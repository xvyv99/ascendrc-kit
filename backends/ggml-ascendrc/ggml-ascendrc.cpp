#include "ggml-ascendrc.h"
#include "buffer.hpp"
#include "context.hpp"
#include "graph_opt.hpp"
#include "ops.hpp"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace ggml_ascendrc;

namespace {

// Environment variables recognized by ggml-ascendrc:
//   GGML_ASCENDRC_PROFILE          - set to print per-op graph timing breakdown
//   GGML_ASCENDRC_DISABLE_FUSION   - 1 disables graph_optimize fusions
//   GGML_ASCENDRC_MAX_BUF_MB       - per-allocation buffer cap in MiB (default 1024; avoids >=16 GiB SMMU BW cliff)
//   GGML_ASCENDRC_DENSE_FIRST      - 0 disables prioritizing dense weights in buffer allocation
//   GGML_ASCENDRC_DENSE_Q4         - 0 (default) off; 1=output.weight Q6_K, 2=+Q8_0, 3=+Q5_K -> Q4_0 i4nz
//   GGML_ASCENDRC_Q5K_COMPACT      - 0 disables compact Q5_K packing
//   GGML_ASCENDRC_IQ3_COMPACT      - 0 disables compact IQ3 packing
//   GGML_ASCENDRC_IQ3_COMPACT_MAX  - exclusive upper bound on blk.<il> index for compact IQ3 (-1 = no cap, 0 disables blk.*)
//   GGML_ASCENDRC_IQ4_XS           - 0 disables IQ4_XS compact packing
//   GGML_ASCENDRC_IQ3_I4NZ         - 0 forces lossless compact unpack instead of IQ3->q4_odd (IQ3_XXS 62->60)
//   GGML_ASCENDRC_MMAP_BUFT        - 1 enables buffer_from_host_ptr device capability
static ggml_guid_t ggml_backend_ascendrc_guid() {
    static ggml_guid guid = {
        0x41, 0x73, 0x63, 0x52, 0x43, 0x30, 0x31, 0x30,
        0x20, 0x64, 0x61, 0x76, 0x2d, 0x6d, 0x33, 0x30
    };
    return &guid;
}

struct AscEventCtx {
    aclrtEvent ev = nullptr;
};

// -- backend interface -------------------------------------------------------

static const char * asc_backend_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "AscendRC0";
}

static void asc_backend_free(ggml_backend_t backend) {
    delete static_cast<AscendRCContext *>(backend->context);
    delete backend;
}

static void asc_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor,
                                 const void * data, size_t offset, size_t size) {
    auto * ctx = static_cast<AscendRCContext *>(backend->context);
    ctx->sync();
    tensor->buffer->iface.set_tensor(tensor->buffer, tensor, data, offset, size);
}

static void asc_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor,
                                 void * data, size_t offset, size_t size) {
    auto * ctx = static_cast<AscendRCContext *>(backend->context);
    ctx->sync();
    tensor->buffer->iface.get_tensor(tensor->buffer, tensor, data, offset, size);
}

static void asc_synchronize(ggml_backend_t backend) {
    static_cast<AscendRCContext *>(backend->context)->sync();
}

static bool asc_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst,
                                 const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_ascendrc(backend_src) || !ggml_backend_is_ascendrc(backend_dst)) {
        return false;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst) ||
        src->type != dst->type || ggml_nbytes(src) != ggml_nbytes(dst)) {
        return false;
    }
    auto * ctx = static_cast<AscendRCContext *>(backend_dst->context);
    return asckit_core_copy(ctx->raw(), src->data, dst->data, ggml_nbytes(src)) == ASCKIT_OK;
}

static enum ggml_status asc_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * ctx = static_cast<AscendRCContext *>(backend->context);
    ctx->v_idx_cache.ptr = nullptr;
    if (ctx->opt_nodes_lo == nullptr || cgraph->nodes == nullptr ||
        static_cast<const void *>(cgraph->nodes) < ctx->opt_nodes_lo ||
        static_cast<const void *>(cgraph->nodes) > ctx->opt_nodes_hi) {
        ctx->fused_nodes.clear();
        ctx->optimized_graph = nullptr;
        ctx->opt_nodes_lo    = nullptr;
        ctx->opt_nodes_hi    = nullptr;
    }
    static const bool kProf = (std::getenv("GGML_ASCENDRC_PROFILE") != nullptr);
    if (!kProf) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * node = cgraph->nodes[i];
            if (node == nullptr) continue;
            enum ggml_status st = compute_node(ctx, node);
            if (st != GGML_STATUS_SUCCESS) {
                GGML_LOG_ERROR("AscendRC: graph_compute failed at node %d (%s, op=%s)\n",
                               i, node->name, ggml_op_name(node->op));
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }
    std::map<std::string, std::pair<int, double>> stats;
    double total_ms = 0.0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr) continue;
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) continue;
        ctx->sync();
        auto t0 = std::chrono::steady_clock::now();
        enum ggml_status st = compute_node(ctx, node);
        ctx->sync();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (st != GGML_STATUS_SUCCESS) {
            GGML_LOG_ERROR("AscendRC: graph_compute failed at node %d (%s, op=%s)\n",
                           i, node->name, ggml_op_name(node->op));
            return st;
        }
        std::string key = ggml_op_name(node->op);
        if (node->op == GGML_OP_MUL_MAT && node->src[0]) {
            key += std::string("[") + ggml_type_name(node->src[0]->type) +
                   " M=" + std::to_string(node->src[1]->ne[1]) +
                   " N=" + std::to_string(node->src[0]->ne[1]) +
                   " K=" + std::to_string(node->src[0]->ne[0]) + "]";
        } else if (node->op == GGML_OP_MUL_MAT_ID && node->src[0] && node->src[2]) {
            key += std::string("[") + ggml_type_name(node->src[0]->type) +
                   " M=" + std::to_string(node->src[2]->ne[1]) +
                   " N=" + std::to_string(node->src[0]->ne[1]) +
                   " K=" + std::to_string(node->src[0]->ne[0]) + "]";
        } else if (node->op == GGML_OP_GATED_DELTA_NET && node->src[2]) {
            key += "[M=" + std::to_string(node->src[2]->ne[2]) + "]";
        }
        auto & e = stats[key];
        e.first += 1;
        e.second += ms;
        total_ms += ms;
    }
    std::vector<std::pair<std::string, std::pair<int, double>>> vec(stats.begin(), stats.end());
    std::sort(vec.begin(), vec.end(), [](const auto & a, const auto & b) { return a.second.second > b.second.second; });
    std::fprintf(stderr, "\n=== AscendRC graph profile (n_nodes=%d, total=%.2f ms) ===\n", cgraph->n_nodes, total_ms);
    for (size_t i = 0; i < std::min<size_t>(vec.size(), 25); ++i) {
        std::fprintf(stderr, "  %-42s x%-4d  %8.2f ms (%5.1f%%, avg %.3f ms)\n",
                     vec[i].first.c_str(), vec[i].second.first, vec[i].second.second,
                     100.0 * vec[i].second.second / (total_ms + 1e-9),
                     vec[i].second.second / vec[i].second.first);
    }
    return GGML_STATUS_SUCCESS;
}

static void asc_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * ctx = static_cast<AscendRCContext *>(backend->context);
    auto * ev  = static_cast<AscEventCtx *>(event->context);
    aclrtRecordEvent(ev->ev, ctx->stream());
}

static void asc_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * ctx = static_cast<AscendRCContext *>(backend->context);
    auto * ev  = static_cast<AscEventCtx *>(event->context);
    aclrtStreamWaitEvent(ctx->stream(), ev->ev);
}

static void asc_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph,
                               ggml_backend_graph_optimize_params * params) {
    auto * ctx = static_cast<AscendRCContext *>(backend->context);
    optimize_graph(ctx, cgraph, params);
}

static const ggml_backend_i kAscBackendIface = {
    /* .get_name            = */ asc_backend_get_name,
    /* .free                = */ asc_backend_free,
    /* .set_tensor_async    = */ asc_set_tensor_async,
    /* .get_tensor_async    = */ asc_get_tensor_async,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ asc_cpy_tensor_async,
    /* .synchronize         = */ asc_synchronize,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ asc_graph_compute,
    /* .event_record        = */ asc_event_record,
    /* .event_wait          = */ asc_event_wait,
    /* .graph_optimize      = */ asc_graph_optimize,
};

// -- device interface --------------------------------------------------------

static const char * asc_dev_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "AscendRC0";
}

static const char * asc_dev_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "Ascend 310B1 RC (asckit direct dav-m300)";
}

static void asc_dev_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_UNUSED(dev);
    size_t f = 0, t = 0;
    if (aclrtGetMemInfo(ACL_HBM_MEM, &f, &t) == ACL_SUCCESS && t > 0) {
        *free  = f;
        *total = t;
        return;
    }
    if (aclrtGetMemInfo(ACL_DDR_MEM, &f, &t) == ACL_SUCCESS && t > 0) {
        *free  = f;
        *total = t;
        return;
    }
    *free  = 0;
    *total = 0;
}

static enum ggml_backend_dev_type asc_dev_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static void asc_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = asc_dev_get_name(dev);
    props->description = asc_dev_get_description(dev);
    props->type        = asc_dev_get_type(dev);
    props->device_id   = nullptr;
    asc_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    static const bool kMmapBuft = (std::getenv("GGML_ASCENDRC_MMAP_BUFT") != nullptr &&
                                   std::getenv("GGML_ASCENDRC_MMAP_BUFT")[0] == '1');
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ kMmapBuft,
        /* .events                = */ true,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t asc_dev_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
    return ggml_backend_ascendrc_init(0);
}

static ggml_backend_buffer_type_t asc_dev_get_buffer_type(ggml_backend_dev_t dev) {
    return get_buffer_type(dev);
}

static bool asc_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    return supports_op(op);
}

static bool asc_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return is_ascendrc_buft(buft);
}

static bool asc_dev_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    return op->op == GGML_OP_MUL_MAT;
}

static ggml_backend_event_t asc_dev_event_new(ggml_backend_dev_t dev) {
    auto * ctx = new AscEventCtx();
    if (aclrtCreateEvent(&ctx->ev) != ACL_SUCCESS) {
        delete ctx;
        return nullptr;
    }
    auto * event = new ggml_backend_event { dev, ctx };
    return event;
}

static void asc_dev_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    if (event != nullptr) {
        auto * ctx = static_cast<AscEventCtx *>(event->context);
        if (ctx != nullptr) {
            if (ctx->ev != nullptr) aclrtDestroyEvent(ctx->ev);
            delete ctx;
        }
        delete event;
    }
}

static void asc_dev_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    if (event != nullptr && event->context != nullptr) {
        auto * ctx = static_cast<AscEventCtx *>(event->context);
        aclrtSynchronizeEvent(ctx->ev);
    }
}

static ggml_backend_buffer_t asc_dev_buffer_from_host_ptr(
        ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(max_tensor_size);
    return create_buffer_from_host_ptr(dev, ptr, size);
}

static const ggml_backend_device_i kAscDevIface = {
    /* .get_name             = */ asc_dev_get_name,
    /* .get_description      = */ asc_dev_get_description,
    /* .get_memory           = */ asc_dev_get_memory,
    /* .get_type             = */ asc_dev_get_type,
    /* .get_props            = */ asc_dev_get_props,
    /* .init_backend         = */ asc_dev_init_backend,
    /* .get_buffer_type      = */ asc_dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ asc_dev_buffer_from_host_ptr,
    /* .supports_op          = */ asc_dev_supports_op,
    /* .supports_buft        = */ asc_dev_supports_buft,
    /* .offload_op           = */ asc_dev_offload_op,
    /* .event_new            = */ asc_dev_event_new,
    /* .event_free           = */ asc_dev_event_free,
    /* .event_synchronize    = */ asc_dev_event_synchronize,
};

// -- reg interface -----------------------------------------------------------

static const char * asc_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_ASCENDRC_NAME;
}

static size_t asc_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    uint32_t count = 0;
    if (aclrtGetDeviceCount(&count) != ACL_SUCCESS) {
        return 0;
    }
    return count > 0 ? 1 : 0;
}

static ggml_backend_dev_t asc_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device dev = {
        /* .iface   = */ kAscDevIface,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };
    return &dev;
}

static const ggml_backend_reg_i kAscRegIface = {
    /* .get_name         = */ asc_reg_get_name,
    /* .get_device_count = */ asc_reg_get_device_count,
    /* .get_device       = */ asc_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

}  // namespace

ggml_backend_t ggml_backend_ascendrc_init(int device) {
    auto * ctx = new AscendRCContext(device);
    auto * backend = new ggml_backend {
        /* .guid    = */ ggml_backend_ascendrc_guid(),
        /* .iface   = */ kAscBackendIface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_ascendrc_reg(), 0),
        /* .context = */ ctx,
    };
    return backend;
}

bool ggml_backend_is_ascendrc(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_ascendrc_guid());
}

ggml_backend_reg_t ggml_backend_ascendrc_reg(void) {
    static bool acl_ready = false;
    if (!acl_ready) {
        // Safe if caller hasn't initialized ACL yet; asckit_ctx_create handles repeated calls.
        uint32_t cnt = 0;
        if (aclrtGetDeviceCount(&cnt) != ACL_SUCCESS) {
            aclInit(nullptr);
        }
        acl_ready = true;
    }
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ kAscRegIface,
        /* .context     = */ nullptr,
    };
    return &reg;
}

static int ggml_backend_ascendrc_score(void) {
    uint32_t cnt = 0;
    if (aclrtGetDeviceCount(&cnt) != ACL_SUCCESS) {
        if (aclInit(nullptr) != ACL_SUCCESS || aclrtGetDeviceCount(&cnt) != ACL_SUCCESS) {
            return 0;
        }
    }
    return cnt > 0 ? 1 : 0;
}

GGML_BACKEND_DL_IMPL(ggml_backend_ascendrc_reg)
GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_ascendrc_score)
