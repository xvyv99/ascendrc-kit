#include "runtime/context.hpp"

#include <memory>
#include "acl/acl.h"
#include "runtime/memory.hpp"

asckit_status_t asckit_ctx::ensure_device() {
    thread_local int32_t tls_device = -1;
    if (tls_device == device_id) {
        return ASCKIT_OK;
    }
    aclError err = aclrtSetDevice(device_id);
    if (err != ACL_SUCCESS) {
        return fail(ASCKIT_ERR_ACL, "aclrtSetDevice failed", static_cast<int32_t>(err));
    }
    tls_device = device_id;
    return ASCKIT_OK;
}

extern "C" {

ASCKIT_API const char* asckit_status_str(asckit_status_t status) {
    switch (status) {
        case ASCKIT_OK:                  return "ASCKIT_OK";
        case ASCKIT_ERR_INVALID_ARG:     return "ASCKIT_ERR_INVALID_ARG";
        case ASCKIT_ERR_UNSUPPORTED:     return "ASCKIT_ERR_UNSUPPORTED";
        case ASCKIT_ERR_OOM:             return "ASCKIT_ERR_OOM";
        case ASCKIT_ERR_KERNEL_LOAD:     return "ASCKIT_ERR_KERNEL_LOAD";
        case ASCKIT_ERR_KERNEL_LAUNCH:   return "ASCKIT_ERR_KERNEL_LAUNCH";
        case ASCKIT_ERR_ACL:             return "ASCKIT_ERR_ACL";
        case ASCKIT_ERR_NOT_INITIALIZED: return "ASCKIT_ERR_NOT_INITIALIZED";
        default:                         return "ASCKIT_ERR_UNKNOWN";
    }
}

ASCKIT_API asckit_status_t asckit_ctx_create(const asckit_ctx_desc_t* desc,
                                             asckit_ctx_t*            out_ctx) {
    if (out_ctx == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    *out_ctx = nullptr;

    const asckit_ctx_desc_t cfg = (desc != nullptr) ? *desc : asckit_ctx_desc_default();
    if (cfg.device_id < 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }

    auto ctx = std::make_unique<asckit_ctx>();
    ctx->device_id            = cfg.device_id;
    ctx->manage_acl_lifecycle = (cfg.manage_acl_lifecycle != 0);

    if (ctx->manage_acl_lifecycle) {
        aclError err = aclInit(nullptr);
        if (err != ACL_SUCCESS) {
            return ASCKIT_ERR_ACL;
        }
    }

    aclError err = aclrtSetDevice(ctx->device_id);
    if (err != ACL_SUCCESS) {
        if (ctx->manage_acl_lifecycle) {
            aclFinalize();
        }
        return ASCKIT_ERR_ACL;
    }

    if (cfg.external_stream != nullptr) {
        ctx->stream      = cfg.external_stream;
        ctx->owns_stream = false;
    } else {
        err = aclrtCreateStream(&ctx->stream);
        if (err != ACL_SUCCESS) {
            aclrtResetDevice(ctx->device_id);
            if (ctx->manage_acl_lifecycle) {
                aclFinalize();
            }
            return ASCKIT_ERR_ACL;
        }
        ctx->owns_stream = true;
    }

    if (cfg.workspace_init_bytes > 0) {
        asckit_status_t st = ctx->arena.reserve(cfg.workspace_init_bytes);
        if (st != ASCKIT_OK) {
            if (ctx->owns_stream && ctx->stream) {
                aclrtDestroyStream(ctx->stream);
            }
            aclrtResetDevice(ctx->device_id);
            if (ctx->manage_acl_lifecycle) {
                aclFinalize();
            }
            return st;
        }
    }

    *out_ctx = ctx.release();
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ctx_destroy(asckit_ctx_t ctx) {
    if (ctx == nullptr) {
        return ASCKIT_OK;
    }

    ctx->ensure_device();
    if (ctx->stream != nullptr) {
        aclrtSynchronizeStream(ctx->stream);
    }

    ctx->arena.release();
    ctx->loader.unload_all();
    if (ctx->rope_cos_lut != nullptr) {
        asckit::runtime::aligned_free(ctx->rope_cos_lut);
        ctx->rope_cos_lut = nullptr;
    }
    if (ctx->rope_sin_lut != nullptr) {
        asckit::runtime::aligned_free(ctx->rope_sin_lut);
        ctx->rope_sin_lut = nullptr;
    }
    if (ctx->vec_desc_ring != nullptr) {
        asckit::runtime::aligned_free(ctx->vec_desc_ring);
        ctx->vec_desc_ring = nullptr;
    }
    ctx->rope_lut_rows = 0;
    ctx->rope_lut_hd   = 0;
    ctx->rope_lut_base = 0.0f;

    if (ctx->owns_stream && ctx->stream != nullptr) {
        aclrtDestroyStream(ctx->stream);
        ctx->stream = nullptr;
    }

    aclrtResetDevice(ctx->device_id);
    if (ctx->manage_acl_lifecycle) {
        aclFinalize();
    }

    delete ctx;
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ctx_sync(asckit_ctx_t ctx) {
    if (ctx == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    ctx->clear_error();
    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) {
        return st;
    }
    aclError err = aclrtSynchronizeStream(ctx->stream);
    ctx->arena.reset();
    if (err != ACL_SUCCESS) {
        return ctx->fail(ASCKIT_ERR_ACL, "aclrtSynchronizeStream failed",
                         static_cast<int32_t>(err));
    }
    return ASCKIT_OK;
}

ASCKIT_API aclrtStream asckit_ctx_get_stream(asckit_ctx_t ctx) {
    return (ctx != nullptr) ? ctx->stream : nullptr;
}

ASCKIT_API int32_t asckit_ctx_get_device(asckit_ctx_t ctx) {
    return (ctx != nullptr) ? ctx->device_id : -1;
}

ASCKIT_API const char* asckit_ctx_get_last_error(asckit_ctx_t ctx) {
    return (ctx != nullptr) ? ctx->last_error.c_str() : "";
}

ASCKIT_API int32_t asckit_ctx_get_last_acl_error(asckit_ctx_t ctx) {
    return (ctx != nullptr) ? ctx->last_acl_error : 0;
}

ASCKIT_API asckit_status_t asckit_malloc(size_t size, size_t alignment, void** out_ptr) {
    return asckit::runtime::aligned_malloc(size, alignment, out_ptr);
}

ASCKIT_API asckit_status_t asckit_free(void* ptr) {
    return asckit::runtime::aligned_free(ptr);
}

}  // extern "C"
