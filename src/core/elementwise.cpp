#include "asckit/core.h"

#include "abi_params.h"
#include "runtime/launch_helper.hpp"
#include "runtime/memory.hpp"
#include <cstring>

namespace {
using asckit::ops::dev_addr;
using asckit::ops::launch_bundle;
}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_core_ewise(asckit_ctx_t      ctx,
                                             asckit_ewise_op_t op,
                                             aclDataType       dtype,
                                             const void*       a,
                                             const void*       b,
                                             void*             dst,
                                             int64_t           rows,
                                             int64_t           cols,
                                             int64_t           b_rows,
                                             int64_t           b_cols) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (a == nullptr || b == nullptr || dst == nullptr || rows < 0 || cols < 0 || b_rows < 0 || b_cols < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_ewise: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;
    if (static_cast<int>(op) < 0 || static_cast<int>(op) > 3) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_ewise: invalid op");
    }
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_ewise: unsupported dtype");
    }
    uint32_t b_mode = 0;
    if (b_rows == rows && b_cols == cols)  b_mode = 0;
    else if (b_rows == 1 && b_cols == cols) b_mode = 1;
    else if (b_rows == 1 && b_cols == 1)    b_mode = 2;
    else if (b_rows == rows && b_cols == 1) b_mode = 3;
    else return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_ewise: unsupported broadcast shape");

    asckit_ewise_params_t p{};
    p.a = dev_addr(a); p.b = dev_addr(b); p.dst = dev_addr(dst);
    p.rows = static_cast<uint64_t>(rows); p.cols = static_cast<uint64_t>(cols);
    p.op = static_cast<uint32_t>(op); p.b_mode = b_mode;
    return launch_bundle(ctx, "elementwise", dtype == ACL_FLOAT ? "asckit_k_ewise_f32" : "asckit_k_ewise_f16", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_scale_f32(asckit_ctx_t ctx,
                                                 const float* src,
                                                 float*       dst,
                                                 int64_t      n,
                                                 float        scale,
                                                 float        bias) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || dst == nullptr || n < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_scale_f32: invalid argument");
    }
    if (n == 0) return ASCKIT_OK;
    asckit_ewise_params_t p{};
    p.a = dev_addr(src); p.dst = dev_addr(dst);
    p.rows = 1; p.cols = static_cast<uint64_t>(n);
    p.scalar0 = scale; p.scalar1 = bias;
    return launch_bundle(ctx, "elementwise", "asckit_k_scale_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_clamp_f32(asckit_ctx_t ctx,
                                                 const float* src,
                                                 float*       dst,
                                                 int64_t      n,
                                                 float        lo,
                                                 float        hi) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || dst == nullptr || n < 0 || lo > hi) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_clamp_f32: invalid argument");
    }
    if (n == 0) return ASCKIT_OK;
    asckit_ewise_params_t p{};
    p.a = dev_addr(src); p.dst = dev_addr(dst);
    p.rows = 1; p.cols = static_cast<uint64_t>(n);
    p.scalar0 = lo; p.scalar1 = hi;
    return launch_bundle(ctx, "elementwise", "asckit_k_clamp_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_fill(asckit_ctx_t ctx,
                                            aclDataType  dtype,
                                            void*        dst,
                                            int64_t      n,
                                            float        value) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (dst == nullptr || n < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_fill: invalid argument");
    }
    if (n == 0) return ASCKIT_OK;
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_fill: unsupported dtype");
    }
    asckit_ewise_params_t p{};
    p.dst     = dev_addr(dst);
    p.rows    = 1;
    p.cols    = static_cast<uint64_t>(n);
    p.scalar0 = value;
    return launch_bundle(ctx, "elementwise", dtype == ACL_FLOAT ? "asckit_k_fill_f32" : "asckit_k_fill_f16", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_unary(asckit_ctx_t      ctx,
                                             asckit_unary_op_t op,
                                             aclDataType       dtype,
                                             const void*       src,
                                             void*             dst,
                                             int64_t           n) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || dst == nullptr || n < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_unary: invalid argument");
    }
    if (n == 0) return ASCKIT_OK;
    if (static_cast<int>(op) < 0 || static_cast<int>(op) > 12) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_unary: invalid op");
    }
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_unary: unsupported dtype");
    }
    asckit_act_params_t p{};
    p.src0 = dev_addr(src); p.dst = dev_addr(dst);
    p.n = static_cast<uint64_t>(n); p.op = static_cast<uint32_t>(op);
    p.pre_scale = 0.0f;
    return launch_bundle(ctx, "activation", dtype == ACL_FLOAT ? "asckit_k_unary_f32" : "asckit_k_unary_f16", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_scale_unary_f32(asckit_ctx_t      ctx,
                                                       asckit_unary_op_t op,
                                                       const float*      src,
                                                       float*            dst,
                                                       int64_t           n,
                                                       float             pre_scale) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || dst == nullptr || n < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_scale_unary_f32: invalid argument");
    }
    if (n == 0) return ASCKIT_OK;
    if (static_cast<int>(op) < 0 || static_cast<int>(op) > 12) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_scale_unary_f32: invalid op");
    }
    asckit_act_params_t p{};
    p.src0 = dev_addr(src); p.dst = dev_addr(dst);
    p.n = static_cast<uint64_t>(n); p.op = static_cast<uint32_t>(op);
    p.pre_scale = pre_scale;
    return launch_bundle(ctx, "activation", "asckit_k_unary_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_unary_mul_add_f32(asckit_ctx_t      ctx,
                                                         asckit_unary_op_t op,
                                                         int64_t           rows,
                                                         int64_t           cols,
                                                         const float*      gate,
                                                         int               gate_bcast,
                                                         const float*      bias,
                                                         const float*      mul_x,
                                                         int               mul_bcast,
                                                         const float*      res,
                                                         float*            dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (gate == nullptr || dst == nullptr || rows < 0 || cols < 0 ||
        rows > static_cast<int64_t>(UINT32_MAX) || cols > static_cast<int64_t>(UINT32_MAX)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_unary_mul_add_f32: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;
    if (static_cast<int>(op) < 0 || static_cast<int>(op) > 12) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_unary_mul_add_f32: invalid op");
    }
    asckit_act_fused_params_t p{};
    p.gate  = dev_addr(gate);
    p.bias  = dev_addr(bias);
    p.mul_x = dev_addr(mul_x);
    p.res   = dev_addr(res);
    p.dst   = dev_addr(dst);
    p.rows  = static_cast<uint32_t>(rows);
    p.cols  = static_cast<uint32_t>(cols);
    p.op    = static_cast<uint32_t>(op);
    p.flags = (gate_bcast ? 1u : 0u) | (mul_bcast ? 2u : 0u);
    return launch_bundle(ctx, "activation", "asckit_k_unary_mul_add_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_glu(asckit_ctx_t    ctx,
                                           asckit_glu_op_t op,
                                           aclDataType     dtype,
                                           const void*     gate,
                                           const void*     up,
                                           void*           dst,
                                           int64_t         n) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (gate == nullptr || up == nullptr || dst == nullptr || n < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_glu: invalid argument");
    }
    if (n == 0) return ASCKIT_OK;
    if (static_cast<int>(op) < 0 || static_cast<int>(op) > 2) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_glu: invalid op");
    }
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_glu: unsupported dtype");
    }
    asckit_act_params_t p{};
    p.src0 = dev_addr(gate); p.src1 = dev_addr(up); p.dst = dev_addr(dst);
    p.n = static_cast<uint64_t>(n); p.op = static_cast<uint32_t>(op);
    return launch_bundle(ctx, "activation", dtype == ACL_FLOAT ? "asckit_k_glu_f32" : "asckit_k_glu_f16", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_vec_chain_f32(asckit_ctx_t                   ctx,
                                                     const asckit_vec_chain_desc_t* descs,
                                                     int32_t                        count) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (descs == nullptr || count <= 0 || count > ASCKIT_VEC_CHAIN_MAX_OPS) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_vec_chain_f32: invalid argument");
    }
    static_assert(sizeof(asckit_vec_chain_desc_t) == sizeof(asckit_vec_desc_t), "vec_desc ABI mismatch");
    constexpr uint32_t kRingSlots = 64u;
    constexpr size_t   kSlotBytes = ASCKIT_VEC_CHAIN_MAX_OPS * sizeof(asckit_vec_desc_t);
    if (ctx->vec_desc_ring == nullptr) {
        void* ring = nullptr;
        asckit_status_t st = asckit::runtime::aligned_malloc(kRingSlots * kSlotBytes, 128u, &ring);
        if (st != ASCKIT_OK) return st;
        ctx->vec_desc_ring = static_cast<uint8_t*>(ring);
        ctx->vec_desc_slot = 0u;
    }
    uint8_t* slot_ptr = ctx->vec_desc_ring + static_cast<size_t>(ctx->vec_desc_slot) * kSlotBytes;
    ctx->vec_desc_slot = (ctx->vec_desc_slot + 1u) % kRingSlots;
    std::memcpy(slot_ptr, descs, static_cast<size_t>(count) * sizeof(asckit_vec_desc_t));

    asckit_vec_chain_params_t p{};
    p.descs = dev_addr(slot_ptr);
    p.count = static_cast<uint32_t>(count);
    return launch_bundle(ctx, "vec_chain", "asckit_k_vec_chain_f32", &p, sizeof(p));
}

}  // extern "C"
