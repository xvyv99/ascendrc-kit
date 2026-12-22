#include "asckit/core.h"

#include "abi_params.h"
#include "runtime/launch_helper.hpp"

namespace {
using asckit::ops::dev_addr;
using asckit::ops::fits_u32;
using asckit::ops::launch_bundle;
}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_core_rms_norm_f32(asckit_ctx_t ctx,
                                                    int64_t      rows,
                                                    int64_t      cols,
                                                    const float* x,
                                                    const float* w,
                                                    float*       dst,
                                                    float        eps) {
    return asckit_core_rms_norm_wrows_f32(ctx, rows, cols, 1, x, w, dst, eps);
}

ASCKIT_API asckit_status_t asckit_core_rms_norm_wrows_f32(asckit_ctx_t ctx,
                                                          int64_t      rows,
                                                          int64_t      cols,
                                                          int64_t      w_rows,
                                                          const float* x,
                                                          const float* w,
                                                          float*       dst,
                                                          float        eps) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || dst == nullptr || !fits_u32(rows) || !fits_u32(cols) || w_rows <= 0 || w_rows > 65535) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_rms_norm_wrows_f32: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;

    asckit_norm_params_t p{};
    p.x        = dev_addr(x);
    p.w        = dev_addr(w);
    p.out_norm = dev_addr(dst);
    p.rows     = static_cast<uint32_t>(rows);
    p.cols     = static_cast<uint32_t>(cols);
    p.eps      = eps;
    p.flags    = ((w != nullptr) ? 1u : 0u) | (static_cast<uint32_t>(w_rows) << 16);
    return launch_bundle(ctx, "norm", "asckit_k_rms_norm_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_l2_norm_f32(asckit_ctx_t ctx,
                                                   int64_t      rows,
                                                   int64_t      cols,
                                                   const float* x,
                                                   float*       dst,
                                                   float        eps) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || dst == nullptr || !fits_u32(rows) || !fits_u32(cols) || eps < 0.0f) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_l2_norm_f32: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;

    asckit_norm_params_t p{};
    p.x        = dev_addr(x);
    p.out_norm = dev_addr(dst);
    p.rows     = static_cast<uint32_t>(rows);
    p.cols     = static_cast<uint32_t>(cols);
    p.eps      = eps;
    return launch_bundle(ctx, "norm", "asckit_k_l2_norm_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_sum_rows_f32(asckit_ctx_t ctx,
                                                    int64_t      rows,
                                                    int64_t      cols,
                                                    const float* x,
                                                    float*       dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || dst == nullptr || !fits_u32(rows) || !fits_u32(cols)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_sum_rows_f32: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;

    asckit_norm_params_t p{};
    p.x        = dev_addr(x);
    p.out_norm = dev_addr(dst);
    p.rows     = static_cast<uint32_t>(rows);
    p.cols     = static_cast<uint32_t>(cols);
    return launch_bundle(ctx, "norm", "asckit_k_sum_rows_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_layer_norm_f32(asckit_ctx_t ctx,
                                                      int64_t      rows,
                                                      int64_t      cols,
                                                      const float* x,
                                                      const float* w,
                                                      const float* b,
                                                      float*       dst,
                                                      float        eps) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || dst == nullptr || !fits_u32(rows) || !fits_u32(cols)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_layer_norm_f32: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;

    asckit_norm_params_t p{};
    p.x        = dev_addr(x);
    p.w        = dev_addr(w);
    p.b        = dev_addr(b);
    p.out_norm = dev_addr(dst);
    p.rows     = static_cast<uint32_t>(rows);
    p.cols     = static_cast<uint32_t>(cols);
    p.eps      = eps;
    p.flags    = ((w != nullptr) ? 1u : 0u) | ((b != nullptr) ? 2u : 0u);
    return launch_bundle(ctx, "norm", "asckit_k_layer_norm_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_softmax_f32(asckit_ctx_t ctx,
                                                   int64_t      rows,
                                                   int64_t      cols,
                                                   const float* x,
                                                   const void*  mask,
                                                   aclDataType  mask_dtype,
                                                   int64_t      mask_rows,
                                                   float*       dst,
                                                   float        scale) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || dst == nullptr || !fits_u32(rows) || !fits_u32(cols)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_softmax_f32: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;
    if (mask != nullptr) {
        if ((mask_dtype != ACL_FLOAT && mask_dtype != ACL_FLOAT16) ||
            !fits_u32(mask_rows) || mask_rows <= 0) {
            return ctx->fail(ASCKIT_ERR_UNSUPPORTED,
                             "asckit_core_softmax_f32: unsupported mask dtype or mask_rows");
        }
    }

    asckit_softmax_params_t p{};
    p.x         = dev_addr(x);
    p.mask      = dev_addr(mask);
    p.dst       = dev_addr(dst);
    p.rows      = static_cast<uint32_t>(rows);
    p.cols      = static_cast<uint32_t>(cols);
    p.mask_rows = (mask != nullptr) ? static_cast<uint32_t>(mask_rows) : 0u;
    p.flags     = ((mask != nullptr) ? 1u : 0u) | ((mask_dtype == ACL_FLOAT16) ? 2u : 0u);
    p.scale     = scale;
    return launch_bundle(ctx, "softmax", "asckit_k_softmax_f32", &p, sizeof(p));
}

}  // extern "C"
