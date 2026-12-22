#include "asckit/adapters/ggml.h"

#include "abi_params.h"
#include "runtime/launch_helper.hpp"

namespace {
using asckit::ops::dev_addr;
using asckit::ops::fits_u32;
using asckit::ops::launch_bundle;
}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_ggml_get_rows_q8_planar(asckit_ctx_t      ctx,
                                                          const int8_t*     src_qs,
                                                          const aclFloat16* src_scales,
                                                          int64_t           src_rows,
                                                          int64_t           cols,
                                                          const void*       idx,
                                                          aclDataType       idx_dtype,
                                                          int64_t           n_idx,
                                                          float*            dst_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src_qs == nullptr || src_scales == nullptr || idx == nullptr || dst_f32 == nullptr ||
        !fits_u32(src_rows) || !fits_u32(cols) || !fits_u32(n_idx) || (cols % 32) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_ggml_get_rows_q8_planar: invalid argument (cols % 32 == 0 required)");
    }
    if (n_idx == 0 || cols == 0) return ASCKIT_OK;
    if (idx_dtype != ACL_INT32 && idx_dtype != ACL_INT64) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED,
                         "asckit_ggml_get_rows_q8_planar: idx_dtype must be INT32 or INT64");
    }

    asckit_rows_params_t p{};
    p.src        = dev_addr(src_qs);
    p.src_scales = dev_addr(src_scales);
    p.idx        = dev_addr(idx);
    p.dst        = dev_addr(dst_f32);
    p.src_rows   = static_cast<uint32_t>(src_rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.n_idx      = static_cast<uint32_t>(n_idx);
    p.idx_is_i64 = (idx_dtype == ACL_INT64) ? 1u : 0u;
    return launch_bundle(ctx, "indexing", "asckit_k_get_rows_q8_0_planar", &p, sizeof(p));
}

}  // extern "C"
