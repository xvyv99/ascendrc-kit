#include "asckit/core.h"

#include "abi_params.h"
#include "runtime/launch_helper.hpp"

namespace {
using asckit::ops::dev_addr;
using asckit::ops::fits_u32;
using asckit::ops::launch_bundle;
}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_core_get_rows(asckit_ctx_t ctx,
                                                aclDataType  dtype,
                                                const void*  src,
                                                int64_t      src_rows,
                                                int64_t      cols,
                                                const void*  idx,
                                                aclDataType  idx_dtype,
                                                int64_t      n_idx,
                                                void*        dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || idx == nullptr || dst == nullptr ||
        !fits_u32(src_rows) || !fits_u32(cols) || !fits_u32(n_idx)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_get_rows: invalid argument");
    }
    if (n_idx == 0 || cols == 0) return ASCKIT_OK;
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_get_rows: unsupported dtype");
    }
    if (idx_dtype != ACL_INT32 && idx_dtype != ACL_INT64) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_get_rows: idx_dtype must be INT32 or INT64");
    }

    asckit_rows_params_t p{};
    p.src        = dev_addr(src);
    p.idx        = dev_addr(idx);
    p.dst        = dev_addr(dst);
    p.src_rows   = static_cast<uint32_t>(src_rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.n_idx      = static_cast<uint32_t>(n_idx);
    p.idx_is_i64 = (idx_dtype == ACL_INT64) ? 1u : 0u;
    const char* entry = (dtype == ACL_FLOAT) ? "asckit_k_get_rows_f32" : "asckit_k_get_rows_f16";
    return launch_bundle(ctx, "indexing", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_get_rows_f16_nz128(asckit_ctx_t      ctx,
                                                          const aclFloat16* src_nz,
                                                          int64_t           src_rows,
                                                          int64_t           cols,
                                                          const void*       idx,
                                                          aclDataType       idx_dtype,
                                                          int64_t           n_idx,
                                                          float*            dst_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src_nz == nullptr || idx == nullptr || dst_f32 == nullptr ||
        !fits_u32(src_rows) || !fits_u32(cols) || !fits_u32(n_idx) ||
        (src_rows % 128) != 0 || (cols % 1024) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_get_rows_f16_nz128: invalid argument");
    }
    if (n_idx == 0 || cols == 0) return ASCKIT_OK;
    if (idx_dtype != ACL_INT32 && idx_dtype != ACL_INT64) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED,
                         "asckit_core_get_rows_f16_nz128: idx_dtype must be INT32 or INT64");
    }

    asckit_rows_params_t p{};
    p.src        = dev_addr(src_nz);
    p.idx        = dev_addr(idx);
    p.dst        = dev_addr(dst_f32);
    p.src_rows   = static_cast<uint32_t>(src_rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.n_idx      = static_cast<uint32_t>(n_idx);
    p.idx_is_i64 = (idx_dtype == ACL_INT64) ? 1u : 0u;
    return launch_bundle(ctx, "indexing", "asckit_k_get_rows_f16_nz128", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_set_rows(asckit_ctx_t ctx,
                                                aclDataType  dtype,
                                                const void*  src,
                                                const void*  idx,
                                                aclDataType  idx_dtype,
                                                int64_t      n_idx,
                                                void*        dst,
                                                int64_t      dst_rows,
                                                int64_t      cols) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || idx == nullptr || dst == nullptr ||
        !fits_u32(dst_rows) || !fits_u32(cols) || !fits_u32(n_idx)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_set_rows: invalid argument");
    }
    if (n_idx == 0 || cols == 0) return ASCKIT_OK;
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_set_rows: unsupported dtype");
    }
    if (idx_dtype != ACL_INT32 && idx_dtype != ACL_INT64) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_set_rows: idx_dtype must be INT32 or INT64");
    }

    asckit_rows_params_t p{};
    p.src        = dev_addr(src);
    p.idx        = dev_addr(idx);
    p.dst        = dev_addr(dst);
    p.dst_rows   = static_cast<uint32_t>(dst_rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.n_idx      = static_cast<uint32_t>(n_idx);
    p.idx_is_i64 = (idx_dtype == ACL_INT64) ? 1u : 0u;
    const char* entry = (dtype == ACL_FLOAT) ? "asckit_k_set_rows_f32" : "asckit_k_set_rows_f16";
    return launch_bundle(ctx, "indexing", entry, &p, sizeof(p));
}

}  // extern "C"
