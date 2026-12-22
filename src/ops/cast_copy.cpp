#include "asckit/ops.h"

#include <cstdint>
#include <limits>
#include "abi_params.h"
#include "runtime/context.hpp"

namespace {

bool is_contiguous_nd(const asckit_tensor_t* t) {
    if (t == nullptr || t->data == nullptr || t->format != ACL_FORMAT_ND) {
        return false;
    }
    if (t->ndim < 1 || t->ndim > ASCKIT_MAX_DIMS) {
        return false;
    }
    const size_t elem_sz = asckit_dtype_size(t->dtype);
    if (elem_sz == 0) {
        return false;
    }
    int64_t expected_stride = static_cast<int64_t>(elem_sz);
    for (int i = 0; i < t->ndim; ++i) {
        if (t->ne[i] < 0) {
            return false;
        }
        if (t->nb[i] != 0 && t->nb[i] != expected_stride) {
            return false;
        }
        if (t->ne[i] > 0 && expected_stride > std::numeric_limits<int64_t>::max() / t->ne[i]) {
            return false;
        }
        expected_stride *= (t->ne[i] == 0 ? 1 : t->ne[i]);
    }
    return true;
}

int64_t tensor_numel(const asckit_tensor_t* t) {
    int64_t n = 1;
    for (int i = 0; i < t->ndim; ++i) {
        n *= t->ne[i];
    }
    return n;
}

const char* select_cast_entry(aclDataType src, aclDataType dst) {
    if (src == ACL_FLOAT   && dst == ACL_FLOAT16) return "asckit_k_cast_f32_to_f16";
    if (src == ACL_FLOAT16 && dst == ACL_FLOAT)   return "asckit_k_cast_f16_to_f32";
    if (src == ACL_FLOAT   && dst == ACL_BF16)    return "asckit_k_cast_f32_to_bf16";
    if (src == ACL_BF16    && dst == ACL_FLOAT)   return "asckit_k_cast_bf16_to_f32";
    if (src == ACL_INT32   && dst == ACL_FLOAT)   return "asckit_k_cast_i32_to_f32";
    if (src == ACL_FLOAT   && dst == ACL_INT32)   return "asckit_k_cast_f32_to_i32";
    if (src == ACL_FLOAT16 && dst == ACL_INT8)    return "asckit_k_cast_f16_to_i8";
    if (src == ACL_INT8    && dst == ACL_FLOAT16) return "asckit_k_cast_i8_to_f16";
    return nullptr;
}

}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_cast(asckit_ctx_t ctx,
                                       const void*  src, aclDataType src_dtype,
                                       void*        dst, aclDataType dst_dtype,
                                       int64_t      n) {
    if (ctx == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    ctx->clear_error();
    if (src == nullptr || dst == nullptr || n < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_cast: null pointer or negative length");
    }
    if (n == 0) {
        return ASCKIT_OK;
    }
    if (src_dtype == dst_dtype) {
        const size_t elem_sz = asckit_dtype_size(src_dtype);
        if (elem_sz == 0) {
            return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_cast: unsupported dtype");
        }
        return asckit_copy_bytes(ctx, src, dst, static_cast<size_t>(n) * elem_sz);
    }

    const char* entry = select_cast_entry(src_dtype, dst_dtype);
    if (entry == nullptr) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED,
                         "asckit_cast: unsupported (src_dtype, dst_dtype) pair");
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) {
        return st;
    }

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("cast_copy", entry, &stub, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err);
    }

    struct {
        const void* src;
        void*       dst;
        uint64_t    n;
    } args{ src, dst, static_cast<uint64_t>(n) };

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &args, sizeof(args), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err, rt_err);
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_copy_bytes(asckit_ctx_t ctx,
                                             const void*  src,
                                             void*        dst,
                                             size_t       nbytes) {
    if (ctx == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    ctx->clear_error();
    if (src == nullptr || dst == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_copy_bytes: null pointer");
    }
    if (nbytes == 0 || src == dst) {
        return ASCKIT_OK;
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) {
        return st;
    }

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("cast_copy", "asckit_k_copy_bytes", &stub, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err);
    }

    struct {
        const void* src;
        void*       dst;
        uint64_t    nbytes;
    } args{ src, dst, static_cast<uint64_t>(nbytes) };

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &args, sizeof(args), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err, rt_err);
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_cast_tensor(asckit_ctx_t           ctx,
                                              const asckit_tensor_t* src,
                                              asckit_tensor_t*       dst) {
    if (ctx == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    ctx->clear_error();
    if (!is_contiguous_nd(src) || !is_contiguous_nd(dst)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_cast_tensor: expected contiguous ND tensors");
    }
    const int64_t ns = tensor_numel(src);
    const int64_t nd = tensor_numel(dst);
    if (ns != nd) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_cast_tensor: element count mismatch");
    }
    return asckit_cast(ctx, src->data, src->dtype, dst->data, dst->dtype, ns);
}

ASCKIT_API asckit_status_t asckit_dequant_q8_0_planar_to_f16(asckit_ctx_t      ctx,
                                                             int64_t           n_elems,
                                                             const int8_t*     src_qs,
                                                             const aclFloat16* src_scales,
                                                             aclFloat16*       dst_f16) {
    if (ctx == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    ctx->clear_error();
    if (src_qs == nullptr || src_scales == nullptr || dst_f16 == nullptr ||
        n_elems < 0 || (n_elems % 32) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_dequant_q8_0_planar_to_f16: invalid pointer or n_elems not multiple of 32");
    }
    if (n_elems == 0) {
        return ASCKIT_OK;
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) {
        return st;
    }

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("dequant_q8", "asckit_k_dequant_q8_0_planar_to_f16", &stub, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err);
    }

    struct {
        const int8_t*     qs;
        const aclFloat16* scales;
        aclFloat16*       dst;
        uint64_t          n_blocks;
    } args{ src_qs, src_scales, dst_f16, static_cast<uint64_t>(n_elems / 32) };

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &args, sizeof(args), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err, rt_err);
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_dequant_q8_0_nz128_to_f16(asckit_ctx_t      ctx,
                                                            int64_t           n_elems,
                                                            const int8_t*     src_qs_nz,
                                                            const aclFloat16* src_scales_nz,
                                                            aclFloat16*       dst_f16_nz) {
    if (ctx == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    ctx->clear_error();
    if (src_qs_nz == nullptr || src_scales_nz == nullptr || dst_f16_nz == nullptr ||
        n_elems < 0 || (n_elems % (128LL * 1024LL)) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_dequant_q8_0_nz128_to_f16: invalid pointer or n_elems not multiple of 131072");
    }
    if (n_elems == 0) {
        return ASCKIT_OK;
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) {
        return st;
    }

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("dequant_q8", "asckit_k_dequant_q8_0_nz128_to_f16", &stub, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err);
    }

    struct {
        const int8_t*     qs;
        const aclFloat16* scales;
        aclFloat16*       dst;
        uint64_t          n_blocks;
    } args{ src_qs_nz, src_scales_nz, dst_f16_nz, static_cast<uint64_t>(n_elems / 32) };

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &args, sizeof(args), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err, rt_err);
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_dequant_q8_0_i8nz_to_f16(asckit_ctx_t      ctx,
                                                           int64_t           n_elems,
                                                           const int8_t*     src_qs_i8nz,
                                                           const aclFloat16* src_scales_nz,
                                                           aclFloat16*       dst_f16_nz) {
    if (ctx == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    ctx->clear_error();
    if (src_qs_i8nz == nullptr || src_scales_nz == nullptr || dst_f16_nz == nullptr ||
        n_elems < 0 || (n_elems % (128LL * 1024LL)) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_dequant_q8_0_i8nz_to_f16: invalid pointer or n_elems not multiple of 131072");
    }
    if (n_elems == 0) {
        return ASCKIT_OK;
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) {
        return st;
    }

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("dequant_q8", "asckit_k_dequant_q8_0_i8nz_to_f16", &stub, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err);
    }

    struct {
        const int8_t*     qs;
        const aclFloat16* scales;
        aclFloat16*       dst;
        uint64_t          n_blocks;
    } args{ src_qs_i8nz, src_scales_nz, dst_f16_nz, static_cast<uint64_t>(n_elems / 32) };

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &args, sizeof(args), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err, rt_err);
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_dequant_q4_0_i4nz_to_f16(asckit_ctx_t      ctx,
                                                           int64_t           n_elems,
                                                           const uint8_t*    src_qs_i4nz,
                                                           const aclFloat16* src_scales_nz,
                                                           aclFloat16*       dst_f16_nz) {
    if (ctx == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    ctx->clear_error();
    if (src_qs_i4nz == nullptr || src_scales_nz == nullptr || dst_f16_nz == nullptr ||
        n_elems < 0 || (n_elems % (128LL * 1024LL)) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_dequant_q4_0_i4nz_to_f16: invalid pointer or n_elems not multiple of 131072");
    }
    if (n_elems == 0) {
        return ASCKIT_OK;
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) {
        return st;
    }

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("gemv_q4", "asckit_k_dequant_q4_0_i4nz_to_f16", &stub, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err);
    }

    struct {
        const uint8_t*    qs;
        const aclFloat16* scales;
        aclFloat16*       dst;
        uint64_t          n_blocks;
    } args{ src_qs_i4nz, src_scales_nz, dst_f16_nz, static_cast<uint64_t>(n_elems / 32) };

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &args, sizeof(args), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err, rt_err);
    }
    return ASCKIT_OK;
}

}  // extern "C"
