#include "asckit/core.h"

#include <cstdint>
#include <limits>
#include "abi_params.h"
#include "runtime/launch_helper.hpp"

namespace {

using asckit::ops::dev_addr;
using asckit::ops::fits_u32;
using asckit::ops::launch_bundle;

bool is_contiguous_nd(const asckit_tensor_t* t) {
    if (t == nullptr || t->data == nullptr || t->format != ACL_FORMAT_ND) return false;
    if (t->ndim < 1 || t->ndim > ASCKIT_MAX_DIMS) return false;
    const size_t elem_sz = asckit_dtype_size(t->dtype);
    if (elem_sz == 0) return false;
    int64_t expected_stride = static_cast<int64_t>(elem_sz);
    for (int i = 0; i < t->ndim; ++i) {
        if (t->ne[i] < 0) return false;
        if (t->nb[i] != 0 && t->nb[i] != expected_stride) return false;
        if (t->ne[i] > 0 && expected_stride > std::numeric_limits<int64_t>::max() / t->ne[i]) return false;
        expected_stride *= (t->ne[i] == 0 ? 1 : t->ne[i]);
    }
    return true;
}

int64_t tensor_numel(const asckit_tensor_t* t) {
    int64_t n = 1;
    for (int i = 0; i < t->ndim; ++i) n *= t->ne[i];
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

ASCKIT_API asckit_status_t asckit_core_cast(asckit_ctx_t ctx,
                                            const void*  src, aclDataType src_dtype,
                                            void*        dst, aclDataType dst_dtype,
                                            int64_t      n) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || dst == nullptr || n < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_cast: null pointer or negative length");
    }
    if (n == 0) return ASCKIT_OK;
    if (src_dtype == dst_dtype) {
        const size_t elem_sz = asckit_dtype_size(src_dtype);
        if (elem_sz == 0) return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_cast: unsupported dtype");
        return asckit_core_copy(ctx, src, dst, static_cast<size_t>(n) * elem_sz);
    }
    const char* entry = select_cast_entry(src_dtype, dst_dtype);
    if (entry == nullptr) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_cast: unsupported (src_dtype, dst_dtype) pair");
    }
    asckit_unary_params_t p{ dev_addr(src), dev_addr(dst), static_cast<uint64_t>(n) };
    return launch_bundle(ctx, "cast_copy", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_copy(asckit_ctx_t ctx,
                                            const void*  src,
                                            void*        dst,
                                            size_t       nbytes) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || dst == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_copy: null pointer");
    }
    if (nbytes == 0 || src == dst) return ASCKIT_OK;
    asckit_unary_params_t p{ dev_addr(src), dev_addr(dst), static_cast<uint64_t>(nbytes) };
    return launch_bundle(ctx, "cast_copy", "asckit_k_copy_bytes", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_cast_tensor(asckit_ctx_t           ctx,
                                                   const asckit_tensor_t* src,
                                                   asckit_tensor_t*       dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!is_contiguous_nd(src) || !is_contiguous_nd(dst)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_cast_tensor: expected contiguous ND tensors");
    }
    const int64_t ns = tensor_numel(src);
    const int64_t nd = tensor_numel(dst);
    if (ns != nd) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_cast_tensor: element count mismatch");
    }
    return asckit_core_cast(ctx, src->data, src->dtype, dst->data, dst->dtype, ns);
}

ASCKIT_API asckit_status_t asckit_core_cont_4d(asckit_ctx_t           ctx,
                                               const asckit_tensor_t* src,
                                               void*                  dst,
                                               aclDataType            dst_dtype) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || src->data == nullptr || dst == nullptr ||
        src->ndim < 1 || src->ndim > ASCKIT_MAX_DIMS) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_cont_4d: invalid argument");
    }
    if (src->dtype != dst_dtype ||
        (src->dtype != ACL_FLOAT && src->dtype != ACL_FLOAT16 && src->dtype != ACL_INT32)) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED,
                         "asckit_core_cont_4d: only matching ACL_FLOAT/ACL_INT32/ACL_FLOAT16 supported");
    }

    const size_t esz = asckit_dtype_size(src->dtype);
    int64_t ne[4] = {1, 1, 1, 1};
    int64_t nb[4] = {static_cast<int64_t>(esz), 0, 0, 0};
    for (int i = 0; i < src->ndim; ++i) {
        if (!fits_u32(src->ne[i])) return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_cont_4d: dim overflow");
        ne[i] = src->ne[i];
        nb[i] = (src->nb[i] != 0) ? src->nb[i] : ((i == 0) ? static_cast<int64_t>(esz) : nb[i - 1] * ne[i - 1]);
    }
    for (int i = src->ndim; i < 4; ++i) nb[i] = nb[i - 1] * ne[i - 1];

    asckit_cont4d_params_t p{};
    p.src = dev_addr(src->data);
    p.dst = dev_addr(dst);
    p.ne0 = static_cast<uint32_t>(ne[0]);
    p.ne1 = static_cast<uint32_t>(ne[1]);
    p.ne2 = static_cast<uint32_t>(ne[2]);
    p.ne3 = static_cast<uint32_t>(ne[3]);
    p.nb0 = static_cast<uint64_t>(nb[0]);
    p.nb1 = static_cast<uint64_t>(nb[1]);
    p.nb2 = static_cast<uint64_t>(nb[2]);
    p.nb3 = static_cast<uint64_t>(nb[3]);

    const char* entry = (src->dtype == ACL_FLOAT16) ? "asckit_k_cont_4d_f16" : "asckit_k_cont_4d_f32";
    return launch_bundle(ctx, "indexing", entry, &p, sizeof(p));
}

}  // extern "C"
