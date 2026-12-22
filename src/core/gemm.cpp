#include "asckit/core.h"

#include <cstdint>
#include <cstring>
#include "abi_params.h"
#include "runtime/launch_helper.hpp"

namespace {

using asckit::ops::dev_addr;
using asckit::ops::dims_fit_u32;
using asckit::ops::launch_bundle;

constexpr uint32_t kFlagTransA = 1u << 0;
constexpr uint32_t kFlagTransB = 1u << 1;
constexpr uint32_t kFlagBIsNz  = 1u << 2;

bool valid_trans(int32_t t) { return t == ASCKIT_NO_TRANS || t == ASCKIT_TRANS; }

uint32_t float_to_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_core_gemm_f16(asckit_ctx_t      ctx,
                                                int64_t           M,
                                                int64_t           N,
                                                int64_t           K,
                                                const aclFloat16* A,
                                                int32_t           transA,
                                                const aclFloat16* B,
                                                int32_t           transB,
                                                void*             C,
                                                aclDataType       out_dtype,
                                                float             alpha,
                                                float             beta) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || A == nullptr || B == nullptr || C == nullptr ||
        !valid_trans(transA) || !valid_trans(transB)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_gemm_f16: invalid argument");
    }
    if (out_dtype != ACL_FLOAT && out_dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_gemm_f16: unsupported out_dtype");
    }
    const bool use_fast128 = (transA == ASCKIT_NO_TRANS) && (alpha == 1.0f) && (beta == 0.0f) &&
                             ((M % 128) == 0) && ((N % 128) == 0) && ((K % 64) == 0);
    const char* entry = (out_dtype == ACL_FLOAT)
        ? (use_fast128 ? "asckit_k_gemm_f16_f32_fast128" : "asckit_k_gemm_f16_f32")
        : (use_fast128 ? "asckit_k_gemm_f16_f16_fast128" : "asckit_k_gemm_f16_f16");

    asckit_gemm_params_t p{};
    p.A = dev_addr(A); p.B = dev_addr(B); p.C = dev_addr(C);
    p.M = static_cast<uint32_t>(M); p.N = static_cast<uint32_t>(N); p.K = static_cast<uint32_t>(K);
    p.flags = (transA ? kFlagTransA : 0u) | (transB ? kFlagTransB : 0u);
    p.alpha = alpha; p.beta = beta;
    return launch_bundle(ctx, "gemm_f16", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_gemm_f16_batch(asckit_ctx_t      ctx,
                                                      int64_t           batch,
                                                      int64_t           M,
                                                      int64_t           N,
                                                      int64_t           K,
                                                      const aclFloat16* A,
                                                      int32_t           transA,
                                                      const aclFloat16* B,
                                                      int32_t           transB,
                                                      void*             C,
                                                      aclDataType       out_dtype,
                                                      float             alpha,
                                                      float             beta) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (batch <= 0 || !dims_fit_u32(M, N, K) || A == nullptr || B == nullptr || C == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_gemm_f16_batch: invalid argument");
    }
    const size_t out_elem_sz = asckit_dtype_size(out_dtype);
    if (out_dtype != ACL_FLOAT && out_dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_gemm_f16_batch: unsupported out_dtype");
    }
    const size_t stride_a = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t stride_b = static_cast<size_t>(K) * static_cast<size_t>(N);
    const size_t stride_c = static_cast<size_t>(M) * static_cast<size_t>(N) * out_elem_sz;
    uint8_t* c_bytes = static_cast<uint8_t*>(C);
    for (int64_t b = 0; b < batch; ++b) {
        asckit_status_t st = asckit_core_gemm_f16(
            ctx, M, N, K,
            A + static_cast<size_t>(b) * stride_a, transA,
            B + static_cast<size_t>(b) * stride_b, transB,
            c_bytes + static_cast<size_t>(b) * stride_c, out_dtype, alpha, beta);
        if (st != ASCKIT_OK) return st;
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_core_gemm_f16_mixed(asckit_ctx_t      ctx,
                                                      int64_t           M,
                                                      int64_t           N,
                                                      int64_t           K,
                                                      const float*      A_f32,
                                                      const aclFloat16* B_f16,
                                                      int32_t           transB,
                                                      float*            C_f32,
                                                      float             alpha,
                                                      float             beta) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || A_f32 == nullptr || B_f16 == nullptr || C_f32 == nullptr ||
        !valid_trans(transB)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_gemm_f16_mixed: invalid argument");
    }
    asckit_gemm_params_t p{};
    p.A = dev_addr(A_f32); p.B = dev_addr(B_f16); p.C = dev_addr(C_f32);
    p.M = static_cast<uint32_t>(M); p.N = static_cast<uint32_t>(N); p.K = static_cast<uint32_t>(K);
    p.flags = transB ? kFlagTransB : 0u;
    p.alpha = alpha; p.beta = beta;
    return launch_bundle(ctx, "gemm_f16_f32_mixed", "asckit_k_gemm_f16_f32_mixed", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_gemm_bf16(asckit_ctx_t    ctx,
                                                 int64_t         M,
                                                 int64_t         N,
                                                 int64_t         K,
                                                 const uint16_t* A,
                                                 int32_t         transA,
                                                 const uint16_t* B,
                                                 int32_t         transB,
                                                 void*           C,
                                                 aclDataType     out_dtype,
                                                 float           alpha,
                                                 float           beta) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || A == nullptr || B == nullptr || C == nullptr ||
        !valid_trans(transA) || !valid_trans(transB)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_gemm_bf16: invalid argument");
    }
    if (out_dtype != ACL_FLOAT && out_dtype != ACL_BF16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_gemm_bf16: unsupported out_dtype");
    }
    const char* entry = (out_dtype == ACL_FLOAT) ? "asckit_k_gemm_bf16_f32" : "asckit_k_gemm_bf16_bf16";
    asckit_gemm_params_t p{};
    p.A = dev_addr(A); p.B = dev_addr(B); p.C = dev_addr(C);
    p.M = static_cast<uint32_t>(M); p.N = static_cast<uint32_t>(N); p.K = static_cast<uint32_t>(K);
    p.flags = (transA ? kFlagTransA : 0u) | (transB ? kFlagTransB : 0u);
    p.alpha = alpha; p.beta = beta;
    return launch_bundle(ctx, "gemm_f16", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_gemm_i8(asckit_ctx_t  ctx,
                                               int64_t       M,
                                               int64_t       N,
                                               int64_t       K,
                                               const int8_t* A,
                                               int32_t       transA,
                                               const int8_t* B,
                                               int32_t       transB,
                                               void*         C,
                                               aclDataType   out_dtype,
                                               float         deq_scale) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || A == nullptr || B == nullptr || C == nullptr ||
        !valid_trans(transA) || !valid_trans(transB)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_gemm_i8: invalid argument");
    }
    const char* entry = nullptr;
    if (out_dtype == ACL_INT32) {
        const bool fast128 = (transA == ASCKIT_NO_TRANS) && (transB == ASCKIT_TRANS) &&
                             ((M % 128) == 0) && ((N % 128) == 0) &&
                             ((K % 256) == 0) && (K <= 2048);
        entry = fast128 ? "asckit_k_gemm_i8_i32_fast128" : "asckit_k_gemm_i8_i32";
    } else if (out_dtype == ACL_FLOAT) {
        entry = "asckit_k_gemm_i8_f32";
    } else if (out_dtype == ACL_FLOAT16) {
        entry = "asckit_k_gemm_i8_f16_deq";
    } else {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_core_gemm_i8: unsupported out_dtype");
    }
    asckit_gemm_params_t p{};
    p.A = dev_addr(A); p.B = dev_addr(B); p.C = dev_addr(C);
    p.M = static_cast<uint32_t>(M); p.N = static_cast<uint32_t>(N); p.K = static_cast<uint32_t>(K);
    p.flags = (transA ? kFlagTransA : 0u) | (transB ? kFlagTransB : 0u);
    p.deq_bits = float_to_bits(deq_scale);
    return launch_bundle(ctx, "gemm_i8", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_gemv_f16(asckit_ctx_t      ctx,
                                                int64_t           M,
                                                int64_t           N,
                                                int64_t           K,
                                                const float*      A_f32,
                                                const aclFloat16* B_nk_f16,
                                                float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || A_f32 == nullptr || B_nk_f16 == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_gemv_f16: invalid argument");
    }
    asckit_gemm_params_t p{};
    p.A = dev_addr(A_f32); p.B = dev_addr(B_nk_f16); p.C = dev_addr(C_f32);
    p.M = static_cast<uint32_t>(M); p.N = static_cast<uint32_t>(N); p.K = static_cast<uint32_t>(K);
    return launch_bundle(ctx, "gemv_f16", "asckit_k_gemv_f16_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_gemv_f16_nz128(asckit_ctx_t      ctx,
                                                      int64_t           M,
                                                      int64_t           N,
                                                      int64_t           K,
                                                      const float*      A_f32,
                                                      const aclFloat16* B_nz128,
                                                      float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || M > 16 || (N % 128) != 0 || (K % 1024) != 0 || K > 8192 ||
        A_f32 == nullptr || B_nz128 == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_gemv_f16_nz128: invalid argument");
    }
    asckit_gemm_params_t p{};
    p.A = dev_addr(A_f32); p.B = dev_addr(B_nz128); p.C = dev_addr(C_f32);
    p.M = static_cast<uint32_t>(M); p.N = static_cast<uint32_t>(N); p.K = static_cast<uint32_t>(K);
    p.flags = kFlagTransB | kFlagBIsNz;
    return launch_bundle(ctx, "gemv_f16", "asckit_k_gemv_f16_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_core_gemm_f16_nz128(asckit_ctx_t      ctx,
                                                      int64_t           M,
                                                      int64_t           N,
                                                      int64_t           K,
                                                      const aclFloat16* A_f16,
                                                      const aclFloat16* B_nz128,
                                                      float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || (M % 128) != 0 || (N % 128) != 0 || (K % 1024) != 0 || K > 8192 ||
        A_f16 == nullptr || B_nz128 == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_core_gemm_f16_nz128: invalid argument");
    }
    asckit_gemm_params_t p{};
    p.A = dev_addr(A_f16); p.B = dev_addr(B_nz128); p.C = dev_addr(C_f32);
    p.M = static_cast<uint32_t>(M); p.N = static_cast<uint32_t>(N); p.K = static_cast<uint32_t>(K);
    p.flags = kFlagTransB | kFlagBIsNz;
    p.alpha = 1.0f; p.beta = 0.0f;
    return launch_bundle(ctx, "gemm_f16", "asckit_k_gemm_f16_f32_fast128", &p, sizeof(p));
}

}  // extern "C"
