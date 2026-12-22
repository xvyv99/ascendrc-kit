#include "asckit/ops.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include "abi_params.h"
#include "runtime/context.hpp"

namespace {

constexpr uint32_t kFlagTransA = 1u << 0;
constexpr uint32_t kFlagTransB = 1u << 1;
constexpr uint32_t kFlagBIsNz  = 1u << 2;

bool valid_trans(int32_t t) {
    return t == ASCKIT_NO_TRANS || t == ASCKIT_TRANS;
}

bool dims_fit_u32(int64_t M, int64_t N, int64_t K) {
    constexpr int64_t kMax = std::numeric_limits<uint32_t>::max();
    return M > 0 && N > 0 && K > 0 && M <= kMax && N <= kMax && K <= kMax;
}

uint32_t float_to_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

asckit_status_t launch_gemm(asckit_ctx_t ctx,
                            const char*  bundle,
                            const char*  entry,
                            asckit_gemm_params_t& params) {
    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) {
        return st;
    }
    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry(bundle, entry, &stub, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err);
    }
    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &params, sizeof(params), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) {
        return ctx->fail(st, err, rt_err);
    }
    return ASCKIT_OK;
}

}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_gemm_f16(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemm_f16: invalid argument");
    }
    if (out_dtype != ACL_FLOAT && out_dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_gemm_f16: unsupported out_dtype");
    }

    const bool use_fast128 = (transA == ASCKIT_NO_TRANS) &&
                             (alpha == 1.0f) && (beta == 0.0f) &&
                             ((M % 128) == 0) && ((N % 128) == 0) && ((K % 64) == 0);
    const char* entry = nullptr;
    if (out_dtype == ACL_FLOAT) {
        entry = use_fast128 ? "asckit_k_gemm_f16_f32_fast128" : "asckit_k_gemm_f16_f32";
    } else {
        entry = use_fast128 ? "asckit_k_gemm_f16_f16_fast128" : "asckit_k_gemm_f16_f16";
    }

    asckit_gemm_params_t params{};
    params.A     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A));
    params.B     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B));
    params.C     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C));
    params.M     = static_cast<uint32_t>(M);
    params.N     = static_cast<uint32_t>(N);
    params.K     = static_cast<uint32_t>(K);
    params.flags = (transA ? kFlagTransA : 0u) | (transB ? kFlagTransB : 0u);
    params.alpha = alpha;
    params.beta  = beta;
    return launch_gemm(ctx, "gemm_f16", entry, params);
}

ASCKIT_API asckit_status_t asckit_gemm_f16_batch(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemm_f16_batch: invalid argument");
    }
    const size_t out_elem_sz = asckit_dtype_size(out_dtype);
    if (out_dtype != ACL_FLOAT && out_dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_gemm_f16_batch: unsupported out_dtype");
    }

    const size_t stride_a = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t stride_b = static_cast<size_t>(K) * static_cast<size_t>(N);
    const size_t stride_c = static_cast<size_t>(M) * static_cast<size_t>(N) * out_elem_sz;
    uint8_t* c_bytes = static_cast<uint8_t*>(C);

    for (int64_t b = 0; b < batch; ++b) {
        asckit_status_t st = asckit_gemm_f16(
            ctx, M, N, K,
            A + static_cast<size_t>(b) * stride_a, transA,
            B + static_cast<size_t>(b) * stride_b, transB,
            c_bytes + static_cast<size_t>(b) * stride_c, out_dtype,
            alpha, beta);
        if (st != ASCKIT_OK) {
            return st;
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_gemm_f16_f32_mixed(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemm_f16_f32_mixed: invalid argument");
    }
    asckit_gemm_params_t params{};
    params.A     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f32));
    params.B     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_f16));
    params.C     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32));
    params.M     = static_cast<uint32_t>(M);
    params.N     = static_cast<uint32_t>(N);
    params.K     = static_cast<uint32_t>(K);
    params.flags = transB ? kFlagTransB : 0u;
    params.alpha = alpha;
    params.beta  = beta;
    return launch_gemm(ctx, "gemm_f16_f32_mixed", "asckit_k_gemm_f16_f32_mixed", params);
}

ASCKIT_API asckit_status_t asckit_gemm_bf16(asckit_ctx_t    ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemm_bf16: invalid argument");
    }
    if (out_dtype != ACL_FLOAT && out_dtype != ACL_BF16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_gemm_bf16: unsupported out_dtype");
    }
    const char* entry = (out_dtype == ACL_FLOAT)
        ? "asckit_k_gemm_bf16_f32"
        : "asckit_k_gemm_bf16_bf16";
    asckit_gemm_params_t params{};
    params.A     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A));
    params.B     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B));
    params.C     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C));
    params.M     = static_cast<uint32_t>(M);
    params.N     = static_cast<uint32_t>(N);
    params.K     = static_cast<uint32_t>(K);
    params.flags = (transA ? kFlagTransA : 0u) | (transB ? kFlagTransB : 0u);
    params.alpha = alpha;
    params.beta  = beta;
    return launch_gemm(ctx, "gemm_f16", entry, params);
}

ASCKIT_API asckit_status_t asckit_gemm_i8(asckit_ctx_t  ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemm_i8: invalid argument");
    }
    const char* entry = nullptr;
    if (out_dtype == ACL_INT32) {
        const bool fast128 = (transA == ASCKIT_NO_TRANS) && (transB == ASCKIT_TRANS) &&
                             ((M % 128) == 0) && ((N % 128) == 0) &&
                             ((K % 256) == 0) && (K <= 2048);
        entry = fast128 ? "asckit_k_gemm_i8_i32_fast128" : "asckit_k_gemm_i8_i32";
    }
    else if (out_dtype == ACL_FLOAT)   entry = "asckit_k_gemm_i8_f32";
    else if (out_dtype == ACL_FLOAT16) entry = "asckit_k_gemm_i8_f16_deq";
    else {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_gemm_i8: unsupported out_dtype");
    }
    asckit_gemm_params_t params{};
    params.A        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A));
    params.B        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B));
    params.C        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C));
    params.M        = static_cast<uint32_t>(M);
    params.N        = static_cast<uint32_t>(N);
    params.K        = static_cast<uint32_t>(K);
    params.flags    = (transA ? kFlagTransA : 0u) | (transB ? kFlagTransB : 0u);
    params.deq_bits = float_to_bits(deq_scale);
    return launch_gemm(ctx, "gemm_i8", entry, params);
}

ASCKIT_API asckit_status_t asckit_gemm_q8_0_planar(asckit_ctx_t      ctx,
                                                   int64_t           M,
                                                   int64_t           N,
                                                   int64_t           K,
                                                   const float*      A_f32,
                                                   const int8_t*     B_qs_i8,
                                                   const aclFloat16* B_scales_f16,
                                                   float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || (K % 32) != 0 ||
        A_f32 == nullptr || B_qs_i8 == nullptr || B_scales_f16 == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemm_q8_0_planar: invalid argument (K must be multiple of 32)");
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) return st;

    const char* bundle = (M <= 4) ? "gemv_q8" : "gemm_q8";
    const char* entry  = (M <= 4) ? "asckit_k_gemv_q8_0_planar" : "asckit_k_gemm_q8_0_planar";
    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry(bundle, entry, &stub, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err);

    asckit_q8_gemm_params_t params{};
    params.A_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f32));
    params.B_qs_i8      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_qs_i8));
    params.B_scales_f16 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_scales_f16));
    params.C_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32));
    params.M            = static_cast<uint32_t>(M);
    params.N            = static_cast<uint32_t>(N);
    params.K            = static_cast<uint32_t>(K);

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &params, sizeof(params), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err, rt_err);
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_gemv_f16_f32(asckit_ctx_t      ctx,
                                               int64_t           M,
                                               int64_t           N,
                                               int64_t           K,
                                               const float*      A_f32,
                                               const aclFloat16* B_nk_f16,
                                               float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || A_f32 == nullptr || B_nk_f16 == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemv_f16_f32: invalid argument");
    }
    asckit_gemm_params_t params{};
    params.A = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f32));
    params.B = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_nk_f16));
    params.C = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32));
    params.M = static_cast<uint32_t>(M);
    params.N = static_cast<uint32_t>(N);
    params.K = static_cast<uint32_t>(K);
    return launch_gemm(ctx, "gemv_f16", "asckit_k_gemv_f16_f32", params);
}

ASCKIT_API asckit_status_t asckit_gemv_f16_f32_nz128(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemv_f16_f32_nz128: invalid argument");
    }
    asckit_gemm_params_t params{};
    params.A     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f32));
    params.B     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_nz128));
    params.C     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32));
    params.M     = static_cast<uint32_t>(M);
    params.N     = static_cast<uint32_t>(N);
    params.K     = static_cast<uint32_t>(K);
    params.flags = kFlagTransB | kFlagBIsNz;
    return launch_gemm(ctx, "gemv_f16", "asckit_k_gemv_f16_f32", params);
}

ASCKIT_API asckit_status_t asckit_gemv_f16_f32_bhead(asckit_ctx_t      ctx,
                                                     int64_t           n_heads,
                                                     int64_t           n_kv_heads,
                                                     int64_t           N,
                                                     int64_t           K,
                                                     const float*      A_f32,
                                                     int64_t           stride_a_elems,
                                                     const aclFloat16* B_f16,
                                                     int64_t           stride_b_elems,
                                                     float*            C_f32,
                                                     int64_t           stride_c_elems) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 || (n_heads / n_kv_heads) > 8 ||
        N <= 0 || (K != 64 && K != 128 && K != 256 && K != 512) ||
        A_f32 == nullptr || B_f16 == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemv_f16_f32_bhead: invalid argument");
    }
    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) return st;

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("gemv_f16", "asckit_k_gemv_f16_f32_bhead", &stub, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err);

    struct {
        uint64_t A;
        uint64_t B;
        uint64_t C;
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t N;
        uint32_t K;
        uint64_t stride_a;
        uint64_t stride_b;
        uint64_t stride_c;
    } params{
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f32)),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_f16)),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32)),
        static_cast<uint32_t>(n_heads),
        static_cast<uint32_t>(n_kv_heads),
        static_cast<uint32_t>(N),
        static_cast<uint32_t>(K),
        static_cast<uint64_t>(stride_a_elems),
        static_cast<uint64_t>(stride_b_elems),
        static_cast<uint64_t>(stride_c_elems),
    };

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &params, sizeof(params), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err, rt_err);
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_gemm_f16_nz128(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemm_f16_nz128: invalid argument");
    }
    asckit_gemm_params_t params{};
    params.A     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f16));
    params.B     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_nz128));
    params.C     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32));
    params.M     = static_cast<uint32_t>(M);
    params.N     = static_cast<uint32_t>(N);
    params.K     = static_cast<uint32_t>(K);
    params.flags = kFlagTransB | kFlagBIsNz;
    params.alpha = 1.0f;
    params.beta  = 0.0f;
    return launch_gemm(ctx, "gemm_f16", "asckit_k_gemm_f16_f32_fast128", params);
}

ASCKIT_API asckit_status_t asckit_gemv_q8_0_nz128(asckit_ctx_t      ctx,
                                                  int64_t           M,
                                                  int64_t           N,
                                                  int64_t           K,
                                                  const float*      A_f32,
                                                  const int8_t*     B_qs_nz,
                                                  const aclFloat16* B_scales_nz,
                                                  float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || M > 16 || (N % 128) != 0 || (K % 1024) != 0 || K > 4096 ||
        A_f32 == nullptr || B_qs_nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemv_q8_0_nz128: invalid argument");
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) return st;

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("gemv_q8", "asckit_k_gemv_q8_0_nz128", &stub, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err);

    asckit_q8_gemm_params_t params{};
    params.A_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f32));
    params.B_qs_i8      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_qs_nz));
    params.B_scales_f16 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_scales_nz));
    params.C_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32));
    params.M            = static_cast<uint32_t>(M);
    params.N            = static_cast<uint32_t>(N);
    params.K            = static_cast<uint32_t>(K);

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &params, sizeof(params), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err, rt_err);
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_gemv_q8_0_i8nz(asckit_ctx_t      ctx,
                                                 int64_t           M,
                                                 int64_t           N,
                                                 int64_t           K,
                                                 const float*      A_f32,
                                                 const int8_t*     B_qs_i8nz,
                                                 const aclFloat16* B_scales_nz,
                                                 float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || M > 16 || (N % 128) != 0 || (K % 1024) != 0 || K > 4096 ||
        A_f32 == nullptr || B_qs_i8nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemv_q8_0_i8nz: invalid argument");
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) return st;

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("gemv_q8", "asckit_k_gemv_q8_0_i8nz", &stub, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err);

    asckit_q8_gemm_params_t params{};
    params.A_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f32));
    params.B_qs_i8      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_qs_i8nz));
    params.B_scales_f16 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_scales_nz));
    params.C_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32));
    params.M            = static_cast<uint32_t>(M);
    params.N            = static_cast<uint32_t>(N);
    params.K            = static_cast<uint32_t>(K);

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &params, sizeof(params), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err, rt_err);
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_gemv_q4_0_i4nz(asckit_ctx_t      ctx,
                                                 int64_t           M,
                                                 int64_t           N,
                                                 int64_t           K,
                                                 const float*      A_f32,
                                                 const uint8_t*    B_qs_i4nz,
                                                 const aclFloat16* B_scales_nz,
                                                 float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || M != 1 || (N % 128) != 0 || (K % 1024) != 0 || K > 8192 ||
        A_f32 == nullptr || B_qs_i4nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemv_q4_0_i4nz: invalid argument");
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) return st;

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("gemv_q4", "asckit_k_gemv_q4_0_i4nz", &stub, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err);

    asckit_q8_gemm_params_t params{};
    params.A_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f32));
    params.B_qs_i8      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_qs_i4nz));
    params.B_scales_f16 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_scales_nz));
    params.C_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32));
    params.M            = static_cast<uint32_t>(M);
    params.N            = static_cast<uint32_t>(N);
    params.K            = static_cast<uint32_t>(K);

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &params, sizeof(params), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err, rt_err);
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_gemm_q4_0_i4nz_f16(asckit_ctx_t      ctx,
                                                     int64_t           M,
                                                     int64_t           N,
                                                     int64_t           K,
                                                     const aclFloat16* A_f16,
                                                     const uint8_t*    B_qs_i4nz,
                                                     const aclFloat16* B_scales_nz,
                                                     float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || (M % 128) != 0 || (N % 128) != 0 || (K % 1024) != 0 ||
        A_f16 == nullptr || B_qs_i4nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemm_q4_0_i4nz_f16: invalid argument");
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) return st;

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("gemm_q4_f16", "asckit_k_gemm_q4_0_i4nz_f16", &stub, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err);

    asckit_q8_gemm_params_t params{};
    params.A_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f16));
    params.B_qs_i8      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_qs_i4nz));
    params.B_scales_f16 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_scales_nz));
    params.C_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32));
    params.M            = static_cast<uint32_t>(M);
    params.N            = static_cast<uint32_t>(N);
    params.K            = static_cast<uint32_t>(K);

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &params, sizeof(params), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err, rt_err);
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_gemm_q8_0_i8nz_f16(asckit_ctx_t      ctx,
                                                     int64_t           M,
                                                     int64_t           N,
                                                     int64_t           K,
                                                     const aclFloat16* A_f16,
                                                     const int8_t*     B_qs_i8nz,
                                                     const aclFloat16* B_scales_nz,
                                                     float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || (M % 128) != 0 || (N % 128) != 0 || (K % 1024) != 0 ||
        A_f16 == nullptr || B_qs_i8nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemm_q8_0_i8nz_f16: invalid argument");
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) return st;

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("gemm_q4_f16", "asckit_k_gemm_q8_0_i8nz_f16", &stub, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err);

    asckit_q8_gemm_params_t params{};
    params.A_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f16));
    params.B_qs_i8      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_qs_i8nz));
    params.B_scales_f16 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_scales_nz));
    params.C_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32));
    params.M            = static_cast<uint32_t>(M);
    params.N            = static_cast<uint32_t>(N);
    params.K            = static_cast<uint32_t>(K);

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &params, sizeof(params), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err, rt_err);
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_gemv_q4_0_i4nz_multi(asckit_ctx_t             ctx,
                                                       int64_t                  K,
                                                       const float*             A_f32,
                                                       int32_t                  n_mats,
                                                       const int64_t*           Ns,
                                                       const uint8_t* const*    B_qs_list,
                                                       const aclFloat16* const* B_scales_list,
                                                       float* const*            C_f32_list) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (A_f32 == nullptr || Ns == nullptr || B_qs_list == nullptr || B_scales_list == nullptr ||
        C_f32_list == nullptr || n_mats < 1 || n_mats > 4 || K <= 0 || (K % 1024) != 0 || K > 8192) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemv_q4_0_i4nz_multi: invalid argument");
    }
    asckit_q4_multi_params_t params{};
    params.A_f32  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_f32));
    params.K      = static_cast<uint32_t>(K);
    params.n_mats = static_cast<uint32_t>(n_mats);
    for (int32_t i = 0; i < n_mats; ++i) {
        if (Ns[i] <= 0 || (Ns[i] % 128) != 0 || B_qs_list[i] == nullptr ||
            B_scales_list[i] == nullptr || C_f32_list[i] == nullptr) {
            return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_gemv_q4_0_i4nz_multi: invalid matrix entry");
        }
        params.N[i]     = static_cast<uint32_t>(Ns[i]);
        params.B_qs[i]  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_qs_list[i]));
        params.B_sc[i]  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_scales_list[i]));
        params.C_f32[i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_f32_list[i]));
    }

    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) return st;

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry("gemv_q4", "asckit_k_gemv_q4_0_i4nz_multi", &stub, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err);

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, &params, sizeof(params), ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err, rt_err);
    return ASCKIT_OK;
}

}  // extern "C"
