#include "asckit/quant.h"

#include "abi_params.h"
#include "runtime/launch_helper.hpp"

namespace {

using asckit::ops::dev_addr;
using asckit::ops::dims_fit_u32;
using asckit::ops::launch_bundle;

struct dequant_args_t {
    uint64_t qs;
    uint64_t scales;
    uint64_t dst;
    uint64_t n_blocks;
};

asckit_status_t launch_quant_gemm(asckit_ctx_t ctx,
                                  const char*  bundle,
                                  const char*  entry,
                                  const void*  A,
                                  const void*  B_qs,
                                  const void*  B_scales,
                                  void*        C,
                                  int64_t      M,
                                  int64_t      N,
                                  int64_t      K) {
    asckit_quant_gemm_params_t p{};
    p.A        = dev_addr(A);
    p.B_qs     = dev_addr(B_qs);
    p.B_scales = dev_addr(B_scales);
    p.C        = dev_addr(C);
    p.M        = static_cast<uint32_t>(M);
    p.N        = static_cast<uint32_t>(N);
    p.K        = static_cast<uint32_t>(K);
    return launch_bundle(ctx, bundle, entry, &p, sizeof(p));
}

}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_quant_dequant_q8_planar(asckit_ctx_t      ctx,
                                                          int64_t           n_elems,
                                                          const int8_t*     src_qs,
                                                          const aclFloat16* src_scales,
                                                          aclFloat16*       dst_f16) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src_qs == nullptr || src_scales == nullptr || dst_f16 == nullptr ||
        n_elems < 0 || (n_elems % 32) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_quant_dequant_q8_planar: invalid pointer or n_elems not multiple of 32");
    }
    if (n_elems == 0) return ASCKIT_OK;
    dequant_args_t args{ dev_addr(src_qs), dev_addr(src_scales), dev_addr(dst_f16),
                         static_cast<uint64_t>(n_elems / 32) };
    return launch_bundle(ctx, "dequant_q8", "asckit_k_dequant_q8_0_planar_to_f16", &args, sizeof(args));
}

ASCKIT_API asckit_status_t asckit_quant_dequant_q8_i8nz(asckit_ctx_t      ctx,
                                                        int64_t           n_elems,
                                                        const int8_t*     src_qs_i8nz,
                                                        const aclFloat16* src_scales_nz,
                                                        aclFloat16*       dst_f16_nz) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src_qs_i8nz == nullptr || src_scales_nz == nullptr || dst_f16_nz == nullptr ||
        n_elems < 0 || (n_elems % (128LL * 1024LL)) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_quant_dequant_q8_i8nz: invalid pointer or n_elems not multiple of 131072");
    }
    if (n_elems == 0) return ASCKIT_OK;
    dequant_args_t args{ dev_addr(src_qs_i8nz), dev_addr(src_scales_nz), dev_addr(dst_f16_nz),
                         static_cast<uint64_t>(n_elems / 32) };
    return launch_bundle(ctx, "dequant_q8", "asckit_k_dequant_q8_0_i8nz_to_f16", &args, sizeof(args));
}

ASCKIT_API asckit_status_t asckit_quant_dequant_q8_i8nz_s256(asckit_ctx_t      ctx,
                                                             int64_t           N,
                                                             int64_t           K,
                                                             const int8_t*     src_qs_i8nz,
                                                             const aclFloat16* src_scales_nz,
                                                             aclFloat16*       dst_f16_nd) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src_qs_i8nz == nullptr || src_scales_nz == nullptr || dst_f16_nd == nullptr ||
        N <= 0 || (N % 128) != 0 || K != 256) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_quant_dequant_q8_i8nz_s256: invalid argument");
    }
    dequant_args_t args{ dev_addr(src_qs_i8nz), dev_addr(src_scales_nz), dev_addr(dst_f16_nd),
                         static_cast<uint64_t>((N * K) / 32) };
    return launch_bundle(ctx, "dequant_q8", "asckit_k_dequant_q8_0_i8nz_s256_to_f16", &args, sizeof(args));
}

ASCKIT_API asckit_status_t asckit_quant_dequant_q4_i4nz(asckit_ctx_t      ctx,
                                                        int64_t           n_elems,
                                                        const uint8_t*    src_qs_i4nz,
                                                        const aclFloat16* src_scales_nz,
                                                        aclFloat16*       dst_f16_nz) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src_qs_i4nz == nullptr || src_scales_nz == nullptr || dst_f16_nz == nullptr ||
        n_elems < 0 || (n_elems % (128LL * 1024LL)) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_quant_dequant_q4_i4nz: invalid pointer or n_elems not multiple of 131072");
    }
    if (n_elems == 0) return ASCKIT_OK;
    dequant_args_t args{ dev_addr(src_qs_i4nz), dev_addr(src_scales_nz), dev_addr(dst_f16_nz),
                         static_cast<uint64_t>(n_elems / 32) };
    return launch_bundle(ctx, "gemv_q4", "asckit_k_dequant_q4_0_i4nz_to_f16", &args, sizeof(args));
}

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_planar(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_quant_gemm_q8_planar: invalid argument (K must be multiple of 32)");
    }
    const char* bundle = (M <= 4) ? "gemv_q8" : "gemm_q8_planar";
    const char* entry  = (M <= 4) ? "asckit_k_gemv_q8_0_planar" : "asckit_k_gemm_q8_0_planar";
    return launch_quant_gemm(ctx, bundle, entry, A_f32, B_qs_i8, B_scales_f16, C_f32, M, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_gemv_q8_i8nz(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemv_q8_i8nz: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemv_q8", "asckit_k_gemv_q8_0_i8nz",
                             A_f32, B_qs_i8nz, B_scales_nz, C_f32, M, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_gemv_q4_i4nz(asckit_ctx_t      ctx,
                                                     int64_t           M,
                                                     int64_t           N,
                                                     int64_t           K,
                                                     const float*      A_f32,
                                                     const uint8_t*    B_qs_i4nz,
                                                     const aclFloat16* B_scales_nz,
                                                     float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || M <= 0 || M > 16 || (N % 128) != 0 || (K % 1024) != 0 ||
        (M > 1 && K > 4096) || K > 8192 ||
        A_f32 == nullptr || B_qs_i4nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemv_q4_i4nz: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemv_q4", "asckit_k_gemv_q4_0_i4nz",
                             A_f32, B_qs_i4nz, B_scales_nz, C_f32, M, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_gemv_q4_i4nz_multi(asckit_ctx_t             ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemv_q4_i4nz_multi: invalid argument");
    }

    asckit_q4_multi_params_t p{};
    p.A_f32  = dev_addr(A_f32);
    p.K      = static_cast<uint32_t>(K);
    p.n_mats = static_cast<uint32_t>(n_mats);
    for (int32_t i = 0; i < n_mats; ++i) {
        if (Ns[i] <= 0 || (Ns[i] % 128) != 0 || B_qs_list[i] == nullptr ||
            B_scales_list[i] == nullptr || C_f32_list[i] == nullptr) {
            return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                             "asckit_quant_gemv_q4_i4nz_multi: invalid matrix entry");
        }
        p.N[i]     = static_cast<uint32_t>(Ns[i]);
        p.B_qs[i]  = dev_addr(B_qs_list[i]);
        p.B_sc[i]  = dev_addr(B_scales_list[i]);
        p.C_f32[i] = dev_addr(C_f32_list[i]);
    }
    return launch_bundle(ctx, "gemv_q4", "asckit_k_gemv_q4_0_i4nz_multi", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_quant_gemv_q4_i4nz_id(asckit_ctx_t      ctx,
                                                        int64_t           N,
                                                        int64_t           K,
                                                        int64_t           n_expert,
                                                        int64_t           n_used,
                                                        int64_t           n_b,
                                                        int64_t           n_tokens,
                                                        const float*      A_f32,
                                                        const uint8_t*    B_qs_base,
                                                        size_t            b_qs_stride_bytes,
                                                        const aclFloat16* B_scales_base,
                                                        size_t            b_sc_stride_elems,
                                                        const int32_t*    ids_i32,
                                                        float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (A_f32 == nullptr || B_qs_base == nullptr || B_scales_base == nullptr ||
        ids_i32 == nullptr || C_f32 == nullptr ||
        N <= 0 || (N % 128) != 0 || K <= 0 || (K % 1024) != 0 || K > 8192 ||
        n_expert <= 0 || n_used <= 0 || n_tokens <= 0 ||
        (n_b != 1 && n_b != n_used) ||
        b_qs_stride_bytes < static_cast<size_t>((N * K) / 2) ||
        (b_qs_stride_bytes % 2) != 0 ||
        b_sc_stride_elems < static_cast<size_t>((N * K) / 32)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemv_q4_i4nz_id: invalid argument");
    }

    asckit_q4_id_params_t p{};
    p.A_f32       = dev_addr(A_f32);
    p.B_qs_base   = dev_addr(B_qs_base);
    p.B_sc_base   = dev_addr(B_scales_base);
    p.ids         = dev_addr(ids_i32);
    p.C_f32       = dev_addr(C_f32);
    p.b_qs_stride = static_cast<uint64_t>(b_qs_stride_bytes);
    p.b_sc_stride = static_cast<uint64_t>(b_sc_stride_elems);
    p.N           = static_cast<uint32_t>(N);
    p.K           = static_cast<uint32_t>(K);
    p.n_expert    = static_cast<uint32_t>(n_expert);
    p.n_used      = static_cast<uint32_t>(n_used);
    p.n_b         = static_cast<uint32_t>(n_b);
    p.n_tokens    = static_cast<uint32_t>(n_tokens);
    return launch_bundle(ctx, "gemv_q4", "asckit_k_gemv_q4_0_i4nz_id", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_quant_gemm_q4_i4nz_f16(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemm_q4_i4nz_f16: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemm_quant_f16", "asckit_k_gemm_q4_0_i4nz_f16",
                             A_f16, B_qs_i4nz, B_scales_nz, C_f32, M, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_i8nz_f16(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemm_q8_i8nz_f16: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemm_quant_f16", "asckit_k_gemm_q8_0_i8nz_f16",
                             A_f16, B_qs_i8nz, B_scales_nz, C_f32, M, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_gemv_q8_i8nz_s256(asckit_ctx_t      ctx,
                                                          int64_t           N,
                                                          int64_t           K,
                                                          const float*      A_f32,
                                                          const int8_t*     B_qs_i8nz,
                                                          const aclFloat16* B_scales_nz,
                                                          float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(1, N, K) || (N % 128) != 0 || K != 256 ||
        A_f32 == nullptr || B_qs_i8nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemv_q8_i8nz_s256: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemv_i8nz_ext", "asckit_k_gemv_q8_0_i8nz_s256",
                             A_f32, B_qs_i8nz, B_scales_nz, C_f32, 1, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_gemv_q5k_i8nz(asckit_ctx_t      ctx,
                                                      int64_t           N,
                                                      int64_t           K,
                                                      const float*      A_f32,
                                                      const int8_t*     B_qs_i8nz,
                                                      const aclFloat16* B_scales_nz,
                                                      const aclFloat16* B_mins_nz,
                                                      float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(1, N, K) || (N % 128) != 0 || ((K % 1024) != 0 && K != 512) || K > 4096 ||
        A_f32 == nullptr || B_qs_i8nz == nullptr || B_scales_nz == nullptr ||
        B_mins_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemv_q5k_i8nz: invalid argument");
    }
    asckit_quant_affine_params_t p{};
    p.A        = dev_addr(A_f32);
    p.B_qs     = dev_addr(B_qs_i8nz);
    p.B_scales = dev_addr(B_scales_nz);
    p.B_mins   = dev_addr(B_mins_nz);
    p.C        = dev_addr(C_f32);
    p.M        = 1u;
    p.N        = static_cast<uint32_t>(N);
    p.K        = static_cast<uint32_t>(K);
    return launch_bundle(ctx, "gemv_i8nz_ext", "asckit_k_gemv_q5k_i8nz_affine", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_quant_gemv_q6k_i8nz_s16(asckit_ctx_t      ctx,
                                                          int64_t           N,
                                                          int64_t           K,
                                                          const float*      A_f32,
                                                          const int8_t*     B_qs_i8nz,
                                                          const aclFloat16* B_scales_s16_nz,
                                                          float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(1, N, K) || (N % 128) != 0 || (K % 1024) != 0 || K > 4096 ||
        A_f32 == nullptr || B_qs_i8nz == nullptr || B_scales_s16_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemv_q6k_i8nz_s16: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemv_i8nz_ext", "asckit_k_gemv_q6k_i8nz_s16",
                             A_f32, B_qs_i8nz, B_scales_s16_nz, C_f32, 1, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_dequant_q5k_i8nz_f16(asckit_ctx_t      ctx,
                                                             int64_t           N,
                                                             int64_t           K,
                                                             const int8_t*     B_qs_i8nz,
                                                             const aclFloat16* B_scales_nz,
                                                             const aclFloat16* B_mins_nz,
                                                             aclFloat16*       dst_f16) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(1, N, K) || (N % 128) != 0 || ((K % 1024) != 0 && K != 512) ||
        B_qs_i8nz == nullptr || B_scales_nz == nullptr || B_mins_nz == nullptr || dst_f16 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_dequant_q5k_i8nz_f16: invalid argument");
    }
    asckit_quant_affine_params_t p{};
    p.B_qs     = dev_addr(B_qs_i8nz);
    p.B_scales = dev_addr(B_scales_nz);
    p.B_mins   = dev_addr(B_mins_nz);
    p.C        = dev_addr(dst_f16);
    p.N        = static_cast<uint32_t>(N);
    p.K        = static_cast<uint32_t>(K);
    return launch_bundle(ctx, "gemv_i8nz_ext", "asckit_k_dequant_q5k_i8nz_to_f16", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_quant_dequant_q6k_i8nz_f16(asckit_ctx_t      ctx,
                                                             int64_t           N,
                                                             int64_t           K,
                                                             const int8_t*     B_qs_i8nz,
                                                             const aclFloat16* B_scales_s16_nz,
                                                             aclFloat16*       dst_f16) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(1, N, K) || (N % 128) != 0 || (K % 1024) != 0 ||
        B_qs_i8nz == nullptr || B_scales_s16_nz == nullptr || dst_f16 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_dequant_q6k_i8nz_f16: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemv_i8nz_ext", "asckit_k_dequant_q6k_i8nz_to_f16",
                             nullptr, B_qs_i8nz, B_scales_s16_nz, dst_f16, 1, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_gemv_q8_i8nz_k8192(asckit_ctx_t      ctx,
                                                           int64_t           N,
                                                           int64_t           K,
                                                           const float*      A_f32,
                                                           const int8_t*     B_qs_i8nz,
                                                           const aclFloat16* B_scales_nz,
                                                           float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(1, N, K) || (N % 128) != 0 || (K % 1024) != 0 || K > 8192 ||
        A_f32 == nullptr || B_qs_i8nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemv_q8_i8nz_k8192: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemv_i8nz_ext", "asckit_k_gemv_q8_0_i8nz_k8192",
                             A_f32, B_qs_i8nz, B_scales_nz, C_f32, 1, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_i8nz_s256_m16(asckit_ctx_t      ctx,
                                                              int64_t           M,
                                                              int64_t           N,
                                                              int64_t           K,
                                                              const float*      A_f32,
                                                              const int8_t*     B_qs_i8nz,
                                                              const aclFloat16* B_scales_nz,
                                                              float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || M <= 0 || M > 1024 || (N % 128) != 0 || K != 256 ||
        A_f32 == nullptr || B_qs_i8nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemm_q8_i8nz_s256_m16: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemm_mtp_m16", "asckit_k_gemm_q8_0_i8nz_s256_m16",
                             A_f32, B_qs_i8nz, B_scales_nz, C_f32, M, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_i8nz_k8192_m16(asckit_ctx_t      ctx,
                                                               int64_t           M,
                                                               int64_t           N,
                                                               int64_t           K,
                                                               const float*      A_f32,
                                                               const int8_t*     B_qs_i8nz,
                                                               const aclFloat16* B_scales_nz,
                                                               float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || M <= 0 || M > 16 || (N % 128) != 0 || (K % 1024) != 0 || K > 8192 ||
        A_f32 == nullptr || B_qs_i8nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemm_q8_i8nz_k8192_m16: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemm_mtp_m16", "asckit_k_gemm_q8_0_i8nz_k8192_m16",
                             A_f32, B_qs_i8nz, B_scales_nz, C_f32, M, N, K);
}

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_i8nz_k8192_m16_ldc(asckit_ctx_t      ctx,
                                                                   int64_t           M,
                                                                   int64_t           N,
                                                                   int64_t           K,
                                                                   int64_t           ldc,
                                                                   const float*      A_f32,
                                                                   const int8_t*     B_qs_i8nz,
                                                                   const aclFloat16* B_scales_nz,
                                                                   float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || !asckit::ops::fits_u32(ldc) || ldc < N ||
        M <= 0 || M > 16 || (N % 128) != 0 || (K % 1024) != 0 || K > 8192 ||
        A_f32 == nullptr || B_qs_i8nz == nullptr || B_scales_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemm_q8_i8nz_k8192_m16_ldc: invalid argument");
    }
    asckit_quant_gemm_params_t p{};
    p.A        = dev_addr(A_f32);
    p.B_qs     = dev_addr(B_qs_i8nz);
    p.B_scales = dev_addr(B_scales_nz);
    p.C        = dev_addr(C_f32);
    p.M        = static_cast<uint32_t>(M);
    p.N        = static_cast<uint32_t>(N);
    p.K        = static_cast<uint32_t>(K);
    p.reserved = static_cast<uint32_t>(ldc);
    return launch_bundle(ctx, "gemm_mtp_m16", "asckit_k_gemm_q8_0_i8nz_k8192_m16", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_planar_ldc(asckit_ctx_t      ctx,
                                                           int64_t           M,
                                                           int64_t           N,
                                                           int64_t           K,
                                                           int64_t           ldc,
                                                           const float*      A_f32,
                                                           const int8_t*     B_qs_i8,
                                                           const aclFloat16* B_scales_f16,
                                                           float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || !asckit::ops::fits_u32(ldc) || ldc < N ||
        M <= 0 || M > 16 || (K % 512) != 0 || K > 8192 ||
        A_f32 == nullptr || B_qs_i8 == nullptr || B_scales_f16 == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemm_q8_planar_ldc: invalid argument");
    }
    asckit_quant_gemm_params_t p{};
    p.A        = dev_addr(A_f32);
    p.B_qs     = dev_addr(B_qs_i8);
    p.B_scales = dev_addr(B_scales_f16);
    p.C        = dev_addr(C_f32);
    p.M        = static_cast<uint32_t>(M);
    p.N        = static_cast<uint32_t>(N);
    p.K        = static_cast<uint32_t>(K);
    p.reserved = static_cast<uint32_t>(ldc);
    return launch_bundle(ctx, "gemv_q8", "asckit_k_gemv_q8_0_planar", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_quant_gemm_q6k_i8nz_s16_m16(asckit_ctx_t      ctx,
                                                              int64_t           M,
                                                              int64_t           N,
                                                              int64_t           K,
                                                              const float*      A_f32,
                                                              const int8_t*     B_qs_i8nz,
                                                              const aclFloat16* B_scales_s16_nz,
                                                              float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!dims_fit_u32(M, N, K) || M <= 0 || M > 16 || (N % 128) != 0 || (K % 1024) != 0 || K > 4096 ||
        A_f32 == nullptr || B_qs_i8nz == nullptr || B_scales_s16_nz == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_quant_gemm_q6k_i8nz_s16_m16: invalid argument");
    }
    return launch_quant_gemm(ctx, "gemm_mtp_m16", "asckit_k_gemm_q6k_i8nz_s16_m16",
                             A_f32, B_qs_i8nz, B_scales_s16_nz, C_f32, M, N, K);
}

}  // extern "C"
