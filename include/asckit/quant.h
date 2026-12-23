#pragma once

#include "asckit/context.h"
#include "asckit/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Layer 2a: Framework-Agnostic Quantized SOA Operators (Q8 / Q4, group=32)
 *
 * All functions accept split (qs, scales) SOA buffers directly with zero
 * dependency on ggml or any external framework block format.
 * ========================================================================== */

/* -- Device Dequantization -> FP16 ----------------------------------------- */

ASCKIT_API asckit_status_t asckit_quant_dequant_q8_planar(asckit_ctx_t      ctx,
                                                          int64_t           n_elems,
                                                          const int8_t*     src_qs,
                                                          const aclFloat16* src_scales,
                                                          aclFloat16*       dst_f16);

ASCKIT_API asckit_status_t asckit_quant_dequant_q8_i8nz(asckit_ctx_t      ctx,
                                                        int64_t           n_elems,
                                                        const int8_t*     src_qs_i8nz,
                                                        const aclFloat16* src_scales_nz,
                                                        aclFloat16*       dst_f16_nz);

ASCKIT_API asckit_status_t asckit_quant_dequant_q8_i8nz_s256(asckit_ctx_t      ctx,
                                                             int64_t           N,
                                                             int64_t           K,
                                                             const int8_t*     src_qs_i8nz,
                                                             const aclFloat16* src_scales_nz,
                                                             aclFloat16*       dst_f16_nd);

ASCKIT_API asckit_status_t asckit_quant_dequant_q4_i4nz(asckit_ctx_t      ctx,
                                                        int64_t           n_elems,
                                                        const uint8_t*    src_qs_i4nz,
                                                        const aclFloat16* src_scales_nz,
                                                        aclFloat16*       dst_f16_nz);

/* -- Quantized GEMV / GEMM ------------------------------------------------- */

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_planar(asckit_ctx_t      ctx,
                                                       int64_t           M,
                                                       int64_t           N,
                                                       int64_t           K,
                                                       const float*      A_f32,
                                                       const int8_t*     B_qs_i8,
                                                       const aclFloat16* B_scales_f16,
                                                       float*            C_f32);

/* Native INT8 Cube Q8 decode GEMV (M <= 16, N % 128 == 0, K % 1024 == 0, K <= 4096). */
ASCKIT_API asckit_status_t asckit_quant_gemv_q8_i8nz(asckit_ctx_t      ctx,
                                                     int64_t           M,
                                                     int64_t           N,
                                                     int64_t           K,
                                                     const float*      A_f32,
                                                     const int8_t*     B_qs_i8nz,
                                                     const aclFloat16* B_scales_nz,
                                                     float*            C_f32);

/* Native INT8 Cube nibble-paired Q4 decode GEMV (M == 1, N % 128 == 0, K % 1024 == 0, K <= 8192). */
ASCKIT_API asckit_status_t asckit_quant_gemv_q4_i4nz(asckit_ctx_t      ctx,
                                                     int64_t           M,
                                                     int64_t           N,
                                                     int64_t           K,
                                                     const float*      A_f32,
                                                     const uint8_t*    B_qs_i4nz,
                                                     const aclFloat16* B_scales_nz,
                                                     float*            C_f32);

/* Multi-output Q4 decode GEMV (1..4 matrices sharing A[0..K-1], single launch). */
ASCKIT_API asckit_status_t asckit_quant_gemv_q4_i4nz_multi(asckit_ctx_t             ctx,
                                                           int64_t                  K,
                                                           const float*             A_f32,
                                                           int32_t                  n_mats,
                                                           const int64_t*           Ns,
                                                           const uint8_t* const*    B_qs_list,
                                                           const aclFloat16* const* B_scales_list,
                                                           float* const*            C_f32_list);

/* Indexed MoE Q4_0 i4nz-slab1024 GEMV (single launch across all tokens & active experts).
 *   A_f32: [n_tokens, n_b, K] (n_b == 1 for shared gate/up, or n_b == n_used for down)
 *   ids:   [n_tokens, n_used] INT32 (-1 skips slot and zeros output row)
 *   C_f32: [n_tokens, n_used, N]
 */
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
                                                        float*            C_f32);

/* Fused on-chip dequant + FP16 Cube prefill GEMM (M % 128 == 0, N % 128 == 0, K % 1024 == 0). */
ASCKIT_API asckit_status_t asckit_quant_gemm_q4_i4nz_f16(asckit_ctx_t      ctx,
                                                         int64_t           M,
                                                         int64_t           N,
                                                         int64_t           K,
                                                         const aclFloat16* A_f16,
                                                         const uint8_t*    B_qs_i4nz,
                                                         const aclFloat16* B_scales_nz,
                                                         float*            C_f32);

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_i8nz_f16(asckit_ctx_t      ctx,
                                                         int64_t           M,
                                                         int64_t           N,
                                                         int64_t           K,
                                                         const aclFloat16* A_f16,
                                                         const int8_t*     B_qs_i8nz,
                                                         const aclFloat16* B_scales_nz,
                                                         float*            C_f32);

/* Extended lossless INT8 Cube M==1 GEMVs & prefill dequant helpers. */
ASCKIT_API asckit_status_t asckit_quant_gemv_q8_i8nz_s256(asckit_ctx_t      ctx,
                                                          int64_t           N,
                                                          int64_t           K,
                                                          const float*      A_f32,
                                                          const int8_t*     B_qs_i8nz,
                                                          const aclFloat16* B_scales_nz,
                                                          float*            C_f32);

ASCKIT_API asckit_status_t asckit_quant_gemv_q8_i8nz_k8192(asckit_ctx_t      ctx,
                                                           int64_t           N,
                                                           int64_t           K,
                                                           const float*      A_f32,
                                                           const int8_t*     B_qs_i8nz,
                                                           const aclFloat16* B_scales_nz,
                                                           float*            C_f32);

ASCKIT_API asckit_status_t asckit_quant_gemv_q5k_i8nz(asckit_ctx_t      ctx,
                                                      int64_t           N,
                                                      int64_t           K,
                                                      const float*      A_f32,
                                                      const int8_t*     B_qs_i8nz,
                                                      const aclFloat16* B_scales_nz,
                                                      const aclFloat16* B_mins_nz,
                                                      float*            C_f32);

ASCKIT_API asckit_status_t asckit_quant_gemv_q6k_i8nz_s16(asckit_ctx_t      ctx,
                                                          int64_t           N,
                                                          int64_t           K,
                                                          const float*      A_f32,
                                                          const int8_t*     B_qs_i8nz,
                                                          const aclFloat16* B_scales_s16_nz,
                                                          float*            C_f32);

/* M=1..16 weight-reuse Cube GEMMs (for MTP speculative verify M=2..4). */
ASCKIT_API asckit_status_t asckit_quant_gemm_q8_i8nz_s256_m16(asckit_ctx_t      ctx,
                                                              int64_t           M,
                                                              int64_t           N,
                                                              int64_t           K,
                                                              const float*      A_f32,
                                                              const int8_t*     B_qs_i8nz,
                                                              const aclFloat16* B_scales_nz,
                                                              float*            C_f32);

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_i8nz_k8192_m16(asckit_ctx_t      ctx,
                                                               int64_t           M,
                                                               int64_t           N,
                                                               int64_t           K,
                                                               const float*      A_f32,
                                                               const int8_t*     B_qs_i8nz,
                                                               const aclFloat16* B_scales_nz,
                                                               float*            C_f32);

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_i8nz_k8192_m16_ldc(asckit_ctx_t      ctx,
                                                                   int64_t           M,
                                                                   int64_t           N,
                                                                   int64_t           K,
                                                                   int64_t           ldc,
                                                                   const float*      A_f32,
                                                                   const int8_t*     B_qs_i8nz,
                                                                   const aclFloat16* B_scales_nz,
                                                                   float*            C_f32);

ASCKIT_API asckit_status_t asckit_quant_gemm_q8_planar_ldc(asckit_ctx_t      ctx,
                                                           int64_t           M,
                                                           int64_t           N,
                                                           int64_t           K,
                                                           int64_t           ldc,
                                                           const float*      A_f32,
                                                           const int8_t*     B_qs_i8,
                                                           const aclFloat16* B_scales_f16,
                                                           float*            C_f32);

ASCKIT_API asckit_status_t asckit_quant_gemm_q6k_i8nz_s16_m16(asckit_ctx_t      ctx,
                                                              int64_t           M,
                                                              int64_t           N,
                                                              int64_t           K,
                                                              const float*      A_f32,
                                                              const int8_t*     B_qs_i8nz,
                                                              const aclFloat16* B_scales_s16_nz,
                                                              float*            C_f32);

ASCKIT_API asckit_status_t asckit_quant_dequant_q5k_i8nz_f16(asckit_ctx_t      ctx,
                                                             int64_t           N,
                                                             int64_t           K,
                                                             const int8_t*     B_qs_i8nz,
                                                             const aclFloat16* B_scales_nz,
                                                             const aclFloat16* B_mins_nz,
                                                             aclFloat16*       dst_f16);

ASCKIT_API asckit_status_t asckit_quant_dequant_q6k_i8nz_f16(asckit_ctx_t      ctx,
                                                             int64_t           N,
                                                             int64_t           K,
                                                             const int8_t*     B_qs_i8nz,
                                                             const aclFloat16* B_scales_s16_nz,
                                                             aclFloat16*       dst_f16);

#ifdef __cplusplus
}  /* extern "C" */
#endif
