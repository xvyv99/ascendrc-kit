#pragma once

#include "asckit/context.h"
#include "asckit/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Layer 3: ggml / llama.cpp Adapter Layer (optional, gated by CMake)
 *
 * Isolates all ggml-specific AoS block formats (block_q8_0 34B, block_q4_0 18B).
 * Core, Quant, and LLM layers have zero dependency on this header.
 * ========================================================================== */

/* Convert ggml block_q8_0 (34B interleaved) <-> planar SOA (int8 qs, fp16 scales). */
ASCKIT_API asckit_status_t asckit_ggml_pack_q8_planar(int64_t     N,
                                                      int64_t     K,
                                                      const void* src_ggml_q8_0,
                                                      int8_t*     dst_qs,
                                                      aclFloat16* dst_scales);

/* Convert ggml block_q8_0 <-> INT8 Cube C0=32 i8nz-slab1024 SOA layout. */
ASCKIT_API asckit_status_t asckit_ggml_pack_q8_i8nz(int64_t     N,
                                                    int64_t     K,
                                                    const void* src_ggml_q8_0,
                                                    int8_t*     dst_qs_i8nz,
                                                    aclFloat16* dst_scales_nz);

ASCKIT_API asckit_status_t asckit_ggml_pack_q8_i8nz_s256(int64_t     N,
                                                         int64_t     K,
                                                         const void* src_ggml_q8_0,
                                                         int8_t*     dst_qs_i8nz,
                                                         aclFloat16* dst_scales_nz);

ASCKIT_API asckit_status_t asckit_ggml_pack_q5k_i8nz(int64_t     N,
                                                     int64_t     K,
                                                     const void* src_ggml_q5_k,
                                                     int8_t*     dst_qs_i8nz,
                                                     aclFloat16* dst_scales_nz,
                                                     aclFloat16* dst_mins_nz);

ASCKIT_API asckit_status_t asckit_ggml_pack_q6k_i8nz_s16(int64_t     N,
                                                         int64_t     K,
                                                         const void* src_ggml_q6_k,
                                                         int8_t*     dst_qs_i8nz,
                                                         aclFloat16* dst_scales_s16_nz);

ASCKIT_API asckit_status_t asckit_ggml_unpack_q8_i8nz(int64_t           N,
                                                      int64_t           K,
                                                      const int8_t*     src_qs_i8nz,
                                                      const aclFloat16* src_scales_nz,
                                                      void*             dst_ggml_q8_0);

/* Convert ggml block_q4_0 (18B interleaved) <-> nibble-paired i4nz-slab1024 SOA layout. */
ASCKIT_API asckit_status_t asckit_ggml_pack_q4_i4nz(int64_t     N,
                                                    int64_t     K,
                                                    const void* src_ggml_q4_0,
                                                    uint8_t*    dst_qs_i4nz,
                                                    aclFloat16* dst_scales_nz);

ASCKIT_API asckit_status_t asckit_ggml_unpack_q4_i4nz(int64_t           N,
                                                      int64_t           K,
                                                      const uint8_t*    src_qs_i4nz,
                                                      const aclFloat16* src_scales_nz,
                                                      void*             dst_ggml_q4_0);

/* Gather & dequantize planar Q8_0 rows -> FP32 dst[n_idx, cols]. */
ASCKIT_API asckit_status_t asckit_ggml_get_rows_q8_planar(asckit_ctx_t      ctx,
                                                          const int8_t*     src_qs,
                                                          const aclFloat16* src_scales,
                                                          int64_t           src_rows,
                                                          int64_t           cols,
                                                          const void*       idx,
                                                          aclDataType       idx_dtype,
                                                          int64_t           n_idx,
                                                          float*            dst_f32);

/* K-quant super-block formats (QK_K = 256), operating directly on raw GGUF bytes. */
typedef enum asckit_kquant_kind {
    ASCKIT_KQUANT_Q4_K = 0,  /* block_q4_K: 144 bytes */
    ASCKIT_KQUANT_Q5_K = 1,  /* block_q5_K: 176 bytes */
    ASCKIT_KQUANT_Q6_K = 2,  /* block_q6_K: 210 bytes */
} asckit_kquant_kind_t;

/* Dequantize raw ggml K-quant matrix [N, K] -> FP16 [N, K] (K % 256 == 0). */
ASCKIT_API asckit_status_t asckit_ggml_dequant_kquant_f16(asckit_ctx_t         ctx,
                                                          asckit_kquant_kind_t kind,
                                                          int64_t              N,
                                                          int64_t              K,
                                                          const void*          src_kquant,
                                                          aclFloat16*          dst_f16);

/* Fused raw ggml K-quant GEMV: C[M, N] = A[M, K] * dequant(B[N, K])^T (K % 256 == 0). */
ASCKIT_API asckit_status_t asckit_ggml_gemv_kquant_f32(asckit_ctx_t         ctx,
                                                       asckit_kquant_kind_t kind,
                                                       int64_t              M,
                                                       int64_t              N,
                                                       int64_t              K,
                                                       const float*         A_f32,
                                                       const void*          B_kquant,
                                                       float*               C_f32);

/* MoE indexed raw ggml K-quant GEMV (supports -1 skip sentinel & repeated expert ids).
 *   A_f32:  [n_tokens, n_b, K] (n_b == 1 for shared A, or n_b == n_used)
 *   B_base: n_expert slices spaced by b_stride_bytes
 *   ids:    int32 [n_tokens, n_used]
 *   C_f32:  [n_tokens, n_used, N] */
ASCKIT_API asckit_status_t asckit_ggml_mul_mat_id_kquant_f32(asckit_ctx_t         ctx,
                                                             asckit_kquant_kind_t kind,
                                                             int64_t              N,
                                                             int64_t              K,
                                                             int64_t              n_expert,
                                                             int64_t              n_used,
                                                             int64_t              n_b,
                                                             int64_t              n_tokens,
                                                             const float*         A_f32,
                                                             const void*          B_base,
                                                             uint64_t             b_stride_bytes,
                                                             const int32_t*       ids,
                                                             float*               C_f32);

/* Gather & dequantize raw ggml K-quant rows -> FP32 dst[n_idx, cols] (cols % 256 == 0). */
ASCKIT_API asckit_status_t asckit_ggml_get_rows_kquant_f32(asckit_ctx_t         ctx,
                                                           asckit_kquant_kind_t kind,
                                                           const void*          src_kquant,
                                                           int64_t              src_rows,
                                                           int64_t              cols,
                                                           const void*          idx,
                                                           aclDataType          idx_dtype,
                                                           int64_t              n_idx,
                                                           float*               dst_f32);

/* --------------------------------------------------------------------------
 * Planar SOA K-quant layout (32B-aligned 1D planes, zero DataCopyPad at runtime):
 *   Q4_K (148 B/blk, +2.7%): qs[nb*128], sc[nb*8], mn[nb*8], d[nb*2], ndm[nb*2]
 *   Q5_K (180 B/blk, +2.2%): qs[nb*128], qh[nb*32], sc[nb*8], mn[nb*8], d[nb*2], ndm[nb*2]
 *   Q6_K (210 B/blk, +0.0%): ql[nb*128], qh[nb*64], sc[nb*16], d[nb*2]
 * -------------------------------------------------------------------------- */
ASCKIT_API asckit_status_t asckit_ggml_pack_kquant_planar(asckit_kquant_kind_t kind,
                                                          int64_t              N,
                                                          int64_t              K,
                                                          const void*          src_ggml_kquant,
                                                          uint8_t*             dst_qs,
                                                          uint8_t*             dst_qh,
                                                          int8_t*              dst_sc,
                                                          int8_t*              dst_mn,
                                                          aclFloat16*          dst_d,
                                                          aclFloat16*          dst_ndm);

ASCKIT_API asckit_status_t asckit_ggml_unpack_kquant_planar(asckit_kquant_kind_t kind,
                                                            int64_t              N,
                                                            int64_t              K,
                                                            const uint8_t*       src_qs,
                                                            const uint8_t*       src_qh,
                                                            const int8_t*        src_sc,
                                                            const int8_t*        src_mn,
                                                            const aclFloat16*    src_d,
                                                            const aclFloat16*    src_ndm,
                                                            void*                dst_ggml_kquant);

ASCKIT_API asckit_status_t asckit_ggml_dequant_kquant_planar_f16(asckit_ctx_t         ctx,
                                                                 asckit_kquant_kind_t kind,
                                                                 int64_t              N,
                                                                 int64_t              K,
                                                                 const uint8_t*       qs,
                                                                 const uint8_t*       qh,
                                                                 const int8_t*        sc,
                                                                 const int8_t*        mn,
                                                                 const aclFloat16*    d,
                                                                 const aclFloat16*    ndm,
                                                                 aclFloat16*          dst_f16);

ASCKIT_API asckit_status_t asckit_ggml_gemv_kquant_planar_f32(asckit_ctx_t         ctx,
                                                              asckit_kquant_kind_t kind,
                                                              int64_t              M,
                                                              int64_t              N,
                                                              int64_t              K,
                                                              const float*         A_f32,
                                                              const uint8_t*       qs,
                                                              const uint8_t*       qh,
                                                              const int8_t*        sc,
                                                              const int8_t*        mn,
                                                              const aclFloat16*    d,
                                                              const aclFloat16*    ndm,
                                                              float*               C_f32);

ASCKIT_API asckit_status_t asckit_ggml_mul_mat_id_kquant_planar_f32(asckit_ctx_t         ctx,
                                                                    asckit_kquant_kind_t kind,
                                                                    int64_t              N,
                                                                    int64_t              K,
                                                                    int64_t              n_expert,
                                                                    int64_t              n_used,
                                                                    int64_t              n_b,
                                                                    int64_t              n_tokens,
                                                                    const float*         A_f32,
                                                                    const uint8_t*       qs_base,
                                                                    uint64_t             qs_stride,
                                                                    const uint8_t*       qh_base,
                                                                    uint64_t             qh_stride,
                                                                    const int8_t*        sc_base,
                                                                    uint64_t             sc_stride,
                                                                    const int8_t*        mn_base,
                                                                    uint64_t             mn_stride,
                                                                    const aclFloat16*    d_base,
                                                                    uint64_t             d_stride_bytes,
                                                                    const aclFloat16*    ndm_base,
                                                                    uint64_t             ndm_stride_bytes,
                                                                    const int32_t*       ids,
                                                                    float*               C_f32);

ASCKIT_API asckit_status_t asckit_ggml_get_rows_kquant_planar_f32(asckit_ctx_t         ctx,
                                                                  asckit_kquant_kind_t kind,
                                                                  const uint8_t*       qs,
                                                                  const uint8_t*       qh,
                                                                  const int8_t*        sc,
                                                                  const int8_t*        mn,
                                                                  const aclFloat16*    d,
                                                                  const aclFloat16*    ndm,
                                                                  int64_t              src_rows,
                                                                  int64_t              cols,
                                                                  const void*          idx,
                                                                  aclDataType          idx_dtype,
                                                                  int64_t              n_idx,
                                                                  float*               dst_f32);

/* IQ3_XXS / IQ3_S packing & INT8 Cube MoE MUL_MAT_ID. */
typedef enum asckit_iq_kind {
    ASCKIT_IQ_IQ3_XXS = 0,
    ASCKIT_IQ_IQ3_S   = 1,
    ASCKIT_IQ_IQ4_XS  = 2,
} asckit_iq_kind_t;

/* Pack IQ3_XXS (99.89% exact: 60 vs 62) or IQ3_S (100% lossless!) into q4_odd i4nz-slab512 layout.
 * Requires N % 128 == 0, K % 512 == 0, K <= 8192. */
ASCKIT_API asckit_status_t asckit_ggml_pack_iq3_i4nz(int32_t     iq_kind,
                                                     int64_t     N,
                                                     int64_t     K,
                                                     const void* src_ggml_iq3,
                                                     uint8_t*    dst_qs_i4nz,
                                                     aclFloat16* dst_scales_nz);

ASCKIT_API asckit_status_t asckit_ggml_gemv_q4_odd_i4nz_id(asckit_ctx_t      ctx,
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

/* Compact lossless IQ3_XXS packer (28 KB/half = 0.4375 B/w: qe 8K + qo 8K + si 8K + d_blk 4K)
 * and IQ4_XS packer (36 KB/half = 0.5625 B/w: nibble-paired pre-interleaved qs 32K + d_blk 4K).
 * Both require N % 128 == 0, K % 512 == 0, K <= 8192. */
ASCKIT_API asckit_status_t asckit_ggml_pack_iq3_xxs_compact(int64_t     N,
                                                            int64_t     K,
                                                            const void* src_ggml_iq3_xxs,
                                                            uint8_t*    dst_qs,
                                                            aclFloat16* dst_scales_nz);

ASCKIT_API asckit_status_t asckit_ggml_pack_iq4_xs_compact(int64_t     N,
                                                           int64_t     K,
                                                           const void* src_ggml_iq4_xs,
                                                           uint8_t*    dst_qs,
                                                           aclFloat16* dst_scales_nz);

ASCKIT_API asckit_status_t asckit_ggml_gemv_iq3_xxs_id(asckit_ctx_t      ctx,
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

ASCKIT_API asckit_status_t asckit_ggml_gemv_iq4_xs_id(asckit_ctx_t      ctx,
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

/* Pre-quantize FP32 activations [rows, K] (K % 512 == 0) once into signed-INT8 even/odd layout
 * for high-batch MoE prefill (avoids re-quantizing A 8x across experts!). */
ASCKIT_API asckit_status_t asckit_ggml_quant_a_i8_eo_f32(asckit_ctx_t ctx,
                                                         int64_t      rows,
                                                         int64_t      K,
                                                         const float* A_f32,
                                                         int8_t*      A_q_i8,
                                                         float*       A_sc_f32);

ASCKIT_API asckit_status_t asckit_ggml_gemv_iq3_xxs_id_preq(asckit_ctx_t      ctx,
                                                            int64_t           N,
                                                            int64_t           K,
                                                            int64_t           n_expert,
                                                            int64_t           n_used,
                                                            int64_t           n_b,
                                                            int64_t           n_tokens,
                                                            const float*      A_f32,
                                                            const int8_t*     A_q_i8,
                                                            const float*      A_sc_f32,
                                                            const uint8_t*    B_qs_base,
                                                            size_t            b_qs_stride_bytes,
                                                            const aclFloat16* B_scales_base,
                                                            size_t            b_sc_stride_elems,
                                                            const int32_t*    ids_i32,
                                                            float*            C_f32);

ASCKIT_API asckit_status_t asckit_ggml_gemv_iq4_xs_id_preq(asckit_ctx_t      ctx,
                                                           int64_t           N,
                                                           int64_t           K,
                                                           int64_t           n_expert,
                                                           int64_t           n_used,
                                                           int64_t           n_b,
                                                           int64_t           n_tokens,
                                                           const float*      A_f32,
                                                           const int8_t*     A_q_i8,
                                                           const float*      A_sc_f32,
                                                           const uint8_t*    B_qs_base,
                                                           size_t            b_qs_stride_bytes,
                                                           const aclFloat16* B_scales_base,
                                                           size_t            b_sc_stride_elems,
                                                           const int32_t*    ids_i32,
                                                           float*            C_f32);

/* Lossless compact K-quant slab512 packers & Cube GEMVs (N % 128 == 0, K % 512 == 0, K <= 4096):
 *   Q5_K compact: 32 KB q4 + 8 KB qh + 4 KB sc + 4 KB mn = 48 KB/half (0.75 B/w vs 1.125 i8nz, -33.3%)
 *   Q6_K compact: 32 KB q4 + 16 KB qh + 8 KB sc16        = 56 KB/half (0.875 B/w vs 1.0625 i8nz, -17.6%) */
ASCKIT_API asckit_status_t asckit_ggml_pack_q5k_compact(int64_t     N,
                                                        int64_t     K,
                                                        const void* src_ggml_q5_k,
                                                        uint8_t*    dst_qs,
                                                        aclFloat16* dst_scales_nz,
                                                        aclFloat16* dst_mins_nz);

ASCKIT_API asckit_status_t asckit_ggml_pack_q6k_compact(int64_t     N,
                                                        int64_t     K,
                                                        const void* src_ggml_q6_k,
                                                        uint8_t*    dst_qs,
                                                        aclFloat16* dst_scales_s16_nz);

ASCKIT_API asckit_status_t asckit_ggml_gemv_q5k_compact(asckit_ctx_t      ctx,
                                                        int64_t           N,
                                                        int64_t           K,
                                                        const float*      A_f32,
                                                        const uint8_t*    B_qs,
                                                        const aclFloat16* B_scales,
                                                        const aclFloat16* B_mins,
                                                        float*            C_f32);

ASCKIT_API asckit_status_t asckit_ggml_gemm_q5k_compact_m16(asckit_ctx_t      ctx,
                                                            int64_t           M,
                                                            int64_t           N,
                                                            int64_t           K,
                                                            const float*      A_f32,
                                                            const uint8_t*    B_qs,
                                                            const aclFloat16* B_scales,
                                                            const aclFloat16* B_mins,
                                                            float*            C_f32);

ASCKIT_API asckit_status_t asckit_ggml_gemv_q6k_compact(asckit_ctx_t      ctx,
                                                        int64_t           N,
                                                        int64_t           K,
                                                        const float*      A_f32,
                                                        const uint8_t*    B_qs,
                                                        const aclFloat16* B_scales_s16,
                                                        float*            C_f32);

#ifdef __cplusplus
}  /* extern "C" */
#endif
