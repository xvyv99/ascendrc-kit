#pragma once

#include "asckit/context.h"
#include "asckit/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* All device operators enqueue asynchronously onto ctx's single aclrtStream.
 * Call asckit_ctx_sync(ctx) before reading outputs on the host.
 */

/* -- Type cast & contiguous byte copy -------------------------------------- */

/* Supported (src_dtype -> dst_dtype) pairs on Ascend 310B1 (dav-m300):
 *   ACL_FLOAT   <-> ACL_FLOAT16
 *   ACL_FLOAT   <-> ACL_BF16
 *   ACL_FLOAT   <-> ACL_INT32
 *   ACL_FLOAT16 <-> ACL_INT8
 */
ASCKIT_API asckit_status_t asckit_cast(asckit_ctx_t ctx,
                                       const void*  src, aclDataType src_dtype,
                                       void*        dst, aclDataType dst_dtype,
                                       int64_t      n);

ASCKIT_API asckit_status_t asckit_copy_bytes(asckit_ctx_t ctx,
                                             const void*  src,
                                             void*        dst,
                                             size_t       nbytes);

/* Tensor-view cast (currently requires contiguous ND tensors with matching element count). */
ASCKIT_API asckit_status_t asckit_cast_tensor(asckit_ctx_t           ctx,
                                              const asckit_tensor_t* src,
                                              asckit_tensor_t*       dst);

/* -- Host-side weight packing (called once at model load) ------------------ */

/* Required byte size for FRACTAL_NZ layout of a 2D [rows, cols] FP16 matrix. */
ASCKIT_API size_t asckit_f16_nz_bytes(int64_t rows, int64_t cols);

/* Pack row-major FP16 [rows, cols] into FRACTAL_NZ (ceil(cols/16), ceil(rows/16), 16, 16). */
ASCKIT_API asckit_status_t asckit_pack_f16_nz(int64_t           rows,
                                              int64_t           cols,
                                              const aclFloat16* src_nd,
                                              aclFloat16*       dst_nz);

/* Pack/unpack FP16 [N, K] row-major weights (N % 128 == 0, K % 1024 == 0) into
 * contiguous slab-blocked NZ layout: [N/128, K/1024, 64, 128, 16] (exact same byte size!).
 * Enables pure 1D linear DataCopy GM->L1 (no Nd2Nz stride penalty!).
 */
ASCKIT_API asckit_status_t asckit_pack_f16_nz128_slab1024(int64_t           N,
                                                          int64_t           K,
                                                          const aclFloat16* src_nd,
                                                          aclFloat16*       dst_nz);
ASCKIT_API asckit_status_t asckit_unpack_f16_nz128_slab1024(int64_t           N,
                                                            int64_t           K,
                                                            const aclFloat16* src_nz,
                                                            aclFloat16*       dst_nd);

/* Unpack ggml block_q8_0 (34B interleaved: fp16 d + int8 qs[32]) for [N, K]
 * weights (K % 32 == 0) into planar SOA arrays:
 *   dst_qs:     int8_t[N * K]
 *   dst_scales: aclFloat16[N * (K / 32)]
 */
ASCKIT_API asckit_status_t asckit_pack_q8_0_planar(int64_t     N,
                                                   int64_t     K,
                                                   const void* src_ggml_q8_0,
                                                   int8_t*     dst_qs,
                                                   aclFloat16* dst_scales);

/* Vectorized device dequantization of planar Q8_0 (n_elems must be multiple of 32)
 * into contiguous FP16 dst_f16[n_elems].
 */
ASCKIT_API asckit_status_t asckit_dequant_q8_0_planar_to_f16(asckit_ctx_t      ctx,
                                                             int64_t           n_elems,
                                                             const int8_t*     src_qs,
                                                             const aclFloat16* src_scales,
                                                             aclFloat16*       dst_f16);

/* Pack/unpack ggml block_q8_0 [N, K] (N % 128 == 0, K % 1024 == 0) into NZ128-slab1024 SOA:
 *   qs:     [N/128, K/1024, 32, 2, 128, 16] int8  (exact match to F16 NZ128-slab1024!)
 *   scales: [N/128, K/1024, 32, 128]        fp16
 * Enables 100% linear 1D GM->UB DMA and 1-shot 64KB UB->L1 DataCopy for Q8_0 Cube GEMV!
 */
ASCKIT_API asckit_status_t asckit_pack_q8_0_nz128_slab1024(int64_t     N,
                                                           int64_t     K,
                                                           const void* src_ggml_q8_0,
                                                           int8_t*     dst_qs_nz,
                                                           aclFloat16* dst_scales_nz);
ASCKIT_API asckit_status_t asckit_unpack_q8_0_nz128_slab1024(int64_t           N,
                                                             int64_t           K,
                                                             const int8_t*     src_qs_nz,
                                                             const aclFloat16* src_scales_nz,
                                                             void*             dst_ggml_q8_0);
ASCKIT_API asckit_status_t asckit_dequant_q8_0_nz128_to_f16(asckit_ctx_t      ctx,
                                                            int64_t           n_elems,
                                                            const int8_t*     src_qs_nz,
                                                            const aclFloat16* src_scales_nz,
                                                            aclFloat16*       dst_f16_nz);
ASCKIT_API asckit_status_t asckit_gemv_q8_0_nz128(asckit_ctx_t      ctx,
                                                  int64_t           M,
                                                  int64_t           N,
                                                  int64_t           K,
                                                  const float*      A_f32,
                                                  const int8_t*     B_qs_nz,
                                                  const aclFloat16* B_scales_nz,
                                                  float*            C_f32);

/* Pack/unpack ggml block_q8_0 [N, K] (N % 128 == 0, K % 1024 == 0) into native INT8 Cube
 * C0=32 NZ128-slab1024 SOA layout:
 *   qs:     [N/128, K/1024, 32, 128, 32] int8  (direct 1D GM->L1 DMA, zero UB round-trip!)
 *   scales: [N/128, K/1024, 32, 128]     fp16
 * and decode GEMV (M <= 16, K <= 4096) via native Mmad<int8, int8, int32>.
 */
ASCKIT_API asckit_status_t asckit_pack_q8_0_i8nz_slab1024(int64_t     N,
                                                          int64_t     K,
                                                          const void* src_ggml_q8_0,
                                                          int8_t*     dst_qs_i8nz,
                                                          aclFloat16* dst_scales_nz);
ASCKIT_API asckit_status_t asckit_unpack_q8_0_i8nz_slab1024(int64_t           N,
                                                            int64_t           K,
                                                            const int8_t*     src_qs_i8nz,
                                                            const aclFloat16* src_scales_nz,
                                                            void*             dst_ggml_q8_0);
ASCKIT_API asckit_status_t asckit_gemv_q8_0_i8nz(asckit_ctx_t      ctx,
                                                 int64_t           M,
                                                 int64_t           N,
                                                 int64_t           K,
                                                 const float*      A_f32,
                                                 const int8_t*     B_qs_i8nz,
                                                 const aclFloat16* B_scales_nz,
                                                 float*            C_f32);
ASCKIT_API asckit_status_t asckit_dequant_q8_0_i8nz_to_f16(asckit_ctx_t      ctx,
                                                           int64_t           n_elems,
                                                           const int8_t*     src_qs_i8nz,
                                                           const aclFloat16* src_scales_nz,
                                                           aclFloat16*       dst_f16_nz);

/* Pack/unpack ggml block_q4_0 [N, K] (N % 128 == 0, K % 1024 == 0) into native INT8 Cube
 * nibble-paired i4nz-slab1024 SOA layout (0.5625 B/weight):
 *   qs:     [N/128, K/1024, 2, 8, 128, 32] uint8 (lo=even block q, hi=odd block q, w=q-8)
 *   scales: [N/128, K/1024, 2, 2, 8, 128]  fp16
 * and decode GEMV (M == 1, K <= 8192) via native Mmad<int8, int8, int32>.
 */
ASCKIT_API asckit_status_t asckit_pack_q4_0_i4nz_slab1024(int64_t     N,
                                                          int64_t     K,
                                                          const void* src_ggml_q4_0,
                                                          uint8_t*    dst_qs_i4nz,
                                                          aclFloat16* dst_scales_nz);
ASCKIT_API asckit_status_t asckit_unpack_q4_0_i4nz_slab1024(int64_t           N,
                                                            int64_t           K,
                                                            const uint8_t*    src_qs_i4nz,
                                                            const aclFloat16* src_scales_nz,
                                                            void*             dst_ggml_q4_0);
ASCKIT_API asckit_status_t asckit_gemv_q4_0_i4nz(asckit_ctx_t      ctx,
                                                 int64_t           M,
                                                 int64_t           N,
                                                 int64_t           K,
                                                 const float*      A_f32,
                                                 const uint8_t*    B_qs_i4nz,
                                                 const aclFloat16* B_scales_nz,
                                                 float*            C_f32);
ASCKIT_API asckit_status_t asckit_dequant_q4_0_i4nz_to_f16(asckit_ctx_t      ctx,
                                                           int64_t           n_elems,
                                                           const uint8_t*    src_qs_i4nz,
                                                           const aclFloat16* src_scales_nz,
                                                           aclFloat16*       dst_f16_nz);
/* Fused Q4_0 i4nz / Q8_0 i8nz -> FP16 Cube GEMM (M % 128 == 0, N % 128 == 0, K % 1024 == 0).
 * Eliminates dequant FP16 weight DDR write/read roundtrip completely!
 */
ASCKIT_API asckit_status_t asckit_gemm_q4_0_i4nz_f16(asckit_ctx_t      ctx,
                                                     int64_t           M,
                                                     int64_t           N,
                                                     int64_t           K,
                                                     const aclFloat16* A_f16,
                                                     const uint8_t*    B_qs_i4nz,
                                                     const aclFloat16* B_scales_nz,
                                                     float*            C_f32);
ASCKIT_API asckit_status_t asckit_gemm_q8_0_i8nz_f16(asckit_ctx_t      ctx,
                                                     int64_t           M,
                                                     int64_t           N,
                                                     int64_t           K,
                                                     const aclFloat16* A_f16,
                                                     const int8_t*     B_qs_i8nz,
                                                     const aclFloat16* B_scales_nz,
                                                     float*            C_f32);
/* Multi-output Q4_0 i4nz decode GEMV (QKV n=3 or Gate+Up n=2, max n_mats=4):
 * Quantizes A[0..K-1] ONCE into L1 and streams all weight matrices in ONE launch!
 */
ASCKIT_API asckit_status_t asckit_gemv_q4_0_i4nz_multi(asckit_ctx_t             ctx,
                                                       int64_t                  K,
                                                       const float*             A_f32,
                                                       int32_t                  n_mats,
                                                       const int64_t*           Ns,
                                                       const uint8_t* const*    B_qs_list,
                                                       const aclFloat16* const* B_scales_list,
                                                       float* const*            C_f32_list);

/* -- Matrix multiplication (C = alpha * op(A) * op(B) + beta * C) ---------- */

/* FP16 GEMM (A: FP16, B: FP16, C: ACL_FLOAT or ACL_FLOAT16).
 * Supports arbitrary M, N, K >= 1, transA/transB in {ASCKIT_NO_TRANS, ASCKIT_TRANS},
 * and full alpha/beta semantics.
 */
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
                                           float             beta);

/* Batched FP16 GEMM over contiguous [batch, ...] slices. */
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
                                                 float             beta);

/* Mixed-precision fused prologue GEMM: A is FP32 [M, K], B is FP16 ([K, N] or
 * [N, K] if transB), C is FP32 [M, N]. Casts A on-chip via UB -> L1 -> Mmad
 * with zero intermediate GM allocation/roundtrip.
 */
ASCKIT_API asckit_status_t asckit_gemm_f16_f32_mixed(asckit_ctx_t      ctx,
                                                     int64_t           M,
                                                     int64_t           N,
                                                     int64_t           K,
                                                     const float*      A_f32,
                                                     const aclFloat16* B_f16,
                                                     int32_t           transB,
                                                     float*            C_f32,
                                                     float             alpha,
                                                     float             beta);

/* BF16 GEMM (A: BF16 uint16_t, B: BF16 uint16_t, C: ACL_FLOAT or ACL_BF16). */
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
                                            float           beta);

/* INT8 GEMM (A: INT8, B: INT8, C: ACL_INT32, ACL_FLOAT, or ACL_FLOAT16).
 *   ACL_INT32:   exact integer accumulation.
 *   ACL_FLOAT:   single-kernel CO1 -> UB -> Cast(i32->f32) -> GM (no shape limits).
 *   ACL_FLOAT16: Fixpipe hardware DEQF16 with scalar `deq_scale`.
 */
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
                                          float         deq_scale);

/* Planar Q8_0 linear GEMM/GEMV: C[M, N] = A[M, K] * dequant(B_qs[N, K], B_scales[N, K/32])^T.
 * Requires K % 32 == 0. Automatically selects UB-resident-A streaming GEMV for
 * decode (M <= 4) and tiled dequant+Cube GEMM for prefill (M > 4).
 */
ASCKIT_API asckit_status_t asckit_gemm_q8_0_planar(asckit_ctx_t      ctx,
                                                   int64_t           M,
                                                   int64_t           N,
                                                   int64_t           K,
                                                   const float*      A_f32,
                                                   const int8_t*     B_qs_i8,
                                                   const aclFloat16* B_scales_f16,
                                                   float*            C_f32);

/* Dedicated FP16 decode GEMV fast path: C[M, N] = A[M, K] * B[N, K]^T (M in 1..4). */
ASCKIT_API asckit_status_t asckit_gemv_f16_f32(asckit_ctx_t      ctx,
                                               int64_t           M,
                                               int64_t           N,
                                               int64_t           K,
                                               const float*      A_f32,
                                               const aclFloat16* B_nk_f16,
                                               float*            C_f32);

/* Batched GQA decode attention GEMV: computes all `n_heads` in ONE kernel launch
 * while reusing each KV head's B tile (and FP16->FP32 cast) across `r2 = n_heads / n_kv_heads` Q heads.
 * Supports K in {64, 128, 256, 512}, r2 <= 8.
 */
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
                                                     int64_t           stride_c_elems);

/* Peak-bandwidth decode GEMV & prefill GEMM over pre-packed NZ128-slab1024 FP16 weights.
 * Requires N % 128 == 0, K % 1024 == 0, K <= 4096.
 */
ASCKIT_API asckit_status_t asckit_gemv_f16_f32_nz128(asckit_ctx_t      ctx,
                                                     int64_t           M,
                                                     int64_t           N,
                                                     int64_t           K,
                                                     const float*      A_f32,
                                                     const aclFloat16* B_nz128,
                                                     float*            C_f32);
ASCKIT_API asckit_status_t asckit_gemm_f16_nz128(asckit_ctx_t      ctx,
                                                 int64_t           M,
                                                 int64_t           N,
                                                 int64_t           K,
                                                 const aclFloat16* A_f16,
                                                 const aclFloat16* B_nz128,
                                                 float*            C_f32);

/* -- Phase 3: Elementwise & Activations ------------------------------------ */

typedef enum asckit_ewise_op {
    ASCKIT_EWISE_ADD = 0,
    ASCKIT_EWISE_SUB = 1,
    ASCKIT_EWISE_MUL = 2,
    ASCKIT_EWISE_DIV = 3,
} asckit_ewise_op_t;

typedef enum asckit_unary_op {
    ASCKIT_UNARY_SQR     = 0,
    ASCKIT_UNARY_SQRT    = 1,
    ASCKIT_UNARY_SILU    = 2,
    ASCKIT_UNARY_GELU    = 3,
    ASCKIT_UNARY_RELU    = 4,
    ASCKIT_UNARY_SIGMOID = 5,
    ASCKIT_UNARY_TANH    = 6,
    ASCKIT_UNARY_EXP     = 7,
    ASCKIT_UNARY_LOG     = 8,
    ASCKIT_UNARY_NEG     = 9,
    ASCKIT_UNARY_ABS     = 10,
} asckit_unary_op_t;

typedef enum asckit_glu_op {
    ASCKIT_GLU_SWIGLU = 0,
    ASCKIT_GLU_GEGLU  = 1,
    ASCKIT_GLU_REGLU  = 2,
} asckit_glu_op_t;

/* Binary elementwise op on contiguous [rows, cols] tensor `a` and `b`.
 * Supports b_mode:
 *   - b_rows == rows && b_cols == cols : elementwise
 *   - b_rows == 1    && b_cols == cols : row broadcast (b repeated per row)
 *   - b_rows == 1    && b_cols == 1    : scalar broadcast
 * Supports ACL_FLOAT and ACL_FLOAT16.
 */
ASCKIT_API asckit_status_t asckit_ewise_binary(asckit_ctx_t      ctx,
                                               asckit_ewise_op_t op,
                                               aclDataType       dtype,
                                               const void*       a,
                                               const void*       b,
                                               void*             dst,
                                               int64_t           rows,
                                               int64_t           cols,
                                               int64_t           b_rows,
                                               int64_t           b_cols);

/* dst[i] = src[i] * scale + bias (FP32). */
ASCKIT_API asckit_status_t asckit_scale_f32(asckit_ctx_t ctx,
                                            const float* src,
                                            float*       dst,
                                            int64_t      n,
                                            float        scale,
                                            float        bias);

/* dst[i] = clamp(src[i], lo, hi) (FP32). */
ASCKIT_API asckit_status_t asckit_clamp_f32(asckit_ctx_t ctx,
                                            const float* src,
                                            float*       dst,
                                            int64_t      n,
                                            float        lo,
                                            float        hi);

/* Unary math & activation ops on contiguous array (ACL_FLOAT or ACL_FLOAT16). */
ASCKIT_API asckit_status_t asckit_unary_math(asckit_ctx_t      ctx,
                                             asckit_unary_op_t op,
                                             aclDataType       dtype,
                                             const void*       src,
                                             void*             dst,
                                             int64_t           n);

/* Gated linear activation: dst = act(gate) * up (ACL_FLOAT or ACL_FLOAT16). */
ASCKIT_API asckit_status_t asckit_glu(asckit_ctx_t    ctx,
                                      asckit_glu_op_t op,
                                      aclDataType     dtype,
                                      const void*     gate,
                                      const void*     up,
                                      void*           dst,
                                      int64_t         n);

/* -- Phase 3: Normalization ------------------------------------------------ */

/* RMSNorm over last dimension `cols`:
 *   dst[r, c] = x[r, c] * rsqrt(mean(x[r, :]^2) + eps) * (w ? w[c] : 1)
 * Uses 1-step Newton-Raphson rsqrt for full FP32 accuracy on dav-m300.
 */
ASCKIT_API asckit_status_t asckit_rms_norm_f32(asckit_ctx_t ctx,
                                               int64_t      rows,
                                               int64_t      cols,
                                               const float* x,
                                               const float* w,
                                               float*       dst,
                                               float        eps);

/* Fused residual add + RMSNorm:
 *   out_sum[r, c]  = x[r, c] + residual[r, c]
 *   out_norm[r, c] = rms_norm(out_sum)[r, c] * (w ? w[c] : 1)
 */
ASCKIT_API asckit_status_t asckit_add_rms_norm_f32(asckit_ctx_t ctx,
                                                   int64_t      rows,
                                                   int64_t      cols,
                                                   const float* x,
                                                   const float* residual,
                                                   const float* w,
                                                   float*       out_norm,
                                                   float*       out_sum,
                                                   float        eps);

/* LayerNorm over last dimension `cols` (w and b optional). */
ASCKIT_API asckit_status_t asckit_layer_norm_f32(asckit_ctx_t ctx,
                                                 int64_t      rows,
                                                 int64_t      cols,
                                                 const float* x,
                                                 const float* w,
                                                 const float* b,
                                                 float*       dst,
                                                 float        eps);

/* -- Phase 3: RoPE --------------------------------------------------------- */

#define ASCKIT_ROPE_NORMAL 0
#define ASCKIT_ROPE_NEOX   2

/* Rotary Position Embedding on contiguous FP32 [ne0, ne1, ne2] tensor:
 *   ne0: head_dim, ne1: n_heads, ne2: n_tokens (pos has length ne2, int32).
 *   mode: ASCKIT_ROPE_NORMAL (0) or ASCKIT_ROPE_NEOX (2).
 *   freq_factors: optional FP32[n_dims/2] (may be NULL).
 */
ASCKIT_API asckit_status_t asckit_rope_f32(asckit_ctx_t   ctx,
                                           const float*   x,
                                           const int32_t* pos,
                                           const float*   freq_factors,
                                           float*         dst,
                                           int64_t        ne0,
                                           int64_t        ne1,
                                           int64_t        ne2,
                                           int32_t        n_dims,
                                           int32_t        mode,
                                           int32_t        n_ctx_orig,
                                           float          freq_base,
                                           float          freq_scale,
                                           float          ext_factor,
                                           float          attn_factor,
                                           float          beta_fast,
                                           float          beta_slow);

/* Fused QK-norm + NeoX RoPE for head_dim=128 (uses cached cos/sin LUT on ctx):
 *   dst = rope_neox(rms_norm(x, eps) * w, pos)
 */
ASCKIT_API asckit_status_t asckit_rms_norm_rope_f32(asckit_ctx_t   ctx,
                                                    const float*   x,
                                                    const float*   w,
                                                    const int32_t* pos,
                                                    float*         dst,
                                                    int64_t        ne0,
                                                    int64_t        ne1,
                                                    int64_t        ne2,
                                                    float          eps,
                                                    float          freq_base);

/* -- Phase 3: Softmax ------------------------------------------------------ */

/* Numerically stable softmax over last dimension `cols` (FP32):
 *   dst[r, c] = softmax(x[r, c] * scale + mask[r % mask_rows, c])
 * mask may be NULL; if non-NULL, mask_dtype must be ACL_FLOAT or ACL_FLOAT16.
 */
ASCKIT_API asckit_status_t asckit_softmax_f32(asckit_ctx_t ctx,
                                              int64_t      rows,
                                              int64_t      cols,
                                              const float* x,
                                              const void*  mask,
                                              aclDataType  mask_dtype,
                                              int64_t      mask_rows,
                                              float*       dst,
                                              float        scale);

/* Tiled online-softmax FlashAttention for D == 128, Q (F32), K/V (F16), optional mask (F16),
 * output O (F32, permuted [D, H_q, N_q] matching ggml_flash_attn_ext).
 */
ASCKIT_API asckit_status_t asckit_flash_attn_f16kv(asckit_ctx_t      ctx,
                                                   int64_t           D,
                                                   int64_t           N_q,
                                                   int64_t           N_kv,
                                                   int64_t           H_q,
                                                   int64_t           H_kv,
                                                   const float*      Q,
                                                   int64_t           q_nb1_elems,
                                                   int64_t           q_nb2_elems,
                                                   const aclFloat16* K,
                                                   int64_t           k_nb1_elems,
                                                   int64_t           k_nb2_elems,
                                                   const aclFloat16* V,
                                                   int64_t           v_nb1_elems,
                                                   int64_t           v_nb2_elems,
                                                   const aclFloat16* mask,
                                                   int64_t           m_nb1_elems,
                                                   float             scale,
                                                   int32_t           is_causal,
                                                   float*            O,
                                                   int64_t           o_nb1_elems,
                                                   int64_t           o_nb2_elems);

/* -- Phase 3: Embedding, KV Cache & Strided Copy --------------------------- */

/* Gather rows: dst[i, :] = src[idx[i], :] (dtype: ACL_FLOAT or ACL_FLOAT16,
 * idx_dtype: ACL_INT32 or ACL_INT64).
 */
ASCKIT_API asckit_status_t asckit_get_rows(asckit_ctx_t ctx,
                                           aclDataType  dtype,
                                           const void*  src,
                                           int64_t      src_rows,
                                           int64_t      cols,
                                           const void*  idx,
                                           aclDataType  idx_dtype,
                                           int64_t      n_idx,
                                           void*        dst);

/* Gather & dequantize planar Q8_0 rows -> FP32 dst[n_idx, cols]. */
ASCKIT_API asckit_status_t asckit_get_rows_q8_0_planar(asckit_ctx_t      ctx,
                                                       const int8_t*     src_qs,
                                                       const aclFloat16* src_scales,
                                                       int64_t           src_rows,
                                                       int64_t           cols,
                                                       const void*       idx,
                                                       aclDataType       idx_dtype,
                                                       int64_t           n_idx,
                                                       float*            dst_f32);

/* Gather rows from NZ128-slab1024 FP16 matrix -> FP32 dst[n_idx, cols]. */
ASCKIT_API asckit_status_t asckit_get_rows_f16_nz128(asckit_ctx_t      ctx,
                                                     const aclFloat16* src_nz,
                                                     int64_t           src_rows,
                                                     int64_t           cols,
                                                     const void*       idx,
                                                     aclDataType       idx_dtype,
                                                     int64_t           n_idx,
                                                     float*            dst_f32);

/* Scatter rows (KV cache update): dst[idx[i], :] = src[i, :].
 * Supports ACL_FLOAT and ACL_FLOAT16, idx_dtype in {ACL_INT32, ACL_INT64}.
 */
ASCKIT_API asckit_status_t asckit_set_rows(asckit_ctx_t ctx,
                                           aclDataType  dtype,
                                           const void*  src,
                                           const void*  idx,
                                           aclDataType  idx_dtype,
                                           int64_t      n_idx,
                                           void*        dst,
                                           int64_t      dst_rows,
                                           int64_t      cols);

/* Fast transposed 2D scatter for FP16 KV-cache updates (no index buffer scan):
 *   dst[pos0 + d * row_stride + t] = src[t * S + d]
 * Requires t in [0, T_len), d in [0, S).
 */
ASCKIT_API asckit_status_t asckit_set_rows_f16_transpose_2d(asckit_ctx_t      ctx,
                                                            const aclFloat16* src,
                                                            aclFloat16*       dst,
                                                            int64_t           T_len,
                                                            int64_t           S,
                                                            int64_t           pos0,
                                                            int64_t           row_stride);

/* Contiguous copy from arbitrary 4D strided tensor view -> packed ND dst.
 * Supports ACL_FLOAT and ACL_FLOAT16 (element counts must match).
 */
ASCKIT_API asckit_status_t asckit_cont_4d(asckit_ctx_t           ctx,
                                          const asckit_tensor_t* src,
                                          void*                  dst,
                                          aclDataType            dst_dtype);

#ifdef __cplusplus
}  /* extern "C" */
#endif
