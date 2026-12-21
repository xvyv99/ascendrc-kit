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

#ifdef __cplusplus
}  /* extern "C" */
#endif
