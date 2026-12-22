#pragma once

#include "asckit/context.h"
#include "asckit/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Layer 2b: Framework-Agnostic Transformer / LLM Fused Operators
 * ========================================================================== */

/* Fused residual add + RMSNorm:
 *   out_sum  = x + residual   (optional if out_sum == NULL)
 *   out_norm = rms_norm(x + residual, eps) * (w ? w : 1)
 */
ASCKIT_API asckit_status_t asckit_llm_add_rms_norm_f32(asckit_ctx_t ctx,
                                                       int64_t      rows,
                                                       int64_t      cols,
                                                       const float* x,
                                                       const float* residual,
                                                       const float* w,
                                                       float*       out_norm,
                                                       float*       out_sum,
                                                       float        eps);

/* Rotary Position Embedding on contiguous FP32 [head_dim, n_heads, n_tokens]. */
#define ASCKIT_ROPE_NORMAL 0
#define ASCKIT_ROPE_NEOX   2

ASCKIT_API asckit_status_t asckit_llm_rope_f32(asckit_ctx_t   ctx,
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

/* Fused QK-norm + NeoX RoPE (fast path: head_dim == 128, cached cos/sin LUT). */
ASCKIT_API asckit_status_t asckit_llm_rms_norm_rope_f32(asckit_ctx_t   ctx,
                                                        const float*   x,
                                                        const float*   w,
                                                        const int32_t* pos,
                                                        float*         dst,
                                                        int64_t        ne0,
                                                        int64_t        ne1,
                                                        int64_t        ne2,
                                                        float          eps,
                                                        float          freq_base);

/* Tiled online-softmax FlashAttention (fast path: D == 128, F32 Q, F16 K/V/mask).
 * Output O has permuted layout [D, H_q, N_q].
 */
ASCKIT_API asckit_status_t asckit_llm_flash_attn_f16kv(asckit_ctx_t      ctx,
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

/* Batched GQA decode attention GEMV: reuses each KV head across r2 = n_heads / n_kv_heads Q heads. */
ASCKIT_API asckit_status_t asckit_llm_gemv_gqa_f16(asckit_ctx_t      ctx,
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

/* Transposed 2D FP16 KV-cache scatter: dst[pos0 + d * row_stride + t] = src[t * S + d]. */
ASCKIT_API asckit_status_t asckit_llm_kv_scatter_t2d_f16(asckit_ctx_t      ctx,
                                                         const aclFloat16* src,
                                                         aclFloat16*       dst,
                                                         int64_t           T_len,
                                                         int64_t           S,
                                                         int64_t           pos0,
                                                         int64_t           row_stride);

#ifdef __cplusplus
}  /* extern "C" */
#endif
