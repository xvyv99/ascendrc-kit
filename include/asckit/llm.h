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

/* Causal 1D depthwise conv (GGML_OP_SSM_CONV, FP32):
 *   sx:  [d_conv - 1 + n_t, d_inner, n_s]
 *   c:   [d_conv, d_inner]
 *   dst: [d_inner, n_t, n_s]
 */
ASCKIT_API asckit_status_t asckit_llm_ssm_conv_f32(asckit_ctx_t ctx,
                                                   int64_t      d_conv,
                                                   int64_t      d_inner,
                                                   int64_t      n_t,
                                                   int64_t      n_s,
                                                   const float* sx,
                                                   const float* c,
                                                   float*       dst);

/* Gated DeltaNet / KDA recurrent linear attention (GGML_OP_GATED_DELTA_NET, FP32).
 * All strides are in float elements. Supports scalar gate (g_is_vec=0) and KDA vector gate
 * (g_is_vec=1), snapshot slots K_snap >= 1, and head/seq broadcast via H_q/H_k/H_v, rq3/rk3.
 * Fast UB-resident path: S_v == 128 (general fallback supports any S_v <= 128, S_v % 8 == 0).
 */
ASCKIT_API asckit_status_t asckit_llm_gated_delta_net_f32(asckit_ctx_t ctx,
                                                          int64_t      S_v,
                                                          int64_t      H_q,
                                                          int64_t      H_k,
                                                          int64_t      H_v,
                                                          int64_t      n_tokens,
                                                          int64_t      n_seqs,
                                                          int64_t      rq3,
                                                          int64_t      rk3,
                                                          int32_t      g_is_vec,
                                                          int64_t      K_snap,
                                                          float        scale,
                                                          const float* q, int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                                                          const float* k, int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                                                          const float* v, int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                                                          const float* g, int64_t g_nb1, int64_t g_nb2, int64_t g_nb3,
                                                          const float* beta, int64_t b_nb1, int64_t b_nb2, int64_t b_nb3,
                                                          const float* state, int64_t state_seq_stride,
                                                          float*       out_attn,
                                                          float*       out_state);

#ifdef __cplusplus
}  /* extern "C" */
#endif
