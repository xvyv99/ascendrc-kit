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

ASCKIT_API asckit_status_t asckit_llm_rope_multi_f32(asckit_ctx_t   ctx,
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
                                                     float          beta_slow,
                                                     const int32_t  sections[4]);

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

/* Gated DeltaNet / KDA with recurrent replay (ggml_gated_delta_net_ext, FP32).
 * Replays n_rep[seq] pending tokens from (pend_k, pend_v, pend_gb) before running the new tokens.
 * When keep != 0, out_state receives the committed state right after replay; otherwise final state.
 */
ASCKIT_API asckit_status_t asckit_llm_gated_delta_net_replay_f32(asckit_ctx_t   ctx,
                                                                 int64_t        S_v,
                                                                 int64_t        H_q,
                                                                 int64_t        H_k,
                                                                 int64_t        H_v,
                                                                 int64_t        n_tokens,
                                                                 int64_t        n_seqs,
                                                                 int64_t        rq3,
                                                                 int64_t        rk3,
                                                                 int32_t        g_is_vec,
                                                                 int64_t        K_snap,
                                                                 int64_t        n_pend,
                                                                 int32_t        keep,
                                                                 float          scale,
                                                                 const float*   q, int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                                                                 const float*   k, int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                                                                 const float*   v, int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                                                                 const float*   g, int64_t g_nb1, int64_t g_nb2, int64_t g_nb3,
                                                                 const float*   beta, int64_t b_nb1, int64_t b_nb2, int64_t b_nb3,
                                                                 const float*   state, int64_t state_seq_stride,
                                                                 const float*   pend_k, int64_t pk_nb1, int64_t pk_nb2, int64_t pk_nb3,
                                                                 const float*   pend_v, int64_t pv_nb1, int64_t pv_nb2, int64_t pv_nb3,
                                                                 const float*   pend_gb, int64_t pgb_nb1, int64_t pgb_nb2, int64_t pgb_nb3,
                                                                 const int32_t* n_rep,
                                                                 float*         out_attn,
                                                                 float*         out_state);

/* DeepSeek-V4 / Qwen4 Hyper-Connection pre-mix (GGML_OP_DSV4_HC_PRE, FP32):
 *   x:       [n_embd, hc, n_tokens]
 *   weights: gated [n_embd, hc, n_tokens] (sigmoid) or ungated [hc, n_tokens]
 *   dst:     [n_embd, n_tokens]
 */
ASCKIT_API asckit_status_t asckit_llm_dsv4_hc_pre_f32(asckit_ctx_t ctx,
                                                      int64_t      n_embd,
                                                      int64_t      hc,
                                                      int64_t      n_tokens,
                                                      float        scale,
                                                      int32_t      gated,
                                                      const float* x,
                                                      const float* weights,
                                                      float*       dst);

/* DeepSeek-V4 / Qwen4 Hyper-Connection post-mix (GGML_OP_DSV4_HC_POST, FP32):
 *   x:        [n_embd, n_tokens]
 *   residual: [n_embd, hc, n_tokens]
 *   post:     [hc, n_tokens]
 *   comb:     optional [hc, hc, n_tokens] (NULL = identity mixing)
 *   dst:      [n_embd, hc, n_tokens]
 */
ASCKIT_API asckit_status_t asckit_llm_dsv4_hc_post_f32(asckit_ctx_t ctx,
                                                       int64_t      n_embd,
                                                       int64_t      hc,
                                                       int64_t      n_tokens,
                                                       const float* x,
                                                       const float* residual,
                                                       const float* post,
                                                       const float* comb,
                                                       float*       dst);

/* Fused DSV4/Qwen4 post-mix with post = 2 * sigmoid(post_scale * raw_post). */
ASCKIT_API asckit_status_t asckit_llm_dsv4_hc_post_sig2_f32(asckit_ctx_t ctx,
                                                            int64_t      n_embd,
                                                            int64_t      hc,
                                                            int64_t      n_tokens,
                                                            float        post_scale,
                                                            const float* x,
                                                            const float* residual,
                                                            const float* raw_post,
                                                            float*       dst);

/* Fused MoE weighted sum: dst[e, t] = sum_{i=0..n_exp-1} weights[i, t] * experts[e, i, t]. */
ASCKIT_API asckit_status_t asckit_llm_moe_weighted_sum_f32(asckit_ctx_t ctx,
                                                           int64_t      E,
                                                           int64_t      n_exp,
                                                           int64_t      n_tokens,
                                                           const float* experts,
                                                           const float* weights,
                                                           float*       dst);

/* Batched N=1 dot-product across M tokens: dst[m, b] = sum_k w[k, b] * x[k, m, b].
 * Supports F16 (is_f16=1) or F32 (is_f16=0) weights with K <= 64, M <= 64. */
ASCKIT_API asckit_status_t asckit_llm_batched_dot_m_f32(asckit_ctx_t ctx,
                                                        int64_t      K,
                                                        int64_t      M,
                                                        int64_t      batch,
                                                        int32_t      is_f16,
                                                        const void*  w,
                                                        const float* x,
                                                        float*       dst);

/* Top-K sparse attention mask selection (GGML_OP_TOP_K_MASK, F16/F32, contiguous). */
ASCKIT_API asckit_status_t asckit_llm_top_k_mask(asckit_ctx_t   ctx,
                                                 aclDataType    dtype,
                                                 int64_t        n_kv,
                                                 int64_t        ne1,
                                                 int64_t        ne2,
                                                 int64_t        ne3,
                                                 int64_t        m_ne1,
                                                 int64_t        m_ne2,
                                                 int64_t        m_ne3,
                                                 int64_t        n_top,
                                                 int64_t        n_blk,
                                                 int64_t        n_pick,
                                                 int64_t        n_extra,
                                                 const void*    mask,
                                                 const int32_t* top_k,
                                                 const float*   score,
                                                 const int32_t* blocks,
                                                 const int32_t* extra,
                                                 void*          dst);

/* Lightning Indexer sparse attention scorer (GGML_OP_LIGHTNING_INDEXER, contiguous).
 *   q:   [n_embd, n_head, n_tokens, n_stream] (F32)
 *   k:   [n_embd, 1, n_kv, n_stream] (F32 or F16)
 *   w:   [n_head, n_tokens, 1, n_stream] (F32)
 *   m:   [n_kv, n_tokens, 1, nem3] (F16)
 *   dst: [n_kv, n_tokens, 1, n_stream] (F32)
 */
ASCKIT_API asckit_status_t asckit_llm_lightning_indexer_f32(asckit_ctx_t      ctx,
                                                            int64_t           n_embd,
                                                            int64_t           n_head,
                                                            int64_t           n_tokens,
                                                            int64_t           n_stream,
                                                            int64_t           n_kv,
                                                            int64_t           nem3,
                                                            aclDataType       k_dtype,
                                                            const float*      q,
                                                            const void*       k,
                                                            const float*      w,
                                                            const aclFloat16* m,
                                                            float*            dst);

/* Vectorized FP32 GEMV (M <= 4, K % 64 == 0, K <= 4096) & row-wise ARGSORT (cols <= 1024). */
ASCKIT_API asckit_status_t asckit_llm_gemv_f32_f32(asckit_ctx_t ctx,
                                                   int64_t      M,
                                                   int64_t      N,
                                                   int64_t      K,
                                                   const float* A_f32,
                                                   const float* B_f32,
                                                   float*       C_f32);

ASCKIT_API asckit_status_t asckit_llm_argsort_f32(asckit_ctx_t ctx,
                                                  int64_t      rows,
                                                  int64_t      cols,
                                                  int32_t      descending,
                                                  const float* src_f32,
                                                  int32_t*     dst_i32);

/* Vectorized exact top-k prefix of argsort (writes only dst[:, 0..top_k-1]). */
ASCKIT_API asckit_status_t asckit_llm_argsort_topk_f32(asckit_ctx_t ctx,
                                                       int64_t      rows,
                                                       int64_t      cols,
                                                       int32_t      top_k,
                                                       int32_t      descending,
                                                       const float* src_f32,
                                                       int32_t*     dst_i32);

#ifdef __cplusplus
}  /* extern "C" */
#endif
