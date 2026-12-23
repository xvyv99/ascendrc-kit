#pragma once

#include <stdint.h>

#ifdef __cplusplus
#include <type_traits>
extern "C" {
#endif

// Shared host <-> device POD parameter definitions for ALL ascendrc-kit kernels.
// Device addresses are stored as uint64_t so bisheng (-x cce) can cast them
// cleanly to __gm__ T* without cross-address-space void* diagnostics.

typedef struct asckit_unary_params {
    uint64_t src;
    uint64_t dst;
    uint64_t n;
} asckit_unary_params_t;

typedef struct asckit_gemm_params {
    uint64_t A;
    uint64_t B;
    uint64_t C;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags;      // bit0: transA, bit1: transB, bit2: B_is_nz
    float    alpha;
    float    beta;
    uint32_t deq_bits;   // IEEE754 float bits for INT8 DEQF16 Fixpipe scalar
    uint32_t reserved;
} asckit_gemm_params_t;

typedef struct asckit_gqa_gemv_params {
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
} asckit_gqa_gemv_params_t;

typedef struct asckit_quant_gemm_params {
    uint64_t A;
    uint64_t B_qs;
    uint64_t B_scales;
    uint64_t C;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t reserved;
} asckit_quant_gemm_params_t;

typedef struct asckit_quant_affine_params {
    uint64_t A;
    uint64_t B_qs;
    uint64_t B_scales;
    uint64_t B_mins;
    uint64_t C;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t reserved;
} asckit_quant_affine_params_t;

typedef struct asckit_q4_multi_params {
    uint64_t A_f32;
    uint64_t B_qs[4];
    uint64_t B_sc[4];
    uint64_t C_f32[4];
    uint32_t N[4];
    uint32_t K;
    uint32_t n_mats;
    uint32_t reserved[2];
} asckit_q4_multi_params_t;

typedef struct asckit_q4_id_params {
    uint64_t A_f32;         // [n_tokens, n_b, K]
    uint64_t B_qs_base;     // expert base pointer
    uint64_t B_sc_base;     // expert scales base pointer
    uint64_t ids;           // [n_tokens, n_used] int32 (-1 skips slot & zeros C)
    uint64_t C_f32;         // [n_tokens, n_used, N]
    uint64_t b_qs_stride;   // bytes per expert slice
    uint64_t b_sc_stride;   // half elements per expert slice
    uint32_t N;
    uint32_t K;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t n_b;           // 1 (shared A) or n_used (per-slot A)
    uint32_t n_tokens;
} asckit_q4_id_params_t;

typedef struct asckit_iq_id_params {
    uint64_t A_f32;         // [n_tokens, n_b, K]
    uint64_t B_qs_base;     // expert base pointer
    uint64_t B_sc_base;     // expert fp16 scales base pointer
    uint64_t ids;           // [n_tokens, n_used] int32 (-1 skips slot & zeros C)
    uint64_t lut;           // device LUT (IQ3_XXS: 256 u32 = 1KB; IQ4_XS: 32 i8 = 32B)
    uint64_t C_f32;         // [n_tokens, n_used, N]
    uint64_t b_qs_stride;   // bytes per expert slice
    uint64_t b_sc_stride;   // half elements per expert slice
    uint32_t N;
    uint32_t K;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t n_b;           // 1 (shared A) or n_used (per-slot A)
    uint32_t n_tokens;
    uint64_t A_q;           // optional pre-quantized int8 A [n_tokens*n_b, K] in (kh, [even8, odd8], 32) order
    uint64_t A_sc;          // optional pre-quantized fp32 scales [n_tokens*n_b, K/32] in (kh, [even8, odd8]) order
} asckit_iq_id_params_t;

typedef struct asckit_quant_a_eo_params {
    uint64_t A_f32;
    uint64_t A_q;
    uint64_t A_sc;
    uint32_t rows;
    uint32_t K;
} asckit_quant_a_eo_params_t;

typedef struct asckit_ssm_conv_params {
    uint64_t sx;            // [d_conv - 1 + n_t, d_inner, n_s] float32
    uint64_t c;             // [d_conv, d_inner] float32
    uint64_t dst;           // [d_inner, n_t, n_s] float32
    uint32_t d_conv;
    uint32_t d_inner;
    uint32_t n_t;
    uint32_t n_s;
} asckit_ssm_conv_params_t;

typedef struct asckit_gdn_params {
    uint64_t q;
    uint64_t k;
    uint64_t v;
    uint64_t g;
    uint64_t beta;
    uint64_t state;         // [S_v, S_v, H_v, n_seqs] float32
    uint64_t out_attn;      // [S_v, H_v, n_tokens, n_seqs] float32
    uint64_t out_state;     // [S_v, S_v, H_v, n_seqs, K_snap] float32
    uint32_t S_v;
    uint32_t H_q;
    uint32_t H_k;
    uint32_t H_v;
    uint32_t n_tokens;
    uint32_t n_seqs;
    uint32_t rq3;           // n_seqs / q_n_seqs
    uint32_t rk3;           // n_seqs / k_n_seqs
    uint32_t g_is_vec;      // 0: scalar [1,H,T,S], 1: KDA vector [S_v,H,T,S]
    uint32_t K_snap;        // >= 1
    float    scale;         // 1 / sqrt(S_v)
    uint32_t reserved;
    // Element strides
    uint64_t q_nb1, q_nb2, q_nb3;
    uint64_t k_nb1, k_nb2, k_nb3;
    uint64_t v_nb1, v_nb2, v_nb3;
    uint64_t g_nb1, g_nb2, g_nb3;
    uint64_t b_nb1, b_nb2, b_nb3;
    uint64_t state_seq_stride;
} asckit_gdn_params_t;

typedef struct asckit_gdn_replay_params {
    asckit_gdn_params_t base;
    uint64_t pend_k;        // [S_v, H_k, n_pend, n_seqs] float32 (may be strided)
    uint64_t pend_v;        // [S_v, H_v, n_pend, n_seqs] float32
    uint64_t pend_gb;       // [g0,  H_v, 2*n_pend, n_seqs] float32 (gates then betas)
    uint64_t n_rep;         // [n_seqs] int32
    uint32_t n_pend;
    uint32_t keep;          // 0: write final state, 1: write committed state after replay
    // Element strides for pend_k, pend_v, pend_gb
    uint64_t pk_nb1, pk_nb2, pk_nb3;
    uint64_t pv_nb1, pv_nb2, pv_nb3;
    uint64_t pgb_nb1, pgb_nb2, pgb_nb3;
} asckit_gdn_replay_params_t;

typedef struct asckit_ewise_params {
    uint64_t a;
    uint64_t b;
    uint64_t dst;
    uint64_t rows;
    uint64_t cols;
    uint32_t op;       // ASCKIT_EWISE_*
    uint32_t b_mode;   // 0: same shape, 1: row broadcast, 2: scalar broadcast
    float    scalar0;  // scale / lo
    float    scalar1;  // bias / hi
} asckit_ewise_params_t;

typedef struct asckit_act_params {
    uint64_t src0;
    uint64_t src1;     // up tensor for GLU; unused for unary
    uint64_t dst;
    uint64_t n;
    uint32_t op;
    float    pre_scale; // optional pre-scale for unary F32 (0.0f = disabled)
} asckit_act_params_t;

typedef struct asckit_norm_params {
    uint64_t x;
    uint64_t residual; // optional for add_rms_norm
    uint64_t w;        // optional weight
    uint64_t b;        // optional bias (layer_norm)
    uint64_t out_norm;
    uint64_t out_sum;  // optional residual sum output (add_rms_norm)
    uint32_t rows;
    uint32_t cols;
    float    eps;
    uint32_t flags;    // bit0: has_w, bit1: has_b, bit2: has_residual, bit3: has_out_sum
} asckit_norm_params_t;

typedef struct asckit_rope_params {
    uint64_t x;
    uint64_t pos;
    uint64_t freq_factors; // optional
    uint64_t dst;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t n_dims;
    uint32_t mode;
    uint32_t n_ctx_orig;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    uint64_t cos_lut;      // optional [lut_rows, half_d] float32
    uint64_t sin_lut;      // optional [lut_rows, half_d] float32
    uint32_t lut_rows;
    uint32_t reserved;
    int32_t  sections[4];  // MROPE/IMROPE sections [t, h, w, e]
} asckit_rope_params_t;

typedef struct asckit_rms_rope_params {
    uint64_t x;
    uint64_t w;
    uint64_t pos;
    uint64_t dst;
    uint64_t cos_lut;
    uint64_t sin_lut;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t lut_rows;
    float    eps;
} asckit_rms_rope_params_t;

typedef struct asckit_softmax_params {
    uint64_t x;
    uint64_t mask;     // optional
    uint64_t dst;
    uint32_t rows;
    uint32_t cols;
    uint32_t mask_rows;
    uint32_t flags;    // bit0: has_mask, bit1: mask_is_f16
    float    scale;
    uint32_t reserved;
} asckit_softmax_params_t;

typedef struct asckit_flash_attn_params {
    uint64_t Q;
    uint64_t K;
    uint64_t V;
    uint64_t mask;
    uint64_t O;
    uint32_t D;
    uint32_t N_q;
    uint32_t N_kv;
    uint32_t H_q;
    uint32_t H_kv;
    uint32_t flags;    // bit0: has_mask, bit1: causal
    float    scale;
    uint64_t q_nb1;
    uint64_t q_nb2;
    uint64_t k_nb1;
    uint64_t k_nb2;
    uint64_t v_nb1;
    uint64_t v_nb2;
    uint64_t m_nb1;
    uint64_t o_nb1;
    uint64_t o_nb2;
} asckit_flash_attn_params_t;

typedef struct asckit_rows_params {
    uint64_t src;
    uint64_t src_scales; // Q8_0 planar adapter only
    uint64_t idx;
    uint64_t dst;
    uint32_t src_rows;
    uint32_t dst_rows;
    uint32_t cols;
    uint32_t n_idx;
    uint32_t idx_is_i64;
    uint32_t reserved;
} asckit_rows_params_t;

typedef struct asckit_cont4d_params {
    uint64_t src;
    uint64_t dst;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t ne3;
    uint64_t nb0;  // in bytes
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} asckit_cont4d_params_t;

typedef struct asckit_concat4d_params {
    uint64_t a;
    uint64_t b;
    uint64_t dst;
    uint32_t a_ne[4];
    uint32_t b_ne[4];
    uint32_t dim;
    uint32_t reserved;
} asckit_concat4d_params_t;

typedef struct asckit_repeat4d_params {
    uint64_t src;
    uint64_t dst;
    uint32_t s_ne[4];
    uint32_t d_ne[4];
} asckit_repeat4d_params_t;

typedef struct asckit_pad4d_params {
    uint64_t src;
    uint64_t dst;
    uint32_t s_ne[4];
    uint32_t d_ne[4];
    uint32_t lp[4];
} asckit_pad4d_params_t;

typedef struct asckit_kquant_params {
    uint64_t A;
    uint64_t B;
    uint64_t C;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t kind;       // 0: Q4_K, 1: Q5_K, 2: Q6_K
} asckit_kquant_params_t;

typedef struct asckit_kquant_id_params {
    uint64_t A;
    uint64_t B_base;
    uint64_t ids;
    uint64_t C;
    uint64_t b_stride_bytes;
    uint32_t N;
    uint32_t K;
    uint32_t kind;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t n_b;
    uint32_t n_tokens;
    uint32_t reserved;
} asckit_kquant_id_params_t;

typedef struct asckit_kquant_planar_params {
    uint64_t A;          // float32 [M, K] or idx ptr (get_rows)
    uint64_t qs;         // uint8_t [nb * 128]
    uint64_t qh;         // uint8_t [nb * 32] (Q5_K) or [nb * 64] (Q6_K)
    uint64_t sc;         // int8_t  [nb * 8] (Q4_K/Q5_K) or [nb * 16] (Q6_K)
    uint64_t mn;         // int8_t  [nb * 8] (Q4_K/Q5_K)
    uint64_t d;          // half    [nb]
    uint64_t ndm;        // half    [nb] (pre-negated -dmin for Q4_K/Q5_K)
    uint64_t C;          // float32 [M, N] or half [N, K]
    uint32_t M;          // or n_idx (get_rows)
    uint32_t N;          // or src_rows (get_rows)
    uint32_t K;          // or cols (get_rows), multiple of 256
    uint32_t kind;       // 0: Q4_K, 1: Q5_K, 2: Q6_K
    uint32_t idx_is_i64; // get_rows only
    uint32_t reserved;
} asckit_kquant_planar_params_t;

typedef struct asckit_kquant_planar_id_params {
    uint64_t A;
    uint64_t qs_base;
    uint64_t qh_base;
    uint64_t sc_base;
    uint64_t mn_base;
    uint64_t d_base;
    uint64_t ndm_base;
    uint64_t ids;
    uint64_t C;
    uint64_t qs_stride;
    uint64_t qh_stride;
    uint64_t sc_stride;
    uint64_t mn_stride;
    uint64_t d_stride;
    uint64_t ndm_stride;
    uint32_t N;
    uint32_t K;
    uint32_t kind;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t n_b;
    uint32_t n_tokens;
    uint32_t reserved;
} asckit_kquant_planar_id_params_t;

typedef struct asckit_dsv4_hc_pre_params {
    uint64_t x;        // [n_embd, hc, n_tokens] f32
    uint64_t w;        // gated: [n_embd, hc, n_tokens]; ungated: [hc, n_tokens] f32
    uint64_t dst;      // [n_embd, n_tokens] f32
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tokens;
    uint32_t gated;
    float    scale;
    uint32_t reserved;
} asckit_dsv4_hc_pre_params_t;

typedef struct asckit_dsv4_hc_post_params {
    uint64_t x;        // [n_embd, n_tokens] f32
    uint64_t residual; // [n_embd, hc, n_tokens] f32
    uint64_t post;     // [hc, n_tokens] f32
    uint64_t comb;     // optional [hc, hc, n_tokens] f32 (0 = NULL)
    uint64_t dst;      // [n_embd, hc, n_tokens] f32
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tokens;
    uint32_t flags;    // bit0: has_comb, bit1: fuse 2*sigmoid(post_scale * post)
    float    post_scale;
    uint32_t reserved;
} asckit_dsv4_hc_post_params_t;

typedef struct asckit_moe_wsum_params {
    uint64_t experts;  // [E, n_exp, nt] f32
    uint64_t weights;  // [n_exp, nt] f32
    uint64_t dst;      // [E, nt] f32
    uint32_t E;
    uint32_t n_exp;
    uint32_t nt;
    uint32_t reserved;
} asckit_moe_wsum_params_t;

typedef struct asckit_top_k_mask_params {
    uint64_t mask;     // [n_kv, ne1, ne2, ne3] f16/f32
    uint64_t top_k;    // [n_top, ne1, ne2, ne3] i32
    uint64_t score;    // optional [n_pick, ne1, ne2, ne3] f32
    uint64_t blocks;   // optional [n_blk, n_pick] i32
    uint64_t extra;    // optional [n_extra, ne1, ne2, ne3] i32
    uint64_t dst;      // [n_kv, ne1, ne2, ne3] f16/f32
    uint32_t n_kv;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t ne3;
    uint32_t m_ne1;
    uint32_t m_ne2;
    uint32_t m_ne3;
    uint32_t n_top;
    uint32_t n_blk;
    uint32_t n_pick;
    uint32_t n_extra;
    uint32_t flags;    // bit0: has_score, bit1: has_blocks, bit2: has_extra
} asckit_top_k_mask_params_t;

typedef struct asckit_lightning_idx_params {
    uint64_t q;        // [n_embd, n_head, n_tokens, n_stream] f32
    uint64_t k;        // [n_embd, 1, n_kv, n_stream] f32 or f16
    uint64_t w;        // [n_head, n_tokens, 1, n_stream] f32
    uint64_t m;        // [n_kv, n_tokens, 1, nem3] f16
    uint64_t dst;      // [n_kv, n_tokens, 1, n_stream] f32
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t n_tokens;
    uint32_t n_stream;
    uint32_t n_kv;
    uint32_t nem3;
    uint32_t k_is_f16;
    uint32_t reserved;
} asckit_lightning_idx_params_t;

#ifdef __cplusplus
}  // extern "C"

#define ASCKIT_CHECK_ABI(T) \
    static_assert(std::is_trivially_copyable<T>::value, #T " must be trivially copyable"); \
    static_assert(sizeof(T) % 8 == 0, #T " must be 8-byte aligned")

ASCKIT_CHECK_ABI(asckit_unary_params_t);
ASCKIT_CHECK_ABI(asckit_gemm_params_t);
ASCKIT_CHECK_ABI(asckit_gqa_gemv_params_t);
ASCKIT_CHECK_ABI(asckit_quant_gemm_params_t);
ASCKIT_CHECK_ABI(asckit_q4_multi_params_t);
ASCKIT_CHECK_ABI(asckit_q4_id_params_t);
ASCKIT_CHECK_ABI(asckit_ssm_conv_params_t);
ASCKIT_CHECK_ABI(asckit_gdn_params_t);
ASCKIT_CHECK_ABI(asckit_gdn_replay_params_t);
ASCKIT_CHECK_ABI(asckit_ewise_params_t);
typedef struct asckit_act_fused_params {
    uint64_t gate;      // [rows, gate_bcast ? 1 : cols] f32
    uint64_t bias;      // optional [cols] f32 (broadcast across rows)
    uint64_t mul_x;     // optional [mul_bcast ? 1 : rows, cols] f32
    uint64_t res;       // optional [rows, cols] f32
    uint64_t dst;       // [rows, cols] f32
    uint32_t rows;
    uint32_t cols;
    uint32_t op;        // asckit_unary_op_t
    uint32_t flags;     // bit0: gate_bcast, bit1: mul_bcast
} asckit_act_fused_params_t;

typedef struct asckit_batched_dot_params {
    uint64_t x;       // [K, M, batch] float32
    uint64_t w;       // [K, 1, batch] float16 (is_f16=1) or float32 (is_f16=0)
    uint64_t dst;     // [1, M, batch] float32
    uint32_t K;
    uint32_t M;
    uint32_t batch;
    uint32_t is_f16;
} asckit_batched_dot_params_t;

typedef struct asckit_argsort_params {
    uint64_t src;     // [rows, cols] float32
    uint64_t dst;     // [rows, cols] int32
    uint64_t rows;
    uint32_t cols;
    uint32_t descending;
    uint32_t top_k;   // 0 = full sort, >0 = exact top_k prefix
    uint32_t reserved;
} asckit_argsort_params_t;

ASCKIT_CHECK_ABI(asckit_act_params_t);
ASCKIT_CHECK_ABI(asckit_act_fused_params_t);
ASCKIT_CHECK_ABI(asckit_batched_dot_params_t);
ASCKIT_CHECK_ABI(asckit_argsort_params_t);
ASCKIT_CHECK_ABI(asckit_norm_params_t);
ASCKIT_CHECK_ABI(asckit_rope_params_t);
ASCKIT_CHECK_ABI(asckit_rms_rope_params_t);
ASCKIT_CHECK_ABI(asckit_softmax_params_t);
ASCKIT_CHECK_ABI(asckit_flash_attn_params_t);
ASCKIT_CHECK_ABI(asckit_rows_params_t);
ASCKIT_CHECK_ABI(asckit_cont4d_params_t);
ASCKIT_CHECK_ABI(asckit_concat4d_params_t);
ASCKIT_CHECK_ABI(asckit_repeat4d_params_t);
ASCKIT_CHECK_ABI(asckit_pad4d_params_t);
ASCKIT_CHECK_ABI(asckit_kquant_params_t);
ASCKIT_CHECK_ABI(asckit_kquant_id_params_t);
ASCKIT_CHECK_ABI(asckit_kquant_planar_params_t);
ASCKIT_CHECK_ABI(asckit_kquant_planar_id_params_t);
ASCKIT_CHECK_ABI(asckit_dsv4_hc_pre_params_t);
ASCKIT_CHECK_ABI(asckit_dsv4_hc_post_params_t);
ASCKIT_CHECK_ABI(asckit_moe_wsum_params_t);
ASCKIT_CHECK_ABI(asckit_top_k_mask_params_t);
ASCKIT_CHECK_ABI(asckit_lightning_idx_params_t);

#undef ASCKIT_CHECK_ABI
#endif
