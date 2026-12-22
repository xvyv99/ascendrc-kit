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
    uint32_t reserved;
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
ASCKIT_CHECK_ABI(asckit_ewise_params_t);
ASCKIT_CHECK_ABI(asckit_act_params_t);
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

#undef ASCKIT_CHECK_ABI
#endif
