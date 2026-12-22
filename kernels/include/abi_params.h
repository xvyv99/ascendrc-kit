#pragma once

#include <stdint.h>

#ifdef __cplusplus
#include <type_traits>
extern "C" {
#endif

// Shared host <-> device POD parameter definitions.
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

typedef struct asckit_q8_gemm_params {
    uint64_t A_f32;
    uint64_t B_qs_i8;
    uint64_t B_scales_f16;
    uint64_t C_f32;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t reserved;
} asckit_q8_gemm_params_t;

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
    uint32_t _pad;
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

typedef struct asckit_rows_params {
    uint64_t src;
    uint64_t src_scales; // Q8_0 planar only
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

#ifdef __cplusplus
}  // extern "C"

static_assert(std::is_trivially_copyable<asckit_unary_params_t>::value,
              "asckit_unary_params_t must be trivially copyable");
static_assert(sizeof(asckit_unary_params_t) % 8 == 0,
              "asckit_unary_params_t must be 8-byte aligned");

static_assert(std::is_trivially_copyable<asckit_gemm_params_t>::value,
              "asckit_gemm_params_t must be trivially copyable");
static_assert(sizeof(asckit_gemm_params_t) % 8 == 0,
              "asckit_gemm_params_t must be 8-byte aligned");

static_assert(std::is_trivially_copyable<asckit_q8_gemm_params_t>::value,
              "asckit_q8_gemm_params_t must be trivially copyable");
static_assert(sizeof(asckit_q8_gemm_params_t) % 8 == 0,
              "asckit_q8_gemm_params_t must be 8-byte aligned");

static_assert(sizeof(asckit_ewise_params_t) % 8 == 0 && std::is_trivially_copyable<asckit_ewise_params_t>::value, "");
static_assert(sizeof(asckit_act_params_t) % 8 == 0 && std::is_trivially_copyable<asckit_act_params_t>::value, "");
static_assert(sizeof(asckit_norm_params_t) % 8 == 0 && std::is_trivially_copyable<asckit_norm_params_t>::value, "");
static_assert(sizeof(asckit_rope_params_t) % 8 == 0 && std::is_trivially_copyable<asckit_rope_params_t>::value, "");
static_assert(sizeof(asckit_softmax_params_t) % 8 == 0 && std::is_trivially_copyable<asckit_softmax_params_t>::value, "");
static_assert(sizeof(asckit_rows_params_t) % 8 == 0 && std::is_trivially_copyable<asckit_rows_params_t>::value, "");
static_assert(sizeof(asckit_cont4d_params_t) % 8 == 0 && std::is_trivially_copyable<asckit_cont4d_params_t>::value, "");
#endif
