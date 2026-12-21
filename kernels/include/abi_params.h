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
#endif
