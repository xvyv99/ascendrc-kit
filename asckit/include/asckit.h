// asckit.h — Simple BLAS interface for Ascend310B
#pragma once

#include <acl/acl.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ASCKIT_NO_TRANS 0
#define ASCKIT_TRANS    1

// -- Lifecycle ---------------------------------------------------------------

aclError asckit_init(void);
aclError asckit_fini(void);
aclError asckit_sync(void);

// -- Matrix Multiply ---------------------------------------------------------
//
// C = op(A) × op(B)
//
// A: FP16, shape [M×K] (or [K×M] if transA)
// B: FP16, shape [K×N] (or [N×K] if transB)
// C: FP32, shape [M×N]
//
// NOTE: alpha and beta parameters are reserved for future use and currently
// ignored.  All operations behave as alpha=1.0, beta=0.0.
aclError asckit_matmul_f16_f32(int M, int N, int K, const aclFloat16* A,
                               int transA, const aclFloat16* B, int transB,
                               float* C, float alpha, float beta);

// -- Batched Matrix Multiply -------------------------------------------------
//
// C[batch×M×N] = op(A) × op(B)  (per batch element)
//
// NOTE: alpha/beta reserved — currently ignored (see above).
aclError asckit_matmul_batch_f16_f32(int batch, int M, int N, int K,
                                     const aclFloat16* A, int transA,
                                     const aclFloat16* B, int transB, float* C,
                                     float alpha, float beta);

// -- Type Cast ---------------------------------------------------------------

aclError asckit_cast_f32_f16(const float* src, aclFloat16* dst, int n);
aclError asckit_cast_i32_f32(const int32_t* src, float* dst, int n);
aclError asckit_cast_f16_i8(const aclFloat16* src, int8_t* dst, int n);

// -- INT8 Matrix Multiply ----------------------------------------------------

aclError asckit_matmul_i8_i32(int M, int N, int K, const int8_t* A, int transA,
                              const int8_t* B, int transB, int32_t* C,
                              float alpha, float beta);

// INT8 matmul + I32→F32 cast (combined single API).
// NOTE: alpha/beta reserved — currently ignored (see above).
//
// KNOWN LIMITATIONS (pre-existing in CastI32ToF32Custom):
//   1. M*N < 16:        tileLength < 16 → RESOURCE ERROR (310B min vector width)
//   2. M*N % 128 != 0:  remainder handling bug → garbled values
//   3. M*N >= 262144:   large tile count → AICORE_EXCEPTION (507015)
//   These are in the cast kernel; asckit_matmul_i8_i32 is not affected.
aclError asckit_matmul_i8_f32(int M, int N, int K, const int8_t* A, int transA,
                              const int8_t* B, int transB, float* C,
                              float alpha, float beta);

#ifdef __cplusplus
}
#endif
