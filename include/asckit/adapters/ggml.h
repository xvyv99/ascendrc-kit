#pragma once

#include "asckit/context.h"
#include "asckit/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Layer 3: ggml / llama.cpp Adapter Layer (optional, gated by CMake)
 *
 * Isolates all ggml-specific AoS block formats (block_q8_0 34B, block_q4_0 18B).
 * Core, Quant, and LLM layers have zero dependency on this header.
 * ========================================================================== */

/* Convert ggml block_q8_0 (34B interleaved) <-> planar SOA (int8 qs, fp16 scales). */
ASCKIT_API asckit_status_t asckit_ggml_pack_q8_planar(int64_t     N,
                                                      int64_t     K,
                                                      const void* src_ggml_q8_0,
                                                      int8_t*     dst_qs,
                                                      aclFloat16* dst_scales);

/* Convert ggml block_q8_0 <-> INT8 Cube C0=32 i8nz-slab1024 SOA layout. */
ASCKIT_API asckit_status_t asckit_ggml_pack_q8_i8nz(int64_t     N,
                                                    int64_t     K,
                                                    const void* src_ggml_q8_0,
                                                    int8_t*     dst_qs_i8nz,
                                                    aclFloat16* dst_scales_nz);

ASCKIT_API asckit_status_t asckit_ggml_unpack_q8_i8nz(int64_t           N,
                                                      int64_t           K,
                                                      const int8_t*     src_qs_i8nz,
                                                      const aclFloat16* src_scales_nz,
                                                      void*             dst_ggml_q8_0);

/* Convert ggml block_q4_0 (18B interleaved) <-> nibble-paired i4nz-slab1024 SOA layout. */
ASCKIT_API asckit_status_t asckit_ggml_pack_q4_i4nz(int64_t     N,
                                                    int64_t     K,
                                                    const void* src_ggml_q4_0,
                                                    uint8_t*    dst_qs_i4nz,
                                                    aclFloat16* dst_scales_nz);

ASCKIT_API asckit_status_t asckit_ggml_unpack_q4_i4nz(int64_t           N,
                                                      int64_t           K,
                                                      const uint8_t*    src_qs_i4nz,
                                                      const aclFloat16* src_scales_nz,
                                                      void*             dst_ggml_q4_0);

/* Gather & dequantize planar Q8_0 rows -> FP32 dst[n_idx, cols]. */
ASCKIT_API asckit_status_t asckit_ggml_get_rows_q8_planar(asckit_ctx_t      ctx,
                                                          const int8_t*     src_qs,
                                                          const aclFloat16* src_scales,
                                                          int64_t           src_rows,
                                                          int64_t           cols,
                                                          const void*       idx,
                                                          aclDataType       idx_dtype,
                                                          int64_t           n_idx,
                                                          float*            dst_f32);

#ifdef __cplusplus
}  /* extern "C" */
#endif
