#pragma once

#include "asckit/context.h"
#include "asckit/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Layer 1: General Core Tensor Operators (framework- and model-agnostic)
 * ========================================================================== */

/* -- Cast, Copy & Contiguous ----------------------------------------------- */

/* Supported (src_dtype -> dst_dtype) pairs on Ascend 310B1 (dav-m300):
 *   ACL_FLOAT   <-> ACL_FLOAT16
 *   ACL_FLOAT   <-> ACL_BF16
 *   ACL_FLOAT   <-> ACL_INT32
 *   ACL_FLOAT16 <-> ACL_INT8
 */
ASCKIT_API asckit_status_t asckit_core_cast(asckit_ctx_t ctx,
                                            const void*  src, aclDataType src_dtype,
                                            void*        dst, aclDataType dst_dtype,
                                            int64_t      n);

ASCKIT_API asckit_status_t asckit_core_copy(asckit_ctx_t ctx,
                                            const void*  src,
                                            void*        dst,
                                            size_t       nbytes);

ASCKIT_API asckit_status_t asckit_core_cast_tensor(asckit_ctx_t           ctx,
                                                   const asckit_tensor_t* src,
                                                   asckit_tensor_t*       dst);

ASCKIT_API asckit_status_t asckit_core_cont_4d(asckit_ctx_t           ctx,
                                               const asckit_tensor_t* src,
                                               void*                  dst,
                                               aclDataType            dst_dtype);

/* -- Hardware-friendly FP16 Layouts (dav-m300 FRACTAL_NZ / NZ128-slab1024) - */

ASCKIT_API size_t asckit_core_f16_nz_bytes(int64_t rows, int64_t cols);

ASCKIT_API asckit_status_t asckit_core_pack_f16_nz(int64_t           rows,
                                                   int64_t           cols,
                                                   const aclFloat16* src_nd,
                                                   aclFloat16*       dst_nz);

ASCKIT_API asckit_status_t asckit_core_pack_f16_nz128(int64_t           N,
                                                      int64_t           K,
                                                      const aclFloat16* src_nd,
                                                      aclFloat16*       dst_nz);

ASCKIT_API asckit_status_t asckit_core_unpack_f16_nz128(int64_t           N,
                                                        int64_t           K,
                                                        const aclFloat16* src_nz,
                                                        aclFloat16*       dst_nd);

/* -- Dense Matrix Multiplication ------------------------------------------- */

ASCKIT_API asckit_status_t asckit_core_gemm_f16(asckit_ctx_t      ctx,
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

ASCKIT_API asckit_status_t asckit_core_gemm_f16_batch(asckit_ctx_t      ctx,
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

ASCKIT_API asckit_status_t asckit_core_gemm_f16_mixed(asckit_ctx_t      ctx,
                                                      int64_t           M,
                                                      int64_t           N,
                                                      int64_t           K,
                                                      const float*      A_f32,
                                                      const aclFloat16* B_f16,
                                                      int32_t           transB,
                                                      float*            C_f32,
                                                      float             alpha,
                                                      float             beta);

ASCKIT_API asckit_status_t asckit_core_gemm_bf16(asckit_ctx_t    ctx,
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

ASCKIT_API asckit_status_t asckit_core_gemm_i8(asckit_ctx_t  ctx,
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

ASCKIT_API asckit_status_t asckit_core_gemv_f16(asckit_ctx_t      ctx,
                                                int64_t           M,
                                                int64_t           N,
                                                int64_t           K,
                                                const float*      A_f32,
                                                const aclFloat16* B_nk_f16,
                                                float*            C_f32);

/* NZ128-slab1024 fast paths: require N % 128 == 0, K % 1024 == 0, K <= 8192. */
ASCKIT_API asckit_status_t asckit_core_gemv_f16_nz128(asckit_ctx_t      ctx,
                                                      int64_t           M,
                                                      int64_t           N,
                                                      int64_t           K,
                                                      const float*      A_f32,
                                                      const aclFloat16* B_nz128,
                                                      float*            C_f32);

ASCKIT_API asckit_status_t asckit_core_gemm_f16_nz128(asckit_ctx_t      ctx,
                                                      int64_t           M,
                                                      int64_t           N,
                                                      int64_t           K,
                                                      const aclFloat16* A_f16,
                                                      const aclFloat16* B_nz128,
                                                      float*            C_f32);

/* -- Elementwise & Activations --------------------------------------------- */

typedef enum asckit_ewise_op {
    ASCKIT_EWISE_ADD = 0,
    ASCKIT_EWISE_SUB = 1,
    ASCKIT_EWISE_MUL = 2,
    ASCKIT_EWISE_DIV = 3,
} asckit_ewise_op_t;

typedef enum asckit_unary_op {
    ASCKIT_UNARY_SQR     = 0,
    ASCKIT_UNARY_SQRT    = 1,
    ASCKIT_UNARY_SILU    = 2,
    ASCKIT_UNARY_GELU    = 3,
    ASCKIT_UNARY_RELU    = 4,
    ASCKIT_UNARY_SIGMOID = 5,
    ASCKIT_UNARY_TANH    = 6,
    ASCKIT_UNARY_EXP      = 7,
    ASCKIT_UNARY_LOG      = 8,
    ASCKIT_UNARY_NEG      = 9,
    ASCKIT_UNARY_ABS      = 10,
    ASCKIT_UNARY_SOFTPLUS = 11,
    ASCKIT_UNARY_SGN      = 12,
} asckit_unary_op_t;

typedef enum asckit_glu_op {
    ASCKIT_GLU_SWIGLU = 0,
    ASCKIT_GLU_GEGLU  = 1,
    ASCKIT_GLU_REGLU  = 2,
} asckit_glu_op_t;

ASCKIT_API asckit_status_t asckit_core_ewise(asckit_ctx_t      ctx,
                                             asckit_ewise_op_t op,
                                             aclDataType       dtype,
                                             const void*       a,
                                             const void*       b,
                                             void*             dst,
                                             int64_t           rows,
                                             int64_t           cols,
                                             int64_t           b_rows,
                                             int64_t           b_cols);

ASCKIT_API asckit_status_t asckit_core_scale_f32(asckit_ctx_t ctx,
                                                 const float* src,
                                                 float*       dst,
                                                 int64_t      n,
                                                 float        scale,
                                                 float        bias);

ASCKIT_API asckit_status_t asckit_core_clamp_f32(asckit_ctx_t ctx,
                                                 const float* src,
                                                 float*       dst,
                                                 int64_t      n,
                                                 float        lo,
                                                 float        hi);

ASCKIT_API asckit_status_t asckit_core_fill(asckit_ctx_t ctx,
                                            aclDataType  dtype,
                                            void*        dst,
                                            int64_t      n,
                                            float        value);

ASCKIT_API asckit_status_t asckit_core_unary(asckit_ctx_t      ctx,
                                             asckit_unary_op_t op,
                                             aclDataType       dtype,
                                             const void*       src,
                                             void*             dst,
                                             int64_t           n);

ASCKIT_API asckit_status_t asckit_core_scale_unary_f32(asckit_ctx_t      ctx,
                                                       asckit_unary_op_t op,
                                                       const float*      src,
                                                       float*            dst,
                                                       int64_t           n,
                                                       float             pre_scale);

ASCKIT_API asckit_status_t asckit_core_unary_mul_add_f32(asckit_ctx_t      ctx,
                                                         asckit_unary_op_t op,
                                                         int64_t           rows,
                                                         int64_t           cols,
                                                         const float*      gate,
                                                         int               gate_bcast,
                                                         const float*      bias,
                                                         const float*      mul_x,
                                                         int               mul_bcast,
                                                         const float*      res,
                                                         float*            dst);

ASCKIT_API asckit_status_t asckit_core_glu(asckit_ctx_t    ctx,
                                           asckit_glu_op_t op,
                                           aclDataType     dtype,
                                           const void*     gate,
                                           const void*     up,
                                           void*           dst,
                                           int64_t         n);

/* -- Compact Vector-Chain Mega-Kernel (eliminates per-op launch tax) ------- */
#define ASCKIT_VEC_CHAIN_MAX_OPS 32

typedef enum asckit_vec_op {
    ASCKIT_VEC_ADD      = 0,
    ASCKIT_VEC_SUB      = 1,
    ASCKIT_VEC_MUL      = 2,
    ASCKIT_VEC_DIV      = 3,
    ASCKIT_VEC_SCALE    = 4,
    ASCKIT_VEC_CLAMP    = 5,
    ASCKIT_VEC_FILL     = 6,
    ASCKIT_VEC_COPY     = 7,
    ASCKIT_VEC_UNARY    = 8,
    ASCKIT_VEC_RMS_NORM = 9,
    ASCKIT_VEC_GLU      = 10,
} asckit_vec_op_t;

typedef struct asckit_vec_chain_desc {
    uint64_t src0;
    uint64_t src1;
    uint64_t dst;
    uint32_t op;
    uint32_t subop;
    uint32_t rows;
    uint32_t cols;
    float    alpha;
    float    beta;
    uint32_t flags;
    uint32_t reserved;
} asckit_vec_chain_desc_t;

ASCKIT_API asckit_status_t asckit_core_vec_chain_f32(asckit_ctx_t                   ctx,
                                                     const asckit_vec_chain_desc_t* descs,
                                                     int32_t                        count);

/* -- Normalization & Softmax ----------------------------------------------- */

ASCKIT_API asckit_status_t asckit_core_rms_norm_f32(asckit_ctx_t ctx,
                                                    int64_t      rows,
                                                    int64_t      cols,
                                                    const float* x,
                                                    const float* w,
                                                    float*       dst,
                                                    float        eps);

ASCKIT_API asckit_status_t asckit_core_rms_norm_wrows_f32(asckit_ctx_t ctx,
                                                          int64_t      rows,
                                                          int64_t      cols,
                                                          int64_t      w_rows,
                                                          const float* x,
                                                          const float* w,
                                                          float*       dst,
                                                          float        eps);

ASCKIT_API asckit_status_t asckit_core_l2_norm_f32(asckit_ctx_t ctx,
                                                   int64_t      rows,
                                                   int64_t      cols,
                                                   const float* x,
                                                   float*       dst,
                                                   float        eps);

ASCKIT_API asckit_status_t asckit_core_sum_rows_f32(asckit_ctx_t ctx,
                                                    int64_t      rows,
                                                    int64_t      cols,
                                                    const float* x,
                                                    float*       dst);

ASCKIT_API asckit_status_t asckit_core_layer_norm_f32(asckit_ctx_t ctx,
                                                      int64_t      rows,
                                                      int64_t      cols,
                                                      const float* x,
                                                      const float* w,
                                                      const float* b,
                                                      float*       dst,
                                                      float        eps);

ASCKIT_API asckit_status_t asckit_core_softmax_f32(asckit_ctx_t ctx,
                                                   int64_t      rows,
                                                   int64_t      cols,
                                                   const float* x,
                                                   const void*  mask,
                                                   aclDataType  mask_dtype,
                                                   int64_t      mask_rows,
                                                   float*       dst,
                                                   float        scale);

/* -- Row Gather / Scatter -------------------------------------------------- */

ASCKIT_API asckit_status_t asckit_core_get_rows(asckit_ctx_t ctx,
                                                aclDataType  dtype,
                                                const void*  src,
                                                int64_t      src_rows,
                                                int64_t      cols,
                                                const void*  idx,
                                                aclDataType  idx_dtype,
                                                int64_t      n_idx,
                                                void*        dst);

ASCKIT_API asckit_status_t asckit_core_get_rows_strided(asckit_ctx_t ctx,
                                                        aclDataType  dtype,
                                                        const void*  src,
                                                        int64_t      src_rows,
                                                        int64_t      cols,
                                                        int64_t      src_row_stride_elems,
                                                        const void*  idx,
                                                        aclDataType  idx_dtype,
                                                        int64_t      n_idx,
                                                        void*        dst);

ASCKIT_API asckit_status_t asckit_core_get_rows_f16_nz128(asckit_ctx_t      ctx,
                                                          const aclFloat16* src_nz,
                                                          int64_t           src_rows,
                                                          int64_t           cols,
                                                          const void*       idx,
                                                          aclDataType       idx_dtype,
                                                          int64_t           n_idx,
                                                          float*            dst_f32);

ASCKIT_API asckit_status_t asckit_core_set_rows(asckit_ctx_t ctx,
                                                aclDataType  dtype,
                                                const void*  src,
                                                const void*  idx,
                                                aclDataType  idx_dtype,
                                                int64_t      n_idx,
                                                void*        dst,
                                                int64_t      dst_rows,
                                                int64_t      cols);

ASCKIT_API asckit_status_t asckit_core_set_rows_strided(asckit_ctx_t ctx,
                                                        aclDataType  dtype,
                                                        const void*  src,
                                                        const void*  idx,
                                                        aclDataType  idx_dtype,
                                                        int64_t      n_idx,
                                                        void*        dst,
                                                        int64_t      dst_rows,
                                                        int64_t      cols,
                                                        int64_t      dst_row_stride_elems);

ASCKIT_API asckit_status_t asckit_core_concat_4d(asckit_ctx_t  ctx,
                                                 aclDataType   dtype,
                                                 const void*   a, const int64_t a_ne[4],
                                                 const void*   b, const int64_t b_ne[4],
                                                 void*         dst,
                                                 int32_t       dim);

ASCKIT_API asckit_status_t asckit_core_repeat_4d(asckit_ctx_t  ctx,
                                                 aclDataType   dtype,
                                                 const void*   src, const int64_t s_ne[4],
                                                 void*         dst, const int64_t d_ne[4]);

ASCKIT_API asckit_status_t asckit_core_pad_4d(asckit_ctx_t  ctx,
                                              aclDataType   dtype,
                                              const void*   src, const int64_t s_ne[4],
                                              void*         dst, const int64_t d_ne[4],
                                              const int32_t lp[4]);

#ifdef __cplusplus
}  /* extern "C" */
#endif
