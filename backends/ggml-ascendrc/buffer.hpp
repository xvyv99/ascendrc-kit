#pragma once

#include "ggml-backend-impl.h"
#include <acl/acl_base.h>
#include <cstddef>
#include <cstdint>

namespace ggml_ascendrc {

static constexpr size_t kAlign = 128;

// Metadata stored in tensor->extra for tensors packed into planar SOA or NZ128 format.
struct AscTensorExtra {
    bool         packed_q8       = false;
    bool         packed_q8_nz128 = false;
    bool         packed_q8_s256  = false;
    bool         packed_q8_k8192 = false;
    bool         packed_q4_nz128 = false;
    bool         packed_iq3_i4nz = false;
    bool         packed_iq3_compact = false;
    bool         packed_iq4_xs   = false;
    bool         packed_nz128    = false;
    bool         packed_kq_planar = false;
    bool         packed_q5k_i8nz = false;
    bool         packed_q5k_compact = false;
    bool         packed_q6k_i8nz = false;
    bool         packed_dense_q4 = false;
    int64_t      q4_main_rows    = 0;
    int8_t *     q8_tail_qs      = nullptr;
    aclFloat16 * q8_tail_scales  = nullptr;
    int64_t      rows            = 0;
    int64_t      cols            = 0;
    int64_t      n_exp           = 1;
    size_t       qs_exp_bytes    = 0;
    size_t       sc_exp_elems    = 0;
    int8_t *     qs              = nullptr;
    aclFloat16 * scales          = nullptr;
    aclFloat16 * mins            = nullptr;
    // Planar K-quant (Q4_K / Q5_K / Q6_K) per-expert slices
    uint8_t *    kq_qs           = nullptr;
    uint8_t *    kq_qh           = nullptr;
    int8_t *     kq_sc           = nullptr;
    int8_t *     kq_mn           = nullptr;
    aclFloat16 * kq_d            = nullptr;
    aclFloat16 * kq_ndm          = nullptr;
    size_t       kq_qs_stride    = 0;
    size_t       kq_qh_stride    = 0;
    size_t       kq_sc_stride    = 0;
    size_t       kq_mn_stride    = 0;
    size_t       kq_d_stride     = 0;
    size_t       kq_ndm_stride   = 0;
};

static inline size_t align_up(size_t x, size_t a) {
    return (x + a - 1) & ~(a - 1);
}

bool is_packable_q8_0(const ggml_tensor * tensor);
bool is_packable_q8_0_nz128(const ggml_tensor * tensor);
bool is_packable_q8_0_s256(const ggml_tensor * tensor);
bool is_packable_q8_0_k8192_tail(const ggml_tensor * tensor);
bool is_packable_q5k_i8nz(const ggml_tensor * tensor);
bool is_packable_q5k_compact(const ggml_tensor * tensor);
bool get_q5k_compact_ptrs(const ggml_tensor * tensor,
                          const uint8_t ** out_qs,
                          const aclFloat16 ** out_scales,
                          const aclFloat16 ** out_mins,
                          int64_t * out_rows,
                          int64_t * out_cols);
bool is_packable_q6k_i8nz(const ggml_tensor * tensor);
bool is_packable_dense_q4(const ggml_tensor * tensor);
bool get_dense_q4_ptrs(const ggml_tensor * tensor,
                       const uint8_t ** out_qs,
                       const aclFloat16 ** out_scales,
                       int64_t * out_main_rows,
                       const int8_t ** out_tail_qs,
                       const aclFloat16 ** out_tail_scales,
                       int64_t * out_rows,
                       int64_t * out_cols);
bool is_packable_q4_0_nz128(const ggml_tensor * tensor);
bool is_packable_iq3_i4nz(const ggml_tensor * tensor);
bool is_packable_iq3_compact(const ggml_tensor * tensor);
bool is_packable_iq4_xs(const ggml_tensor * tensor);
bool get_iq3_i4nz_exps_ptrs(const ggml_tensor * tensor,
                            const uint8_t ** out_qs,
                            size_t * out_qs_stride_bytes,
                            const aclFloat16 ** out_scales,
                            size_t * out_sc_stride_elems,
                            int64_t * out_rows,
                            int64_t * out_cols,
                            int64_t * out_n_exp);
bool get_iq_compact_exps_ptrs(const ggml_tensor * tensor,
                              bool * out_is_iq3,
                              const uint8_t ** out_qs,
                              size_t * out_qs_stride_bytes,
                              const aclFloat16 ** out_scales,
                              size_t * out_sc_stride_elems,
                              int64_t * out_rows,
                              int64_t * out_cols,
                              int64_t * out_n_exp);
bool is_packable_f16_nz128(const ggml_tensor * tensor);
bool is_packed_f16_nz128(const ggml_tensor * tensor);
bool is_packable_kquant_planar(const ggml_tensor * tensor);
bool get_kquant_planar_ptrs(const ggml_tensor * tensor, const AscTensorExtra ** out_extra);
bool get_q8_0_nz128_ptrs(const ggml_tensor * tensor,
                         const int8_t ** out_qs,
                         const aclFloat16 ** out_scales,
                         int64_t * out_rows,
                         int64_t * out_cols);
bool get_q8_0_s256_ptrs(const ggml_tensor * tensor,
                        const int8_t ** out_qs,
                        const aclFloat16 ** out_scales,
                        int64_t * out_rows,
                        int64_t * out_cols);
bool get_q8_0_k8192_tail_ptrs(const ggml_tensor * tensor,
                              const int8_t ** out_qs,
                              const aclFloat16 ** out_scales,
                              int64_t * out_rows,
                              int64_t * out_cols);
bool get_q5k_i8nz_ptrs(const ggml_tensor * tensor,
                       const int8_t ** out_qs,
                       const aclFloat16 ** out_scales,
                       const aclFloat16 ** out_mins,
                       int64_t * out_rows,
                       int64_t * out_cols);
bool get_q6k_i8nz_ptrs(const ggml_tensor * tensor,
                       const int8_t ** out_qs,
                       const aclFloat16 ** out_scales,
                       int64_t * out_rows,
                       int64_t * out_cols);
bool get_q4_0_nz128_ptrs(const ggml_tensor * tensor,
                         const uint8_t ** out_qs,
                         const aclFloat16 ** out_scales,
                         int64_t * out_rows,
                         int64_t * out_cols);
bool get_q4_0_nz128_exps_ptrs(const ggml_tensor * tensor,
                              const uint8_t ** out_qs,
                              size_t * out_qs_stride_bytes,
                              const aclFloat16 ** out_scales,
                              size_t * out_sc_stride_elems,
                              int64_t * out_rows,
                              int64_t * out_cols,
                              int64_t * out_n_exp);
bool get_q8_0_planar_ptrs(const ggml_tensor * tensor,
                          const int8_t ** out_qs,
                          const aclFloat16 ** out_scales,
                          int64_t * out_rows,
                          int64_t * out_cols);

ggml_backend_buffer_type_t get_buffer_type(ggml_backend_dev_t dev);
ggml_backend_buffer_t create_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size);
bool is_ascendrc_buft(ggml_backend_buffer_type_t buft);

}  // namespace ggml_ascendrc
