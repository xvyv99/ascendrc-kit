#include "buffer.hpp"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <acl/acl_rt.h>
#include <asckit/asckit.h>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace ggml_ascendrc {

namespace {

struct AscBufferCtx {
    void *                       base  = nullptr;
    size_t                       size  = 0;
    bool                         owned = true;
    std::vector<std::unique_ptr<AscTensorExtra>> extras;
};

static inline size_t q8_0_qs_bytes(int64_t rows, int64_t cols) {
    return align_up(static_cast<size_t>(rows) * static_cast<size_t>(cols), kAlign);
}

static inline size_t q8_0_scales_bytes(int64_t rows, int64_t cols) {
    return align_up(static_cast<size_t>(rows) * static_cast<size_t>(cols / 32) * sizeof(aclFloat16), kAlign);
}

static inline size_t q4_0_qs_bytes(int64_t rows, int64_t cols) {
    return align_up((static_cast<size_t>(rows) * static_cast<size_t>(cols)) / 2u, kAlign);
}

static inline size_t q4_0_scales_bytes(int64_t rows, int64_t cols) {
    return align_up(static_cast<size_t>(rows) * static_cast<size_t>(cols / 32) * sizeof(aclFloat16), kAlign);
}

static bool kq_kind_from_ggml(ggml_type t, asckit_kquant_kind_t * out) {
    switch (t) {
        case GGML_TYPE_Q4_K: *out = ASCKIT_KQUANT_Q4_K; return true;
        case GGML_TYPE_Q5_K: *out = ASCKIT_KQUANT_Q5_K; return true;
        case GGML_TYPE_Q6_K: *out = ASCKIT_KQUANT_Q6_K; return true;
        default: return false;
    }
}

static void kq_slice_strides(ggml_type t, int64_t rows, int64_t cols,
                             size_t * qs_s, size_t * qh_s, size_t * sc_s,
                             size_t * mn_s, size_t * d_s,  size_t * ndm_s) {
    const size_t nb = static_cast<size_t>(rows) * static_cast<size_t>(cols / 256);
    *qs_s  = align_up(nb * 128u, kAlign);
    *qh_s  = (t == GGML_TYPE_Q5_K) ? align_up(nb * 32u, kAlign)
           : (t == GGML_TYPE_Q6_K) ? align_up(nb * 64u, kAlign) : 0u;
    *sc_s  = (t == GGML_TYPE_Q6_K) ? align_up(nb * 16u, kAlign) : align_up(nb * 8u, kAlign);
    *mn_s  = (t == GGML_TYPE_Q6_K) ? 0u : align_up(nb * 8u, kAlign);
    *d_s   = align_up(nb * sizeof(aclFloat16), kAlign);
    *ndm_s = (t == GGML_TYPE_Q6_K) ? 0u : align_up(nb * sizeof(aclFloat16), kAlign);
}

static size_t kq_total_bytes(ggml_type t, int64_t rows, int64_t cols, int64_t n_exp) {
    size_t qs_s, qh_s, sc_s, mn_s, d_s, ndm_s;
    kq_slice_strides(t, rows, cols, &qs_s, &qh_s, &sc_s, &mn_s, &d_s, &ndm_s);
    return static_cast<size_t>(n_exp) * (qs_s + qh_s + sc_s + mn_s + d_s + ndm_s);
}

static void unpack_q8_0_planar_to_ggml(int64_t rows, int64_t cols,
                                       const int8_t * qs, const aclFloat16 * scales,
                                       void * dst_ggml) {
    const int64_t nblk_k = cols / 32;
    uint8_t * out = static_cast<uint8_t *>(dst_ggml);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nblk_k; ++b) {
            const aclFloat16 d = scales[r * nblk_k + b];
            std::memcpy(out, &d, sizeof(aclFloat16));
            std::memcpy(out + 2, qs + r * cols + b * 32, 32);
            out += 34;
        }
    }
}

static bool pack_dense_to_q4_i4nz(ggml_type type,
                                  int64_t rows, int64_t cols,
                                  const void * src_data,
                                  int64_t n_main,
                                  uint8_t * dst_qs, aclFloat16 * dst_sc,
                                  int8_t * dst_tail_qs, aclFloat16 * dst_tail_sc) {
    const auto * traits = ggml_get_type_traits(type);
    if (traits == nullptr || traits->to_float == nullptr) {
        return false;
    }
    const size_t src_row_bytes = ggml_row_size(type, cols);
    const size_t n_tiles       = static_cast<size_t>(n_main / 128);
    const size_t k_slabs       = static_cast<size_t>(cols / 1024);
    const size_t tile_qs_b     = k_slabs * 2u * (8u * 128u * 32u);
    const size_t tile_sc_e     = k_slabs * 2u * (2u * 8u * 128u);
    const int n_threads        = static_cast<int>(std::min<size_t>(3u, std::max<size_t>(1u, n_tiles)));
    bool ok = true;

    auto worker = [&](int tid) {
        std::vector<float>      f32_buf(static_cast<size_t>(cols));
        std::vector<block_q4_0> q4_tile(128u * static_cast<size_t>(cols / 32));
        for (size_t nt = static_cast<size_t>(tid); nt < n_tiles; nt += static_cast<size_t>(n_threads)) {
            for (int64_t r = 0; r < 128; ++r) {
                const uint8_t * row_src = static_cast<const uint8_t *>(src_data) +
                                          (nt * 128u + static_cast<size_t>(r)) * src_row_bytes;
                traits->to_float(row_src, f32_buf.data(), cols);
                quantize_row_q4_0_ref(f32_buf.data(),
                                      q4_tile.data() + static_cast<size_t>(r) * static_cast<size_t>(cols / 32),
                                      cols);
            }
            asckit_status_t st = asckit_ggml_pack_q4_i4nz(
                128, cols, q4_tile.data(),
                dst_qs + nt * tile_qs_b,
                dst_sc + nt * tile_sc_e);
            if (st != ASCKIT_OK) {
                ok = false;
                return;
            }
        }
    };

    if (n_threads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            threads.emplace_back(worker, t);
        }
        for (auto & th : threads) {
            th.join();
        }
    }
    if (!ok) return false;

    const int64_t n_tail = rows - n_main;
    if (n_tail > 0) {
        if (type != GGML_TYPE_Q8_0 || dst_tail_qs == nullptr || dst_tail_sc == nullptr) {
            return false;
        }
        const uint8_t * tail_src = static_cast<const uint8_t *>(src_data) +
                                   static_cast<size_t>(n_main) * src_row_bytes;
        if (asckit_ggml_pack_q8_planar(n_tail, cols, tail_src, dst_tail_qs, dst_tail_sc) != ASCKIT_OK) {
            return false;
        }
    }
    return true;
}

static void asc_buf_free(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<AscBufferCtx *>(buffer->context);
    if (ctx != nullptr) {
        if (ctx->owned && ctx->base != nullptr) {
            asckit_free(ctx->base);
        }
        delete ctx;
    }
}

static void * asc_buf_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<AscBufferCtx *>(buffer->context)->base;
}

static enum ggml_status asc_buf_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto * bctx = static_cast<AscBufferCtx *>(buffer->context);
    if (tensor->view_src != nullptr || !bctx->owned) {
        // Read-only host-mapped (mmap) buffers stay in raw GGUF layout (zero-copy SVM on dav-m300).
        return GGML_STATUS_SUCCESS;
    }
    if (is_packable_dense_q4(tensor)) {
        auto extra = std::make_unique<AscTensorExtra>();
        extra->packed_dense_q4 = false;
        extra->rows         = tensor->ne[1];
        extra->cols         = tensor->ne[0];
        extra->n_exp        = 1;
        extra->q4_main_rows = (extra->rows / 128) * 128;
        const int64_t n_tail = extra->rows - extra->q4_main_rows;
        uint8_t * ptr = static_cast<uint8_t *>(tensor->data);
        extra->qs     = reinterpret_cast<int8_t *>(ptr);      ptr += q4_0_qs_bytes(extra->q4_main_rows, extra->cols);
        extra->scales = reinterpret_cast<aclFloat16 *>(ptr);  ptr += q4_0_scales_bytes(extra->q4_main_rows, extra->cols);
        if (n_tail > 0) {
            extra->q8_tail_qs     = reinterpret_cast<int8_t *>(ptr); ptr += q8_0_qs_bytes(n_tail, extra->cols);
            extra->q8_tail_scales = reinterpret_cast<aclFloat16 *>(ptr);
        }
        tensor->extra = extra.get();
        bctx->extras.push_back(std::move(extra));
    } else if (is_packable_q8_0(tensor)) {
        auto extra  = std::make_unique<AscTensorExtra>();
        extra->packed_q8 = false;  // flips to true once full tensor is uploaded via set_tensor
        extra->rows      = ggml_nrows(tensor);
        extra->cols      = tensor->ne[0];
        extra->qs        = static_cast<int8_t *>(tensor->data);
        extra->scales    = reinterpret_cast<aclFloat16 *>(
            static_cast<uint8_t *>(tensor->data) + q8_0_qs_bytes(extra->rows, extra->cols));
        tensor->extra    = extra.get();
        bctx->extras.push_back(std::move(extra));
    } else if (is_packable_iq3_compact(tensor) || is_packable_iq4_xs(tensor)) {
        auto extra  = std::make_unique<AscTensorExtra>();
        extra->packed_iq3_compact = false;
        extra->packed_iq4_xs      = false;
        extra->rows               = tensor->ne[1];
        extra->cols               = tensor->ne[0];
        extra->n_exp              = tensor->ne[2];
        const size_t n_halves     = static_cast<size_t>((extra->rows / 128) * (extra->cols / 512));
        const size_t half_qs_b    = (tensor->type == GGML_TYPE_IQ3_XXS) ? 24576u : 32768u;
        extra->qs_exp_bytes       = n_halves * half_qs_b;
        extra->sc_exp_elems       = n_halves * 2048u;
        extra->qs                 = static_cast<int8_t *>(tensor->data);
        extra->scales             = reinterpret_cast<aclFloat16 *>(
            static_cast<uint8_t *>(tensor->data) + static_cast<size_t>(extra->n_exp) * extra->qs_exp_bytes);
        tensor->extra             = extra.get();
        bctx->extras.push_back(std::move(extra));
    } else if (is_packable_iq3_i4nz(tensor)) {
        auto extra  = std::make_unique<AscTensorExtra>();
        extra->packed_iq3_i4nz = false;
        extra->rows            = tensor->ne[1];
        extra->cols            = tensor->ne[0];
        extra->n_exp           = tensor->ne[2];
        extra->qs_exp_bytes    = q4_0_qs_bytes(extra->rows, extra->cols);
        extra->sc_exp_elems    = q4_0_scales_bytes(extra->rows, extra->cols) / sizeof(aclFloat16);
        extra->qs              = static_cast<int8_t *>(tensor->data);
        extra->scales          = reinterpret_cast<aclFloat16 *>(
            static_cast<uint8_t *>(tensor->data) + static_cast<size_t>(extra->n_exp) * extra->qs_exp_bytes);
        tensor->extra          = extra.get();
        bctx->extras.push_back(std::move(extra));
    } else if (is_packable_q4_0_nz128(tensor)) {
        auto extra  = std::make_unique<AscTensorExtra>();
        extra->packed_q4_nz128 = false;
        extra->rows            = tensor->ne[1];
        extra->cols            = tensor->ne[0];
        extra->n_exp           = tensor->ne[2];
        extra->qs_exp_bytes    = q4_0_qs_bytes(extra->rows, extra->cols);
        extra->sc_exp_elems    = q4_0_scales_bytes(extra->rows, extra->cols) / sizeof(aclFloat16);
        extra->qs              = static_cast<int8_t *>(tensor->data);
        extra->scales          = reinterpret_cast<aclFloat16 *>(
            static_cast<uint8_t *>(tensor->data) + static_cast<size_t>(extra->n_exp) * extra->qs_exp_bytes);
        tensor->extra          = extra.get();
        bctx->extras.push_back(std::move(extra));
    } else if (is_packable_q5k_compact(tensor)) {
        auto extra  = std::make_unique<AscTensorExtra>();
        extra->packed_q5k_compact = false;
        extra->rows   = tensor->ne[1];
        extra->cols   = tensor->ne[0];
        const size_t nh = static_cast<size_t>((extra->rows / 128) * (extra->cols / 512));
        uint8_t * ptr = static_cast<uint8_t *>(tensor->data);
        extra->qs     = reinterpret_cast<int8_t *>(ptr);      ptr += nh * 40960u;
        extra->scales = reinterpret_cast<aclFloat16 *>(ptr);  ptr += nh * 4096u;
        extra->mins   = reinterpret_cast<aclFloat16 *>(ptr);
        tensor->extra = extra.get();
        bctx->extras.push_back(std::move(extra));
    } else if (is_packable_q5k_i8nz(tensor)) {
        auto extra  = std::make_unique<AscTensorExtra>();
        extra->packed_q5k_i8nz = false;
        extra->rows   = tensor->ne[1];
        extra->cols   = tensor->ne[0];
        const size_t qs_b = q8_0_qs_bytes(extra->rows, extra->cols);
        const size_t sc_b = q8_0_scales_bytes(extra->rows, extra->cols);
        uint8_t * ptr = static_cast<uint8_t *>(tensor->data);
        extra->qs     = reinterpret_cast<int8_t *>(ptr);      ptr += qs_b;
        extra->scales = reinterpret_cast<aclFloat16 *>(ptr);  ptr += sc_b;
        extra->mins   = reinterpret_cast<aclFloat16 *>(ptr);
        tensor->extra = extra.get();
        bctx->extras.push_back(std::move(extra));
    } else if (is_packable_q6k_i8nz(tensor)) {
        auto extra  = std::make_unique<AscTensorExtra>();
        extra->packed_q6k_i8nz = false;
        extra->rows   = tensor->ne[1];
        extra->cols   = tensor->ne[0];
        const size_t qs_b = q8_0_qs_bytes(extra->rows, extra->cols);
        uint8_t * ptr = static_cast<uint8_t *>(tensor->data);
        extra->qs     = reinterpret_cast<int8_t *>(ptr);      ptr += qs_b;
        extra->scales = reinterpret_cast<aclFloat16 *>(ptr);
        tensor->extra = extra.get();
        bctx->extras.push_back(std::move(extra));
    } else if (is_packable_kquant_planar(tensor)) {
        auto extra  = std::make_unique<AscTensorExtra>();
        extra->packed_kq_planar = false;
        extra->rows  = tensor->ne[1];
        extra->cols  = tensor->ne[0];
        extra->n_exp = tensor->ne[2];
        kq_slice_strides(tensor->type, extra->rows, extra->cols,
                         &extra->kq_qs_stride, &extra->kq_qh_stride,
                         &extra->kq_sc_stride, &extra->kq_mn_stride,
                         &extra->kq_d_stride,  &extra->kq_ndm_stride);
        uint8_t * ptr = static_cast<uint8_t *>(tensor->data);
        const size_t ne = static_cast<size_t>(extra->n_exp);
        extra->kq_qs  = ptr; ptr += ne * extra->kq_qs_stride;
        extra->kq_qh  = extra->kq_qh_stride  ? ptr : nullptr; ptr += ne * extra->kq_qh_stride;
        extra->kq_sc  = reinterpret_cast<int8_t *>(ptr); ptr += ne * extra->kq_sc_stride;
        extra->kq_mn  = extra->kq_mn_stride  ? reinterpret_cast<int8_t *>(ptr) : nullptr; ptr += ne * extra->kq_mn_stride;
        extra->kq_d   = reinterpret_cast<aclFloat16 *>(ptr); ptr += ne * extra->kq_d_stride;
        extra->kq_ndm = extra->kq_ndm_stride ? reinterpret_cast<aclFloat16 *>(ptr) : nullptr;
        tensor->extra = extra.get();
        bctx->extras.push_back(std::move(extra));
    } else if (is_packable_f16_nz128(tensor)) {
        auto extra  = std::make_unique<AscTensorExtra>();
        extra->packed_nz128 = false;
        extra->rows         = tensor->ne[1];
        extra->cols         = tensor->ne[0];
        tensor->extra       = extra.get();
        bctx->extras.push_back(std::move(extra));
    }
    return GGML_STATUS_SUCCESS;
}

static void asc_buf_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                  uint8_t value, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    std::memset(static_cast<uint8_t *>(tensor->data) + offset, value, size);
}

static void asc_buf_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                               const void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    if (tensor->extra != nullptr && is_packable_dense_q4(tensor)) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes && tensor->op == GGML_OP_NONE) {
            if (pack_dense_to_q4_i4nz(tensor->type, extra->rows, extra->cols, data,
                                      extra->q4_main_rows,
                                      reinterpret_cast<uint8_t *>(extra->qs), extra->scales,
                                      extra->q8_tail_qs, extra->q8_tail_scales)) {
                extra->packed_dense_q4 = true;
                return;
            }
            GGML_LOG_WARN("AscendRC: dense_q4 pack failed for %s\n", tensor->name);
        }
        extra->packed_dense_q4 = false;
    } else if (tensor->extra != nullptr && tensor->type == GGML_TYPE_Q8_0) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes && is_packable_q8_0_nz128(tensor) && tensor->op == GGML_OP_NONE) {
            asckit_status_t st = asckit_ggml_pack_q8_i8nz(
                extra->rows, extra->cols, data, extra->qs, extra->scales);
            if (st == ASCKIT_OK) {
                extra->packed_q8_nz128 = true;
                extra->packed_q8_s256  = false;
                extra->packed_q8       = false;
                return;
            }
        }
        if (offset == 0 && size == full_bytes && is_packable_q8_0_s256(tensor) && tensor->op == GGML_OP_NONE) {
            asckit_status_t st = asckit_ggml_pack_q8_i8nz_s256(
                extra->rows, extra->cols, data, extra->qs, extra->scales);
            if (st == ASCKIT_OK) {
                extra->packed_q8_s256  = true;
                extra->packed_q8_k8192 = false;
                extra->packed_q8_nz128 = false;
                extra->packed_q8       = false;
                return;
            }
        }
        if (offset == 0 && size == full_bytes && is_packable_q8_0_k8192_tail(tensor) && tensor->op == GGML_OP_NONE) {
            const int64_t n_main = (extra->rows / 128) * 128;
            const int64_t n_tail = extra->rows - n_main;
            const size_t raw_row_bytes = static_cast<size_t>(extra->cols / 32) * 34u;
            asckit_status_t st = asckit_ggml_pack_q8_i8nz(
                n_main, extra->cols, data, extra->qs, extra->scales);
            if (st == ASCKIT_OK && n_tail > 0) {
                st = asckit_ggml_pack_q8_planar(
                    n_tail, extra->cols,
                    static_cast<const uint8_t *>(data) + static_cast<size_t>(n_main) * raw_row_bytes,
                    extra->qs + static_cast<size_t>(n_main) * static_cast<size_t>(extra->cols),
                    extra->scales + static_cast<size_t>(n_main) * static_cast<size_t>(extra->cols / 32));
            }
            if (st == ASCKIT_OK) {
                extra->packed_q8_k8192 = true;
                extra->packed_q8_s256  = false;
                extra->packed_q8_nz128 = false;
                extra->packed_q8       = false;
                return;
            }
        }
        if (offset == 0 && size == full_bytes && is_packable_q8_0(tensor)) {
            asckit_status_t st = asckit_ggml_pack_q8_planar(
                extra->rows, extra->cols, data, extra->qs, extra->scales);
            if (st == ASCKIT_OK) {
                extra->packed_q8       = true;
                extra->packed_q8_nz128 = false;
                extra->packed_q8_s256  = false;
                extra->packed_q8_k8192 = false;
                return;
            }
            GGML_LOG_WARN("AscendRC: q8_0 planar pack failed (%s), falling back to raw copy\n",
                          asckit_status_str(st));
        }
        extra->packed_q8       = false;
        extra->packed_q8_nz128 = false;
        extra->packed_q8_s256  = false;
    } else if (tensor->extra != nullptr && (is_packable_iq3_compact(tensor) || is_packable_iq4_xs(tensor))) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes && tensor->op == GGML_OP_NONE) {
            const bool is_iq3 = (tensor->type == GGML_TYPE_IQ3_XXS);
            const size_t raw_blk = is_iq3 ? 98u : 136u;
            const size_t raw_exp_bytes = static_cast<size_t>(extra->rows) * static_cast<size_t>(extra->cols / 256) * raw_blk;
            bool ok = true;
            const int64_t n_exp = extra->n_exp;
            const int n_th = (n_exp >= 16) ? 3 : 1;
            std::vector<int> errs(static_cast<size_t>(n_th), 0);
            auto worker = [&](int tid) {
                for (int64_t e = tid; e < n_exp; e += n_th) {
                    const uint8_t * src_e = static_cast<const uint8_t *>(data) + static_cast<size_t>(e) * raw_exp_bytes;
                    uint8_t * dst_q = reinterpret_cast<uint8_t *>(extra->qs) + static_cast<size_t>(e) * extra->qs_exp_bytes;
                    aclFloat16 * dst_s = extra->scales + static_cast<size_t>(e) * extra->sc_exp_elems;
                    asckit_status_t st = is_iq3
                        ? asckit_ggml_pack_iq3_xxs_compact(extra->rows, extra->cols, src_e, dst_q, dst_s)
                        : asckit_ggml_pack_iq4_xs_compact(extra->rows, extra->cols, src_e, dst_q, dst_s);
                    if (st != ASCKIT_OK) {
                        errs[static_cast<size_t>(tid)] = static_cast<int>(st);
                        return;
                    }
                }
            };
            if (n_th == 1) {
                worker(0);
            } else {
                std::vector<std::thread> ths;
                for (int t = 1; t < n_th; ++t) ths.emplace_back(worker, t);
                worker(0);
                for (auto & th : ths) th.join();
            }
            for (int er : errs) {
                if (er != 0) {
                    GGML_LOG_WARN("AscendRC: %s compact pack failed (%s)\n",
                                  is_iq3 ? "iq3_xxs" : "iq4_xs",
                                  asckit_status_str(static_cast<asckit_status_t>(er)));
                    ok = false;
                    break;
                }
            }
            if (ok) {
                if (is_iq3) extra->packed_iq3_compact = true;
                else        extra->packed_iq4_xs      = true;
                return;
            }
        }
        extra->packed_iq3_compact = false;
        extra->packed_iq4_xs      = false;
    } else if (tensor->extra != nullptr && is_packable_iq3_i4nz(tensor)) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes && tensor->op == GGML_OP_NONE) {
            const int32_t kind = (tensor->type == GGML_TYPE_IQ3_XXS) ? ASCKIT_IQ_IQ3_XXS : ASCKIT_IQ_IQ3_S;
            const size_t raw_blk = (kind == ASCKIT_IQ_IQ3_XXS) ? 98u : 110u;
            const size_t raw_exp_bytes = static_cast<size_t>(extra->rows) * static_cast<size_t>(extra->cols / 256) * raw_blk;
            bool ok = true;
            const int64_t n_exp = extra->n_exp;
            const int n_th = (n_exp >= 16) ? 3 : 1;
            std::vector<int> errs(static_cast<size_t>(n_th), 0);
            auto worker = [&](int tid) {
                for (int64_t e = tid; e < n_exp; e += n_th) {
                    asckit_status_t st = asckit_ggml_pack_iq3_i4nz(
                        kind, extra->rows, extra->cols,
                        static_cast<const uint8_t *>(data) + static_cast<size_t>(e) * raw_exp_bytes,
                        reinterpret_cast<uint8_t *>(extra->qs) + static_cast<size_t>(e) * extra->qs_exp_bytes,
                        extra->scales + static_cast<size_t>(e) * extra->sc_exp_elems);
                    if (st != ASCKIT_OK) {
                        errs[static_cast<size_t>(tid)] = static_cast<int>(st);
                        return;
                    }
                }
            };
            if (n_th == 1) {
                worker(0);
            } else {
                std::vector<std::thread> ths;
                for (int t = 1; t < n_th; ++t) ths.emplace_back(worker, t);
                worker(0);
                for (auto & th : ths) th.join();
            }
            for (int er : errs) {
                if (er != 0) {
                    GGML_LOG_WARN("AscendRC: iq3 i4nz pack failed (%s)\n", asckit_status_str(static_cast<asckit_status_t>(er)));
                    ok = false;
                    break;
                }
            }
            if (ok) {
                extra->packed_iq3_i4nz = true;
                return;
            }
        }
        extra->packed_iq3_i4nz = false;
    } else if (tensor->extra != nullptr && tensor->type == GGML_TYPE_Q4_0) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes && is_packable_q4_0_nz128(tensor) && tensor->op == GGML_OP_NONE) {
            const size_t raw_exp_bytes = static_cast<size_t>(extra->rows) * static_cast<size_t>(extra->cols / 32) * 18u;
            bool ok = true;
            for (int64_t e = 0; e < extra->n_exp; ++e) {
                asckit_status_t st = asckit_ggml_pack_q4_i4nz(
                    extra->rows, extra->cols,
                    static_cast<const uint8_t *>(data) + static_cast<size_t>(e) * raw_exp_bytes,
                    reinterpret_cast<uint8_t *>(extra->qs) + static_cast<size_t>(e) * extra->qs_exp_bytes,
                    extra->scales + static_cast<size_t>(e) * extra->sc_exp_elems);
                if (st != ASCKIT_OK) {
                    GGML_LOG_WARN("AscendRC: q4_0 i4nz pack failed (%s), falling back to raw copy\n",
                                  asckit_status_str(st));
                    ok = false;
                    break;
                }
            }
            if (ok) {
                extra->packed_q4_nz128 = true;
                return;
            }
        }
        extra->packed_q4_nz128 = false;
    } else if (tensor->extra != nullptr && is_packable_q5k_compact(tensor)) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes && tensor->op == GGML_OP_NONE) {
            asckit_status_t st = asckit_ggml_pack_q5k_compact(
                extra->rows, extra->cols, data,
                reinterpret_cast<uint8_t *>(extra->qs), extra->scales, extra->mins);
            if (st == ASCKIT_OK) {
                extra->packed_q5k_compact = true;
                return;
            }
            GGML_LOG_WARN("AscendRC: q5_K compact pack failed (%s)\n", asckit_status_str(st));
        }
        extra->packed_q5k_compact = false;
    } else if (tensor->extra != nullptr && is_packable_q5k_i8nz(tensor)) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes && tensor->op == GGML_OP_NONE) {
            asckit_status_t st = asckit_ggml_pack_q5k_i8nz(
                extra->rows, extra->cols, data, extra->qs, extra->scales, extra->mins);
            if (st == ASCKIT_OK) {
                extra->packed_q5k_i8nz = true;
                return;
            }
            GGML_LOG_WARN("AscendRC: q5k i8nz pack failed (%s)\n", asckit_status_str(st));
        }
        extra->packed_q5k_i8nz = false;
    } else if (tensor->extra != nullptr && is_packable_q6k_i8nz(tensor)) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes && tensor->op == GGML_OP_NONE) {
            asckit_status_t st = asckit_ggml_pack_q6k_i8nz_s16(
                extra->rows, extra->cols, data, extra->qs, extra->scales);
            if (st == ASCKIT_OK) {
                extra->packed_q6k_i8nz = true;
                return;
            }
            GGML_LOG_WARN("AscendRC: q6k i8nz pack failed (%s)\n", asckit_status_str(st));
        }
        extra->packed_q6k_i8nz = false;
    } else if (tensor->extra != nullptr && is_packable_kquant_planar(tensor)) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        asckit_kquant_kind_t kind = ASCKIT_KQUANT_Q4_K;
        if (offset == 0 && size == full_bytes && tensor->op == GGML_OP_NONE && kq_kind_from_ggml(tensor->type, &kind)) {
            const size_t raw_blk = ggml_type_size(tensor->type);
            const size_t raw_exp_bytes = static_cast<size_t>(extra->rows) * static_cast<size_t>(extra->cols / 256) * raw_blk;
            bool ok = true;
            for (int64_t e = 0; e < extra->n_exp; ++e) {
                const size_t eu = static_cast<size_t>(e);
                asckit_status_t st = asckit_ggml_pack_kquant_planar(
                    kind, extra->rows, extra->cols,
                    static_cast<const uint8_t *>(data) + eu * raw_exp_bytes,
                    extra->kq_qs + eu * extra->kq_qs_stride,
                    extra->kq_qh ? (extra->kq_qh + eu * extra->kq_qh_stride) : nullptr,
                    extra->kq_sc + eu * extra->kq_sc_stride,
                    extra->kq_mn ? (extra->kq_mn + eu * extra->kq_mn_stride) : nullptr,
                    reinterpret_cast<aclFloat16 *>(reinterpret_cast<uint8_t *>(extra->kq_d) + eu * extra->kq_d_stride),
                    extra->kq_ndm ? reinterpret_cast<aclFloat16 *>(reinterpret_cast<uint8_t *>(extra->kq_ndm) + eu * extra->kq_ndm_stride) : nullptr);
                if (st != ASCKIT_OK) {
                    GGML_LOG_WARN("AscendRC: kquant planar pack failed (%s), falling back to raw copy\n",
                                  asckit_status_str(st));
                    ok = false;
                    break;
                }
            }
            if (ok) {
                extra->packed_kq_planar = true;
                return;
            }
        }
        extra->packed_kq_planar = false;
    } else if (tensor->extra != nullptr && tensor->type == GGML_TYPE_BF16 &&
               tensor->op == GGML_OP_NONE) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes && is_packable_f16_nz128(tensor)) {
            const size_t n_elems = static_cast<size_t>(extra->rows) * static_cast<size_t>(extra->cols);
            std::vector<aclFloat16> tmp(n_elems);
            const auto * src = static_cast<const uint16_t *>(data);
            for (size_t i = 0; i < n_elems; ++i) {
                uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(float));
                tmp[i] = aclFloatToFloat16(f);
            }
            asckit_status_t st = asckit_core_pack_f16_nz128(
                extra->rows, extra->cols, tmp.data(),
                static_cast<aclFloat16 *>(tensor->data));
            if (st == ASCKIT_OK) {
                extra->packed_nz128 = true;
                return;
            }
        }
        extra->packed_nz128 = false;
    } else if (tensor->extra != nullptr && tensor->type == GGML_TYPE_F16 &&
               tensor->op == GGML_OP_NONE) {
        auto * extra = static_cast<AscTensorExtra *>(tensor->extra);
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes && is_packable_f16_nz128(tensor)) {
            asckit_status_t st = asckit_core_pack_f16_nz128(
                extra->rows, extra->cols,
                static_cast<const aclFloat16 *>(data),
                static_cast<aclFloat16 *>(tensor->data));
            if (st == ASCKIT_OK) {
                extra->packed_nz128 = true;
                return;
            }
        }
        extra->packed_nz128 = false;
    }
    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
}

static void asc_buf_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
                               void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    if (tensor->extra != nullptr && tensor->type == GGML_TYPE_Q8_0) {
        const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
        if (extra->packed_q8_nz128) {
            if (offset == 0 && size == ggml_nbytes(tensor)) {
                asckit_ggml_unpack_q8_i8nz(extra->rows, extra->cols, extra->qs, extra->scales, data);
                return;
            }
            std::vector<uint8_t> tmp(ggml_nbytes(tensor));
            asckit_ggml_unpack_q8_i8nz(extra->rows, extra->cols, extra->qs, extra->scales, tmp.data());
            std::memcpy(data, tmp.data() + offset, size);
            return;
        }
        if (extra->packed_q8) {
            if (offset == 0 && size == ggml_nbytes(tensor)) {
                unpack_q8_0_planar_to_ggml(extra->rows, extra->cols, extra->qs, extra->scales, data);
                return;
            }
            std::vector<uint8_t> tmp(ggml_nbytes(tensor));
            unpack_q8_0_planar_to_ggml(extra->rows, extra->cols, extra->qs, extra->scales, tmp.data());
            std::memcpy(data, tmp.data() + offset, size);
            return;
        }
    } else if (tensor->extra != nullptr && tensor->type == GGML_TYPE_Q4_0) {
        const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
        if (extra->packed_q4_nz128) {
            const size_t raw_exp_bytes = static_cast<size_t>(extra->rows) * static_cast<size_t>(extra->cols / 32) * 18u;
            if (offset == 0 && size == ggml_nbytes(tensor)) {
                for (int64_t e = 0; e < extra->n_exp; ++e) {
                    asckit_ggml_unpack_q4_i4nz(
                        extra->rows, extra->cols,
                        reinterpret_cast<const uint8_t *>(extra->qs) + static_cast<size_t>(e) * extra->qs_exp_bytes,
                        extra->scales + static_cast<size_t>(e) * extra->sc_exp_elems,
                        static_cast<uint8_t *>(data) + static_cast<size_t>(e) * raw_exp_bytes);
                }
                return;
            }
            std::vector<uint8_t> tmp(ggml_nbytes(tensor));
            for (int64_t e = 0; e < extra->n_exp; ++e) {
                asckit_ggml_unpack_q4_i4nz(
                    extra->rows, extra->cols,
                    reinterpret_cast<const uint8_t *>(extra->qs) + static_cast<size_t>(e) * extra->qs_exp_bytes,
                    extra->scales + static_cast<size_t>(e) * extra->sc_exp_elems,
                    tmp.data() + static_cast<size_t>(e) * raw_exp_bytes);
            }
            std::memcpy(data, tmp.data() + offset, size);
            return;
        }
    } else if (tensor->extra != nullptr && is_packable_kquant_planar(tensor)) {
        const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
        asckit_kquant_kind_t kind = ASCKIT_KQUANT_Q4_K;
        if (extra->packed_kq_planar && kq_kind_from_ggml(tensor->type, &kind)) {
            const size_t raw_blk = ggml_type_size(tensor->type);
            const size_t raw_exp_bytes = static_cast<size_t>(extra->rows) * static_cast<size_t>(extra->cols / 256) * raw_blk;
            if (offset == 0 && size == ggml_nbytes(tensor)) {
                for (int64_t e = 0; e < extra->n_exp; ++e) {
                    const size_t eu = static_cast<size_t>(e);
                    asckit_ggml_unpack_kquant_planar(
                        kind, extra->rows, extra->cols,
                        extra->kq_qs + eu * extra->kq_qs_stride,
                        extra->kq_qh ? (extra->kq_qh + eu * extra->kq_qh_stride) : nullptr,
                        extra->kq_sc + eu * extra->kq_sc_stride,
                        extra->kq_mn ? (extra->kq_mn + eu * extra->kq_mn_stride) : nullptr,
                        reinterpret_cast<const aclFloat16 *>(reinterpret_cast<const uint8_t *>(extra->kq_d) + eu * extra->kq_d_stride),
                        extra->kq_ndm ? reinterpret_cast<const aclFloat16 *>(reinterpret_cast<const uint8_t *>(extra->kq_ndm) + eu * extra->kq_ndm_stride) : nullptr,
                        static_cast<uint8_t *>(data) + eu * raw_exp_bytes);
                }
                return;
            }
            std::vector<uint8_t> tmp(ggml_nbytes(tensor));
            for (int64_t e = 0; e < extra->n_exp; ++e) {
                const size_t eu = static_cast<size_t>(e);
                asckit_ggml_unpack_kquant_planar(
                    kind, extra->rows, extra->cols,
                    extra->kq_qs + eu * extra->kq_qs_stride,
                    extra->kq_qh ? (extra->kq_qh + eu * extra->kq_qh_stride) : nullptr,
                    extra->kq_sc + eu * extra->kq_sc_stride,
                    extra->kq_mn ? (extra->kq_mn + eu * extra->kq_mn_stride) : nullptr,
                    reinterpret_cast<const aclFloat16 *>(reinterpret_cast<const uint8_t *>(extra->kq_d) + eu * extra->kq_d_stride),
                    extra->kq_ndm ? reinterpret_cast<const aclFloat16 *>(reinterpret_cast<const uint8_t *>(extra->kq_ndm) + eu * extra->kq_ndm_stride) : nullptr,
                    tmp.data() + eu * raw_exp_bytes);
            }
            std::memcpy(data, tmp.data() + offset, size);
            return;
        }
    } else if (tensor->extra != nullptr && tensor->type == GGML_TYPE_F16) {
        const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
        if (extra->packed_nz128) {
            if (offset == 0 && size == ggml_nbytes(tensor)) {
                asckit_core_unpack_f16_nz128(
                    extra->rows, extra->cols,
                    static_cast<const aclFloat16 *>(tensor->data),
                    static_cast<aclFloat16 *>(data));
                return;
            }
            std::vector<aclFloat16> tmp(static_cast<size_t>(extra->rows * extra->cols));
            asckit_core_unpack_f16_nz128(
                extra->rows, extra->cols,
                static_cast<const aclFloat16 *>(tensor->data), tmp.data());
            std::memcpy(data, reinterpret_cast<const uint8_t *>(tmp.data()) + offset, size);
            return;
        }
    }
    std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
}

static void asc_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<AscBufferCtx *>(buffer->context);
    if (ctx->owned && ctx->base != nullptr && ctx->size > 0) {
        std::memset(ctx->base, value, ctx->size);
    }
}

static void asc_buf_reset(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<AscBufferCtx *>(buffer->context);
    ctx->extras.clear();
}

static bool asc_buf_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED(buffer);
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_nbytes(src) != ggml_nbytes(dst)) {
        return false;
    }
    if (src->type == GGML_TYPE_Q8_0 && src->extra != nullptr &&
        static_cast<const AscTensorExtra *>(src->extra)->packed_q8 &&
        dst->type == GGML_TYPE_Q8_0 && dst->extra != nullptr) {
        const auto * se = static_cast<const AscTensorExtra *>(src->extra);
        auto *       de = static_cast<AscTensorExtra *>(dst->extra);
        const size_t total = q8_0_qs_bytes(se->rows, se->cols) + q8_0_scales_bytes(se->rows, se->cols);
        std::memcpy(dst->data, src->data, total);
        de->packed_q8 = true;
        return true;
    }
    // If either side is in non-host memory, let ggml fall back to get_tensor/set_tensor.
    if (src->buffer != nullptr && !ggml_backend_buft_is_host(src->buffer->buft) &&
        !is_ascendrc_buft(src->buffer->buft)) {
        return false;
    }
    if (src->type == GGML_TYPE_Q8_0 && dst->type == GGML_TYPE_Q8_0 && dst->extra != nullptr) {
        auto * de = static_cast<AscTensorExtra *>(dst->extra);
        if (src->extra == nullptr && is_packable_q8_0(dst)) {
            asckit_status_t st = asckit_ggml_pack_q8_planar(
                de->rows, de->cols, src->data, de->qs, de->scales);
            if (st == ASCKIT_OK) {
                de->packed_q8 = true;
                return true;
            }
        }
    }
    std::memcpy(dst->data, src->data, ggml_nbytes(dst));
    return true;
}

static const ggml_backend_buffer_i kAscBufIface = {
    /* .free_buffer   = */ asc_buf_free,
    /* .get_base      = */ asc_buf_get_base,
    /* .init_tensor   = */ asc_buf_init_tensor,
    /* .memset_tensor = */ asc_buf_memset_tensor,
    /* .set_tensor    = */ asc_buf_set_tensor,
    /* .get_tensor    = */ asc_buf_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ asc_buf_cpy_tensor,
    /* .clear         = */ asc_buf_clear,
    /* .reset         = */ asc_buf_reset,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

static const char * asc_buft_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "AscendRC0";
}

static ggml_backend_buffer_t asc_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // llama-bench may allocate model weight buffers before init_backend() runs on this thread.
    aclrtContext cur_ctx = nullptr;
    if (aclrtGetCurrentContext(&cur_ctx) != ACL_SUCCESS || cur_ctx == nullptr) {
        aclrtSetDevice(0);
    }
    size_t alloc_size = size > 0 ? align_up(size, kAlign) : kAlign;
    void * ptr = nullptr;
    asckit_status_t st = asckit_malloc(alloc_size, kAlign, &ptr);
    if (st != ASCKIT_OK || ptr == nullptr) {
        GGML_LOG_ERROR("AscendRC: asckit_malloc(%zu) failed: %s\n", alloc_size, asckit_status_str(st));
        return nullptr;
    }
    auto * ctx = new AscBufferCtx();
    ctx->base = ptr;
    ctx->size = alloc_size;
    return ggml_backend_buffer_init(buft, kAscBufIface, ctx, size);
}

static size_t asc_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return kAlign;
}

static size_t asc_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    if (is_packable_dense_q4(tensor)) {
        const int64_t rows   = tensor->ne[1];
        const int64_t cols   = tensor->ne[0];
        const int64_t n_main = (rows / 128) * 128;
        const int64_t n_tail = rows - n_main;
        size_t bytes = q4_0_qs_bytes(n_main, cols) + q4_0_scales_bytes(n_main, cols);
        if (n_tail > 0) {
            bytes += q8_0_qs_bytes(n_tail, cols) + q8_0_scales_bytes(n_tail, cols);
        }
        return bytes;
    }
    if (is_packable_q8_0(tensor)) {
        const int64_t rows = ggml_nrows(tensor);
        const int64_t cols = tensor->ne[0];
        return q8_0_qs_bytes(rows, cols) + q8_0_scales_bytes(rows, cols);
    }
    if (is_packable_iq3_compact(tensor) || is_packable_iq4_xs(tensor)) {
        const int64_t rows       = tensor->ne[1];
        const int64_t cols       = tensor->ne[0];
        const int64_t n_exp      = tensor->ne[2];
        const size_t n_halves    = static_cast<size_t>((rows / 128) * (cols / 512));
        const size_t half_qs_b   = (tensor->type == GGML_TYPE_IQ3_XXS) ? 24576u : 32768u;
        return static_cast<size_t>(n_exp) * n_halves * (half_qs_b + 4096u);
    }
    if (is_packable_iq3_i4nz(tensor)) {
        const int64_t rows  = tensor->ne[1];
        const int64_t cols  = tensor->ne[0];
        const int64_t n_exp = tensor->ne[2];
        return static_cast<size_t>(n_exp) * (q4_0_qs_bytes(rows, cols) + q4_0_scales_bytes(rows, cols));
    }
    if (is_packable_q4_0_nz128(tensor)) {
        const int64_t rows  = tensor->ne[1];
        const int64_t cols  = tensor->ne[0];
        const int64_t n_exp = tensor->ne[2];
        return static_cast<size_t>(n_exp) * (q4_0_qs_bytes(rows, cols) + q4_0_scales_bytes(rows, cols));
    }
    if (is_packable_q5k_compact(tensor)) {
        const size_t nh = static_cast<size_t>((tensor->ne[1] / 128) * (tensor->ne[0] / 512));
        return nh * 49152u;
    }
    if (is_packable_q5k_i8nz(tensor)) {
        const int64_t rows = tensor->ne[1];
        const int64_t cols = tensor->ne[0];
        return q8_0_qs_bytes(rows, cols) + 2u * q8_0_scales_bytes(rows, cols);
    }
    if (is_packable_q6k_i8nz(tensor)) {
        const int64_t rows = tensor->ne[1];
        const int64_t cols = tensor->ne[0];
        const size_t sc16_b = align_up(static_cast<size_t>(rows) * static_cast<size_t>(cols / 16) * sizeof(aclFloat16), kAlign);
        return q8_0_qs_bytes(rows, cols) + sc16_b;
    }
    if (is_packable_kquant_planar(tensor)) {
        return kq_total_bytes(tensor->type, tensor->ne[1], tensor->ne[0], tensor->ne[2]);
    }
    return ggml_nbytes(tensor);
}

static bool asc_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // Return false so ggml routes Q8_0 uploads/downloads through set_tensor/get_tensor
    // for planar SOA packing, while non-quantized tensors stay standard layout.
    return false;
}

static size_t asc_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // Ascend 310B1 CANN SMMU/driver cliff: any single aclrtMalloc >= 16 GiB drops MTE2
    // streaming bandwidth across the ENTIRE allocation from 30.43 GB/s to 19.68 GB/s (-35.2%).
    // Capping each buffer at 1 GiB keeps all allocations <= 15 GiB at full 30.43 GB/s!
    static const size_t kMaxBuf = []() -> size_t {
        if (const char * e = std::getenv("GGML_ASCENDRC_MAX_BUF_MB")) {
            const size_t mb = static_cast<size_t>(std::strtoull(e, nullptr, 10));
            if (mb >= 64) return mb << 20;
        }
        return static_cast<size_t>(1024) << 20;
    }();
    return kMaxBuf;
}

static ggml_backend_buffer_t asc_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft,
                                                     struct ggml_tensor ** tensors,
                                                     int n_tensors) {
    // Ascend 310B1 CANN SMMU/driver cliff: chunks past ~15 GiB total drop from 30.43 -> 19.72 GB/s.
    // Allocate dense tensors (ne[2] == 1, ~72% of decode DDR traffic including lm_head/Q5_K/Q8_0)
    // FIRST so they always land in the 30.43 GB/s fast region, and MoE experts (3.125% active)
    // SECOND so only a tiny fraction of active bytes ever touch the 19.72 GB/s tail.
    static const bool kDenseFirst = (std::getenv("GGML_ASCENDRC_DENSE_FIRST") == nullptr ||
                                     std::getenv("GGML_ASCENDRC_DENSE_FIRST")[0] != '0');
    const size_t alignment = asc_buft_get_alignment(buft);
    const size_t max_size  = asc_buft_get_max_size(buft);

    std::vector<ggml_tensor *> ordered;
    ordered.reserve(static_cast<size_t>(n_tensors));
    if (kDenseFirst) {
        for (int i = 0; i < n_tensors; ++i) {
            auto * t = tensors[i];
            if (t->data == nullptr && t->view_src == nullptr && t->ne[2] == 1 && t->ne[3] == 1) {
                ordered.push_back(t);
            }
        }
        for (int i = 0; i < n_tensors; ++i) {
            auto * t = tensors[i];
            if (t->data == nullptr && t->view_src == nullptr && !(t->ne[2] == 1 && t->ne[3] == 1)) {
                ordered.push_back(t);
            }
        }
        for (int i = 0; i < n_tensors; ++i) {
            auto * t = tensors[i];
            if (t->data != nullptr || t->view_src != nullptr) {
                ordered.push_back(t);
            }
        }
    } else {
        ordered.assign(tensors, tensors + n_tensors);
    }

    struct PlanItem { size_t size; int first; int last; };
    std::vector<PlanItem> plan;
    size_t cur_size = 0;
    int first = 0;
    for (int i = 0; i < n_tensors; ++i) {
        auto * t = ordered[static_cast<size_t>(i)];
        size_t sz = 0;
        if (t->data == nullptr && t->view_src == nullptr) {
            sz = align_up(asc_buft_get_alloc_size(buft, t), alignment);
        }
        if (sz > 0 && cur_size > 0 && (cur_size + sz) > max_size) {
            plan.push_back({ cur_size, first, i });
            cur_size = sz;
            first = i;
        } else {
            cur_size += sz;
        }
    }
    if (cur_size > 0) {
        plan.push_back({ cur_size, first, n_tensors });
    }

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());
    for (const auto & item : plan) {
        ggml_backend_buffer_t buffer = asc_buft_alloc_buffer(buft, item.size);
        if (buffer == nullptr) {
            for (auto * b : buffers) ggml_backend_buffer_free(b);
            return nullptr;
        }
        ggml_tallocr tallocr = ggml_tallocr_new(buffer);
        for (int j = item.first; j < item.last; ++j) {
            auto * t = ordered[static_cast<size_t>(j)];
            if (t->data == nullptr) {
                if (t->view_src == nullptr) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        for (auto * b : buffers) ggml_backend_buffer_free(b);
                        ggml_backend_buffer_free(buffer);
                        return nullptr;
                    }
                } else if (t->buffer == nullptr) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        for (auto * b : buffers) ggml_backend_buffer_free(b);
                        ggml_backend_buffer_free(buffer);
                        return nullptr;
                    }
                }
            } else if (t->view_src != nullptr && t->buffer == nullptr) {
                if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                    for (auto * b : buffers) ggml_backend_buffer_free(b);
                    ggml_backend_buffer_free(buffer);
                    return nullptr;
                }
            }
        }
        buffers.push_back(buffer);
    }
    if (buffers.empty()) return nullptr;
    if (buffers.size() == 1) return buffers[0];
    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

static const ggml_backend_buffer_type_i kAscBuftIface = {
    /* .get_name         = */ asc_buft_get_name,
    /* .alloc_buffer     = */ asc_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ asc_buft_alloc_buffer_n,
    /* .get_alignment    = */ asc_buft_get_alignment,
    /* .get_max_size     = */ asc_buft_get_max_size,
    /* .get_alloc_size   = */ asc_buft_get_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ asc_buft_is_host,
};

// ggml buffer alloc/init cannot inspect GET_ROWS consumers yet, so embedding
// tables are excluded by name from packed matmul layouts.
static bool is_embedding_tensor(const ggml_tensor * tensor) {
    return std::strncmp(tensor->name, "token_embd", 10) == 0;
}

}  // namespace

bool is_packable_dense_q4(const ggml_tensor * tensor) {
    static const int kDenseQ4 = []() -> int {
        const char * e = std::getenv("GGML_ASCENDRC_DENSE_Q4");
        return e ? std::atoi(e) : 0;
    }();
    if (kDenseQ4 <= 0 || tensor == nullptr || tensor->view_src != nullptr ||
        tensor->op != GGML_OP_NONE || tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
        tensor->ne[1] < 128 || (tensor->ne[0] % 1024) != 0 || tensor->ne[0] > 8192 ||
        is_embedding_tensor(tensor) ||
        !ggml_is_contiguous(tensor)) {
        return false;
    }
    if (kDenseQ4 >= 1 && tensor->type == GGML_TYPE_Q6_K &&
        std::strcmp(tensor->name, "output.weight") == 0 && (tensor->ne[1] % 128) == 0) {
        return true;
    }
    if (kDenseQ4 >= 2 && tensor->type == GGML_TYPE_Q8_0) {
        return true;
    }
    if (kDenseQ4 >= 3 && tensor->type == GGML_TYPE_Q5_K && (tensor->ne[1] % 128) == 0) {
        return true;
    }
    return false;
}

bool get_dense_q4_ptrs(const ggml_tensor * tensor,
                       const uint8_t ** out_qs,
                       const aclFloat16 ** out_scales,
                       int64_t * out_main_rows,
                       const int8_t ** out_tail_qs,
                       const aclFloat16 ** out_tail_scales,
                       int64_t * out_rows,
                       int64_t * out_cols) {
    if (tensor == nullptr || tensor->extra == nullptr) return false;
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_dense_q4) return false;
    if (out_qs)          *out_qs          = reinterpret_cast<const uint8_t *>(extra->qs);
    if (out_scales)      *out_scales      = extra->scales;
    if (out_main_rows)   *out_main_rows   = extra->q4_main_rows;
    if (out_tail_qs)     *out_tail_qs     = extra->q8_tail_qs;
    if (out_tail_scales) *out_tail_scales = extra->q8_tail_scales;
    if (out_rows)        *out_rows        = extra->rows;
    if (out_cols)        *out_cols        = extra->cols;
    return true;
}

bool is_packable_q8_0(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           !is_packable_dense_q4(tensor) &&
           tensor->type == GGML_TYPE_Q8_0 &&
           tensor->view_src == nullptr &&
           (tensor->ne[0] % 32) == 0 &&
           ggml_is_contiguous(tensor);
}

bool is_packable_q8_0_nz128(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           tensor->type == GGML_TYPE_Q8_0 &&
           tensor->view_src == nullptr &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[1] % 128) == 0 &&
           (tensor->ne[0] % 1024) == 0 &&
           tensor->ne[0] <= 4096 &&
           ggml_is_contiguous(tensor);
}

bool is_packable_q8_0_s256(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           tensor->type == GGML_TYPE_Q8_0 &&
           tensor->view_src == nullptr &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[1] % 128) == 0 &&
           tensor->ne[0] == 256 &&
           !is_embedding_tensor(tensor) &&
           ggml_is_contiguous(tensor);
}

bool is_packable_q8_0_k8192_tail(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           tensor->type == GGML_TYPE_Q8_0 &&
           tensor->view_src == nullptr &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           tensor->ne[1] >= 128 &&
           (tensor->ne[0] % 1024) == 0 && tensor->ne[0] <= 8192 &&
           (tensor->ne[0] > 4096 || (tensor->ne[1] % 128) != 0) &&
           !is_embedding_tensor(tensor) &&
           ggml_is_contiguous(tensor);
}

bool is_packable_q5k_compact(const ggml_tensor * tensor) {
    static const bool kEnabled = (std::getenv("GGML_ASCENDRC_Q5K_COMPACT") == nullptr ||
                                  std::getenv("GGML_ASCENDRC_Q5K_COMPACT")[0] != '0');
    return kEnabled &&
           tensor != nullptr &&
           tensor->type == GGML_TYPE_Q5_K &&
           tensor->view_src == nullptr &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[1] % 128) == 0 &&
           (tensor->ne[0] % 512) == 0 &&
           tensor->ne[0] <= 4096 &&
           !is_embedding_tensor(tensor) &&
           ggml_is_contiguous(tensor);
}

bool get_q5k_compact_ptrs(const ggml_tensor * tensor,
                          const uint8_t ** out_qs,
                          const aclFloat16 ** out_scales,
                          const aclFloat16 ** out_mins,
                          int64_t * out_rows,
                          int64_t * out_cols) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q5_K || tensor->extra == nullptr) {
        return false;
    }
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_q5k_compact) return false;
    if (out_qs)     *out_qs     = reinterpret_cast<const uint8_t *>(extra->qs);
    if (out_scales) *out_scales = extra->scales;
    if (out_mins)   *out_mins   = extra->mins;
    if (out_rows)   *out_rows   = extra->rows;
    if (out_cols)   *out_cols   = extra->cols;
    return true;
}

bool is_packable_q5k_i8nz(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           !is_packable_q5k_compact(tensor) &&
           tensor->type == GGML_TYPE_Q5_K &&
           tensor->view_src == nullptr &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[1] % 128) == 0 &&
           (((tensor->ne[0] % 1024) == 0 && tensor->ne[0] <= 4096) || tensor->ne[0] == 512) &&
           !is_embedding_tensor(tensor) &&
           ggml_is_contiguous(tensor);
}

bool is_packable_q6k_i8nz(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           tensor->type == GGML_TYPE_Q6_K &&
           tensor->view_src == nullptr &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[1] % 128) == 0 &&
           (tensor->ne[0] % 1024) == 0 &&
           tensor->ne[0] <= 4096 &&
           !is_embedding_tensor(tensor) &&
           ggml_is_contiguous(tensor);
}

bool is_packable_iq3_compact(const ggml_tensor * tensor) {
    static const bool kEnabled = (std::getenv("GGML_ASCENDRC_IQ3_COMPACT") == nullptr ||
                                  std::getenv("GGML_ASCENDRC_IQ3_COMPACT")[0] != '0');
    static const int kMaxLayer = []() -> int {
        if (const char * e = std::getenv("GGML_ASCENDRC_IQ3_COMPACT_MAX")) return std::atoi(e);
        return -1;
    }();
    if (!kEnabled || tensor == nullptr || tensor->type != GGML_TYPE_IQ3_XXS ||
        tensor->view_src != nullptr || tensor->ne[2] < 1 || tensor->ne[3] != 1 ||
        (tensor->ne[1] % 128) != 0 || (tensor->ne[0] % 512) != 0 || tensor->ne[0] > 8192 ||
        !ggml_is_contiguous(tensor)) {
        return false;
    }
    if (kMaxLayer >= 0 && std::strncmp(tensor->name, "blk.", 4) == 0) {
        const int il = std::atoi(tensor->name + 4);
        if (il >= kMaxLayer) return false;
    }
    return true;
}

bool is_packable_iq4_xs(const ggml_tensor * tensor) {
    static const bool kEnabled = (std::getenv("GGML_ASCENDRC_IQ4_XS") == nullptr ||
                                  std::getenv("GGML_ASCENDRC_IQ4_XS")[0] != '0');
    return kEnabled &&
           tensor != nullptr &&
           tensor->type == GGML_TYPE_IQ4_XS &&
           tensor->view_src == nullptr &&
           tensor->ne[2] >= 1 && tensor->ne[3] == 1 &&
           (tensor->ne[1] % 128) == 0 &&
           (tensor->ne[0] % 512) == 0 &&
           tensor->ne[0] <= 8192 &&
           ggml_is_contiguous(tensor);
}

bool get_iq_compact_exps_ptrs(const ggml_tensor * tensor,
                              bool * out_is_iq3,
                              const uint8_t ** out_qs,
                              size_t * out_qs_stride_bytes,
                              const aclFloat16 ** out_scales,
                              size_t * out_sc_stride_elems,
                              int64_t * out_rows,
                              int64_t * out_cols,
                              int64_t * out_n_exp) {
    if (tensor == nullptr || tensor->extra == nullptr) return false;
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_iq3_compact && !extra->packed_iq4_xs) return false;
    if (out_is_iq3)          *out_is_iq3          = extra->packed_iq3_compact;
    if (out_qs)              *out_qs              = reinterpret_cast<const uint8_t *>(extra->qs);
    if (out_qs_stride_bytes) *out_qs_stride_bytes = extra->qs_exp_bytes;
    if (out_scales)          *out_scales          = extra->scales;
    if (out_sc_stride_elems) *out_sc_stride_elems = extra->sc_exp_elems;
    if (out_rows)            *out_rows            = extra->rows;
    if (out_cols)            *out_cols            = extra->cols;
    if (out_n_exp)           *out_n_exp           = extra->n_exp;
    return true;
}

// Repack IQ3_S/IQ3_XXS experts into int4 Fractal-NZ (q4_odd) for ~2.6x higher
// streaming BW on dav-m300 (22.8 GB/s vs 8.8 GB/s compact unpack, +84% bytes).
// Tradeoff: IQ3_S is 100% lossless; IQ3_XXS clamps max magnitude 62 -> 60 (99.89%
// exact). Set GGML_ASCENDRC_IQ3_I4NZ=0 to force strictly lossless compact unpack.
bool is_packable_iq3_i4nz(const ggml_tensor * tensor) {
    static const bool kEnabled = (std::getenv("GGML_ASCENDRC_IQ3_I4NZ") == nullptr ||
                                  std::getenv("GGML_ASCENDRC_IQ3_I4NZ")[0] != '0');
    return kEnabled &&
           tensor != nullptr &&
           !is_packable_iq3_compact(tensor) &&
           (tensor->type == GGML_TYPE_IQ3_XXS || tensor->type == GGML_TYPE_IQ3_S) &&
           tensor->view_src == nullptr &&
           tensor->ne[2] >= 1 && tensor->ne[3] == 1 &&
           (tensor->ne[1] % 128) == 0 &&
           (tensor->ne[0] % 512) == 0 &&
           tensor->ne[0] <= 8192 &&
           ggml_is_contiguous(tensor);
}

bool get_iq3_i4nz_exps_ptrs(const ggml_tensor * tensor,
                            const uint8_t ** out_qs,
                            size_t * out_qs_stride_bytes,
                            const aclFloat16 ** out_scales,
                            size_t * out_sc_stride_elems,
                            int64_t * out_rows,
                            int64_t * out_cols,
                            int64_t * out_n_exp) {
    if (tensor == nullptr || tensor->extra == nullptr ||
        (tensor->type != GGML_TYPE_IQ3_XXS && tensor->type != GGML_TYPE_IQ3_S)) {
        return false;
    }
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_iq3_i4nz) return false;
    if (out_qs)              *out_qs              = reinterpret_cast<const uint8_t *>(extra->qs);
    if (out_qs_stride_bytes) *out_qs_stride_bytes = extra->qs_exp_bytes;
    if (out_scales)          *out_scales          = extra->scales;
    if (out_sc_stride_elems) *out_sc_stride_elems = extra->sc_exp_elems;
    if (out_rows)            *out_rows            = extra->rows;
    if (out_cols)            *out_cols            = extra->cols;
    if (out_n_exp)           *out_n_exp           = extra->n_exp;
    return true;
}

bool is_packable_q4_0_nz128(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           tensor->type == GGML_TYPE_Q4_0 &&
           tensor->view_src == nullptr &&
           tensor->ne[2] >= 1 && tensor->ne[3] == 1 &&
           (tensor->ne[1] % 128) == 0 &&
           (tensor->ne[0] % 1024) == 0 &&
           tensor->ne[0] <= 8192 &&
           ggml_is_contiguous(tensor);
}

bool is_packable_f16_nz128(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           (tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_BF16) &&
           tensor->view_src == nullptr &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (tensor->ne[1] % 128) == 0 &&
           (tensor->ne[0] % 1024) == 0 &&
           tensor->ne[0] <= 8192 &&
           ggml_is_contiguous(tensor);
}

bool is_packed_f16_nz128(const ggml_tensor * tensor) {
    if (tensor == nullptr ||
        (tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_BF16) ||
        tensor->extra == nullptr) {
        return false;
    }
    return static_cast<const AscTensorExtra *>(tensor->extra)->packed_nz128;
}

bool is_packable_kquant_planar(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           (tensor->type == GGML_TYPE_Q4_K ||
            tensor->type == GGML_TYPE_Q5_K ||
            tensor->type == GGML_TYPE_Q6_K) &&
           tensor->view_src == nullptr &&
           tensor->ne[2] >= 1 && tensor->ne[3] == 1 &&
           (tensor->ne[0] % 256) == 0 &&
           ggml_is_contiguous(tensor);
}

bool get_kquant_planar_ptrs(const ggml_tensor * tensor, const AscTensorExtra ** out_extra) {
    if (tensor == nullptr || tensor->extra == nullptr) return false;
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_kq_planar) return false;
    if (out_extra) *out_extra = extra;
    return true;
}

bool get_q8_0_nz128_ptrs(const ggml_tensor * tensor,
                         const int8_t ** out_qs,
                         const aclFloat16 ** out_scales,
                         int64_t * out_rows,
                         int64_t * out_cols) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q8_0 || tensor->extra == nullptr) {
        return false;
    }
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_q8_nz128) {
        return false;
    }
    if (out_qs)     *out_qs     = extra->qs;
    if (out_scales) *out_scales = extra->scales;
    if (out_rows)   *out_rows   = extra->rows;
    if (out_cols)   *out_cols   = extra->cols;
    return true;
}

bool get_q8_0_s256_ptrs(const ggml_tensor * tensor,
                        const int8_t ** out_qs,
                        const aclFloat16 ** out_scales,
                        int64_t * out_rows,
                        int64_t * out_cols) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q8_0 || tensor->extra == nullptr) {
        return false;
    }
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_q8_s256) return false;
    if (out_qs)     *out_qs     = extra->qs;
    if (out_scales) *out_scales = extra->scales;
    if (out_rows)   *out_rows   = extra->rows;
    if (out_cols)   *out_cols   = extra->cols;
    return true;
}

bool get_q8_0_k8192_tail_ptrs(const ggml_tensor * tensor,
                              const int8_t ** out_qs,
                              const aclFloat16 ** out_scales,
                              int64_t * out_rows,
                              int64_t * out_cols) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q8_0 || tensor->extra == nullptr) {
        return false;
    }
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_q8_k8192) return false;
    if (out_qs)     *out_qs     = extra->qs;
    if (out_scales) *out_scales = extra->scales;
    if (out_rows)   *out_rows   = extra->rows;
    if (out_cols)   *out_cols   = extra->cols;
    return true;
}

bool get_q5k_i8nz_ptrs(const ggml_tensor * tensor,
                       const int8_t ** out_qs,
                       const aclFloat16 ** out_scales,
                       const aclFloat16 ** out_mins,
                       int64_t * out_rows,
                       int64_t * out_cols) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q5_K || tensor->extra == nullptr) {
        return false;
    }
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_q5k_i8nz) return false;
    if (out_qs)     *out_qs     = extra->qs;
    if (out_scales) *out_scales = extra->scales;
    if (out_mins)   *out_mins   = extra->mins;
    if (out_rows)   *out_rows   = extra->rows;
    if (out_cols)   *out_cols   = extra->cols;
    return true;
}

bool get_q6k_i8nz_ptrs(const ggml_tensor * tensor,
                       const int8_t ** out_qs,
                       const aclFloat16 ** out_scales,
                       int64_t * out_rows,
                       int64_t * out_cols) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q6_K || tensor->extra == nullptr) {
        return false;
    }
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_q6k_i8nz) return false;
    if (out_qs)     *out_qs     = extra->qs;
    if (out_scales) *out_scales = extra->scales;
    if (out_rows)   *out_rows   = extra->rows;
    if (out_cols)   *out_cols   = extra->cols;
    return true;
}

bool get_q4_0_nz128_ptrs(const ggml_tensor * tensor,
                         const uint8_t ** out_qs,
                         const aclFloat16 ** out_scales,
                         int64_t * out_rows,
                         int64_t * out_cols) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q4_0 || tensor->extra == nullptr) {
        return false;
    }
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_q4_nz128 || extra->n_exp != 1) {
        return false;
    }
    if (out_qs)     *out_qs     = reinterpret_cast<const uint8_t *>(extra->qs);
    if (out_scales) *out_scales = extra->scales;
    if (out_rows)   *out_rows   = extra->rows;
    if (out_cols)   *out_cols   = extra->cols;
    return true;
}

bool get_q4_0_nz128_exps_ptrs(const ggml_tensor * tensor,
                              const uint8_t ** out_qs,
                              size_t * out_qs_stride_bytes,
                              const aclFloat16 ** out_scales,
                              size_t * out_sc_stride_elems,
                              int64_t * out_rows,
                              int64_t * out_cols,
                              int64_t * out_n_exp) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q4_0 || tensor->extra == nullptr) {
        return false;
    }
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_q4_nz128) {
        return false;
    }
    if (out_qs)              *out_qs              = reinterpret_cast<const uint8_t *>(extra->qs);
    if (out_qs_stride_bytes) *out_qs_stride_bytes = extra->qs_exp_bytes;
    if (out_scales)          *out_scales          = extra->scales;
    if (out_sc_stride_elems) *out_sc_stride_elems = extra->sc_exp_elems;
    if (out_rows)            *out_rows            = extra->rows;
    if (out_cols)            *out_cols            = extra->cols;
    if (out_n_exp)           *out_n_exp           = extra->n_exp;
    return true;
}

bool get_q8_0_planar_ptrs(const ggml_tensor * tensor,
                          const int8_t ** out_qs,
                          const aclFloat16 ** out_scales,
                          int64_t * out_rows,
                          int64_t * out_cols) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_Q8_0 || tensor->extra == nullptr) {
        return false;
    }
    const auto * extra = static_cast<const AscTensorExtra *>(tensor->extra);
    if (!extra->packed_q8) {
        return false;
    }
    if (out_qs)     *out_qs     = extra->qs;
    if (out_scales) *out_scales = extra->scales;
    if (out_rows)   *out_rows   = extra->rows;
    if (out_cols)   *out_cols   = extra->cols;
    return true;
}

ggml_backend_buffer_type_t get_buffer_type(ggml_backend_dev_t dev) {
    static ggml_backend_buffer_type buft = {
        /* .iface   = */ kAscBuftIface,
        /* .device  = */ dev,
        /* .context = */ nullptr,
    };
    buft.device = dev;
    return &buft;
}

ggml_backend_buffer_t create_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size) {
    if (ptr == nullptr || size == 0) {
        return nullptr;
    }
    auto * ctx = new AscBufferCtx();
    ctx->base  = ptr;
    ctx->size  = size;
    ctx->owned = false;
    return ggml_backend_buffer_init(get_buffer_type(dev), kAscBufIface, ctx, size);
}

bool is_ascendrc_buft(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == asc_buft_get_name;
}

}  // namespace ggml_ascendrc
