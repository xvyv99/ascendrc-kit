#include "ops.hpp"
#include "buffer.hpp"
#include "context.hpp"
#include "ggml-impl.h"

#include <asckit/asckit.h>
#include <cmath>
#include <cstring>

namespace ggml_ascendrc {

namespace {

static bool to_acl_dtype(ggml_type t, aclDataType * out) {
    switch (t) {
        case GGML_TYPE_F32: *out = ACL_FLOAT;   return true;
        case GGML_TYPE_F16: *out = ACL_FLOAT16; return true;
        case GGML_TYPE_I32: *out = ACL_INT32;   return true;
        case GGML_TYPE_I64: *out = ACL_INT64;   return true;
        default: return false;
    }
}

static bool is_f32_or_f16(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16;
}

static bool to_kquant_kind(ggml_type t, asckit_kquant_kind_t * out) {
    switch (t) {
        case GGML_TYPE_Q4_K: *out = ASCKIT_KQUANT_Q4_K; return true;
        case GGML_TYPE_Q5_K: *out = ASCKIT_KQUANT_Q5_K; return true;
        case GGML_TYPE_Q6_K: *out = ASCKIT_KQUANT_Q6_K; return true;
        default: return false;
    }
}

static bool is_valid_ewise_broadcast(const ggml_tensor * a, const ggml_tensor * b,
                                     int64_t * out_rows, int64_t * out_cols,
                                     int64_t * out_brows, int64_t * out_bcols) {
    if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b)) {
        return false;
    }
    const int64_t ne_a = ggml_nelements(a);
    const int64_t ne_b = ggml_nelements(b);
    if (ne_a == 0 || ne_b == 0) {
        return false;
    }
    if (ne_a == ne_b && ggml_are_same_shape(a, b)) {
        if (out_rows)  *out_rows  = ggml_nrows(a);
        if (out_cols)  *out_cols  = a->ne[0];
        if (out_brows) *out_brows = ggml_nrows(b);
        if (out_bcols) *out_bcols = b->ne[0];
        return true;
    }
    if (ne_b == 1) {
        if (out_rows)  *out_rows  = ggml_nrows(a);
        if (out_cols)  *out_cols  = a->ne[0];
        if (out_brows) *out_brows = 1;
        if (out_bcols) *out_bcols = 1;
        return true;
    }
    if (b->ne[0] == a->ne[0] && b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1) {
        if (out_rows)  *out_rows  = ggml_nrows(a);
        if (out_cols)  *out_cols  = a->ne[0];
        if (out_brows) *out_brows = 1;
        if (out_bcols) *out_bcols = b->ne[0];
        return true;
    }
    if (a->ne[0] == b->ne[0] && a->ne[1] == b->ne[1] &&
        b->ne[2] == 1 && b->ne[3] == 1 &&
        a->ne[2] >= 1 && a->ne[3] >= 1) {
        if (out_rows)  *out_rows  = a->ne[2] * a->ne[3];
        if (out_cols)  *out_cols  = a->ne[0] * a->ne[1];
        if (out_brows) *out_brows = 1;
        if (out_bcols) *out_bcols = b->ne[0] * b->ne[1];
        return true;
    }
    if (b->ne[0] == 1 && ggml_nrows(b) == ggml_nrows(a) &&
        a->ne[1] == b->ne[1] && a->ne[2] == b->ne[2] && a->ne[3] == b->ne[3]) {
        if (out_rows)  *out_rows  = ggml_nrows(a);
        if (out_cols)  *out_cols  = a->ne[0];
        if (out_brows) *out_brows = ggml_nrows(b);
        if (out_bcols) *out_bcols = 1;
        return true;
    }
    return false;
}

static bool is_mul_mat_supported(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (src0 == nullptr || src1 == nullptr || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    if (K <= 0 || N <= 0 || M <= 0 || src1->ne[0] != K) {
        return false;
    }
    if (src0->ne[2] <= 0 || src0->ne[3] <= 0 ||
        (src1->ne[2] % src0->ne[2]) != 0 ||
        (src1->ne[3] % src0->ne[3]) != 0) {
        return false;
    }

    if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32) {
        return is_packable_f16_nz128(src0) &&
               src1->ne[2] == 1 && src1->ne[3] == 1 &&
               src1->nb[0] == sizeof(float) &&
               (M == 1 || src1->nb[1] == static_cast<size_t>(K) * sizeof(float));
    }

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        return src0->ne[2] == 1 && src0->ne[3] == 1 &&
               src1->ne[2] == 1 && src1->ne[3] == 1 &&
               ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
               (K % 64) == 0 && K <= 4096 &&
               (M <= 16 || ((static_cast<size_t>(M) * K + static_cast<size_t>(N) * K) * sizeof(aclFloat16) <= (32u << 20)));
    }

    if (src0->type == GGML_TYPE_F16 && (src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32)) {
        const size_t s0_sz = sizeof(aclFloat16);
        const size_t s1_sz = ggml_type_size(src1->type);
        if (src0->nb[0] != s0_sz || src1->nb[0] != s1_sz) {
            return false;
        }
        const bool s0_row_ok = (N == 1 || src0->nb[1] == static_cast<size_t>(K) * s0_sz);
        const bool s1_row_ok = (M == 1 || src1->nb[1] == static_cast<size_t>(K) * s1_sz);
        if (s0_row_ok && s1_row_ok) {
            return true;
        }
        // Also support permuted KV/Q views (e.g. kq = K_cache @ Q in build_attn_mha:
        // K_cache has nb=[2, 2048, 256], Q has nb=[4, 8192, 512]) by packing via asckit_core_cont_4d.
        const size_t s0_bytes = static_cast<size_t>(K) * static_cast<size_t>(N) *
                                static_cast<size_t>(src0->ne[2]) * static_cast<size_t>(src0->ne[3]) * s0_sz;
        const size_t s1_bytes = static_cast<size_t>(K) * static_cast<size_t>(M) *
                                static_cast<size_t>(src1->ne[2]) * static_cast<size_t>(src1->ne[3]) * s1_sz;
        if (!s0_row_ok && s0_bytes > (32u << 20)) return false;
        if (!s1_row_ok && s1_bytes > (32u << 20)) return false;
        return src1->type == GGML_TYPE_F32;
    }

    if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32) {
        return src0->ne[2] == 1 && src0->ne[3] == 1 &&
               src0->view_src == nullptr && ggml_is_contiguous(src0) &&
               (K % 32) == 0 &&
               src1->nb[0] == sizeof(float) &&
               (M == 1 || src1->nb[1] == static_cast<size_t>(K) * sizeof(float));
    }

    if (src0->type == GGML_TYPE_Q4_0 && src1->type == GGML_TYPE_F32) {
        return is_packable_q4_0_nz128(src0) &&
               src0->ne[2] == 1 &&
               src1->ne[2] == 1 && src1->ne[3] == 1 &&
               src1->nb[0] == sizeof(float) &&
               (M == 1 || src1->nb[1] == static_cast<size_t>(K) * sizeof(float));
    }

    asckit_kquant_kind_t kq_kind = ASCKIT_KQUANT_Q4_K;
    if (to_kquant_kind(src0->type, &kq_kind) && src1->type == GGML_TYPE_F32) {
        return src0->ne[2] == 1 && src0->ne[3] == 1 &&
               src1->ne[2] == 1 && src1->ne[3] == 1 &&
               src0->view_src == nullptr && ggml_is_contiguous(src0) &&
               (K % 256) == 0 &&
               src1->nb[0] == sizeof(float) &&
               (M == 1 || src1->nb[1] == static_cast<size_t>(K) * sizeof(float));
    }

    return false;
}

static asckit_status_t check_status(AscendRCContext * ctx, asckit_status_t st, const char * opname) {
    if (st != ASCKIT_OK) {
        GGML_LOG_ERROR("AscendRC: %s failed: %s (%s)\n",
                       opname, asckit_status_str(st), asckit_ctx_get_last_error(ctx->raw()));
    }
    return st;
}

static asckit_status_t run_mul_mat(AscendRCContext * ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    const int64_t ne02 = src0->ne[2], ne03 = src0->ne[3];
    const int64_t ne12 = src1->ne[2], ne13 = src1->ne[3];
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    // Exact FP32 linear weights (e.g. Qwen4 ffn_moe_logits [2048, 256] & shared_expert_gate [2048, 1]).
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) {
        const auto * A = static_cast<const float *>(src1->data);
        const auto * B = static_cast<const float *>(src0->data);
        auto * C       = static_cast<float *>(dst->data);
        if (M <= 16) {
            return asckit_llm_gemv_f32_f32(ctx->raw(), M, N, K, A, B, C);
        }
        const size_t a16_bytes = align_up(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
        const size_t b16_bytes = align_up(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
        auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(a16_bytes + b16_bytes));
        auto * a_f16   = reinterpret_cast<aclFloat16 *>(scratch);
        auto * b_f16   = reinterpret_cast<aclFloat16 *>(scratch + a16_bytes);
        auto st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16, ACL_FLOAT16, M * K);
        if (st != ASCKIT_OK) return st;
        st = asckit_core_cast(ctx->raw(), B, ACL_FLOAT, b_f16, ACL_FLOAT16, N * K);
        if (st != ASCKIT_OK) return st;
        return asckit_core_gemm_f16(ctx->raw(), M, N, K,
                                    a_f16, ASCKIT_NO_TRANS,
                                    b_f16, ASCKIT_TRANS,
                                    C, ACL_FLOAT, 1.0f, 0.0f);
    }

    // Opt-in load-time aggressive dense Q4_0 i4nz quantization (GGML_ASCENDRC_DENSE_Q4={1,2,3}).
    if (src1->type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        const uint8_t *    dq4_qs = nullptr;
        const aclFloat16 * dq4_sc = nullptr;
        const int8_t *     t_qs   = nullptr;
        const aclFloat16 * t_sc   = nullptr;
        int64_t n_main = 0, rows = 0, cols = 0;
        if (get_dense_q4_ptrs(src0, &dq4_qs, &dq4_sc, &n_main, &t_qs, &t_sc, &rows, &cols)) {
            const auto * A = static_cast<const float *>(src1->data);
            auto * C       = static_cast<float *>(dst->data);
            const int64_t n_tail = N - n_main;
            if (M == 1) {
                auto st = asckit_quant_gemv_q4_i4nz(ctx->raw(), 1, n_main, K, A, dq4_qs, dq4_sc, C);
                if (st != ASCKIT_OK || n_tail == 0) return st;
                return asckit_quant_gemm_q8_planar(ctx->raw(), 1, n_tail, K, A, t_qs, t_sc, C + n_main);
            }
            if (n_tail == 0) {
                const int64_t m128 = (M / 128) * 128;
                int64_t m0 = 0;
                if (m128 > 0) {
                    const size_t a16_bytes = align_up(static_cast<size_t>(m128) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
                    if (a16_bytes <= (16u << 20)) {
                        auto * a_f16 = static_cast<aclFloat16 *>(ctx->ensure_scratch(a16_bytes));
                        auto st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16, ACL_FLOAT16, m128 * K);
                        if (st != ASCKIT_OK) return st;
                        st = asckit_quant_gemm_q4_i4nz_f16(ctx->raw(), m128, n_main, K, a_f16, dq4_qs, dq4_sc, C);
                        if (st != ASCKIT_OK) return st;
                        m0 = m128;
                    }
                }
                if (m0 < M) {
                    const int64_t rem = M - m0;
                    if (K <= 4096 && (N % 128) == 0 && (K % 1024) == 0) {
                        for (; m0 < M; m0 += 16) {
                            const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                            auto st = asckit_quant_gemv_q4_i4nz(ctx->raw(), mb, n_main, K, A + m0 * K, dq4_qs, dq4_sc, C + m0 * N);
                            if (st != ASCKIT_OK) return st;
                        }
                        return ASCKIT_OK;
                    }
                    const size_t b16_bytes = align_up(static_cast<size_t>(n_main) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
                    if (rem > 1 && b16_bytes <= (64u << 20)) {
                        auto * b_f16 = static_cast<aclFloat16 *>(ctx->ensure_scratch(b16_bytes));
                        auto st = asckit_quant_dequant_q4_i4nz(ctx->raw(), n_main * K, dq4_qs, dq4_sc, b_f16);
                        if (st != ASCKIT_OK) return st;
                        for (; m0 < M; m0 += 16) {
                            const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                            st = (mb == 1)
                                ? asckit_quant_gemv_q4_i4nz(ctx->raw(), 1, n_main, K, A + m0 * K, dq4_qs, dq4_sc, C + m0 * N)
                                : asckit_core_gemv_f16_nz128(ctx->raw(), mb, n_main, K, A + m0 * K, b_f16, C + m0 * N);
                            if (st != ASCKIT_OK) return st;
                        }
                    } else {
                        for (; m0 < M; ++m0) {
                            auto st = asckit_quant_gemv_q4_i4nz(ctx->raw(), 1, n_main, K, A + m0 * K, dq4_qs, dq4_sc, C + m0 * N);
                            if (st != ASCKIT_OK) return st;
                        }
                    }
                }
                return ASCKIT_OK;
            }
            // n_tail > 0 (e.g. Qwen4 hc_*_down_inject N=260, n_main=256, n_tail=4):
            // For M >= 4, run batched Q4 Cube/FP16 GEMM for n_main and Q8 tail into scratch,
            // then merge with a single stream concat_4d (zero host sync!).
            if (M >= 4) {
                const size_t c_main_bytes = align_up(static_cast<size_t>(M) * static_cast<size_t>(n_main) * sizeof(float), kAlign);
                const size_t c_tail_bytes = align_up(static_cast<size_t>(M) * static_cast<size_t>(n_tail) * sizeof(float), kAlign);
                const int64_t m128 = (M / 128) * 128;
                const size_t a16_bytes = (m128 > 0)
                    ? align_up(static_cast<size_t>(m128) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign) : 0;
                const size_t b16_bytes = (M > m128 && (M - m128) > 1)
                    ? align_up(static_cast<size_t>(n_main) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign) : 0;
                if (a16_bytes <= (16u << 20) && b16_bytes <= (32u << 20)) {
                    auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(c_main_bytes + c_tail_bytes + a16_bytes + b16_bytes));
                    auto * c_main  = reinterpret_cast<float *>(scratch);
                    auto * c_tail  = reinterpret_cast<float *>(scratch + c_main_bytes);
                    auto * a_f16   = reinterpret_cast<aclFloat16 *>(scratch + c_main_bytes + c_tail_bytes);
                    auto * b_f16   = reinterpret_cast<aclFloat16 *>(scratch + c_main_bytes + c_tail_bytes + a16_bytes);
                    int64_t m0 = 0;
                    if (m128 > 0) {
                        auto st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16, ACL_FLOAT16, m128 * K);
                        if (st != ASCKIT_OK) return st;
                        st = asckit_quant_gemm_q4_i4nz_f16(ctx->raw(), m128, n_main, K, a_f16, dq4_qs, dq4_sc, c_main);
                        if (st != ASCKIT_OK) return st;
                        m0 = m128;
                    }
                    if (m0 < M) {
                        const int64_t rem = M - m0;
                        if (rem > 1) {
                            auto st = asckit_quant_dequant_q4_i4nz(ctx->raw(), n_main * K, dq4_qs, dq4_sc, b_f16);
                            if (st != ASCKIT_OK) return st;
                            for (; m0 < M; m0 += 16) {
                                const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                                st = (mb == 1)
                                    ? asckit_quant_gemv_q4_i4nz(ctx->raw(), 1, n_main, K, A + m0 * K, dq4_qs, dq4_sc, c_main + m0 * n_main)
                                    : asckit_core_gemv_f16_nz128(ctx->raw(), mb, n_main, K, A + m0 * K, b_f16, c_main + m0 * n_main);
                                if (st != ASCKIT_OK) return st;
                            }
                        } else {
                            auto st = asckit_quant_gemv_q4_i4nz(ctx->raw(), 1, n_main, K, A + m0 * K, dq4_qs, dq4_sc, c_main + m0 * n_main);
                            if (st != ASCKIT_OK) return st;
                        }
                    }
                    for (int64_t mt = 0; mt < M; mt += 16) {
                        const int64_t mb = (M - mt < 16) ? (M - mt) : 16;
                        auto st = asckit_quant_gemm_q8_planar_ldc(ctx->raw(), mb, n_tail, K, n_tail, A + mt * K, t_qs, t_sc, c_tail + mt * n_tail);
                        if (st != ASCKIT_OK) return st;
                    }
                    const int64_t a_ne[4] = { n_main, M, 1, 1 };
                    const int64_t b_ne[4] = { n_tail, M, 1, 1 };
                    return asckit_core_concat_4d(ctx->raw(), ACL_FLOAT, c_main, a_ne, c_tail, b_ne, C, 0);
                }
            }
            for (int64_t m0 = 0; m0 < M; ++m0) {
                auto st = asckit_quant_gemv_q4_i4nz(ctx->raw(), 1, n_main, K, A + m0 * K, dq4_qs, dq4_sc, C + m0 * N);
                if (st != ASCKIT_OK) return st;
            }
            for (int64_t m0 = 0; m0 < M; m0 += 16) {
                const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                auto st = asckit_quant_gemm_q8_planar_ldc(ctx->raw(), mb, n_tail, K, N, A + m0 * K, t_qs, t_sc, C + m0 * N + n_main);
                if (st != ASCKIT_OK) return st;
            }
            return ASCKIT_OK;
        }
    }

    // Lossless INT8 Cube fast paths for Q5_K (compact 48 KB/half or i8nz-affine) and Q6_K (i8nz-s16)!
    if (src0->type == GGML_TYPE_Q5_K && src1->type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        const uint8_t *    b_qs_c = nullptr;
        const aclFloat16 * b_sc_c = nullptr;
        const aclFloat16 * b_mn_c = nullptr;
        int64_t rows = 0, cols = 0;
        if (get_q5k_compact_ptrs(src0, &b_qs_c, &b_sc_c, &b_mn_c, &rows, &cols)) {
            const auto * A = static_cast<const float *>(src1->data);
            auto * C       = static_cast<float *>(dst->data);
            if (M == 1) {
                return asckit_ggml_gemv_q5k_compact(ctx->raw(), N, K, A, b_qs_c, b_sc_c, b_mn_c, C);
            }
            for (int64_t m0 = 0; m0 < M; m0 += 16) {
                const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                auto st = asckit_ggml_gemm_q5k_compact_m16(ctx->raw(), mb, N, K, A + m0 * K, b_qs_c, b_sc_c, b_mn_c, C + m0 * N);
                if (st != ASCKIT_OK) return st;
            }
            return ASCKIT_OK;
        }
        const int8_t *     b_qs = nullptr;
        const aclFloat16 * b_sc = nullptr;
        const aclFloat16 * b_mn = nullptr;
        if (get_q5k_i8nz_ptrs(src0, &b_qs, &b_sc, &b_mn, &rows, &cols)) {
            const auto * A = static_cast<const float *>(src1->data);
            auto * C       = static_cast<float *>(dst->data);
            if (M == 1) {
                return asckit_quant_gemv_q5k_i8nz(ctx->raw(), N, K, A, b_qs, b_sc, b_mn, C);
            }
            const size_t a16_bytes = align_up(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
            const size_t b16_bytes = align_up(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
            if (a16_bytes <= (16u << 20) && b16_bytes <= (64u << 20)) {
                auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(a16_bytes + b16_bytes));
                auto * a_f16   = reinterpret_cast<aclFloat16 *>(scratch);
                auto * b_f16   = reinterpret_cast<aclFloat16 *>(scratch + a16_bytes);
                auto st = asckit_quant_dequant_q5k_i8nz_f16(ctx->raw(), N, K, b_qs, b_sc, b_mn, b_f16);
                if (st != ASCKIT_OK) return st;
                st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16, ACL_FLOAT16, M * K);
                if (st != ASCKIT_OK) return st;
                return asckit_core_gemm_f16(ctx->raw(), M, N, K,
                                            a_f16, ASCKIT_NO_TRANS,
                                            b_f16, ASCKIT_TRANS,
                                            C, ACL_FLOAT, 1.0f, 0.0f);
            }
            for (int64_t m = 0; m < M; ++m) {
                auto st = asckit_quant_gemv_q5k_i8nz(ctx->raw(), N, K, A + m * K, b_qs, b_sc, b_mn, C + m * N);
                if (st != ASCKIT_OK) return st;
            }
            return ASCKIT_OK;
        }
    }
    if (src0->type == GGML_TYPE_Q6_K && src1->type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        const int8_t *     b_qs = nullptr;
        const aclFloat16 * b_sc = nullptr;
        int64_t rows = 0, cols = 0;
        if (get_q6k_i8nz_ptrs(src0, &b_qs, &b_sc, &rows, &cols)) {
            const auto * A = static_cast<const float *>(src1->data);
            auto * C       = static_cast<float *>(dst->data);
            if (M == 1) {
                return asckit_quant_gemv_q6k_i8nz_s16(ctx->raw(), N, K, A, b_qs, b_sc, C);
            }
            const size_t a16_bytes = align_up(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
            const size_t b16_bytes = align_up(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
            if (a16_bytes <= (16u << 20) && b16_bytes <= (64u << 20)) {
                auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(a16_bytes + b16_bytes));
                auto * a_f16   = reinterpret_cast<aclFloat16 *>(scratch);
                auto * b_f16   = reinterpret_cast<aclFloat16 *>(scratch + a16_bytes);
                auto st = asckit_quant_dequant_q6k_i8nz_f16(ctx->raw(), N, K, b_qs, b_sc, b_f16);
                if (st != ASCKIT_OK) return st;
                st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16, ACL_FLOAT16, M * K);
                if (st != ASCKIT_OK) return st;
                return asckit_core_gemm_f16(ctx->raw(), M, N, K,
                                            a_f16, ASCKIT_NO_TRANS,
                                            b_f16, ASCKIT_TRANS,
                                            C, ACL_FLOAT, 1.0f, 0.0f);
            }
            if (M <= 16) {
                return asckit_quant_gemm_q6k_i8nz_s16_m16(ctx->raw(), M, N, K, A, b_qs, b_sc, C);
            }
            for (int64_t m0 = 0; m0 < M; m0 += 16) {
                const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                auto st = asckit_quant_gemm_q6k_i8nz_s16_m16(ctx->raw(), mb, N, K, A + m0 * K, b_qs, b_sc, C + m0 * N);
                if (st != ASCKIT_OK) return st;
            }
            return ASCKIT_OK;
        }
    }

    // K-quant weights (Q4_K / Q5_K / Q6_K): prefer planar 1D-burst path (10x-15x faster!).
    asckit_kquant_kind_t kq_kind = ASCKIT_KQUANT_Q4_K;
    if (to_kquant_kind(src0->type, &kq_kind) && src1->type == GGML_TYPE_F32) {
        const auto * A = static_cast<const float *>(src1->data);
        auto * C       = static_cast<float *>(dst->data);
        const AscTensorExtra * kqe = nullptr;
        const bool has_planar = get_kquant_planar_ptrs(src0, &kqe);
        if (M <= 4) {
            return has_planar
                ? asckit_ggml_gemv_kquant_planar_f32(ctx->raw(), kq_kind, M, N, K, A,
                                                     kqe->kq_qs, kqe->kq_qh, kqe->kq_sc,
                                                     kqe->kq_mn, kqe->kq_d, kqe->kq_ndm, C)
                : asckit_ggml_gemv_kquant_f32(ctx->raw(), kq_kind, M, N, K, A, src0->data, C);
        }
        const size_t a16_bytes = align_up(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
        const size_t b16_bytes = align_up(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
        if (a16_bytes <= (16u << 20) && b16_bytes <= (48u << 20)) {
            auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(a16_bytes + b16_bytes));
            auto * a_f16   = reinterpret_cast<aclFloat16 *>(scratch);
            auto * b_f16   = reinterpret_cast<aclFloat16 *>(scratch + a16_bytes);
            auto st = has_planar
                ? asckit_ggml_dequant_kquant_planar_f16(ctx->raw(), kq_kind, N, K,
                                                        kqe->kq_qs, kqe->kq_qh, kqe->kq_sc,
                                                        kqe->kq_mn, kqe->kq_d, kqe->kq_ndm, b_f16)
                : asckit_ggml_dequant_kquant_f16(ctx->raw(), kq_kind, N, K, src0->data, b_f16);
            if (st != ASCKIT_OK) return st;
            st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16, ACL_FLOAT16, M * K);
            if (st != ASCKIT_OK) return st;
            return asckit_core_gemm_f16(ctx->raw(), M, N, K,
                                        a_f16, ASCKIT_NO_TRANS,
                                        b_f16, ASCKIT_TRANS,
                                        C, ACL_FLOAT, 1.0f, 0.0f);
        }
        return has_planar
            ? asckit_ggml_gemv_kquant_planar_f32(ctx->raw(), kq_kind, M, N, K, A,
                                                 kqe->kq_qs, kqe->kq_qh, kqe->kq_sc,
                                                 kqe->kq_mn, kqe->kq_d, kqe->kq_ndm, C)
            : asckit_ggml_gemv_kquant_f32(ctx->raw(), kq_kind, M, N, K, A, src0->data, C);
    }

    // Q4_0 nibble-paired i4nz-slab1024 linear weights (0.5625 B/weight!)
    if (src0->type == GGML_TYPE_Q4_0 && src1->type == GGML_TYPE_F32) {
        const uint8_t *    b_qs = nullptr;
        const aclFloat16 * b_sc = nullptr;
        int64_t rows = 0, cols = 0;
        if (ne12 != 1 || ne13 != 1 || !get_q4_0_nz128_ptrs(src0, &b_qs, &b_sc, &rows, &cols)) {
            return ASCKIT_ERR_UNSUPPORTED;
        }
        const auto * A = static_cast<const float *>(src1->data);
        auto * C       = static_cast<float *>(dst->data);
        if (M == 1) {
            return asckit_quant_gemv_q4_i4nz(ctx->raw(), 1, N, K, A, b_qs, b_sc, C);
        }
        const int64_t m128 = (M / 128) * 128;
        int64_t m0 = 0;
        if (m128 > 0 && (N % 128) == 0 && (K % 1024) == 0) {
            const size_t a16_bytes = align_up(static_cast<size_t>(m128) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
            if (a16_bytes <= (16u << 20)) {
                auto * a_f16 = static_cast<aclFloat16 *>(ctx->ensure_scratch(a16_bytes));
                auto st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16, ACL_FLOAT16, m128 * K);
                if (st != ASCKIT_OK) return st;
                st = asckit_quant_gemm_q4_i4nz_f16(ctx->raw(), m128, N, K, a_f16, b_qs, b_sc, C);
                if (st != ASCKIT_OK) return st;
                m0 = m128;
            }
        }
        if (m0 < M) {
            const int64_t rem = M - m0;
            const size_t b16_bytes = align_up(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
            if (rem > 1 && b16_bytes <= (32u << 20)) {
                auto * b_f16 = static_cast<aclFloat16 *>(ctx->ensure_scratch(b16_bytes));
                auto st = asckit_quant_dequant_q4_i4nz(ctx->raw(), N * K, b_qs, b_sc, b_f16);
                if (st != ASCKIT_OK) return st;
                for (; m0 < M; m0 += 16) {
                    const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                    st = (mb == 1)
                        ? asckit_quant_gemv_q4_i4nz(ctx->raw(), 1, N, K, A + m0 * K, b_qs, b_sc, C + m0 * N)
                        : asckit_core_gemv_f16_nz128(ctx->raw(), mb, N, K, A + m0 * K, b_f16, C + m0 * N);
                    if (st != ASCKIT_OK) return st;
                }
            } else {
                for (; m0 < M; ++m0) {
                    auto st = asckit_quant_gemv_q4_i4nz(ctx->raw(), 1, N, K, A + m0 * K, b_qs, b_sc, C + m0 * N);
                    if (st != ASCKIT_OK) return st;
                }
            }
        }
        return ASCKIT_OK;
    }

    // Q8_0 linear weights: C[M, N] = A[M, K] * dequant(B_qs, B_scales)^T
    if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32) {
        const int8_t *     b_qs = nullptr;
        const aclFloat16 * b_sc = nullptr;
        int64_t rows = 0, cols = 0;

        // Fast NZ128-slab1024 Q8_0 path (1D linear GM->UB DMA + 1-shot 64KB UB->L1 + Cube Mmad!).
        if (ne12 == 1 && ne13 == 1 && get_q8_0_nz128_ptrs(src0, &b_qs, &b_sc, &rows, &cols)) {
            const auto * A = static_cast<const float *>(src1->data);
            auto * C       = static_cast<float *>(dst->data);
            int64_t m0 = 0;
            const int64_t m128 = (M / 128) * 128;
            if (m128 > 0 && (N % 128) == 0 && (K % 1024) == 0) {
                const size_t a16_bytes = align_up(static_cast<size_t>(m128) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
                if (a16_bytes <= (16u << 20)) {
                    auto * a_f16 = static_cast<aclFloat16 *>(ctx->ensure_scratch(a16_bytes));
                    auto st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16, ACL_FLOAT16, m128 * K);
                    if (st != ASCKIT_OK) return st;
                    st = asckit_quant_gemm_q8_i8nz_f16(ctx->raw(), m128, N, K, a_f16, b_qs, b_sc, C);
                    if (st != ASCKIT_OK) return st;
                    m0 = m128;
                }
            }
            for (; m0 < M; m0 += 16) {
                const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                auto st = (mb == 1)
                    ? asckit_quant_gemv_q8_i8nz(ctx->raw(), 1, N, K, A + m0 * K, b_qs, b_sc, C + m0 * N)
                    : asckit_quant_gemm_q8_i8nz_k8192_m16(ctx->raw(), mb, N, K, A + m0 * K, b_qs, b_sc, C + m0 * N);
                if (st != ASCKIT_OK) return st;
            }
            return ASCKIT_OK;
        }

        // Fast i8nz-s256 Q8_0 path (e.g. Qwen4 hc_*_up [256, 8192]: 0.42ms -> 0.054ms!).
        if (ne12 == 1 && ne13 == 1 && get_q8_0_s256_ptrs(src0, &b_qs, &b_sc, &rows, &cols)) {
            const auto * A = static_cast<const float *>(src1->data);
            auto * C       = static_cast<float *>(dst->data);
            if (M == 1) {
                return asckit_quant_gemv_q8_i8nz_s256(ctx->raw(), N, K, A, b_qs, b_sc, C);
            }
            if (M >= 32) {
                const size_t a16_bytes = align_up(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
                const size_t b16_bytes = align_up(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
                if (a16_bytes <= (16u << 20) && b16_bytes <= (32u << 20)) {
                    auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(a16_bytes + b16_bytes));
                    auto * a_f16   = reinterpret_cast<aclFloat16 *>(scratch);
                    auto * b_f16   = reinterpret_cast<aclFloat16 *>(scratch + a16_bytes);
                    auto st = asckit_quant_dequant_q8_i8nz_s256(ctx->raw(), N, K, b_qs, b_sc, b_f16);
                    if (st != ASCKIT_OK) return st;
                    st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16, ACL_FLOAT16, M * K);
                    if (st != ASCKIT_OK) return st;
                    return asckit_core_gemm_f16(ctx->raw(), M, N, K,
                                                a_f16, ASCKIT_NO_TRANS,
                                                b_f16, ASCKIT_TRANS,
                                                C, ACL_FLOAT, 1.0f, 0.0f);
                }
            }
            for (int64_t m0 = 0; m0 < M; m0 += 16) {
                const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                auto st = asckit_quant_gemm_q8_i8nz_s256_m16(ctx->raw(), mb, N, K, A + m0 * K, b_qs, b_sc, C + m0 * N);
                if (st != ASCKIT_OK) return st;
            }
            return ASCKIT_OK;
        }

        // Fast i8nz-k8192 + tail Q8_0 path (e.g. Qwen4 hc_*_down_inject [260, 8192]: 0.31ms -> ~0.08ms!).
        if (ne12 == 1 && ne13 == 1 && get_q8_0_k8192_tail_ptrs(src0, &b_qs, &b_sc, &rows, &cols)) {
            const auto * A = static_cast<const float *>(src1->data);
            auto * C       = static_cast<float *>(dst->data);
            const int64_t n_main = (N / 128) * 128;
            const int64_t n_tail = N - n_main;
            if (M == 1) {
                auto st = asckit_quant_gemv_q8_i8nz_k8192(ctx->raw(), n_main, K, A, b_qs, b_sc, C);
                if (st != ASCKIT_OK) return st;
                if (n_tail > 0) {
                    st = asckit_quant_gemm_q8_planar(
                        ctx->raw(), 1, n_tail, K, A,
                        b_qs + static_cast<size_t>(n_main) * static_cast<size_t>(K),
                        b_sc + static_cast<size_t>(n_main) * static_cast<size_t>(K / 32),
                        C + n_main);
                    if (st != ASCKIT_OK) return st;
                }
                return ASCKIT_OK;
            }
            if (n_tail == 0) {
                for (int64_t m0 = 0; m0 < M; m0 += 16) {
                    const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                    auto st = asckit_quant_gemm_q8_i8nz_k8192_m16(ctx->raw(), mb, n_main, K, A + m0 * K, b_qs, b_sc, C + m0 * N);
                    if (st != ASCKIT_OK) return st;
                }
            } else {
                // n_main < N (e.g. Qwen4 hc_*_down_inject N=260, n_main=256, n_tail=4):
                // Use k8192_m16_ldc + gemm_q8_planar_ldc so weight slab is read once across M<=16!
                for (int64_t m0 = 0; m0 < M; m0 += 16) {
                    const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                    auto st = asckit_quant_gemm_q8_i8nz_k8192_m16_ldc(ctx->raw(), mb, n_main, K, N, A + m0 * K, b_qs, b_sc, C + m0 * N);
                    if (st != ASCKIT_OK) return st;
                    st = asckit_quant_gemm_q8_planar_ldc(
                        ctx->raw(), mb, n_tail, K, N, A + m0 * K,
                        b_qs + static_cast<size_t>(n_main) * static_cast<size_t>(K),
                        b_sc + static_cast<size_t>(n_main) * static_cast<size_t>(K / 32),
                        C + m0 * N + n_main);
                    if (st != ASCKIT_OK) return st;
                }
            }
            return ASCKIT_OK;
        }

        if (!get_q8_0_planar_ptrs(src0, &b_qs, &b_sc, &rows, &cols)) {
            return ASCKIT_ERR_UNSUPPORTED;
        }
        // Fast prefill path: vectorized Q8_0 -> FP16 dequant once + FP32->FP16 A cast once
        // + peak fast128 Cube GEMM (replaces scalar dequant inside gemm_q8).
        const size_t a16_bytes = align_up(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
        const size_t b16_bytes = align_up(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
        const bool use_fast_deq = (M >= 32) && (ne12 == 1) && (ne13 == 1) &&
                                  (b16_bytes <= (24u << 20)) && (a16_bytes <= (16u << 20));
        if (use_fast_deq) {
            auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(a16_bytes + b16_bytes));
            auto * a_f16   = reinterpret_cast<aclFloat16 *>(scratch);
            auto * b_f16   = reinterpret_cast<aclFloat16 *>(scratch + a16_bytes);
            auto st = asckit_quant_dequant_q8_planar(ctx->raw(), N * K, b_qs, b_sc, b_f16);
            if (st != ASCKIT_OK) return st;
            st = asckit_core_cast(ctx->raw(), src1->data, ACL_FLOAT, a_f16, ACL_FLOAT16, M * K);
            if (st != ASCKIT_OK) return st;
            return asckit_core_gemm_f16(ctx->raw(), M, N, K,
                                   a_f16, ASCKIT_NO_TRANS,
                                   b_f16, ASCKIT_TRANS,
                                   dst->data, ACL_FLOAT, 1.0f, 0.0f);
        }
        // Batched GQA attention decode fast path is below (F16 x F32 path).
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                const auto * A = reinterpret_cast<const float *>(
                    static_cast<const uint8_t *>(src1->data) + i12 * src1->nb[2] + i13 * src1->nb[3]);
                auto * C = reinterpret_cast<float *>(
                    static_cast<uint8_t *>(dst->data) + i12 * dst->nb[2] + i13 * dst->nb[3]);
                auto st = asckit_quant_gemm_q8_planar(ctx->raw(), M, N, K, A, b_qs, b_sc, C);
                if (st != ASCKIT_OK) return st;
            }
        }
        return ASCKIT_OK;
    }

    // If a synthetic test uploaded an F16 src1 matching NZ128 shape (e.g. test-backend-ops),
    // unpack it back to ND in scratch before GEMM.
    const aclFloat16 * src1_f16_nd = (src1->type == GGML_TYPE_F16)
        ? static_cast<const aclFloat16 *>(src1->data) : nullptr;
    if (src1->type == GGML_TYPE_F16 && is_packed_f16_nz128(src1)) {
        const size_t bytes = ggml_nbytes(src1);
        auto * tmp = static_cast<aclFloat16 *>(ctx->ensure_scratch(bytes));
        auto st = asckit_core_unpack_f16_nz128(
            src1->ne[1], src1->ne[0], static_cast<const aclFloat16 *>(src1->data), tmp);
        if (st != ASCKIT_OK) return st;
        src1_f16_nd = tmp;
    }

    // Fast path for pre-packed NZ128-slab1024 FP16 (or BF16->FP16) weights.
    if ((src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        is_packed_f16_nz128(src0) &&
        (M == 1 || src1->nb[1] == static_cast<size_t>(K) * ggml_type_size(src1->type))) {
        const auto * B = static_cast<const aclFloat16 *>(src0->data);
        auto * C       = static_cast<float *>(dst->data);
        int64_t m0 = 0;
        const int64_t m128 = (M / 128) * 128;
        if (src1->type == GGML_TYPE_F32) {
            const auto * A = static_cast<const float *>(src1->data);
            if (m128 > 0) {
                const size_t a16_bytes = align_up(static_cast<size_t>(m128) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign);
                auto * a_f16 = static_cast<aclFloat16 *>(ctx->ensure_scratch(a16_bytes));
                auto st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16, ACL_FLOAT16, m128 * K);
                if (st != ASCKIT_OK) return st;
                st = asckit_core_gemm_f16_nz128(ctx->raw(), m128, N, K, a_f16, B, C);
                if (st != ASCKIT_OK) return st;
                m0 = m128;
            }
            for (; m0 < M; m0 += 16) {
                const int64_t mb = (M - m0 < 16) ? (M - m0) : 16;
                auto st = asckit_core_gemv_f16_nz128(ctx->raw(), mb, N, K, A + m0 * K, B, C + m0 * N);
                if (st != ASCKIT_OK) return st;
            }
            return ASCKIT_OK;
        }
        // src1 is F16
        const auto * A16 = src1_f16_nd;
        if (m128 > 0) {
            auto st = asckit_core_gemm_f16_nz128(ctx->raw(), m128, N, K, A16, B, C);
            if (st != ASCKIT_OK) return st;
            m0 = m128;
        }
        if (m0 < M) {
            const int64_t rem = M - m0;
            const size_t a32_bytes = align_up(static_cast<size_t>(rem) * static_cast<size_t>(K) * sizeof(float), kAlign);
            auto * a_f32 = static_cast<float *>(ctx->ensure_scratch(a32_bytes));
            auto st = asckit_core_cast(ctx->raw(), A16 + m0 * K, ACL_FLOAT16, a_f32, ACL_FLOAT, rem * K);
            if (st != ASCKIT_OK) return st;
            for (int64_t off = 0; off < rem; off += 16) {
                const int64_t mb = (rem - off < 16) ? (rem - off) : 16;
                st = asckit_core_gemv_f16_nz128(ctx->raw(), mb, N, K, a_f32 + off * K, B, C + (m0 + off) * N);
                if (st != ASCKIT_OK) return st;
            }
        }
        return ASCKIT_OK;
    }

    // Fast contiguous batched dot-product: N==1, any M (1..64), no broadcast (e.g. Qwen4 PLE depthwise conv).
    // Replaces thousands of single-element GEMV launches with 1-3 vectorized launches!
    if ((src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32) &&
        src1->type == GGML_TYPE_F32 &&
        N == 1 && ne02 == ne12 && ne03 == ne13 && ne12 * ne13 > 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
        const int64_t batch = ne12 * ne13;
        if (M > 1 && (K == 4 ? M <= 4096 : M <= 64) && K <= 64) {
            return asckit_llm_batched_dot_m_f32(
                ctx->raw(), K, M, batch, src0->type == GGML_TYPE_F16 ? 1 : 0,
                src0->data, static_cast<const float *>(src1->data), static_cast<float *>(dst->data));
        }
        if (M == 1) {
            const size_t elems  = static_cast<size_t>(batch) * static_cast<size_t>(K);
            const size_t bytes  = align_up(elems * sizeof(float), kAlign);
            const size_t total  = (src0->type == GGML_TYPE_F16) ? (2u * bytes) : bytes;
            if (total <= (64u << 20)) {
                auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(total));
                const float * w_f32 = static_cast<const float *>(src0->data);
                float * prod = reinterpret_cast<float *>(scratch);
                if (src0->type == GGML_TYPE_F16) {
                    auto * w_tmp = reinterpret_cast<float *>(scratch + bytes);
                    auto st = asckit_core_cast(ctx->raw(), src0->data, ACL_FLOAT16, w_tmp, ACL_FLOAT, static_cast<int64_t>(elems));
                    if (st != ASCKIT_OK) return st;
                    w_f32 = w_tmp;
                }
                auto st = asckit_core_ewise(ctx->raw(), ASCKIT_EWISE_MUL, ACL_FLOAT,
                                            w_f32, src1->data, prod, batch, K, batch, K);
                if (st != ASCKIT_OK) return st;
                return asckit_core_sum_rows_f32(ctx->raw(), batch, K, prod, static_cast<float *>(dst->data));
            }
        }
    }

    // Fast contiguous batched FP16xFP16 when strides match packed batch layout and no broadcast.
    if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 &&
        ne02 == ne12 && ne03 == ne13 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const int64_t batch = ne12 * ne13;
        return asckit_core_gemm_f16_batch(
            ctx->raw(), batch, M, N, K,
            src1_f16_nd, ASCKIT_NO_TRANS,
            static_cast<const aclFloat16 *>(src0->data), ASCKIT_TRANS,
            dst->data, ACL_FLOAT, 1.0f, 0.0f);
    }

    // Handle permuted F16 src0 (e.g. K_cache in build_attn_mha) and/or permuted F32 src1 (Q)
    // by materializing contiguous copies once into scratch.
    const bool need_cont_s0 = (src0->type == GGML_TYPE_F16) &&
                              (N > 1) && (src0->nb[1] != static_cast<size_t>(K) * sizeof(aclFloat16));
    const bool need_cont_s1 = (src0->type == GGML_TYPE_F16) && (src1->type == GGML_TYPE_F32) &&
                              (M > 1) && (src1->nb[1] != static_cast<size_t>(K) * sizeof(float));
    const size_t cont_s0_bytes = need_cont_s0
        ? align_up(static_cast<size_t>(K) * static_cast<size_t>(N) *
                   static_cast<size_t>(ne02) * static_cast<size_t>(ne03) * sizeof(aclFloat16), kAlign)
        : 0;
    const size_t cont_s1_bytes = need_cont_s1
        ? align_up(static_cast<size_t>(M) * static_cast<size_t>(K) *
                   static_cast<size_t>(ne12) * static_cast<size_t>(ne13) * sizeof(float), kAlign)
        : 0;
    const bool use_cast_a = (src0->type == GGML_TYPE_F16) && (src1->type == GGML_TYPE_F32) &&
                            (M >= 32) && ((static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(aclFloat16)) <= (16u << 20));
    const size_t a16_bytes = use_cast_a
        ? align_up(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(aclFloat16), kAlign)
        : 0;

    aclFloat16 * s0_cont       = nullptr;
    float *      s1_cont       = nullptr;
    aclFloat16 * a_f16_scratch = nullptr;
    if (cont_s0_bytes + cont_s1_bytes + a16_bytes > 0) {
        auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(cont_s0_bytes + cont_s1_bytes + a16_bytes));
        size_t off = 0;
        if (need_cont_s0) {
            s0_cont = reinterpret_cast<aclFloat16 *>(scratch + off);
            off += cont_s0_bytes;
            asckit_tensor_t st_t{};
            st_t.data   = src0->data;
            st_t.dtype  = ACL_FLOAT16;
            st_t.format = ACL_FORMAT_ND;
            st_t.ndim   = 4;
            for (int d = 0; d < 4; ++d) {
                st_t.ne[d] = src0->ne[d];
                st_t.nb[d] = src0->nb[d];
            }
            auto st = asckit_core_cont_4d(ctx->raw(), &st_t, s0_cont, ACL_FLOAT16);
            if (st != ASCKIT_OK) return st;
        }
        if (need_cont_s1) {
            s1_cont = reinterpret_cast<float *>(scratch + off);
            off += cont_s1_bytes;
            asckit_tensor_t st_t{};
            st_t.data   = src1->data;
            st_t.dtype  = ACL_FLOAT;
            st_t.format = ACL_FORMAT_ND;
            st_t.ndim   = 4;
            for (int d = 0; d < 4; ++d) {
                st_t.ne[d] = src1->ne[d];
                st_t.nb[d] = src1->nb[d];
            }
            auto st = asckit_core_cont_4d(ctx->raw(), &st_t, s1_cont, ACL_FLOAT);
            if (st != ASCKIT_OK) return st;
        }
        if (use_cast_a) {
            a_f16_scratch = reinterpret_cast<aclFloat16 *>(scratch + off);
        }
    }

    const size_t s0_nb2 = need_cont_s0 ? static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(aclFloat16) : src0->nb[2];
    const size_t s0_nb3 = need_cont_s0 ? static_cast<size_t>(ne02) * s0_nb2 : src0->nb[3];
    const uint8_t * s0_base = need_cont_s0 ? reinterpret_cast<const uint8_t *>(s0_cont)
                                           : static_cast<const uint8_t *>(src0->data);

    const size_t s1_nb2 = need_cont_s1 ? static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float) : src1->nb[2];
    const size_t s1_nb3 = need_cont_s1 ? static_cast<size_t>(ne12) * s1_nb2 : src1->nb[3];
    const uint8_t * s1_base = need_cont_s1 ? reinterpret_cast<const uint8_t *>(s1_cont)
                                           : static_cast<const uint8_t *>(src1->data);

    // Batched GQA attention decode / MTP verify fast path (1 launch per token instead of 16!).
    if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 &&
        M >= 1 && M <= 16 && ne03 == 1 && ne13 == 1 && ne12 > 1 && r2 <= 8 &&
        (K == 64 || K == 128 || K == 256 || K == 512) &&
        (s0_nb2 % sizeof(aclFloat16)) == 0 &&
        (s1_nb2 % sizeof(float)) == 0 &&
        (dst->nb[2] % sizeof(float)) == 0 &&
        (M == 1 || ((need_cont_s1 || src1->nb[1] == static_cast<size_t>(K) * sizeof(float)) &&
                    dst->nb[1] == static_cast<size_t>(N) * sizeof(float)))) {
        for (int64_t m = 0; m < M; ++m) {
            auto st = asckit_llm_gemv_gqa_f16(
                ctx->raw(), ne12, ne02, N, K,
                reinterpret_cast<const float *>(s1_base) + m * K,
                static_cast<int64_t>(s1_nb2 / sizeof(float)),
                reinterpret_cast<const aclFloat16 *>(s0_base),
                static_cast<int64_t>(s0_nb2 / sizeof(aclFloat16)),
                reinterpret_cast<float *>(dst->data) + m * N,
                static_cast<int64_t>(dst->nb[2] / sizeof(float)));
            if (st != ASCKIT_OK) return st;
        }
        return ASCKIT_OK;
    }

    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const int64_t i03 = i13 / r3;
            const int64_t i02 = i12 / r2;
            const auto * B = reinterpret_cast<const aclFloat16 *>(
                s0_base + i02 * s0_nb2 + i03 * s0_nb3);
            auto * C = reinterpret_cast<float *>(
                static_cast<uint8_t *>(dst->data) + i12 * dst->nb[2] + i13 * dst->nb[3]);

            asckit_status_t st = ASCKIT_OK;
            if (src1->type == GGML_TYPE_F16) {
                const auto * A = reinterpret_cast<const aclFloat16 *>(
                    s1_base + i12 * s1_nb2 + i13 * s1_nb3);
                st = asckit_core_gemm_f16(ctx->raw(), M, N, K, A, ASCKIT_NO_TRANS,
                                     B, ASCKIT_TRANS, C, ACL_FLOAT, 1.0f, 0.0f);
            } else {
                const auto * A = reinterpret_cast<const float *>(
                    s1_base + i12 * s1_nb2 + i13 * s1_nb3);
                if (M <= 4) {
                    st = asckit_core_gemv_f16(ctx->raw(), M, N, K, A, B, C);
                } else if (a_f16_scratch != nullptr) {
                    st = asckit_core_cast(ctx->raw(), A, ACL_FLOAT, a_f16_scratch, ACL_FLOAT16, M * K);
                    if (st != ASCKIT_OK) return st;
                    st = asckit_core_gemm_f16(ctx->raw(), M, N, K, a_f16_scratch, ASCKIT_NO_TRANS,
                                         B, ASCKIT_TRANS, C, ACL_FLOAT, 1.0f, 0.0f);
                } else {
                    st = asckit_core_gemm_f16_mixed(ctx->raw(), M, N, K, A, B, ASCKIT_TRANS, C, 1.0f, 0.0f);
                }
            }
            if (st != ASCKIT_OK) return st;
        }
    }
    return ASCKIT_OK;
}

static asckit_status_t run_get_rows(AscendRCContext * ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    aclDataType idx_dt = ACL_INT32;
    if (!to_acl_dtype(src1->type, &idx_dt)) return ASCKIT_ERR_UNSUPPORTED;

    const int64_t cols     = src0->ne[0];
    const int64_t src_rows = src0->ne[1];
    const int64_t n_idx    = src1->ne[0];

    if (src0->ne[2] > 1 || src1->ne[1] > 1) {
        if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->type != GGML_TYPE_I32 || cols != 1 || src1->ne[1] != src0->ne[2]) {
            return ASCKIT_ERR_UNSUPPORTED;
        }
        const int64_t batch = src0->ne[2];
        for (int64_t b = 0; b < batch; ++b) {
            const auto * sb = reinterpret_cast<const uint8_t *>(src0->data) + static_cast<size_t>(b) * src0->nb[2];
            const auto * ib = reinterpret_cast<const uint8_t *>(src1->data) + static_cast<size_t>(b) * src1->nb[1];
            auto *       db = reinterpret_cast<uint8_t *>(dst->data)        + static_cast<size_t>(b) * dst->nb[2];
            auto st = asckit_core_get_rows_strided(
                ctx->raw(), ACL_FLOAT, sb, src_rows, 1, 1, ib, ACL_INT32, n_idx, db);
            if (st != ASCKIT_OK) return st;
        }
        return ASCKIT_OK;
    }

    if (src0->type == GGML_TYPE_Q8_0) {
        const int8_t * qs = nullptr;
        const aclFloat16 * sc = nullptr;
        int64_t r = 0, c = 0;
        if (!get_q8_0_planar_ptrs(src0, &qs, &sc, &r, &c)) {
            return ASCKIT_ERR_UNSUPPORTED;
        }
        return asckit_ggml_get_rows_q8_planar(ctx->raw(), qs, sc, src_rows, cols,
                                           src1->data, idx_dt, n_idx,
                                           static_cast<float *>(dst->data));
    }
    asckit_kquant_kind_t kq_kind = ASCKIT_KQUANT_Q4_K;
    if (to_kquant_kind(src0->type, &kq_kind) && dst->type == GGML_TYPE_F32) {
        const AscTensorExtra * kqe = nullptr;
        if (get_kquant_planar_ptrs(src0, &kqe)) {
            return asckit_ggml_get_rows_kquant_planar_f32(ctx->raw(), kq_kind,
                                                          kqe->kq_qs, kqe->kq_qh, kqe->kq_sc,
                                                          kqe->kq_mn, kqe->kq_d, kqe->kq_ndm,
                                                          src_rows, cols, src1->data, idx_dt, n_idx,
                                                          static_cast<float *>(dst->data));
        }
        return asckit_ggml_get_rows_kquant_f32(ctx->raw(), kq_kind, src0->data,
                                               src_rows, cols, src1->data, idx_dt, n_idx,
                                               static_cast<float *>(dst->data));
    }
    if (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
        if (is_packed_f16_nz128(src0)) {
            return asckit_core_get_rows_f16_nz128(ctx->raw(),
                                             static_cast<const aclFloat16 *>(src0->data),
                                             src_rows, cols, src1->data, idx_dt, n_idx,
                                             static_cast<float *>(dst->data));
        }
        const size_t tmp_bytes = static_cast<size_t>(n_idx * cols) * sizeof(aclFloat16);
        auto * tmp = static_cast<aclFloat16 *>(ctx->ensure_scratch(tmp_bytes));
        auto st = asckit_core_get_rows_strided(
            ctx->raw(), ACL_FLOAT16, src0->data, src_rows, cols,
            static_cast<int64_t>(src0->nb[1] / sizeof(aclFloat16)),
            src1->data, idx_dt, n_idx, tmp);
        if (st != ASCKIT_OK) return st;
        return asckit_core_cast(ctx->raw(), tmp, ACL_FLOAT16, dst->data, ACL_FLOAT, n_idx * cols);
    }
    // Guard against calling get_rows on NZ128-packed weights with non-F32 dst.
    if (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16 && is_packed_f16_nz128(src0)) {
        return ASCKIT_ERR_UNSUPPORTED;
    }
    aclDataType dt = ACL_FLOAT;
    if (!to_acl_dtype(src0->type, &dt) || src0->type != dst->type) {
        return ASCKIT_ERR_UNSUPPORTED;
    }
    return asckit_core_get_rows_strided(
        ctx->raw(), dt, src0->data, src_rows, cols,
        static_cast<int64_t>(src0->nb[1] / ggml_type_size(src0->type)),
        src1->data, idx_dt, n_idx, dst->data);
}

static asckit_status_t run_set_rows(AscendRCContext * ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    aclDataType idx_dt = ACL_INT32;
    if (!to_acl_dtype(src1->type, &idx_dt)) return ASCKIT_ERR_UNSUPPORTED;

    const int64_t cols     = src0->ne[0];
    const int64_t n_idx    = src0->ne[1];
    const int64_t dst_rows = dst->ne[1];

    if (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) {
        const size_t tmp_bytes = static_cast<size_t>(n_idx * cols) * sizeof(aclFloat16);
        auto * tmp = static_cast<aclFloat16 *>(ctx->ensure_scratch(tmp_bytes));
        auto st = asckit_core_cast(ctx->raw(), src0->data, ACL_FLOAT, tmp, ACL_FLOAT16, n_idx * cols);
        if (st != ASCKIT_OK) return st;

        // Fast transposed 2D V-cache path on unified RC memory (verified once per graph!).
        if (cols == 1 && src1->type == GGML_TYPE_I64 && n_idx >= 128) {
            auto & vc = ctx->v_idx_cache;
            if (vc.ptr != src1->data || vc.n_idx != n_idx) {
                vc.ptr   = src1->data;
                vc.n_idx = n_idx;
                vc.valid = false;
                const auto * idx_p = static_cast<const int64_t *>(src1->data);
                const int64_t pos0 = idx_p[0];
                const int64_t row_stride = idx_p[1] - pos0;
                int64_t S = 0;
                if (pos0 >= 0 && row_stride > 0) {
                    const int64_t lim = (n_idx < 4096) ? n_idx : 4096;
                    for (int64_t k = 1; k < lim; ++k) {
                        if (idx_p[k] == pos0 + 1) {
                            S = k;
                            break;
                        }
                    }
                    if (S == 0 && n_idx <= 4096) {
                        // Single-token decode case (T_len == 1): idx[d] = pos0 + d * row_stride.
                        bool ok1 = true;
                        for (int64_t d = 0; d < n_idx; ++d) {
                            if (idx_p[d] != pos0 + d * row_stride) {
                                ok1 = false;
                                break;
                            }
                        }
                        if (ok1) {
                            vc.valid = true; vc.T_len = 1; vc.S = n_idx;
                            vc.pos0 = pos0; vc.row_stride = row_stride;
                        }
                    }
                }
                if (!vc.valid && S >= 16 && (n_idx % S) == 0) {
                    const int64_t T_len = n_idx / S;
                    bool ok = (T_len >= 2);
                    for (int64_t t = 0; t < T_len && ok; ++t) {
                        const int64_t base_i = t * S;
                        const int64_t base_v = pos0 + t;
                        for (int64_t d = 0; d < S; ++d) {
                            if (idx_p[base_i + d] != base_v + d * row_stride) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (ok) {
                        vc.valid = true; vc.T_len = T_len; vc.S = S;
                        vc.pos0 = pos0; vc.row_stride = row_stride;
                    }
                }
            }
            if (vc.valid) {
                return asckit_llm_kv_scatter_t2d_f16(
                    ctx->raw(), tmp, static_cast<aclFloat16 *>(dst->data),
                    vc.T_len, vc.S, vc.pos0, vc.row_stride);
            }
        }
        return asckit_core_set_rows_strided(
            ctx->raw(), ACL_FLOAT16, tmp, src1->data, idx_dt,
            n_idx, dst->data, dst_rows, cols,
            static_cast<int64_t>(dst->nb[1] / sizeof(aclFloat16)));
    }
    aclDataType dt = ACL_FLOAT;
    if (!to_acl_dtype(dst->type, &dt) || src0->type != dst->type) {
        return ASCKIT_ERR_UNSUPPORTED;
    }
    return asckit_core_set_rows_strided(
        ctx->raw(), dt, src0->data, src1->data, idx_dt,
        n_idx, dst->data, dst_rows, cols,
        static_cast<int64_t>(dst->nb[1] / ggml_type_size(dst->type)));
}

static asckit_status_t run_cont_or_cpy(AscendRCContext * ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const int64_t n = ggml_nelements(src0);
    if (n == 0) return ASCKIT_OK;

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        if (src0->type == dst->type) {
            return asckit_core_copy(ctx->raw(), src0->data, dst->data, ggml_nbytes(src0));
        }
        aclDataType sdt, ddt;
        if (to_acl_dtype(src0->type, &sdt) && to_acl_dtype(dst->type, &ddt)) {
            return asckit_core_cast(ctx->raw(), src0->data, sdt, dst->data, ddt, n);
        }
        return ASCKIT_ERR_UNSUPPORTED;
    }

    if (src0->type == dst->type && is_f32_or_f16(src0->type) && ggml_is_contiguous(dst)) {
        aclDataType dt = ACL_FLOAT;
        to_acl_dtype(src0->type, &dt);
        asckit_tensor_t st{};
        st.data   = src0->data;
        st.dtype  = dt;
        st.format = ACL_FORMAT_ND;
        st.ndim   = 4;
        for (int d = 0; d < 4; ++d) {
            st.ne[d] = src0->ne[d];
            st.nb[d] = src0->nb[d];
        }
        return asckit_core_cont_4d(ctx->raw(), &st, dst->data, dt);
    }
    return ASCKIT_ERR_UNSUPPORTED;
}

}  // namespace

bool supports_op(const ggml_tensor * op) {
    if (op == nullptr) {
        return false;
    }
    if (ggml_nelements(op) == 0) {
        return true;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT:
            return is_mul_mat_supported(op);

        case GGML_OP_MUL_MAT_ID: {
            const ggml_tensor * s2 = op->src[2];
            if (!s0 || !s1 || !s2) return false;
            const bool shape_ok =
                s1->type == GGML_TYPE_F32 && s2->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
                s1->ne[0] == s0->ne[0] &&
                (s1->ne[1] == 1 || s1->ne[1] == s2->ne[0]) &&
                s1->ne[2] == s2->ne[1] && s1->ne[3] == 1 && s2->ne[2] == 1 && s2->ne[3] == 1 &&
                s2->nb[0] == sizeof(int32_t) &&
                ggml_is_contiguous(s1) && ggml_is_contiguous(op);
            if (!shape_ok) return false;
            if (is_packable_q4_0_nz128(s0))  return true;
            if (is_packable_iq3_compact(s0)) return true;
            if (is_packable_iq4_xs(s0))      return true;
            if (is_packable_iq3_i4nz(s0))    return true;
            asckit_kquant_kind_t kq_kind = ASCKIT_KQUANT_Q4_K;
            return to_kquant_kind(s0->type, &kq_kind) &&
                   s0->ne[3] == 1 && (s0->ne[0] % 256) == 0 &&
                   s0->view_src == nullptr && ggml_is_contiguous(s0);
        }

        case GGML_OP_SSM_CONV:
            return s0 && s1 &&
                   s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(op);

        case GGML_OP_DSV4_HC_PRE:
            return s0 && s1 &&
                   s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   s0->ne[3] == 1 && ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(op);

        case GGML_OP_DSV4_HC_POST: {
            const ggml_tensor * post = op->src[2];
            const ggml_tensor * comb = op->src[3];
            return s0 && s1 && post &&
                   s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 &&
                   post->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   (!comb || (comb->type == GGML_TYPE_F32 && ggml_is_contiguous(comb))) &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(s1) &&
                   ggml_is_contiguous(post) && ggml_is_contiguous(op);
        }

        case GGML_OP_TOP_K_MASK: {
            const ggml_tensor * score  = op->src[2];
            const ggml_tensor * blocks = op->src[3];
            const ggml_tensor * extra  = op->src[4];
            return s0 && s1 && is_f32_or_f16(s0->type) && s0->type == op->type &&
                   s1->type == GGML_TYPE_I32 &&
                   (!score  || (score->type  == GGML_TYPE_F32 && ggml_is_contiguous(score))) &&
                   (!blocks || (blocks->type == GGML_TYPE_I32 && ggml_is_contiguous(blocks))) &&
                   (!extra  || (extra->type  == GGML_TYPE_I32 && ggml_is_contiguous(extra))) &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(op);
        }

        case GGML_OP_LIGHTNING_INDEXER: {
            const ggml_tensor * w = op->src[2];
            const ggml_tensor * m = op->src[3];
            return s0 && s1 && w && m &&
                   s0->type == GGML_TYPE_F32 && is_f32_or_f16(s1->type) &&
                   w->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(s1) &&
                   ggml_is_contiguous(w) && ggml_is_contiguous(m) && ggml_is_contiguous(op);
        }

        case GGML_OP_GATED_DELTA_NET: {
            const ggml_tensor * v     = op->src[2];
            const ggml_tensor * g     = op->src[3];
            const ggml_tensor * beta  = op->src[4];
            const ggml_tensor * state = op->src[5];
            const ggml_tensor * pk    = op->src[6];
            if (!s0 || !s1 || !v || !g || !beta || !state) return false;
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
                g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32) {
                return false;
            }
            const int64_t S_v = v->ne[0];
            const int64_t H_v = v->ne[1];
            const int64_t K_snap = ggml_get_op_params_i32(op, 0);
            if (S_v <= 0 || S_v > 128 || K_snap < 1 || (H_v % s0->ne[1]) != 0 || (H_v % s1->ne[1]) != 0) {
                return false;
            }
            if (g->ne[0] != 1 && g->ne[0] != S_v) return false;
            if (beta->ne[0] != 1) return false;
            if (pk != nullptr) {
                const ggml_tensor * pv    = op->src[7];
                const ggml_tensor * pgb   = op->src[8];
                const ggml_tensor * n_rep = op->src[9];
                const int64_t n_pend = ggml_get_op_params_i32(op, 1);
                const bool    keep   = ggml_get_op_params_i32(op, 2) != 0;
                if (!pv || !pgb || !n_rep || n_pend < 0 || (keep && K_snap != 1)) return false;
                if (pk->type != GGML_TYPE_F32 || pv->type != GGML_TYPE_F32 ||
                    pgb->type != GGML_TYPE_F32 || n_rep->type != GGML_TYPE_I32) {
                    return false;
                }
                if (!ggml_is_contiguous_rows(pk) || !ggml_is_contiguous_rows(pv) ||
                    !ggml_is_contiguous_rows(pgb) || !ggml_is_contiguous(n_rep)) {
                    return false;
                }
            }
            return ggml_is_contiguous_rows(s0) && ggml_is_contiguous_rows(s1) && ggml_is_contiguous_rows(v) &&
                   ggml_is_contiguous(g) && ggml_is_contiguous(beta) && ggml_is_contiguous(state) &&
                   ggml_is_contiguous(op);
        }

        case GGML_OP_GET_ROWS: {
            if (!s0 || !s1 || s0->ne[3] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1 ||
                !ggml_is_contiguous(op) ||
                (s1->type != GGML_TYPE_I32 && s1->type != GGML_TYPE_I64)) {
                return false;
            }
            // Batched scalar-row gather (e.g. MoE router weights [1, 256, M, 1] x [8, M, 1, 1]).
            if (s0->ne[2] > 1 || s1->ne[1] > 1) {
                return s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                       s1->type == GGML_TYPE_I32 && s0->ne[0] == 1 &&
                       s0->ne[2] <= 64 && s1->ne[1] == s0->ne[2] &&
                       s1->nb[0] == sizeof(int32_t) && ggml_is_contiguous(s0);
            }
            if (!ggml_is_contiguous(s1)) {
                return false;
            }
            if (s0->type == GGML_TYPE_Q8_0) {
                return op->type == GGML_TYPE_F32 && (s0->ne[0] % 32) == 0 &&
                       s0->view_src == nullptr && ggml_is_contiguous(s0);
            }
            asckit_kquant_kind_t kq_kind = ASCKIT_KQUANT_Q4_K;
            if (to_kquant_kind(s0->type, &kq_kind)) {
                return op->type == GGML_TYPE_F32 && (s0->ne[0] % 256) == 0 &&
                       s0->view_src == nullptr && ggml_is_contiguous(s0);
            }
            if (!ggml_is_contiguous_rows(s0)) return false;
            if (s0->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F32) return true;
            return is_f32_or_f16(s0->type) && s0->type == op->type;
        }

        case GGML_OP_SET_ROWS:
            if (!s0 || !s1 || s0->ne[2] != 1 || s0->ne[3] != 1 ||
                s1->ne[1] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1 ||
                op->ne[2] != 1 || op->ne[3] != 1 ||
                !ggml_is_contiguous(s0) || !ggml_is_contiguous(s1) || !ggml_is_contiguous_rows(op) ||
                (s1->type != GGML_TYPE_I32 && s1->type != GGML_TYPE_I64)) {
                return false;
            }
            if (s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16) return true;
            return is_f32_or_f16(op->type) && s0->type == op->type;

        case GGML_OP_RMS_NORM:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   s0->nb[0] == sizeof(float) && ggml_is_contiguous(op) &&
                   (ggml_is_contiguous(s0) || ggml_nbytes(s0) <= (16u << 20));

        case GGML_OP_L2_NORM:
        case GGML_OP_NORM:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op);

        case GGML_OP_ROPE: {
            if (!s0 || !s1 || s0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                s1->type != GGML_TYPE_I32 || s0->ne[3] != 1 ||
                !ggml_is_contiguous(s0) || !ggml_is_contiguous(s1) || !ggml_is_contiguous(op)) {
                return false;
            }
            const int mode       = reinterpret_cast<const int32_t *>(op->op_params)[2];
            const int n_dims     = reinterpret_cast<const int32_t *>(op->op_params)[1];
            const int n_ctx_orig = reinterpret_cast<const int32_t *>(op->op_params)[4];
            const int n_offs     = reinterpret_cast<const int32_t *>(op->op_params)[15];
            const float ext_fac  = reinterpret_cast<const float *>(op->op_params)[7];
            const bool is_mrope  = (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE);
            if (n_offs != 0 || (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && !is_mrope)) {
                return false;
            }
            if (is_mrope) {
                if (s1->ne[0] < 4 * s0->ne[2] || (s0->ne[0] % 8) != 0 || ((n_dims / 2) % 8) != 0 ||
                    s0->ne[1] * s0->ne[0] > 16384) {
                    return false;
                }
            }
            // Reject YaRN configurations whose truncate/n_ctx_orig==0 semantics aren't in the C ABI yet.
            if (ext_fac != 0.0f && (n_ctx_orig <= 0 || ggml_rope_get_truncate(op))) {
                return false;
            }
            const ggml_tensor * ff = op->src[2];
            if (ff != nullptr && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff))) {
                return false;
            }
            return s0->ne[0] <= 1024;
        }

        case GGML_OP_SOFT_MAX: {
            if (!s0 || s0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                op->src[2] != nullptr ||
                !ggml_is_contiguous(s0) || !ggml_is_contiguous(op)) {
                return false;
            }
            float max_bias = 0.0f;
            std::memcpy(&max_bias, &op->op_params[1], sizeof(float));
            if (max_bias != 0.0f) return false;
            if (s1 != nullptr) {
                if (!is_f32_or_f16(s1->type) || !ggml_is_contiguous(s1)) return false;
                if (s1->ne[0] != s0->ne[0] || s1->ne[2] != 1 || s1->ne[3] != 1) return false;
                const int64_t rows = ggml_nrows(s0);
                if (s1->ne[1] <= 0 || (rows % s1->ne[1]) != 0) return false;
            }
            return true;
        }

        case GGML_OP_FLASH_ATTN_EXT: {
            const ggml_tensor * s2    = op->src[2];
            const ggml_tensor * s3    = op->src[3];
            const ggml_tensor * sinks = op->src[4];
            if (!s0 || !s1 || !s2 || sinks != nullptr) return false;
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F16 ||
                s2->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (s0->ne[0] != 128 || s1->ne[0] != 128 || s2->ne[0] != 128 || op->ne[0] != 128) {
                return false;
            }
            if (s0->ne[3] != 1 || s1->ne[3] != 1 || s2->ne[3] != 1 || op->ne[3] != 1) {
                return false;
            }
            if (s1->ne[1] != s2->ne[1] || s1->ne[2] != s2->ne[2] || s1->ne[2] <= 0 ||
                (s0->ne[2] % s1->ne[2]) != 0 || (s0->ne[2] / s1->ne[2]) > 8) {
                return false;
            }
            if (s0->nb[0] != sizeof(float) || s1->nb[0] != sizeof(aclFloat16) ||
                s2->nb[0] != sizeof(aclFloat16) || op->nb[0] != sizeof(float)) {
                return false;
            }
            if ((s0->nb[1] % sizeof(float)) != 0 || (s0->nb[2] % sizeof(float)) != 0 ||
                (s1->nb[1] % (16 * sizeof(aclFloat16))) != 0 || (s1->nb[2] % sizeof(aclFloat16)) != 0 ||
                (s2->nb[1] % (16 * sizeof(aclFloat16))) != 0 || (s2->nb[2] % sizeof(aclFloat16)) != 0 ||
                (op->nb[1] % sizeof(float)) != 0 || (op->nb[2] % sizeof(float)) != 0) {
                return false;
            }
            float max_bias = 0.0f, softcap = 0.0f;
            std::memcpy(&max_bias, &op->op_params[1], sizeof(float));
            std::memcpy(&softcap,  &op->op_params[2], sizeof(float));
            if (max_bias != 0.0f || softcap != 0.0f) return false;
            if (s3 != nullptr) {
                if (s3->type != GGML_TYPE_F16 || !ggml_is_contiguous(s3) ||
                    s3->ne[0] != s1->ne[1] || s3->ne[1] < s0->ne[1] ||
                    s3->ne[2] != 1 || s3->ne[3] != 1) {
                    return false;
                }
            }
            return true;
        }

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (!s0 || !s1 || !is_f32_or_f16(s0->type) ||
                s0->type != s1->type || s0->type != op->type ||
                !ggml_is_contiguous(op)) {
                return false;
            }
            if (is_valid_ewise_broadcast(s0, s1, nullptr, nullptr, nullptr, nullptr)) {
                return true;
            }
            if (ggml_is_contiguous(s1) && s0->nb[0] == ggml_type_size(s0->type) &&
                s1->ne[0] == s0->ne[0] && s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                ggml_nbytes(s0) <= (16u << 20)) {
                return true;
            }
            return ggml_are_same_shape(s0, s1) &&
                   s0->nb[0] == ggml_type_size(s0->type) &&
                   s1->nb[0] == ggml_type_size(s1->type) &&
                   ggml_nbytes(s0) <= (16u << 20);

        case GGML_OP_SCALE:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op);

        case GGML_OP_CLAMP:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op);

        case GGML_OP_FILL:
            return is_f32_or_f16(op->type) && ggml_is_contiguous(op);

        case GGML_OP_SUM_ROWS:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op);

        case GGML_OP_ARGSORT:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   s0->ne[0] > 0 && s0->ne[0] <= 1024 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op);

        case GGML_OP_TOP_K:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   s0->ne[0] > 0 && s0->ne[0] <= 1024 &&
                   op->ne[0] == s0->ne[0] &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op);

        case GGML_OP_CONCAT:
            if (!s0 || !s1 || !is_f32_or_f16(s0->type) || s0->type != s1->type || s0->type != op->type ||
                !ggml_is_contiguous(op)) {
                return false;
            }
            return (ggml_is_contiguous(s0) || (s0->nb[0] == ggml_type_size(s0->type) && ggml_nbytes(s0) <= (16u << 20))) &&
                   (ggml_is_contiguous(s1) || (s1->nb[0] == ggml_type_size(s1->type) && ggml_nbytes(s1) <= (16u << 20)));

        case GGML_OP_REPEAT:
            return s0 && is_f32_or_f16(s0->type) && s0->type == op->type &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op);

        case GGML_OP_PAD: {
            if (!s0 || !is_f32_or_f16(s0->type) || s0->type != op->type ||
                !ggml_is_contiguous(s0) || !ggml_is_contiguous(op)) return false;
            return ggml_get_op_params_i32(op, 8) == 0;  // non-circular only
        }

        case GGML_OP_SQR:
        case GGML_OP_SQRT:
            return s0 && s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(op);

        case GGML_OP_GLU: {
            if (!s0 || !s1 || !is_f32_or_f16(s0->type) ||
                s0->type != s1->type || s0->type != op->type ||
                !ggml_are_same_shape(s0, s1) ||
                !ggml_is_contiguous(s0) || !ggml_is_contiguous(s1) || !ggml_is_contiguous(op)) {
                return false;
            }
            const auto glu_op = static_cast<ggml_glu_op>(ggml_get_op_params_i32(op, 0));
            return glu_op == GGML_GLU_OP_SWIGLU ||
                   glu_op == GGML_GLU_OP_GEGLU  ||
                   glu_op == GGML_GLU_OP_REGLU;
        }

        case GGML_OP_UNARY: {
            if (!s0 || !is_f32_or_f16(s0->type) || s0->type != op->type ||
                !ggml_is_contiguous(op) ||
                (!ggml_is_contiguous(s0) &&
                 (s0->nb[0] != ggml_type_size(s0->type) || ggml_nbytes(s0) > (16u << 20)))) {
                return false;
            }
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_SGN:
                    return true;
                default:
                    return false;
            }
        }

        case GGML_OP_CPY:
        case GGML_OP_CONT:
            if (!s0 || ggml_nelements(s0) != ggml_nelements(op)) return false;
            if (ggml_is_contiguous(s0) && ggml_is_contiguous(op)) {
                if (s0->type == op->type && !ggml_is_quantized(s0->type)) return true;
                return is_f32_or_f16(s0->type) && is_f32_or_f16(op->type);
            }
            return s0->type == op->type && is_f32_or_f16(s0->type) && ggml_is_contiguous(op);

        default:
            return false;
    }
}

enum ggml_status compute_node(AscendRCContext * ctx, ggml_tensor * node) {
    if (ggml_nelements(node) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    // Check graph_optimize fusion map.
    auto fit = ctx->fused_nodes.find(node);
    if (fit != ctx->fused_nodes.end() && fit->second.top_k_sort == 0) {
        if (fit->second.skip_node) {
            return GGML_STATUS_SUCCESS;
        }
        if (fit->second.is_moe_wsum) {
            const ggml_tensor * exp_t = fit->second.w_node;
            const ggml_tensor * w_t   = fit->second.add_node;
            asckit_status_t st = asckit_llm_moe_weighted_sum_f32(
                ctx->raw(), exp_t->ne[0], exp_t->ne[1], exp_t->ne[2],
                static_cast<const float *>(exp_t->data),
                static_cast<const float *>(w_t->data),
                static_cast<float *>(node->data));
            return check_status(ctx, st, "fused_moe_wsum") == ASCKIT_OK
                   ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        if (fit->second.is_hc_sig2) {
            const ggml_tensor * s0 = node->src[0];
            const ggml_tensor * s1 = node->src[1];
            const auto * raw_post = reinterpret_cast<const float *>(
                static_cast<const uint8_t *>(fit->second.w_node->data) + fit->second.src_byte_off);
            asckit_status_t st = asckit_llm_dsv4_hc_post_sig2_f32(
                ctx->raw(), s0->ne[0], s1->ne[1], s0->ne[1], fit->second.pre_scale,
                static_cast<const float *>(s0->data),
                static_cast<const float *>(s1->data),
                raw_post,
                static_cast<float *>(node->data));
            return check_status(ctx, st, "fused_hc_post_sig2") == ASCKIT_OK
                   ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        if (fit->second.is_scale_silu) {
            const auto * raw_src = reinterpret_cast<const float *>(
                static_cast<const uint8_t *>(fit->second.w_node->data) + fit->second.src_byte_off);
            const asckit_unary_op_t uop = (fit->second.act_op != 0)
                ? static_cast<asckit_unary_op_t>(fit->second.act_op)
                : ASCKIT_UNARY_SILU;
            asckit_status_t st = asckit_core_scale_unary_f32(
                ctx->raw(), uop,
                raw_src, static_cast<float *>(node->data),
                ggml_nelements(node), fit->second.pre_scale);
            return check_status(ctx, st, "fused_scale_unary") == ASCKIT_OK
                   ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        if (fit->second.is_act_fused) {
            const auto & fi = fit->second;
            asckit_status_t st = asckit_core_unary_mul_add_f32(
                ctx->raw(), static_cast<asckit_unary_op_t>(fi.act_op),
                fi.act_rows, fi.act_cols,
                static_cast<const float *>(fi.act_gate->data),
                (fi.act_flags & 1) ? 1 : 0,
                fi.act_bias ? static_cast<const float *>(fi.act_bias->data) : nullptr,
                fi.act_mul  ? static_cast<const float *>(fi.act_mul->data)  : nullptr,
                (fi.act_flags & 2) ? 1 : 0,
                fi.act_res  ? static_cast<const float *>(fi.act_res->data)  : nullptr,
                static_cast<float *>(node->data));
            return check_status(ctx, st, "fused_act_mul_add") == ASCKIT_OK
                   ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        if (fit->second.n_multi_mm >= 2) {
            const int cnt = fit->second.n_multi_mm;
            const ggml_tensor * first = fit->second.multi_mm[0];
            int64_t Ns[4] = {};
            const uint8_t * qs_list[4] = {};
            const aclFloat16 * sc_list[4] = {};
            float * c_list[4] = {};
            for (int g = 0; g < cnt; ++g) {
                const ggml_tensor * mm = fit->second.multi_mm[g];
                int64_t r = 0, c = 0;
                if (!get_q4_0_nz128_ptrs(mm->src[0], &qs_list[g], &sc_list[g], &r, &c)) {
                    return GGML_STATUS_FAILED;
                }
                Ns[g]     = mm->src[0]->ne[1];
                c_list[g] = static_cast<float *>(mm->data);
            }
            asckit_status_t st = asckit_quant_gemv_q4_i4nz_multi(
                ctx->raw(),
                first->src[0]->ne[0],
                static_cast<const float *>(first->src[1]->data),
                cnt, Ns, qs_list, sc_list, c_list);
            return check_status(ctx, st, "fused_gemv_q4_multi") == ASCKIT_OK
                   ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        const ggml_tensor * add_n  = fit->second.add_node;
        const ggml_tensor * norm_n = fit->second.norm_node;
        float eps = 1e-6f;
        std::memcpy(&eps, norm_n->op_params, sizeof(float));

        if (fit->second.is_rms_rope) {
            const float * fp = reinterpret_cast<const float *>(node->op_params);
            const float freq_base = fp[5];
            const ggml_tensor * x = norm_n->src[0];
            asckit_status_t st = asckit_llm_rms_norm_rope_f32(
                ctx->raw(),
                static_cast<const float *>(x->data),
                static_cast<const float *>(fit->second.w_node->data),
                static_cast<const int32_t *>(node->src[1]->data),
                static_cast<float *>(node->data),
                x->ne[0], x->ne[1], x->ne[2],
                eps, freq_base);
            return check_status(ctx, st, "fused_rms_norm_rope") == ASCKIT_OK
                   ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        const ggml_tensor * x = add_n ? add_n->src[0] : norm_n->src[0];
        const int64_t rows = ggml_nrows(x);
        const int64_t cols = x->ne[0];

        const float * w_ptr = nullptr;
        if (node->op == GGML_OP_MUL) {
            w_ptr = static_cast<const float *>(
                (node->src[0] == norm_n) ? node->src[1]->data : node->src[0]->data);
        }

        asckit_status_t st = ASCKIT_OK;
        if (add_n != nullptr) {
            st = asckit_llm_add_rms_norm_f32(
                ctx->raw(), rows, cols,
                static_cast<const float *>(add_n->src[0]->data),
                static_cast<const float *>(add_n->src[1]->data),
                w_ptr,
                static_cast<float *>(node->data),
                static_cast<float *>(add_n->data),
                eps);
        } else {
            st = asckit_core_rms_norm_wrows_f32(
                ctx->raw(), rows, cols, fit->second.w_rows,
                static_cast<const float *>(x->data),
                w_ptr,
                static_cast<float *>(node->data),
                eps);
        }
        return check_status(ctx, st, "fused_rms_norm") == ASCKIT_OK
               ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    const ggml_tensor * s0 = node->src[0];
    const ggml_tensor * s1 = node->src[1];
    asckit_status_t st = ASCKIT_OK;

    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return GGML_STATUS_SUCCESS;

        case GGML_OP_MUL_MAT:
            st = run_mul_mat(ctx, node);
            break;

        case GGML_OP_MUL_MAT_ID: {
            const ggml_tensor * ids = node->src[2];
            const int32_t * ids_ptr = static_cast<const int32_t *>(ids->data);
            if (ids->ne[1] > 1 && ids->nb[1] != static_cast<size_t>(ids->ne[0]) * sizeof(int32_t)) {
                const int64_t n_used = ids->ne[0];
                const int64_t n_tok  = ids->ne[1];
                const size_t need    = align_up(static_cast<size_t>(n_used * n_tok) * sizeof(int32_t), kAlign);
                auto * id_buf        = static_cast<int32_t *>(ctx->ensure_scratch(need));
                asckit_tensor_t st_ids{};
                st_ids.data   = ids->data;
                st_ids.dtype  = ACL_INT32;
                st_ids.format = ACL_FORMAT_ND;
                st_ids.ndim   = 4;
                for (int d = 0; d < 4; ++d) {
                    st_ids.ne[d] = ids->ne[d];
                    st_ids.nb[d] = ids->nb[d];
                }
                st = asckit_core_cont_4d(ctx->raw(), &st_ids, id_buf, ACL_INT32);
                if (st != ASCKIT_OK) break;
                ids_ptr = id_buf;
            }
            asckit_kquant_kind_t kq_kind = ASCKIT_KQUANT_Q4_K;
            if (to_kquant_kind(s0->type, &kq_kind)) {
                const AscTensorExtra * kqe = nullptr;
                if (get_kquant_planar_ptrs(s0, &kqe)) {
                    st = asckit_ggml_mul_mat_id_kquant_planar_f32(
                        ctx->raw(), kq_kind,
                        s0->ne[1], s0->ne[0], s0->ne[2],
                        ids->ne[0], s1->ne[1], ids->ne[1],
                        static_cast<const float *>(s1->data),
                        kqe->kq_qs, kqe->kq_qs_stride,
                        kqe->kq_qh, kqe->kq_qh_stride,
                        kqe->kq_sc, kqe->kq_sc_stride,
                        kqe->kq_mn, kqe->kq_mn_stride,
                        kqe->kq_d,  kqe->kq_d_stride,
                        kqe->kq_ndm, kqe->kq_ndm_stride,
                        ids_ptr,
                        static_cast<float *>(node->data));
                    break;
                }
                st = asckit_ggml_mul_mat_id_kquant_f32(
                    ctx->raw(), kq_kind,
                    s0->ne[1], s0->ne[0], s0->ne[2],
                    ids->ne[0], s1->ne[1], ids->ne[1],
                    static_cast<const float *>(s1->data),
                    s0->data, static_cast<uint64_t>(s0->nb[2]),
                    ids_ptr,
                    static_cast<float *>(node->data));
                break;
            }
            const uint8_t *    b_qs = nullptr;
            const aclFloat16 * b_sc = nullptr;
            size_t qs_stride = 0, sc_stride = 0;
            int64_t rows = 0, cols = 0, n_exp = 0;
            bool is_iq3_c = false;
            if (get_iq_compact_exps_ptrs(s0, &is_iq3_c, &b_qs, &qs_stride, &b_sc, &sc_stride, &rows, &cols, &n_exp)) {
                const int64_t n_used = ids->ne[0];
                const int64_t n_b    = s1->ne[1];
                const int64_t n_tok  = ids->ne[1];
                const int64_t total_jobs = n_tok * n_used;
                if (total_jobs >= 64 && total_jobs <= 4096 && n_exp > 0 && n_exp <= 256 && cols <= 4096) {
                    const int64_t a_rows = n_tok * n_b;
                    const size_t aq_bytes = align_up(static_cast<size_t>(a_rows) * static_cast<size_t>(cols), kAlign);
                    const size_t as_bytes = align_up(static_cast<size_t>(a_rows) * static_cast<size_t>(cols / 32) * sizeof(float), kAlign);
                    auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(aq_bytes + as_bytes));
                    auto * a_q  = reinterpret_cast<int8_t *>(scratch);
                    auto * a_sc = reinterpret_cast<float *>(scratch + aq_bytes);
                    st = asckit_ggml_quant_a_i8_eo_f32(ctx->raw(), a_rows, cols,
                                                       static_cast<const float *>(s1->data), a_q, a_sc);
                    if (st != ASCKIT_OK) break;
                    st = is_iq3_c
                        ? asckit_ggml_gemv_iq3_xxs_id_preq(
                            ctx->raw(), rows, cols, n_exp, n_used, n_b, n_tok,
                            static_cast<const float *>(s1->data), a_q, a_sc,
                            b_qs, qs_stride, b_sc, sc_stride, ids_ptr, static_cast<float *>(node->data))
                        : asckit_ggml_gemv_iq4_xs_id_preq(
                            ctx->raw(), rows, cols, n_exp, n_used, n_b, n_tok,
                            static_cast<const float *>(s1->data), a_q, a_sc,
                            b_qs, qs_stride, b_sc, sc_stride, ids_ptr, static_cast<float *>(node->data));
                    break;
                }
                st = is_iq3_c
                    ? asckit_ggml_gemv_iq3_xxs_id(
                        ctx->raw(),
                        rows, cols, n_exp,
                        n_used, n_b, n_tok,
                        static_cast<const float *>(s1->data),
                        b_qs, qs_stride, b_sc, sc_stride,
                        ids_ptr,
                        static_cast<float *>(node->data))
                    : asckit_ggml_gemv_iq4_xs_id(
                        ctx->raw(),
                        rows, cols, n_exp,
                        n_used, n_b, n_tok,
                        static_cast<const float *>(s1->data),
                        b_qs, qs_stride, b_sc, sc_stride,
                        ids_ptr,
                        static_cast<float *>(node->data));
                break;
            }
            if (get_iq3_i4nz_exps_ptrs(s0, &b_qs, &qs_stride, &b_sc, &sc_stride, &rows, &cols, &n_exp)) {
                st = asckit_ggml_gemv_q4_odd_i4nz_id(
                    ctx->raw(),
                    rows, cols, n_exp,
                    ids->ne[0], s1->ne[1], ids->ne[1],
                    static_cast<const float *>(s1->data),
                    b_qs, qs_stride, b_sc, sc_stride,
                    ids_ptr,
                    static_cast<float *>(node->data));
                break;
            }
            if (!get_q4_0_nz128_exps_ptrs(s0, &b_qs, &qs_stride, &b_sc, &sc_stride, &rows, &cols, &n_exp)) {
                st = ASCKIT_ERR_UNSUPPORTED;
                break;
            }
            st = asckit_quant_gemv_q4_i4nz_id(
                ctx->raw(),
                rows, cols, n_exp,
                ids->ne[0], s1->ne[1], ids->ne[1],
                static_cast<const float *>(s1->data),
                b_qs, qs_stride, b_sc, sc_stride,
                ids_ptr,
                static_cast<float *>(node->data));
            break;
        }

        case GGML_OP_SSM_CONV:
            st = asckit_llm_ssm_conv_f32(
                ctx->raw(),
                s1->ne[0], s1->ne[1], node->ne[1], node->ne[2],
                static_cast<const float *>(s0->data),
                static_cast<const float *>(s1->data),
                static_cast<float *>(node->data));
            break;

        case GGML_OP_DSV4_HC_PRE: {
            const float scale   = ggml_get_op_params_f32(node, 0);
            const int32_t gated = ggml_get_op_params_i32(node, 1);
            st = asckit_llm_dsv4_hc_pre_f32(
                ctx->raw(), s0->ne[0], s0->ne[1], s0->ne[2], scale, gated,
                static_cast<const float *>(s0->data),
                static_cast<const float *>(s1->data),
                static_cast<float *>(node->data));
            break;
        }

        case GGML_OP_DSV4_HC_POST: {
            const ggml_tensor * post = node->src[2];
            const ggml_tensor * comb = node->src[3];
            st = asckit_llm_dsv4_hc_post_f32(
                ctx->raw(), s0->ne[0], s1->ne[1], s0->ne[1],
                static_cast<const float *>(s0->data),
                static_cast<const float *>(s1->data),
                static_cast<const float *>(post->data),
                comb ? static_cast<const float *>(comb->data) : nullptr,
                static_cast<float *>(node->data));
            break;
        }

        case GGML_OP_TOP_K_MASK: {
            aclDataType dt = ACL_FLOAT16;
            to_acl_dtype(s0->type, &dt);
            const ggml_tensor * score  = node->src[2];
            const ggml_tensor * blocks = node->src[3];
            const ggml_tensor * extra  = node->src[4];
            const int64_t n_pick = blocks ? blocks->ne[1] : (score ? score->ne[0] : s0->ne[0]);
            st = asckit_llm_top_k_mask(
                ctx->raw(), dt,
                s0->ne[0], node->ne[1], node->ne[2], node->ne[3],
                s0->ne[1], s0->ne[2], s0->ne[3],
                s1->ne[0], blocks ? blocks->ne[0] : 1, n_pick, extra ? extra->ne[0] : 0,
                s0->data,
                static_cast<const int32_t *>(s1->data),
                score  ? static_cast<const float *>(score->data)    : nullptr,
                blocks ? static_cast<const int32_t *>(blocks->data) : nullptr,
                extra  ? static_cast<const int32_t *>(extra->data)  : nullptr,
                node->data);
            break;
        }

        case GGML_OP_LIGHTNING_INDEXER: {
            aclDataType kdt = ACL_FLOAT;
            to_acl_dtype(s1->type, &kdt);
            const ggml_tensor * w = node->src[2];
            const ggml_tensor * m = node->src[3];
            st = asckit_llm_lightning_indexer_f32(
                ctx->raw(),
                s0->ne[0], s0->ne[1], s0->ne[2], s0->ne[3],
                s1->ne[2], m->ne[3], kdt,
                static_cast<const float *>(s0->data),
                s1->data,
                static_cast<const float *>(w->data),
                static_cast<const aclFloat16 *>(m->data),
                static_cast<float *>(node->data));
            break;
        }

        case GGML_OP_GATED_DELTA_NET: {
            const ggml_tensor * v     = node->src[2];
            const ggml_tensor * g     = node->src[3];
            const ggml_tensor * beta  = node->src[4];
            const ggml_tensor * state = node->src[5];
            const ggml_tensor * pk    = node->src[6];
            const int64_t S_v      = v->ne[0];
            const int64_t H_v      = v->ne[1];
            const int64_t n_tokens = v->ne[2];
            const int64_t n_seqs   = v->ne[3];
            const int64_t K_snap   = ggml_get_op_params_i32(node, 0);
            float * out_attn  = static_cast<float *>(node->data);
            float * out_state = out_attn + S_v * H_v * n_tokens * n_seqs;
            if (pk != nullptr) {
                const ggml_tensor * pv    = node->src[7];
                const ggml_tensor * pgb   = node->src[8];
                const ggml_tensor * n_rep = node->src[9];
                const int64_t n_pend = ggml_get_op_params_i32(node, 1);
                const int32_t keep   = ggml_get_op_params_i32(node, 2) != 0 ? 1 : 0;
                st = asckit_llm_gated_delta_net_replay_f32(
                    ctx->raw(),
                    S_v, s0->ne[1], s1->ne[1], H_v, n_tokens, n_seqs,
                    n_seqs / s0->ne[3], n_seqs / s1->ne[3],
                    (g->ne[0] == S_v) ? 1 : 0, K_snap, n_pend, keep,
                    1.0f / std::sqrt(static_cast<float>(S_v)),
                    static_cast<const float *>(s0->data),
                        static_cast<int64_t>(s0->nb[1] / sizeof(float)),
                        static_cast<int64_t>(s0->nb[2] / sizeof(float)),
                        static_cast<int64_t>(s0->nb[3] / sizeof(float)),
                    static_cast<const float *>(s1->data),
                        static_cast<int64_t>(s1->nb[1] / sizeof(float)),
                        static_cast<int64_t>(s1->nb[2] / sizeof(float)),
                        static_cast<int64_t>(s1->nb[3] / sizeof(float)),
                    static_cast<const float *>(v->data),
                        static_cast<int64_t>(v->nb[1] / sizeof(float)),
                        static_cast<int64_t>(v->nb[2] / sizeof(float)),
                        static_cast<int64_t>(v->nb[3] / sizeof(float)),
                    static_cast<const float *>(g->data),
                        static_cast<int64_t>(g->nb[1] / sizeof(float)),
                        static_cast<int64_t>(g->nb[2] / sizeof(float)),
                        static_cast<int64_t>(g->nb[3] / sizeof(float)),
                    static_cast<const float *>(beta->data),
                        static_cast<int64_t>(beta->nb[1] / sizeof(float)),
                        static_cast<int64_t>(beta->nb[2] / sizeof(float)),
                        static_cast<int64_t>(beta->nb[3] / sizeof(float)),
                    static_cast<const float *>(state->data),
                        static_cast<int64_t>(state->nb[3] / sizeof(float)),
                    static_cast<const float *>(pk->data),
                        static_cast<int64_t>(pk->nb[1] / sizeof(float)),
                        static_cast<int64_t>(pk->nb[2] / sizeof(float)),
                        static_cast<int64_t>(pk->nb[3] / sizeof(float)),
                    static_cast<const float *>(pv->data),
                        static_cast<int64_t>(pv->nb[1] / sizeof(float)),
                        static_cast<int64_t>(pv->nb[2] / sizeof(float)),
                        static_cast<int64_t>(pv->nb[3] / sizeof(float)),
                    static_cast<const float *>(pgb->data),
                        static_cast<int64_t>(pgb->nb[1] / sizeof(float)),
                        static_cast<int64_t>(pgb->nb[2] / sizeof(float)),
                        static_cast<int64_t>(pgb->nb[3] / sizeof(float)),
                    static_cast<const int32_t *>(n_rep->data),
                    out_attn, out_state);
                break;
            }
            st = asckit_llm_gated_delta_net_f32(
                ctx->raw(),
                S_v, s0->ne[1], s1->ne[1], H_v, n_tokens, n_seqs,
                n_seqs / s0->ne[3], n_seqs / s1->ne[3],
                (g->ne[0] == S_v) ? 1 : 0, K_snap,
                1.0f / std::sqrt(static_cast<float>(S_v)),
                static_cast<const float *>(s0->data),
                    static_cast<int64_t>(s0->nb[1] / sizeof(float)),
                    static_cast<int64_t>(s0->nb[2] / sizeof(float)),
                    static_cast<int64_t>(s0->nb[3] / sizeof(float)),
                static_cast<const float *>(s1->data),
                    static_cast<int64_t>(s1->nb[1] / sizeof(float)),
                    static_cast<int64_t>(s1->nb[2] / sizeof(float)),
                    static_cast<int64_t>(s1->nb[3] / sizeof(float)),
                static_cast<const float *>(v->data),
                    static_cast<int64_t>(v->nb[1] / sizeof(float)),
                    static_cast<int64_t>(v->nb[2] / sizeof(float)),
                    static_cast<int64_t>(v->nb[3] / sizeof(float)),
                static_cast<const float *>(g->data),
                    static_cast<int64_t>(g->nb[1] / sizeof(float)),
                    static_cast<int64_t>(g->nb[2] / sizeof(float)),
                    static_cast<int64_t>(g->nb[3] / sizeof(float)),
                static_cast<const float *>(beta->data),
                    static_cast<int64_t>(beta->nb[1] / sizeof(float)),
                    static_cast<int64_t>(beta->nb[2] / sizeof(float)),
                    static_cast<int64_t>(beta->nb[3] / sizeof(float)),
                static_cast<const float *>(state->data),
                    static_cast<int64_t>(state->nb[3] / sizeof(float)),
                out_attn, out_state);
            break;
        }

        case GGML_OP_GET_ROWS:
            st = run_get_rows(ctx, node);
            break;

        case GGML_OP_SET_ROWS:
            st = run_set_rows(ctx, node);
            break;

        case GGML_OP_RMS_NORM: {
            float eps = 1e-6f;
            std::memcpy(&eps, node->op_params, sizeof(float));
            const float * x_ptr = static_cast<const float *>(s0->data);
            if (!ggml_is_contiguous(s0)) {
                const size_t bytes = align_up(ggml_nbytes(s0), kAlign);
                auto * tmp = static_cast<float *>(ctx->ensure_scratch(bytes));
                asckit_tensor_t st_t{};
                st_t.data   = s0->data;
                st_t.dtype  = ACL_FLOAT;
                st_t.format = ACL_FORMAT_ND;
                st_t.ndim   = 4;
                for (int d = 0; d < 4; ++d) { st_t.ne[d] = s0->ne[d]; st_t.nb[d] = s0->nb[d]; }
                st = asckit_core_cont_4d(ctx->raw(), &st_t, tmp, ACL_FLOAT);
                if (st != ASCKIT_OK) break;
                x_ptr = tmp;
            }
            st = asckit_core_rms_norm_f32(ctx->raw(), ggml_nrows(s0), s0->ne[0],
                                          x_ptr, nullptr,
                                          static_cast<float *>(node->data), eps);
            break;
        }

        case GGML_OP_L2_NORM: {
            float eps = 1e-6f;
            std::memcpy(&eps, node->op_params, sizeof(float));
            st = asckit_core_l2_norm_f32(ctx->raw(), ggml_nrows(s0), s0->ne[0],
                                          static_cast<const float *>(s0->data),
                                          static_cast<float *>(node->data), eps);
            break;
        }

        case GGML_OP_NORM: {
            float eps = 1e-5f;
            std::memcpy(&eps, node->op_params, sizeof(float));
            st = asckit_core_layer_norm_f32(ctx->raw(), ggml_nrows(s0), s0->ne[0],
                                       static_cast<const float *>(s0->data),
                                       nullptr, nullptr,
                                       static_cast<float *>(node->data), eps);
            break;
        }

        case GGML_OP_ROPE: {
            const int32_t * ip = reinterpret_cast<const int32_t *>(node->op_params);
            const float   * fp = reinterpret_cast<const float *>(node->op_params);
            const int32_t n_dims     = ip[1];
            const int32_t mode       = ip[2];
            const int32_t n_ctx_orig = ip[4];
            const float freq_base    = fp[5];
            const float freq_scale   = fp[6];
            const float ext_factor   = fp[7];
            const float attn_factor  = fp[8];
            const float beta_fast    = fp[9];
            const float beta_slow    = fp[10];
            const float * ff = node->src[2] ? static_cast<const float *>(node->src[2]->data) : nullptr;
            if (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) {
                const int32_t sections[4] = { ip[11], ip[12], ip[13], ip[14] };
                st = asckit_llm_rope_multi_f32(ctx->raw(),
                                     static_cast<const float *>(s0->data),
                                     static_cast<const int32_t *>(s1->data),
                                     ff,
                                     static_cast<float *>(node->data),
                                     s0->ne[0], s0->ne[1], s0->ne[2],
                                     n_dims, mode, n_ctx_orig,
                                     freq_base, freq_scale, ext_factor,
                                     attn_factor, beta_fast, beta_slow, sections);
            } else {
                st = asckit_llm_rope_f32(ctx->raw(),
                                     static_cast<const float *>(s0->data),
                                     static_cast<const int32_t *>(s1->data),
                                     ff,
                                     static_cast<float *>(node->data),
                                     s0->ne[0], s0->ne[1], s0->ne[2],
                                     n_dims, mode, n_ctx_orig,
                                     freq_base, freq_scale, ext_factor,
                                     attn_factor, beta_fast, beta_slow);
            }
            break;
        }

        case GGML_OP_SOFT_MAX: {
            float scale = 1.0f;
            std::memcpy(&scale, &node->op_params[0], sizeof(float));
            aclDataType mdt = ACL_FLOAT;
            int64_t mrows = 0;
            const void * mptr = nullptr;
            if (s1 != nullptr) {
                to_acl_dtype(s1->type, &mdt);
                mptr  = s1->data;
                mrows = s1->ne[1];
                if (s1->type == GGML_TYPE_F16 && is_packed_f16_nz128(s1)) {
                    const size_t mbytes = ggml_nbytes(s1);
                    auto * tmp = static_cast<aclFloat16 *>(ctx->ensure_scratch(mbytes));
                    asckit_status_t ust = asckit_core_unpack_f16_nz128(
                        s1->ne[1], s1->ne[0], static_cast<const aclFloat16 *>(s1->data), tmp);
                    if (ust != ASCKIT_OK) { st = ust; break; }
                    mptr = tmp;
                }
            }
            st = asckit_core_softmax_f32(ctx->raw(), ggml_nrows(s0), s0->ne[0],
                                    static_cast<const float *>(s0->data),
                                    mptr, mdt, mrows,
                                    static_cast<float *>(node->data), scale);
            break;
        }

        case GGML_OP_FLASH_ATTN_EXT: {
            const ggml_tensor * s2 = node->src[2];
            const ggml_tensor * s3 = node->src[3];
            float scale = 1.0f;
            std::memcpy(&scale, &node->op_params[0], sizeof(float));
            const int32_t is_causal = (s3 != nullptr && s0->ne[1] == s1->ne[1] &&
                                       std::strstr(s3->name, "kq_mask") != nullptr) ? 1 : 0;
            st = asckit_llm_flash_attn_f16kv(
                ctx->raw(),
                s0->ne[0], s0->ne[1], s1->ne[1], s0->ne[2], s1->ne[2],
                static_cast<const float *>(s0->data),
                static_cast<int64_t>(s0->nb[1] / sizeof(float)),
                static_cast<int64_t>(s0->nb[2] / sizeof(float)),
                static_cast<const aclFloat16 *>(s1->data),
                static_cast<int64_t>(s1->nb[1] / sizeof(aclFloat16)),
                static_cast<int64_t>(s1->nb[2] / sizeof(aclFloat16)),
                static_cast<const aclFloat16 *>(s2->data),
                static_cast<int64_t>(s2->nb[1] / sizeof(aclFloat16)),
                static_cast<int64_t>(s2->nb[2] / sizeof(aclFloat16)),
                s3 != nullptr ? static_cast<const aclFloat16 *>(s3->data) : nullptr,
                s3 != nullptr ? static_cast<int64_t>(s3->nb[1] / sizeof(aclFloat16)) : 0,
                scale, is_causal,
                static_cast<float *>(node->data),
                static_cast<int64_t>(node->nb[1] / sizeof(float)),
                static_cast<int64_t>(node->nb[2] / sizeof(float)));
            break;
        }

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            aclDataType dt = ACL_FLOAT;
            to_acl_dtype(s0->type, &dt);
            int64_t rows = 0, cols = 0, brows = 0, bcols = 0;
            const void * p0 = s0->data;
            const void * p1 = s1->data;
            if (!is_valid_ewise_broadcast(s0, s1, &rows, &cols, &brows, &bcols)) {
                const bool is_row_bcast = ggml_is_contiguous(s1) &&
                                          s1->ne[0] == s0->ne[0] && s1->ne[1] == 1 &&
                                          s1->ne[2] == 1 && s1->ne[3] == 1;
                if (!ggml_are_same_shape(s0, s1) && !is_row_bcast) {
                    return GGML_STATUS_FAILED;
                }
                const bool c0 = !ggml_is_contiguous(s0);
                const bool c1 = !ggml_is_contiguous(s1);
                const size_t b0 = c0 ? align_up(ggml_nbytes(s0), kAlign) : 0;
                const size_t b1 = c1 ? align_up(ggml_nbytes(s1), kAlign) : 0;
                auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(b0 + b1));
                if (c0) {
                    asckit_tensor_t st_t{};
                    st_t.data = s0->data; st_t.dtype = dt; st_t.format = ACL_FORMAT_ND; st_t.ndim = 4;
                    for (int d = 0; d < 4; ++d) { st_t.ne[d] = s0->ne[d]; st_t.nb[d] = s0->nb[d]; }
                    st = asckit_core_cont_4d(ctx->raw(), &st_t, scratch, dt);
                    if (st != ASCKIT_OK) break;
                    p0 = scratch;
                }
                if (c1) {
                    asckit_tensor_t st_t{};
                    st_t.data = s1->data; st_t.dtype = dt; st_t.format = ACL_FORMAT_ND; st_t.ndim = 4;
                    for (int d = 0; d < 4; ++d) { st_t.ne[d] = s1->ne[d]; st_t.nb[d] = s1->nb[d]; }
                    st = asckit_core_cont_4d(ctx->raw(), &st_t, scratch + b0, dt);
                    if (st != ASCKIT_OK) break;
                    p1 = scratch + b0;
                }
                rows  = ggml_nrows(s0);
                cols  = s0->ne[0];
                brows = is_row_bcast ? 1 : rows;
                bcols = cols;
            }
            asckit_ewise_op_t eop = ASCKIT_EWISE_ADD;
            if (node->op == GGML_OP_SUB) eop = ASCKIT_EWISE_SUB;
            else if (node->op == GGML_OP_MUL) eop = ASCKIT_EWISE_MUL;
            else if (node->op == GGML_OP_DIV) eop = ASCKIT_EWISE_DIV;
            st = asckit_core_ewise(ctx->raw(), eop, dt,
                                   p0, p1, node->data,
                                   rows, cols, brows, bcols);
            break;
        }

        case GGML_OP_SCALE: {
            float scale = 1.0f, bias = 0.0f;
            std::memcpy(&scale, &node->op_params[0], sizeof(float));
            std::memcpy(&bias,  &node->op_params[1], sizeof(float));
            st = asckit_core_scale_f32(ctx->raw(),
                                  static_cast<const float *>(s0->data),
                                  static_cast<float *>(node->data),
                                  ggml_nelements(s0), scale, bias);
            break;
        }

        case GGML_OP_CLAMP: {
            float lo = 0.0f, hi = 0.0f;
            std::memcpy(&lo, &node->op_params[0], sizeof(float));
            std::memcpy(&hi, &node->op_params[1], sizeof(float));
            st = asckit_core_clamp_f32(ctx->raw(),
                                  static_cast<const float *>(s0->data),
                                  static_cast<float *>(node->data),
                                  ggml_nelements(s0), lo, hi);
            break;
        }

        case GGML_OP_FILL: {
            aclDataType dt = ACL_FLOAT;
            to_acl_dtype(node->type, &dt);
            float val = 0.0f;
            std::memcpy(&val, &node->op_params[0], sizeof(float));
            st = asckit_core_fill(ctx->raw(), dt, node->data, ggml_nelements(node), val);
            break;
        }

        case GGML_OP_SUM_ROWS:
            st = asckit_core_sum_rows_f32(ctx->raw(), ggml_nrows(s0), s0->ne[0],
                                          static_cast<const float *>(s0->data),
                                          static_cast<float *>(node->data));
            break;

        case GGML_OP_TOP_K:
            st = asckit_llm_argsort_f32(ctx->raw(),
                                        ggml_nrows(s0), s0->ne[0], 1,
                                        static_cast<const float *>(s0->data),
                                        static_cast<int32_t *>(node->data));
            break;

        case GGML_OP_ARGSORT: {
            const int32_t order = ggml_get_op_params_i32(node, 0);
            const int32_t desc  = (order == GGML_SORT_ORDER_DESC) ? 1 : 0;
            auto fit = ctx->fused_nodes.find(node);
            if (fit != ctx->fused_nodes.end() && fit->second.top_k_sort > 0) {
                st = asckit_llm_argsort_topk_f32(ctx->raw(),
                                                 ggml_nrows(s0), s0->ne[0],
                                                 fit->second.top_k_sort, desc,
                                                 static_cast<const float *>(s0->data),
                                                 static_cast<int32_t *>(node->data));
            } else {
                st = asckit_llm_argsort_f32(ctx->raw(),
                                            ggml_nrows(s0), s0->ne[0], desc,
                                            static_cast<const float *>(s0->data),
                                            static_cast<int32_t *>(node->data));
            }
            break;
        }

        case GGML_OP_CONCAT: {
            aclDataType dt = ACL_FLOAT;
            to_acl_dtype(s0->type, &dt);
            const int32_t dim = ggml_get_op_params_i32(node, 0);
            const void * p0 = s0->data;
            const void * p1 = s1->data;
            const bool c0 = !ggml_is_contiguous(s0);
            const bool c1 = !ggml_is_contiguous(s1);
            if (c0 || c1) {
                const size_t b0 = c0 ? align_up(ggml_nbytes(s0), kAlign) : 0;
                const size_t b1 = c1 ? align_up(ggml_nbytes(s1), kAlign) : 0;
                auto * scratch = static_cast<uint8_t *>(ctx->ensure_scratch(b0 + b1));
                if (c0) {
                    asckit_tensor_t st_t{};
                    st_t.data = s0->data; st_t.dtype = dt; st_t.format = ACL_FORMAT_ND; st_t.ndim = 4;
                    for (int d = 0; d < 4; ++d) { st_t.ne[d] = s0->ne[d]; st_t.nb[d] = s0->nb[d]; }
                    st = asckit_core_cont_4d(ctx->raw(), &st_t, scratch, dt);
                    if (st != ASCKIT_OK) break;
                    p0 = scratch;
                }
                if (c1) {
                    asckit_tensor_t st_t{};
                    st_t.data = s1->data; st_t.dtype = dt; st_t.format = ACL_FORMAT_ND; st_t.ndim = 4;
                    for (int d = 0; d < 4; ++d) { st_t.ne[d] = s1->ne[d]; st_t.nb[d] = s1->nb[d]; }
                    st = asckit_core_cont_4d(ctx->raw(), &st_t, scratch + b0, dt);
                    if (st != ASCKIT_OK) break;
                    p1 = scratch + b0;
                }
            }
            st = asckit_core_concat_4d(ctx->raw(), dt,
                                       p0, s0->ne, p1, s1->ne,
                                       node->data, dim);
            break;
        }

        case GGML_OP_REPEAT: {
            aclDataType dt = ACL_FLOAT;
            to_acl_dtype(s0->type, &dt);
            st = asckit_core_repeat_4d(ctx->raw(), dt,
                                       s0->data, s0->ne, node->data, node->ne);
            break;
        }

        case GGML_OP_PAD: {
            aclDataType dt = ACL_FLOAT;
            to_acl_dtype(s0->type, &dt);
            const int32_t lp[4] = {
                ggml_get_op_params_i32(node, 0),
                ggml_get_op_params_i32(node, 2),
                ggml_get_op_params_i32(node, 4),
                ggml_get_op_params_i32(node, 6),
            };
            st = asckit_core_pad_4d(ctx->raw(), dt,
                                    s0->data, s0->ne, node->data, node->ne, lp);
            break;
        }

        case GGML_OP_SQR:
            st = asckit_core_unary(ctx->raw(), ASCKIT_UNARY_SQR, ACL_FLOAT,
                                   s0->data, node->data, ggml_nelements(s0));
            break;

        case GGML_OP_SQRT:
            st = asckit_core_unary(ctx->raw(), ASCKIT_UNARY_SQRT, ACL_FLOAT,
                                   s0->data, node->data, ggml_nelements(s0));
            break;

        case GGML_OP_GLU: {
            aclDataType dt = ACL_FLOAT;
            to_acl_dtype(s0->type, &dt);
            const auto gop_ggml = static_cast<ggml_glu_op>(ggml_get_op_params_i32(node, 0));
            const int32_t swapped = ggml_get_op_params_i32(node, 1);
            asckit_glu_op_t gop = ASCKIT_GLU_SWIGLU;
            if (gop_ggml == GGML_GLU_OP_GEGLU) gop = ASCKIT_GLU_GEGLU;
            else if (gop_ggml == GGML_GLU_OP_REGLU) gop = ASCKIT_GLU_REGLU;
            const void * gate = swapped ? s1->data : s0->data;
            const void * up   = swapped ? s0->data : s1->data;
            st = asckit_core_glu(ctx->raw(), gop, dt, gate, up, node->data, ggml_nelements(s0));
            break;
        }

        case GGML_OP_UNARY: {
            aclDataType dt = ACL_FLOAT;
            to_acl_dtype(s0->type, &dt);
            asckit_unary_op_t uop = ASCKIT_UNARY_RELU;
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_RELU:    uop = ASCKIT_UNARY_RELU;    break;
                case GGML_UNARY_OP_SIGMOID: uop = ASCKIT_UNARY_SIGMOID; break;
                case GGML_UNARY_OP_TANH:    uop = ASCKIT_UNARY_TANH;    break;
                case GGML_UNARY_OP_SILU:    uop = ASCKIT_UNARY_SILU;    break;
                case GGML_UNARY_OP_GELU:    uop = ASCKIT_UNARY_GELU;    break;
                case GGML_UNARY_OP_EXP:      uop = ASCKIT_UNARY_EXP;      break;
                case GGML_UNARY_OP_NEG:      uop = ASCKIT_UNARY_NEG;      break;
                case GGML_UNARY_OP_ABS:      uop = ASCKIT_UNARY_ABS;      break;
                case GGML_UNARY_OP_SOFTPLUS: uop = ASCKIT_UNARY_SOFTPLUS; break;
                case GGML_UNARY_OP_SGN:      uop = ASCKIT_UNARY_SGN;      break;
                default: return GGML_STATUS_FAILED;
            }
            const void * x_ptr = s0->data;
            if (!ggml_is_contiguous(s0)) {
                const size_t bytes = align_up(ggml_nbytes(s0), kAlign);
                auto * tmp = ctx->ensure_scratch(bytes);
                asckit_tensor_t st_t{};
                st_t.data = s0->data; st_t.dtype = dt; st_t.format = ACL_FORMAT_ND; st_t.ndim = 4;
                for (int d = 0; d < 4; ++d) { st_t.ne[d] = s0->ne[d]; st_t.nb[d] = s0->nb[d]; }
                st = asckit_core_cont_4d(ctx->raw(), &st_t, tmp, dt);
                if (st != ASCKIT_OK) break;
                x_ptr = tmp;
            }
            st = asckit_core_unary(ctx->raw(), uop, dt, x_ptr, node->data, ggml_nelements(s0));
            break;
        }

        case GGML_OP_CPY:
        case GGML_OP_CONT:
            st = run_cont_or_cpy(ctx, node);
            break;

        default:
            return GGML_STATUS_FAILED;
    }

    return check_status(ctx, st, ggml_op_name(node->op)) == ASCKIT_OK
           ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

}  // namespace ggml_ascendrc
