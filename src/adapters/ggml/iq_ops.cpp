#include "asckit/adapters/ggml.h"

#include "abi_params.h"
#include "iq_tables.hpp"
#include "runtime/launch_helper.hpp"

#include <cstring>

namespace {
using asckit::ops::dev_addr;
using asckit::ops::launch_bundle;
}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_ggml_pack_iq3_i4nz(int32_t     iq_kind,
                                                     int64_t     N,
                                                     int64_t     K,
                                                     const void* src_ggml_iq3,
                                                     uint8_t*    dst_qs_i4nz,
                                                     aclFloat16* dst_scales_nz) {
    if (src_ggml_iq3 == nullptr || dst_qs_i4nz == nullptr || dst_scales_nz == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || (K % 512) != 0 || K > 8192) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    if (iq_kind != ASCKIT_IQ_IQ3_XXS && iq_kind != ASCKIT_IQ_IQ3_S) {
        return ASCKIT_ERR_UNSUPPORTED;
    }
    const size_t n_tiles = static_cast<size_t>(N / 128);
    const size_t n_halves = static_cast<size_t>(K / 512);
    const size_t n_sb_row = static_cast<size_t>(K / 256);
    const size_t blk_b    = (iq_kind == ASCKIT_IQ_IQ3_XXS) ? 98u : 110u;
    const uint8_t* src    = static_cast<const uint8_t*>(src_ggml_iq3);
    uint16_t* sc_dst      = reinterpret_cast<uint16_t*>(dst_scales_nz);

    auto f16_to_f32 = [](uint16_t h) -> float {
        return aclFloat16ToFloat(static_cast<aclFloat16>(h));
    };
    auto f32_to_f16 = [](float x) -> uint16_t {
        return static_cast<uint16_t>(aclFloatToFloat16(x));
    };

    // Pack into exact q4_0 i4nz-slab512 layout:
    //   qs:     [N/128, K/512, 8, 128, 32] uint8 (lo=even blk, hi=odd blk)
    //   scales: [N/128, K/512, 2, 8, 128]  fp16
    // Value formula inside gemv_q4_odd_i4nz_id: w = d_q4 * (q_u4 - 7.5)
    //   IQ3_S   : 100.000% EXACT! d_q4 = 2.0 * d * (1 + 2*sc4), q_u4 in [0..15] -> +- {1,3,5,7,9,11,13,15}
    //   IQ3_XXS : 99.89% exact (60 vs 62): d_q4 = 8.0 * 0.5 * d * (0.5 + sc4)
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128u;
        for (size_t kh = 0; kh < n_halves; ++kh) {
            const size_t h_idx = nt * n_halves + kh;
            uint8_t*  qs_half  = dst_qs_i4nz + h_idx * (8u * 128u * 32u);
            uint16_t* sc_half  = sc_dst      + h_idx * (2u * 8u * 128u);
            const size_t sb0   = kh * 2u;  // 2 super-blocks = 512 elems = 16 blocks of 32
            for (size_t r = 0; r < 128u; ++r) {
                const uint8_t* row_src = src + ((n0 + r) * n_sb_row + sb0) * blk_b;
                uint8_t q4_blk[16][32];
                uint16_t d_blk[16];
                for (size_t sb = 0; sb < 2u; ++sb) {
                    const uint8_t* blk = row_src + sb * blk_b;
                    uint16_t db_u = 0;
                    std::memcpy(&db_u, blk, 2);
                    const float d = f16_to_f32(db_u);
                    if (iq_kind == ASCKIT_IQ_IQ3_XXS) {
                        const uint8_t* qs  = blk + 2;
                        const uint8_t* gas = blk + 66;
                        for (int ib = 0; ib < 8; ++ib) {
                            uint32_t aux = 0;
                            std::memcpy(&aux, gas + 4 * ib, 4);
                            const float d_q4 = 4.0f * d * (0.5f + static_cast<float>(aux >> 28));
                            d_blk[sb * 8u + ib] = f32_to_f16(d_q4);
                            for (int l = 0; l < 4; ++l) {
                                const uint32_t si = (aux >> (7 * l)) & 127u;
                                const uint32_t s_lo = asckit::ggml_iq::kEvenSignsU32[2u * si + 0u];
                                const uint32_t s_hi = asckit::ggml_iq::kEvenSignsU32[2u * si + 1u];
                                const uint32_t g1   = asckit::ggml_iq::kIq3xxsGrid[qs[ib * 8 + 2 * l + 0]];
                                const uint32_t g2   = asckit::ggml_iq::kIq3xxsGrid[qs[ib * 8 + 2 * l + 1]];
                                for (int j = 0; j < 4; ++j) {
                                    const uint32_t m1 = (g1 >> (8 * j)) & 0xFFu;
                                    const uint32_t m2 = (g2 >> (8 * j)) & 0xFFu;
                                    const int8_t sg1  = static_cast<int8_t>((s_lo >> (8 * j)) & 0xFFu);
                                    const int8_t sg2  = static_cast<int8_t>((s_hi >> (8 * j)) & 0xFFu);
                                    const uint8_t k1  = (m1 >= 62u) ? 7u : static_cast<uint8_t>((m1 - 4u) / 8u);
                                    const uint8_t k2  = (m2 >= 62u) ? 7u : static_cast<uint8_t>((m2 - 4u) / 8u);
                                    q4_blk[sb * 8u + ib][l * 8 + j]     = (sg1 > 0) ? (8u + k1) : (7u - k1);
                                    q4_blk[sb * 8u + ib][l * 8 + 4 + j] = (sg2 > 0) ? (8u + k2) : (7u - k2);
                                }
                            }
                        }
                    } else {
                        const uint8_t* qs = blk + 2;
                        const uint8_t* qh = blk + 66;
                        const uint8_t* sg = blk + 74;
                        const uint8_t* sc = blk + 106;
                        for (int ib = 0; ib < 8; ++ib) {
                            const uint32_t sc4  = (ib & 1) ? (sc[ib / 2] >> 4) : (sc[ib / 2] & 0xFu);
                            const float d_q4    = 2.0f * d * static_cast<float>(1u + 2u * sc4);
                            d_blk[sb * 8u + ib] = f32_to_f16(d_q4);
                            for (int l = 0; l < 4; ++l) {
                                const uint32_t q1 = qs[ib * 8 + 2 * l + 0] | (((qh[ib] >> (2 * l))     & 1u) << 8);
                                const uint32_t q2 = qs[ib * 8 + 2 * l + 1] | (((qh[ib] >> (2 * l + 1)) & 1u) << 8);
                                const uint32_t s_lo = asckit::ggml_iq::kFullSignsU32[2u * sg[ib * 4 + l] + 0u];
                                const uint32_t s_hi = asckit::ggml_iq::kFullSignsU32[2u * sg[ib * 4 + l] + 1u];
                                const uint32_t g1   = asckit::ggml_iq::kIq3sGrid[q1];
                                const uint32_t g2   = asckit::ggml_iq::kIq3sGrid[q2];
                                for (int j = 0; j < 4; ++j) {
                                    const uint32_t m1 = (g1 >> (8 * j)) & 0xFFu;
                                    const uint32_t m2 = (g2 >> (8 * j)) & 0xFFu;
                                    const int8_t sg1  = static_cast<int8_t>((s_lo >> (8 * j)) & 0xFFu);
                                    const int8_t sg2  = static_cast<int8_t>((s_hi >> (8 * j)) & 0xFFu);
                                    const uint8_t k1  = static_cast<uint8_t>((m1 - 1u) / 2u);
                                    const uint8_t k2  = static_cast<uint8_t>((m2 - 1u) / 2u);
                                    q4_blk[sb * 8u + ib][l * 8 + j]     = (sg1 > 0) ? (8u + k1) : (7u - k1);
                                    q4_blk[sb * 8u + ib][l * 8 + 4 + j] = (sg2 > 0) ? (8u + k2) : (7u - k2);
                                }
                            }
                        }
                    }
                }
                for (size_t bp = 0; bp < 8u; ++bp) {
                    sc_half[bp * 128u + r]         = d_blk[2u * bp];
                    sc_half[1024u + bp * 128u + r] = d_blk[2u * bp + 1u];
                    uint8_t* dst_p = qs_half + (bp * 128u + r) * 32u;
                    for (size_t j = 0; j < 32u; ++j) {
                        dst_p[j] = static_cast<uint8_t>(q4_blk[2u * bp][j] | (q4_blk[2u * bp + 1u][j] << 4));
                    }
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_gemv_q4_odd_i4nz_id(asckit_ctx_t      ctx,
                                                           int64_t           N,
                                                           int64_t           K,
                                                           int64_t           n_expert,
                                                           int64_t           n_used,
                                                           int64_t           n_b,
                                                           int64_t           n_tokens,
                                                           const float*      A_f32,
                                                           const uint8_t*    B_qs_base,
                                                           size_t            b_qs_stride_bytes,
                                                           const aclFloat16* B_scales_base,
                                                           size_t            b_sc_stride_elems,
                                                           const int32_t*    ids_i32,
                                                           float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (A_f32 == nullptr || B_qs_base == nullptr || B_scales_base == nullptr ||
        ids_i32 == nullptr || C_f32 == nullptr ||
        N <= 0 || (N % 128) != 0 || K <= 0 || (K % 512) != 0 || K > 8192 ||
        n_expert <= 0 || n_used <= 0 || n_tokens <= 0 || (n_b != 1 && n_b != n_used)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ggml_gemv_q4_odd_i4nz_id: invalid argument");
    }
    asckit_q4_id_params_t p{};
    p.A_f32       = dev_addr(A_f32);
    p.B_qs_base   = dev_addr(B_qs_base);
    p.B_sc_base   = dev_addr(B_scales_base);
    p.ids         = dev_addr(ids_i32);
    p.C_f32       = dev_addr(C_f32);
    p.b_qs_stride = static_cast<uint64_t>(b_qs_stride_bytes);
    p.b_sc_stride = static_cast<uint64_t>(b_sc_stride_elems);
    p.N           = static_cast<uint32_t>(N);
    p.K           = static_cast<uint32_t>(K);
    p.n_expert    = static_cast<uint32_t>(n_expert);
    p.n_used      = static_cast<uint32_t>(n_used);
    p.n_b         = static_cast<uint32_t>(n_b);
    p.n_tokens    = static_cast<uint32_t>(n_tokens);
    return launch_bundle(ctx, "gemv_q4", "asckit_k_gemv_q4_odd_i4nz_id", &p, sizeof(p));
}

}  // extern "C"
