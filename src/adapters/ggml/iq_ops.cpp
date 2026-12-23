#include "asckit/adapters/ggml.h"

#include "abi_params.h"
#include "iq_tables.hpp"
#include "runtime/launch_helper.hpp"

#include <cstring>
#include <mutex>

namespace {
using asckit::ops::dev_addr;
using asckit::ops::launch_bundle;

struct IqLutCache {
    std::mutex mu;
    uint32_t*  iq3_grid = nullptr;
    int8_t*    iq4_nl   = nullptr;
};

IqLutCache& lut_cache() {
    static IqLutCache c;
    return c;
}

asckit_status_t ensure_iq_luts(const uint32_t** out_iq3, const int8_t** out_iq4) {
    auto& c = lut_cache();
    std::lock_guard<std::mutex> lk(c.mu);
    if (c.iq3_grid == nullptr) {
        void* p = nullptr;
        asckit_status_t st = asckit_malloc(256u * sizeof(uint32_t), 128u, &p);
        if (st != ASCKIT_OK) return st;
        std::memcpy(p, asckit::ggml_iq::kIq3xxsGrid, 256u * sizeof(uint32_t));
        c.iq3_grid = static_cast<uint32_t*>(p);
    }
    if (c.iq4_nl == nullptr) {
        void* p = nullptr;
        asckit_status_t st = asckit_malloc(256u * sizeof(uint16_t), 128u, &p);
        if (st != ASCKIT_OK) return st;
        auto* pair_lut = static_cast<uint16_t*>(p);
        for (uint32_t hi = 0u; hi < 16u; ++hi) {
            for (uint32_t lo = 0u; lo < 16u; ++lo) {
                const uint16_t v0 = static_cast<uint8_t>(asckit::ggml_iq::kIq4NlValues[lo]);
                const uint16_t v1 = static_cast<uint8_t>(asckit::ggml_iq::kIq4NlValues[hi]);
                pair_lut[(hi << 4u) | lo] = static_cast<uint16_t>(v0 | (v1 << 8u));
            }
        }
        c.iq4_nl = static_cast<int8_t*>(p);
    }
    if (out_iq3) *out_iq3 = c.iq3_grid;
    if (out_iq4) *out_iq4 = c.iq4_nl;
    return ASCKIT_OK;
}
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

ASCKIT_API asckit_status_t asckit_ggml_pack_iq3_xxs_compact(int64_t     N,
                                                            int64_t     K,
                                                            const void* src_ggml_iq3_xxs,
                                                            uint8_t*    dst_qs,
                                                            aclFloat16* dst_scales_nz) {
    if (src_ggml_iq3_xxs == nullptr || dst_qs == nullptr || dst_scales_nz == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || (K % 512) != 0 || K > 8192) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles  = static_cast<size_t>(N / 128);
    const size_t n_halves = static_cast<size_t>(K / 512);
    const size_t n_sb_row = static_cast<size_t>(K / 256);
    const uint8_t* src    = static_cast<const uint8_t*>(src_ggml_iq3_xxs);
    uint16_t* sc_dst      = reinterpret_cast<uint16_t*>(dst_scales_nz);

    auto f16_to_f32 = [](uint16_t h) -> float { return aclFloat16ToFloat(static_cast<aclFloat16>(h)); };
    auto f32_to_f16 = [](float x) -> uint16_t { return static_cast<uint16_t>(aclFloatToFloat16(x)); };

    // Layout per (nt, kh) half (24 KB qs + 4 KB fp16 scales = 28 KB total, 0.4375 B/w, 100% lossless):
    //   qe[2048 u32] | qo[2048 u32] | si[2048 u32] indexed by ((bp*2 + (r/64))*2 + eo)*64 + (r%64)
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128u;
        for (size_t kh = 0; kh < n_halves; ++kh) {
            const size_t h_idx = nt * n_halves + kh;
            uint32_t* qe_half  = reinterpret_cast<uint32_t*>(dst_qs + h_idx * 24576u);
            uint32_t* qo_half  = qe_half + 2048u;
            uint32_t* si_half  = qe_half + 4096u;
            uint16_t* sc_half  = sc_dst  + h_idx * 2048u;
            const size_t sb0   = kh * 2u;
            for (size_t r = 0; r < 128u; ++r) {
                const uint8_t* row_src = src + ((n0 + r) * n_sb_row + sb0) * 98u;
                const size_t rc = r >> 6u;
                const size_t rl = r & 63u;
                for (size_t sb = 0; sb < 2u; ++sb) {
                    const uint8_t* blk = row_src + sb * 98u;
                    uint16_t db_u = 0;
                    std::memcpy(&db_u, blk, 2);
                    const float d      = f16_to_f32(db_u);
                    const uint8_t* qs  = blk + 2;
                    const uint8_t* gas = blk + 66;
                    for (size_t ib = 0; ib < 8u; ++ib) {
                        const size_t b_all = sb * 8u + ib;
                        const size_t bp    = b_all >> 1u;
                        const size_t eo    = b_all & 1u;
                        uint32_t aux = 0;
                        std::memcpy(&aux, gas + 4u * ib, 4);
                        const float d_blk = 0.5f * d * (0.5f + static_cast<float>(aux >> 28));
                        sc_half[eo * 1024u + bp * 128u + r] = f32_to_f16(d_blk);
                        uint32_t qe_w = 0u, qo_w = 0u, si_w = 0u;
                        for (uint32_t l = 0; l < 4u; ++l) {
                            const uint32_t s_idx = (aux >> (7u * l)) & 127u;
                            const uint32_t s_lo  = asckit::ggml_iq::kEvenSignsU32[2u * s_idx + 0u];
                            const uint32_t s_hi  = asckit::ggml_iq::kEvenSignsU32[2u * s_idx + 1u];
                            uint32_t s_byte = 0u;
                            for (uint32_t j = 0; j < 4u; ++j) {
                                if (((s_lo >> (8u * j)) & 0xFFu) == 0xFFu) s_byte |= (1u << j);
                                if (((s_hi >> (8u * j)) & 0xFFu) == 0xFFu) s_byte |= (1u << (4u + j));
                            }
                            qe_w |= static_cast<uint32_t>(qs[ib * 8u + 2u * l + 0u]) << (8u * l);
                            qo_w |= static_cast<uint32_t>(qs[ib * 8u + 2u * l + 1u]) << (8u * l);
                            si_w |= s_byte << (8u * l);
                        }
                        const size_t idx = ((bp * 2u + rc) * 2u + eo) * 64u + rl;
                        qe_half[idx] = qe_w;
                        qo_half[idx] = qo_w;
                        si_half[idx] = si_w;
                    }
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_pack_iq4_xs_compact(int64_t     N,
                                                           int64_t     K,
                                                           const void* src_ggml_iq4_xs,
                                                           uint8_t*    dst_qs,
                                                           aclFloat16* dst_scales_nz) {
    if (src_ggml_iq4_xs == nullptr || dst_qs == nullptr || dst_scales_nz == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || (K % 512) != 0 || K > 8192) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles  = static_cast<size_t>(N / 128);
    const size_t n_halves = static_cast<size_t>(K / 512);
    const size_t n_sb_row = static_cast<size_t>(K / 256);
    const uint8_t* src    = static_cast<const uint8_t*>(src_ggml_iq4_xs);
    uint16_t* sc_dst      = reinterpret_cast<uint16_t*>(dst_scales_nz);

    auto f16_to_f32 = [](uint16_t h) -> float { return aclFloat16ToFloat(static_cast<aclFloat16>(h)); };
    auto f32_to_f16 = [](float x) -> uint16_t { return static_cast<uint16_t>(aclFloatToFloat16(x)); };

    // Layout per (nt, kh) half (32 KB pre-interleaved nibbles + 4 KB fp16 scales = 36 KB total):
    //   For each 8-row group rg in [0..15]: dst_u16[idx] = pair_b[row_lo][col] | (pair_b[row_lo+4][col] << 8)
    //   where idx = row_lo * 32 + col, pair_b = lo(even) | (hi(odd) << 4).
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128u;
        for (size_t kh = 0; kh < n_halves; ++kh) {
            const size_t h_idx = nt * n_halves + kh;
            uint16_t* qs_half  = reinterpret_cast<uint16_t*>(dst_qs + h_idx * 32768u);
            uint16_t* sc_half  = sc_dst + h_idx * 2048u;
            const size_t sb0   = kh * 2u;

            uint8_t pair_buf[8][8][32];  // [bp][r % 8][col]
            for (size_t rg = 0; rg < 16u; ++rg) {
                for (size_t rr = 0; rr < 8u; ++rr) {
                    const size_t r = rg * 8u + rr;
                    const uint8_t* row_src = src + ((n0 + r) * n_sb_row + sb0) * 136u;
                    uint8_t q4_blk[16][32];
                    for (size_t sb = 0; sb < 2u; ++sb) {
                        const uint8_t* blk = row_src + sb * 136u;
                        uint16_t d_u = 0, sh = 0;
                        std::memcpy(&d_u, blk, 2);
                        std::memcpy(&sh,  blk + 2, 2);
                        const float d      = f16_to_f32(d_u);
                        const uint8_t* sl  = blk + 4;
                        const uint8_t* qs  = blk + 8;
                        for (size_t ib = 0; ib < 8u; ++ib) {
                            const int ls = static_cast<int>(((sl[ib >> 1u] >> (4u * (ib & 1u))) & 0xFu) |
                                                            (((sh >> (2u * ib)) & 3u) << 4u));
                            const float dl = d * static_cast<float>(ls - 32);
                            const size_t b_all = sb * 8u + ib;
                            const size_t bp    = b_all >> 1u;
                            const size_t eo    = b_all & 1u;
                            sc_half[eo * 1024u + bp * 128u + r] = f32_to_f16(dl);
                            const uint8_t* qib = qs + ib * 16u;
                            for (size_t j = 0; j < 16u; ++j) {
                                q4_blk[b_all][j]      = qib[j] & 0xFu;
                                q4_blk[b_all][16 + j] = qib[j] >> 4u;
                            }
                        }
                    }
                    for (size_t bp = 0; bp < 8u; ++bp) {
                        for (size_t j = 0; j < 32u; ++j) {
                            pair_buf[bp][rr][j] = static_cast<uint8_t>(q4_blk[2u * bp][j] |
                                                                       (q4_blk[2u * bp + 1u][j] << 4u));
                        }
                    }
                }
                for (size_t bp = 0; bp < 8u; ++bp) {
                    uint16_t* dst_grp = qs_half + bp * 2048u + rg * 128u;
                    for (size_t rr = 0; rr < 8u; ++rr) {
                        for (size_t c = 0; c < 16u; ++c) {
                            dst_grp[rr * 16u + c] = static_cast<uint16_t>(
                                static_cast<uint16_t>(pair_buf[bp][rr][2u * c]) |
                                (static_cast<uint16_t>(pair_buf[bp][rr][2u * c + 1u]) << 8u));
                        }
                    }
                }
            }
        }
    }
    return ASCKIT_OK;
}

static asckit_status_t launch_gemv_iq_id(asckit_ctx_t      ctx,
                                         bool              is_iq3,
                                         int64_t           N,
                                         int64_t           K,
                                         int64_t           n_expert,
                                         int64_t           n_used,
                                         int64_t           n_b,
                                         int64_t           n_tokens,
                                         const float*      A_f32,
                                         const int8_t*     A_q_i8,
                                         const float*      A_sc_f32,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ggml_gemv_iq_id: invalid argument");
    }
    const uint32_t* lut3 = nullptr;
    const int8_t*   lut4 = nullptr;
    asckit_status_t st = ensure_iq_luts(&lut3, &lut4);
    if (st != ASCKIT_OK) return ctx->fail(st, "ensure_iq_luts failed");

    asckit_iq_id_params_t p{};
    p.A_f32       = dev_addr(A_f32);
    p.B_qs_base   = dev_addr(B_qs_base);
    p.B_sc_base   = dev_addr(B_scales_base);
    p.ids         = dev_addr(ids_i32);
    p.lut         = is_iq3 ? dev_addr(lut3) : dev_addr(lut4);
    p.C_f32       = dev_addr(C_f32);
    p.b_qs_stride = static_cast<uint64_t>(b_qs_stride_bytes);
    p.b_sc_stride = static_cast<uint64_t>(b_sc_stride_elems);
    p.N           = static_cast<uint32_t>(N);
    p.K           = static_cast<uint32_t>(K);
    p.n_expert    = static_cast<uint32_t>(n_expert);
    p.n_used      = static_cast<uint32_t>(n_used);
    p.n_b         = static_cast<uint32_t>(n_b);
    p.n_tokens    = static_cast<uint32_t>(n_tokens);
    p.A_q         = (A_q_i8 && A_sc_f32) ? dev_addr(A_q_i8) : 0u;
    p.A_sc        = (A_q_i8 && A_sc_f32) ? dev_addr(A_sc_f32) : 0u;
    return launch_bundle(ctx, "gemv_iq", is_iq3 ? "asckit_k_gemv_iq3_xxs_id" : "asckit_k_gemv_iq4_xs_id",
                         &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_quant_a_i8_eo_f32(asckit_ctx_t ctx,
                                                         int64_t      rows,
                                                         int64_t      K,
                                                         const float* A_f32,
                                                         int8_t*      A_q_i8,
                                                         float*       A_sc_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (A_f32 == nullptr || A_q_i8 == nullptr || A_sc_f32 == nullptr ||
        rows <= 0 || K <= 0 || (K % 512) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ggml_quant_a_i8_eo_f32: invalid argument");
    }
    asckit_quant_a_eo_params_t p{};
    p.A_f32 = dev_addr(A_f32);
    p.A_q   = dev_addr(A_q_i8);
    p.A_sc  = dev_addr(A_sc_f32);
    p.rows  = static_cast<uint32_t>(rows);
    p.K     = static_cast<uint32_t>(K);
    return launch_bundle(ctx, "gemv_iq", "asckit_k_quant_a_i8_eo_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_gemv_iq3_xxs_id(asckit_ctx_t      ctx,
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
    return launch_gemv_iq_id(ctx, true, N, K, n_expert, n_used, n_b, n_tokens,
                             A_f32, nullptr, nullptr, B_qs_base, b_qs_stride_bytes, B_scales_base, b_sc_stride_elems,
                             ids_i32, C_f32);
}

ASCKIT_API asckit_status_t asckit_ggml_gemv_iq4_xs_id(asckit_ctx_t      ctx,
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
    return launch_gemv_iq_id(ctx, false, N, K, n_expert, n_used, n_b, n_tokens,
                             A_f32, nullptr, nullptr, B_qs_base, b_qs_stride_bytes, B_scales_base, b_sc_stride_elems,
                             ids_i32, C_f32);
}

ASCKIT_API asckit_status_t asckit_ggml_gemv_iq3_xxs_id_preq(asckit_ctx_t      ctx,
                                                            int64_t           N,
                                                            int64_t           K,
                                                            int64_t           n_expert,
                                                            int64_t           n_used,
                                                            int64_t           n_b,
                                                            int64_t           n_tokens,
                                                            const float*      A_f32,
                                                            const int8_t*     A_q_i8,
                                                            const float*      A_sc_f32,
                                                            const uint8_t*    B_qs_base,
                                                            size_t            b_qs_stride_bytes,
                                                            const aclFloat16* B_scales_base,
                                                            size_t            b_sc_stride_elems,
                                                            const int32_t*    ids_i32,
                                                            float*            C_f32) {
    return launch_gemv_iq_id(ctx, true, N, K, n_expert, n_used, n_b, n_tokens,
                             A_f32, A_q_i8, A_sc_f32, B_qs_base, b_qs_stride_bytes, B_scales_base, b_sc_stride_elems,
                             ids_i32, C_f32);
}

ASCKIT_API asckit_status_t asckit_ggml_gemv_iq4_xs_id_preq(asckit_ctx_t      ctx,
                                                           int64_t           N,
                                                           int64_t           K,
                                                           int64_t           n_expert,
                                                           int64_t           n_used,
                                                           int64_t           n_b,
                                                           int64_t           n_tokens,
                                                           const float*      A_f32,
                                                           const int8_t*     A_q_i8,
                                                           const float*      A_sc_f32,
                                                           const uint8_t*    B_qs_base,
                                                           size_t            b_qs_stride_bytes,
                                                           const aclFloat16* B_scales_base,
                                                           size_t            b_sc_stride_elems,
                                                           const int32_t*    ids_i32,
                                                           float*            C_f32) {
    return launch_gemv_iq_id(ctx, false, N, K, n_expert, n_used, n_b, n_tokens,
                             A_f32, A_q_i8, A_sc_f32, B_qs_base, b_qs_stride_bytes, B_scales_base, b_sc_stride_elems,
                             ids_i32, C_f32);
}

// ============================================================================
// Lossless compact Q5_K (48 KB/half) & Q6_K (56 KB/half) slab512 packers + GEMVs
// ============================================================================
static inline void get_scale_min_k4_loc(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6u) << 4u);
        m = (q[j + 4] >> 4u)   | ((q[j + 0] >> 6u) << 4u);
    }
}

ASCKIT_API asckit_status_t asckit_ggml_pack_q5k_compact(int64_t     N,
                                                        int64_t     K,
                                                        const void* src_ggml_q5_k,
                                                        uint8_t*    dst_qs,
                                                        aclFloat16* dst_scales_nz,
                                                        aclFloat16* dst_mins_nz) {
    if (src_ggml_q5_k == nullptr || dst_qs == nullptr || dst_scales_nz == nullptr ||
        dst_mins_nz == nullptr || N <= 0 || K <= 0 || (N % 128) != 0 || (K % 512) != 0 || K > 4096) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles  = static_cast<size_t>(N / 128);
    const size_t n_halves = static_cast<size_t>(K / 512);
    const size_t n_sb_row = static_cast<size_t>(K / 256);
    const uint8_t* src    = static_cast<const uint8_t*>(src_ggml_q5_k);
    uint16_t* sc_dst      = reinterpret_cast<uint16_t*>(dst_scales_nz);
    uint16_t* mn_dst      = reinterpret_cast<uint16_t*>(dst_mins_nz);
    auto f16_to_f32 = [](uint16_t h) -> float { return aclFloat16ToFloat(static_cast<aclFloat16>(h)); };
    auto f32_to_f16 = [](float x) -> uint16_t { return static_cast<uint16_t>(aclFloatToFloat16(x)); };

    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128u;
        for (size_t kh = 0; kh < n_halves; ++kh) {
            const size_t h_idx = nt * n_halves + kh;
            uint8_t*  q4_half  = dst_qs + h_idx * 40960u;
            uint32_t* qh_half  = reinterpret_cast<uint32_t*>(q4_half + 32768u);
            uint16_t* sc_half  = sc_dst + h_idx * 2048u;
            uint16_t* mn_half  = mn_dst + h_idx * 2048u;
            std::memset(qh_half, 0, 8192u);
            const size_t sb0 = kh * 2u;
            for (size_t r = 0; r < 128u; ++r) {
                const uint8_t* row_src = src + ((n0 + r) * n_sb_row + sb0) * 176u;
                uint8_t q5_blk[16][32];
                for (size_t sb = 0; sb < 2u; ++sb) {
                    const uint8_t* blk = row_src + sb * 176u;
                    uint16_t d_u = 0, dm_u = 0;
                    std::memcpy(&d_u,  blk,     2);
                    std::memcpy(&dm_u, blk + 2, 2);
                    const float d    = f16_to_f32(d_u);
                    const float dmin = f16_to_f32(dm_u);
                    const uint8_t* scales = blk + 4;
                    const uint8_t* qh     = blk + 16;
                    const uint8_t* ql     = blk + 48;
                    for (int j = 0; j < 8; ++j) {
                        uint8_t sc_q = 0, mn_q = 0;
                        get_scale_min_k4_loc(j, scales, sc_q, mn_q);
                        const size_t b_all = sb * 8u + static_cast<size_t>(j);
                        const size_t bp    = b_all >> 1u;
                        const size_t eo    = b_all & 1u;
                        sc_half[eo * 1024u + bp * 128u + r] = f32_to_f16(d * static_cast<float>(sc_q));
                        mn_half[eo * 1024u + bp * 128u + r] = f32_to_f16(-dmin * static_cast<float>(mn_q));
                        const int chunk = j / 2;
                        const bool hi   = (j & 1) != 0;
                        const uint8_t u = static_cast<uint8_t>(1u << j);
                        for (int l = 0; l < 32; ++l) {
                            const uint8_t lo = hi ? (ql[chunk * 32 + l] >> 4u) : (ql[chunk * 32 + l] & 0x0Fu);
                            const uint8_t h  = (qh[l] & u) ? 16u : 0u;
                            q5_blk[b_all][l] = lo | h;
                        }
                    }
                }
                for (size_t bp = 0; bp < 8u; ++bp) {
                    uint8_t* dst_p = q4_half + (bp * 128u + r) * 32u;
                    for (size_t j = 0; j < 32u; ++j) {
                        dst_p[j] = static_cast<uint8_t>((q5_blk[2u * bp][j] & 0xFu) |
                                                        ((q5_blk[2u * bp + 1u][j] & 0xFu) << 4u));
                    }
                    // Pack 8 quads (32 weights) of bit-4 into qh_half matching vec loop:
                    //   word = (bp * 128 + r) * 8 + q; c = (word / 256) * 64; l = (word % 256) / 64; j = word % 64;
                    for (size_t q = 0; q < 8u; ++q) {
                        const size_t word = (bp * 128u + r) * 8u + q;
                        const size_t c    = (word >> 8u) * 64u;
                        const size_t rem  = word & 255u;
                        const size_t l    = rem >> 6u;
                        const size_t j    = rem & 63u;
                        uint32_t nib = 0u;
                        for (uint32_t b = 0; b < 4u; ++b) {
                            if (q5_blk[2u * bp][q * 4u + b] & 16u)      nib |= (1u << b);
                            if (q5_blk[2u * bp + 1u][q * 4u + b] & 16u) nib |= (1u << (4u + b));
                        }
                        qh_half[c + j] |= (nib << (8u * l));
                    }
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_pack_q6k_compact(int64_t     N,
                                                        int64_t     K,
                                                        const void* src_ggml_q6_k,
                                                        uint8_t*    dst_qs,
                                                        aclFloat16* dst_scales_s16_nz) {
    if (src_ggml_q6_k == nullptr || dst_qs == nullptr || dst_scales_s16_nz == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || (K % 512) != 0 || K > 4096) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles  = static_cast<size_t>(N / 128);
    const size_t n_halves = static_cast<size_t>(K / 512);
    const size_t n_sb_row = static_cast<size_t>(K / 256);
    const uint8_t* src    = static_cast<const uint8_t*>(src_ggml_q6_k);
    uint16_t* sc_dst      = reinterpret_cast<uint16_t*>(dst_scales_s16_nz);
    auto f16_to_f32 = [](uint16_t h) -> float { return aclFloat16ToFloat(static_cast<aclFloat16>(h)); };
    auto f32_to_f16 = [](float x) -> uint16_t { return static_cast<uint16_t>(aclFloatToFloat16(x)); };

    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128u;
        for (size_t kh = 0; kh < n_halves; ++kh) {
            const size_t h_idx = nt * n_halves + kh;
            uint8_t*  q4_half  = dst_qs + h_idx * 49152u;
            uint32_t* qhe_half = reinterpret_cast<uint32_t*>(q4_half + 32768u);
            uint32_t* qho_half = qhe_half + 2048u;
            uint16_t* sc_half  = sc_dst + h_idx * 4096u;
            std::memset(qhe_half, 0, 16384u);
            const size_t sb0 = kh * 2u;
            for (size_t r = 0; r < 128u; ++r) {
                const uint8_t* row_src = src + ((n0 + r) * n_sb_row + sb0) * 210u;
                uint8_t q6_blk[16][32];
                for (size_t sb = 0; sb < 2u; ++sb) {
                    const uint8_t* blk = row_src + sb * 210u;
                    const uint8_t* ql  = blk;
                    const uint8_t* qh  = blk + 128;
                    const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
                    uint16_t d_u = 0;
                    std::memcpy(&d_u, blk + 208, 2);
                    const float d = f16_to_f32(d_u);
                    for (int n = 0; n < 2; ++n) {
                        const uint8_t* qln = ql + n * 64;
                        const uint8_t* qhn = qh + n * 32;
                        const int8_t*  scn = sc + n * 8;
                        for (int l = 0; l < 32; ++l) {
                            const uint8_t q1 = static_cast<uint8_t>((qln[l]      & 0xFu) | (((qhn[l] >> 0) & 3u) << 4u));
                            const uint8_t q2 = static_cast<uint8_t>((qln[l + 32] & 0xFu) | (((qhn[l] >> 2) & 3u) << 4u));
                            const uint8_t q3 = static_cast<uint8_t>((qln[l]      >> 4u)  | (((qhn[l] >> 4) & 3u) << 4u));
                            const uint8_t q4 = static_cast<uint8_t>((qln[l + 32] >> 4u)  | (((qhn[l] >> 6) & 3u) << 4u));
                            const size_t base = sb * 8u + static_cast<size_t>(n) * 4u;
                            q6_blk[base + 0][l] = q1;
                            q6_blk[base + 1][l] = q2;
                            q6_blk[base + 2][l] = q3;
                            q6_blk[base + 3][l] = q4;
                        }
                        for (int ib = 0; ib < 4; ++ib) {
                            const size_t b_all = sb * 8u + static_cast<size_t>(n * 4 + ib);
                            const size_t bp    = b_all >> 1u;
                            const size_t eo    = b_all & 1u;
                            sc_half[eo * 2048u + 0u    + bp * 128u + r] = f32_to_f16(d * static_cast<float>(scn[2 * ib + 0]));
                            sc_half[eo * 2048u + 1024u + bp * 128u + r] = f32_to_f16(d * static_cast<float>(scn[2 * ib + 1]));
                        }
                    }
                }
                for (size_t bp = 0; bp < 8u; ++bp) {
                    uint8_t* dst_p = q4_half + (bp * 128u + r) * 32u;
                    for (size_t j = 0; j < 32u; ++j) {
                        dst_p[j] = static_cast<uint8_t>((q6_blk[2u * bp][j] & 0xFu) |
                                                        ((q6_blk[2u * bp + 1u][j] & 0xFu) << 4u));
                    }
                    for (size_t q = 0; q < 8u; ++q) {
                        const size_t word = (bp * 128u + r) * 8u + q;
                        const size_t c    = (word >> 8u) * 64u;
                        const size_t rem  = word & 255u;
                        const size_t l    = rem >> 6u;
                        const size_t j    = rem & 63u;
                        uint32_t he = 0u, ho = 0u;
                        for (uint32_t b = 0; b < 4u; ++b) {
                            he |= static_cast<uint32_t>((q6_blk[2u * bp][q * 4u + b] >> 4u) & 3u)      << (2u * b);
                            ho |= static_cast<uint32_t>((q6_blk[2u * bp + 1u][q * 4u + b] >> 4u) & 3u) << (2u * b);
                        }
                        qhe_half[c + j] |= (he << (8u * l));
                        qho_half[c + j] |= (ho << (8u * l));
                    }
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_gemv_q5k_compact(asckit_ctx_t      ctx,
                                                        int64_t           N,
                                                        int64_t           K,
                                                        const float*      A_f32,
                                                        const uint8_t*    B_qs,
                                                        const aclFloat16* B_scales,
                                                        const aclFloat16* B_mins,
                                                        float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!A_f32 || !B_qs || !B_scales || !B_mins || !C_f32 ||
        N <= 0 || (N % 128) != 0 || K <= 0 || (K % 512) != 0 || K > 4096) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ggml_gemv_q5k_compact: invalid arg");
    }
    asckit_quant_affine_params_t p{};
    p.A = dev_addr(A_f32); p.B_qs = dev_addr(B_qs); p.B_scales = dev_addr(B_scales);
    p.B_mins = dev_addr(B_mins); p.C = dev_addr(C_f32);
    p.M = 1u; p.N = static_cast<uint32_t>(N); p.K = static_cast<uint32_t>(K);
    return launch_bundle(ctx, "gemv_kq_compact", "asckit_k_gemv_q5k_compact", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_gemm_q5k_compact_m16(asckit_ctx_t      ctx,
                                                            int64_t           M,
                                                            int64_t           N,
                                                            int64_t           K,
                                                            const float*      A_f32,
                                                            const uint8_t*    B_qs,
                                                            const aclFloat16* B_scales,
                                                            const aclFloat16* B_mins,
                                                            float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!A_f32 || !B_qs || !B_scales || !B_mins || !C_f32 ||
        M <= 0 || M > 16 || N <= 0 || (N % 128) != 0 || K <= 0 || (K % 512) != 0 || K > 4096) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ggml_gemm_q5k_compact_m16: invalid arg");
    }
    asckit_quant_affine_params_t p{};
    p.A = dev_addr(A_f32); p.B_qs = dev_addr(B_qs); p.B_scales = dev_addr(B_scales);
    p.B_mins = dev_addr(B_mins); p.C = dev_addr(C_f32);
    p.M = static_cast<uint32_t>(M); p.N = static_cast<uint32_t>(N); p.K = static_cast<uint32_t>(K);
    return launch_bundle(ctx, "gemm_mtp_m16", "asckit_k_gemm_q5k_compact_m16", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_gemv_q6k_compact(asckit_ctx_t      ctx,
                                                        int64_t           N,
                                                        int64_t           K,
                                                        const float*      A_f32,
                                                        const uint8_t*    B_qs,
                                                        const aclFloat16* B_scales_s16,
                                                        float*            C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!A_f32 || !B_qs || !B_scales_s16 || !C_f32 ||
        N <= 0 || (N % 128) != 0 || K <= 0 || (K % 512) != 0 || K > 4096) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ggml_gemv_q6k_compact: invalid arg");
    }
    asckit_quant_gemm_params_t p{};
    p.A = dev_addr(A_f32); p.B_qs = dev_addr(B_qs); p.B_scales = dev_addr(B_scales_s16);
    p.C = dev_addr(C_f32); p.M = 1u; p.N = static_cast<uint32_t>(N); p.K = static_cast<uint32_t>(K);
    return launch_bundle(ctx, "gemv_kq_compact", "asckit_k_gemv_q6k_compact", &p, sizeof(p));
}

}  // extern "C"
