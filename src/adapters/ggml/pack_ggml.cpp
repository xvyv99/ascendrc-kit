#include "asckit/adapters/ggml.h"

#include <cstdint>
#include <cstring>

namespace {

constexpr size_t kQ8BlockSize  = 32;
constexpr size_t kQ8BlockBytes = sizeof(uint16_t) + kQ8BlockSize;  // 34B ggml block_q8_0
constexpr size_t kQ4BlockBytes = sizeof(uint16_t) + 16;            // 18B ggml block_q4_0

}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_ggml_pack_q8_planar(int64_t     N,
                                                      int64_t     K,
                                                      const void* src_ggml_q8_0,
                                                      int8_t*     dst_qs,
                                                      aclFloat16* dst_scales) {
    if (src_ggml_q8_0 == nullptr || dst_qs == nullptr || dst_scales == nullptr ||
        N <= 0 || K <= 0 || (K % 32) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_rows     = static_cast<size_t>(N);
    const size_t k_cols     = static_cast<size_t>(K);
    const size_t n_blocks_k = k_cols / kQ8BlockSize;
    const uint8_t* src      = static_cast<const uint8_t*>(src_ggml_q8_0);
    uint16_t*      scales   = reinterpret_cast<uint16_t*>(dst_scales);

    for (size_t n = 0; n < n_rows; ++n) {
        for (size_t b = 0; b < n_blocks_k; ++b) {
            const uint8_t* blk = src + (n * n_blocks_k + b) * kQ8BlockBytes;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, sizeof(uint16_t));
            scales[n * n_blocks_k + b] = d_bits;
            std::memcpy(dst_qs + n * k_cols + b * kQ8BlockSize,
                        blk + sizeof(uint16_t), kQ8BlockSize);
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_pack_q8_i8nz(int64_t     N,
                                                    int64_t     K,
                                                    const void* src_ggml_q8_0,
                                                    int8_t*     dst_qs_i8nz,
                                                    aclFloat16* dst_scales_nz) {
    if (src_ggml_q8_0 == nullptr || dst_qs_i8nz == nullptr || dst_scales_nz == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || (K % 1024) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles    = static_cast<size_t>(N / 128);
    const size_t k_slabs    = static_cast<size_t>(K / 1024);
    const size_t n_blocks_k = static_cast<size_t>(K / 32);
    const uint8_t* src      = static_cast<const uint8_t*>(src_ggml_q8_0);
    uint16_t*      sc_dst   = reinterpret_cast<uint16_t*>(dst_scales_nz);

    // qs:     [N/128, K/1024, 32, 128, 32] int8  (INT8 Cube L1 FRACTAL_NZ C0=32)
    // scales: [N/128, K/1024, 32, 128]     fp16
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128;
        for (size_t ks = 0; ks < k_slabs; ++ks) {
            const size_t slab_idx = nt * k_slabs + ks;
            int8_t*   qs_slab = dst_qs_i8nz + slab_idx * (128u * 1024u);
            uint16_t* sc_slab = sc_dst      + slab_idx * (32u * 128u);
            const size_t blk0 = ks * 32u;
            for (size_t r = 0; r < 128u; ++r) {
                const uint8_t* row_src = src + ((n0 + r) * n_blocks_k + blk0) * kQ8BlockBytes;
                for (size_t b = 0; b < 32u; ++b) {
                    const uint8_t* blk = row_src + b * kQ8BlockBytes;
                    uint16_t d_bits = 0;
                    std::memcpy(&d_bits, blk, sizeof(uint16_t));
                    sc_slab[b * 128u + r] = d_bits;
                    std::memcpy(qs_slab + (b * 128u + r) * 32u, blk + 2, 32);
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_unpack_q8_i8nz(int64_t           N,
                                                      int64_t           K,
                                                      const int8_t*     src_qs_i8nz,
                                                      const aclFloat16* src_scales_nz,
                                                      void*             dst_ggml_q8_0) {
    if (src_qs_i8nz == nullptr || src_scales_nz == nullptr || dst_ggml_q8_0 == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || (K % 1024) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles    = static_cast<size_t>(N / 128);
    const size_t k_slabs    = static_cast<size_t>(K / 1024);
    const size_t n_blocks_k = static_cast<size_t>(K / 32);
    const uint16_t* sc_src  = reinterpret_cast<const uint16_t*>(src_scales_nz);
    uint8_t*        dst     = static_cast<uint8_t*>(dst_ggml_q8_0);

    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128;
        for (size_t ks = 0; ks < k_slabs; ++ks) {
            const size_t slab_idx = nt * k_slabs + ks;
            const int8_t*   qs_slab = src_qs_i8nz + slab_idx * (128u * 1024u);
            const uint16_t* sc_slab = sc_src      + slab_idx * (32u * 128u);
            const size_t blk0 = ks * 32u;
            for (size_t r = 0; r < 128u; ++r) {
                uint8_t* row_dst = dst + ((n0 + r) * n_blocks_k + blk0) * kQ8BlockBytes;
                for (size_t b = 0; b < 32u; ++b) {
                    uint8_t* blk = row_dst + b * kQ8BlockBytes;
                    uint16_t d_bits = sc_slab[b * 128u + r];
                    std::memcpy(blk, &d_bits, sizeof(uint16_t));
                    std::memcpy(blk + 2, qs_slab + (b * 128u + r) * 32u, 32);
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_pack_q4_i4nz(int64_t     N,
                                                    int64_t     K,
                                                    const void* src_ggml_q4_0,
                                                    uint8_t*    dst_qs_i4nz,
                                                    aclFloat16* dst_scales_nz) {
    if (src_ggml_q4_0 == nullptr || dst_qs_i4nz == nullptr || dst_scales_nz == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || (K % 1024) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles    = static_cast<size_t>(N / 128);
    const size_t k_slabs    = static_cast<size_t>(K / 1024);
    const size_t n_blocks_k = static_cast<size_t>(K / 32);
    const uint8_t* src      = static_cast<const uint8_t*>(src_ggml_q4_0);
    uint16_t*      sc_dst   = reinterpret_cast<uint16_t*>(dst_scales_nz);

    // qs:     [N/128, K/1024, 2, 8, 128, 32] uint8  (lo=even block, hi=odd block)
    // scales: [N/128, K/1024, 2, 2, 8, 128]  fp16
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128;
        for (size_t ks = 0; ks < k_slabs; ++ks) {
            for (size_t h = 0; h < 2u; ++h) {
                const size_t h_idx   = (nt * k_slabs + ks) * 2u + h;
                uint8_t*  qs_half = dst_qs_i4nz + h_idx * (8u * 128u * 32u);
                uint16_t* sc_half = sc_dst      + h_idx * (2u * 8u * 128u);
                const size_t blk0 = ks * 32u + h * 16u;
                for (size_t r = 0; r < 128u; ++r) {
                    const uint8_t* row_src = src + ((n0 + r) * n_blocks_k + blk0) * kQ4BlockBytes;
                    for (size_t bp = 0; bp < 8u; ++bp) {
                        const uint8_t* blk_e = row_src + (2u * bp) * kQ4BlockBytes;
                        const uint8_t* blk_o = row_src + (2u * bp + 1u) * kQ4BlockBytes;
                        uint16_t de = 0, do_ = 0;
                        std::memcpy(&de,  blk_e, sizeof(uint16_t));
                        std::memcpy(&do_, blk_o, sizeof(uint16_t));
                        sc_half[bp * 128u + r]         = de;
                        sc_half[1024u + bp * 128u + r] = do_;
                        uint8_t* dst_p = qs_half + (bp * 128u + r) * 32u;
                        const uint8_t* qe = blk_e + 2;
                        const uint8_t* qo = blk_o + 2;
                        for (size_t j = 0; j < 16u; ++j) {
                            const uint8_t e_lo = qe[j] & 0x0Fu;
                            const uint8_t e_hi = qe[j] >> 4;
                            const uint8_t o_lo = qo[j] & 0x0Fu;
                            const uint8_t o_hi = qo[j] >> 4;
                            dst_p[j]       = static_cast<uint8_t>(e_lo | (o_lo << 4));
                            dst_p[j + 16u] = static_cast<uint8_t>(e_hi | (o_hi << 4));
                        }
                    }
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_unpack_q4_i4nz(int64_t           N,
                                                      int64_t           K,
                                                      const uint8_t*    src_qs_i4nz,
                                                      const aclFloat16* src_scales_nz,
                                                      void*             dst_ggml_q4_0) {
    if (src_qs_i4nz == nullptr || src_scales_nz == nullptr || dst_ggml_q4_0 == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || (K % 1024) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles    = static_cast<size_t>(N / 128);
    const size_t k_slabs    = static_cast<size_t>(K / 1024);
    const size_t n_blocks_k = static_cast<size_t>(K / 32);
    const uint16_t* sc_src  = reinterpret_cast<const uint16_t*>(src_scales_nz);
    uint8_t*        dst     = static_cast<uint8_t*>(dst_ggml_q4_0);

    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128;
        for (size_t ks = 0; ks < k_slabs; ++ks) {
            for (size_t h = 0; h < 2u; ++h) {
                const size_t h_idx   = (nt * k_slabs + ks) * 2u + h;
                const uint8_t*  qs_half = src_qs_i4nz + h_idx * (8u * 128u * 32u);
                const uint16_t* sc_half = sc_src      + h_idx * (2u * 8u * 128u);
                const size_t blk0 = ks * 32u + h * 16u;
                for (size_t r = 0; r < 128u; ++r) {
                    uint8_t* row_dst = dst + ((n0 + r) * n_blocks_k + blk0) * kQ4BlockBytes;
                    for (size_t bp = 0; bp < 8u; ++bp) {
                        uint8_t* blk_e = row_dst + (2u * bp) * kQ4BlockBytes;
                        uint8_t* blk_o = row_dst + (2u * bp + 1u) * kQ4BlockBytes;
                        uint16_t de  = sc_half[bp * 128u + r];
                        uint16_t do_ = sc_half[1024u + bp * 128u + r];
                        std::memcpy(blk_e, &de,  sizeof(uint16_t));
                        std::memcpy(blk_o, &do_, sizeof(uint16_t));
                        const uint8_t* src_p = qs_half + (bp * 128u + r) * 32u;
                        uint8_t* qe = blk_e + 2;
                        uint8_t* qo = blk_o + 2;
                        for (size_t j = 0; j < 16u; ++j) {
                            const uint8_t b0 = src_p[j];
                            const uint8_t b1 = src_p[j + 16u];
                            qe[j] = static_cast<uint8_t>((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
                            qo[j] = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xF0u));
                        }
                    }
                }
            }
        }
    }
    return ASCKIT_OK;
}

static void kquant_get_scale_min_k4(int j, const uint8_t* q, uint8_t* sc, uint8_t* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m  = static_cast<uint8_t>((q[j + 4] >> 4)  | ((q[j]      >> 6) << 4));
    }
}

static void kquant_set_scale_min_k4(const uint8_t sc[8], const uint8_t m[8], uint8_t q[12]) {
    std::memset(q, 0, 12);
    for (int j = 0; j < 4; ++j) {
        q[j]     |= static_cast<uint8_t>(sc[j] & 63);
        q[j + 4] |= static_cast<uint8_t>(m[j]  & 63);
    }
    for (int j = 4; j < 8; ++j) {
        q[j + 4] |= static_cast<uint8_t>((sc[j] & 0xF) | ((m[j] & 0xF) << 4));
        q[j - 4] |= static_cast<uint8_t>((sc[j] >> 4) << 6);
        q[j]     |= static_cast<uint8_t>((m[j]  >> 4) << 6);
    }
}

ASCKIT_API asckit_status_t asckit_ggml_pack_q8_i8nz_s256(int64_t     N,
                                                         int64_t     K,
                                                         const void* src_ggml_q8_0,
                                                         int8_t*     dst_qs_i8nz,
                                                         aclFloat16* dst_scales_nz) {
    if (src_ggml_q8_0 == nullptr || dst_qs_i8nz == nullptr || dst_scales_nz == nullptr ||
        N <= 0 || K != 256 || (N % 128) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles = static_cast<size_t>(N / 128);
    const uint8_t* src   = static_cast<const uint8_t*>(src_ggml_q8_0);
    uint16_t*      sc_d  = reinterpret_cast<uint16_t*>(dst_scales_nz);
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0   = nt * 128u;
        int8_t*   qs_tile = dst_qs_i8nz + nt * (128u * 256u);
        uint16_t* sc_tile = sc_d        + nt * (8u * 128u);
        for (size_t r = 0; r < 128u; ++r) {
            const uint8_t* row_src = src + (n0 + r) * 8u * kQ8BlockBytes;
            for (size_t b = 0; b < 8u; ++b) {
                const uint8_t* blk = row_src + b * kQ8BlockBytes;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, sizeof(uint16_t));
                sc_tile[b * 128u + r] = d_bits;
                std::memcpy(qs_tile + (b * 128u + r) * 32u, blk + 2, 32);
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_pack_q5k_i8nz(int64_t     N,
                                                     int64_t     K,
                                                     const void* src_ggml_q5_k,
                                                     int8_t*     dst_qs_i8nz,
                                                     aclFloat16* dst_scales_nz,
                                                     aclFloat16* dst_mins_nz) {
    if (src_ggml_q5_k == nullptr || dst_qs_i8nz == nullptr ||
        dst_scales_nz == nullptr || dst_mins_nz == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || ((K % 1024) != 0 && K != 512) || K > 4096) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t slab     = ((K % 1024) == 0) ? 1024u : 512u;
    const size_t slab_b   = slab / 32u;
    const size_t n_tiles  = static_cast<size_t>(N / 128);
    const size_t k_slabs  = static_cast<size_t>(K) / slab;
    const size_t nb_row   = static_cast<size_t>(K / 256);
    const uint8_t* src    = static_cast<const uint8_t*>(src_ggml_q5_k);
    uint16_t* sc_dst      = reinterpret_cast<uint16_t*>(dst_scales_nz);
    uint16_t* mn_dst      = reinterpret_cast<uint16_t*>(dst_mins_nz);

    auto f16_to_f32 = [](uint16_t h) -> float {
        return aclFloat16ToFloat(static_cast<aclFloat16>(h));
    };
    auto f32_to_f16 = [](float x) -> uint16_t {
        return static_cast<uint16_t>(aclFloatToFloat16(x));
    };

    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128u;
        for (size_t ks = 0; ks < k_slabs; ++ks) {
            const size_t sidx = nt * k_slabs + ks;
            int8_t*   qs_slab = dst_qs_i8nz + sidx * (128u * slab);
            uint16_t* sc_slab = sc_dst      + sidx * (slab_b * 128u);
            uint16_t* mn_slab = mn_dst      + sidx * (slab_b * 128u);
            const size_t k0   = ks * slab;
            for (size_t r = 0; r < 128u; ++r) {
                const uint8_t* row_src = src + (n0 + r) * nb_row * 176u;
                const size_t sb_start  = k0 / 256u;
                const size_t sb_cnt    = slab / 256u;
                for (size_t sb = 0; sb < sb_cnt; ++sb) {
                    const uint8_t* blk = row_src + (sb_start + sb) * 176u;
                    uint16_t d_bits = 0, dm_bits = 0;
                    std::memcpy(&d_bits,  blk + 0, 2);
                    std::memcpy(&dm_bits, blk + 2, 2);
                    const float df  = f16_to_f32(d_bits);
                    const float dmf = f16_to_f32(dm_bits);
                    const uint8_t* sc_tab = blk + 4;
                    const uint8_t* qh     = blk + 16;
                    const uint8_t* qs     = blk + 48;
                    for (int n = 0; n < 4; ++n) {
                        uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
                        kquant_get_scale_min_k4(2 * n,     sc_tab, &s0, &m0);
                        kquant_get_scale_min_k4(2 * n + 1, sc_tab, &s1, &m1);
                        const size_t b0 = sb * 8u + static_cast<size_t>(2 * n);
                        const size_t b1 = b0 + 1u;
                        sc_slab[b0 * 128u + r] = f32_to_f16(df  * static_cast<float>(s0));
                        mn_slab[b0 * 128u + r] = f32_to_f16(-dmf * static_cast<float>(m0));
                        sc_slab[b1 * 128u + r] = f32_to_f16(df  * static_cast<float>(s1));
                        mn_slab[b1 * 128u + r] = f32_to_f16(-dmf * static_cast<float>(m1));
                        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * n));
                        const uint8_t u2 = static_cast<uint8_t>(2u << (2 * n));
                        int8_t* d0 = qs_slab + (b0 * 128u + r) * 32u;
                        int8_t* d1 = qs_slab + (b1 * 128u + r) * 32u;
                        for (int l = 0; l < 32; ++l) {
                            d0[l] = static_cast<int8_t>((qs[n * 32 + l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0));
                            d1[l] = static_cast<int8_t>((qs[n * 32 + l] >> 4)    + ((qh[l] & u2) ? 16 : 0));
                        }
                    }
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_pack_q6k_i8nz_s16(int64_t     N,
                                                         int64_t     K,
                                                         const void* src_ggml_q6_k,
                                                         int8_t*     dst_qs_i8nz,
                                                         aclFloat16* dst_scales_s16_nz) {
    if (src_ggml_q6_k == nullptr || dst_qs_i8nz == nullptr || dst_scales_s16_nz == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || (K % 1024) != 0 || K > 4096) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles = static_cast<size_t>(N / 128);
    const size_t k_slabs = static_cast<size_t>(K / 1024);
    const size_t nb_row  = static_cast<size_t>(K / 256);
    const uint8_t* src   = static_cast<const uint8_t*>(src_ggml_q6_k);
    uint16_t* sc_dst     = reinterpret_cast<uint16_t*>(dst_scales_s16_nz);

    auto f16_to_f32 = [](uint16_t h) -> float {
        return aclFloat16ToFloat(static_cast<aclFloat16>(h));
    };
    auto f32_to_f16 = [](float x) -> uint16_t {
        return static_cast<uint16_t>(aclFloatToFloat16(x));
    };

    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128u;
        for (size_t ks = 0; ks < k_slabs; ++ks) {
            const size_t sidx = nt * k_slabs + ks;
            int8_t*   qs_slab  = dst_qs_i8nz + sidx * (128u * 1024u);
            uint16_t* sc_even  = sc_dst      + sidx * (64u * 128u);
            uint16_t* sc_odd   = sc_even     + (32u * 128u);
            const size_t sb0   = ks * 4u;
            for (size_t r = 0; r < 128u; ++r) {
                const uint8_t* row_src = src + (n0 + r) * nb_row * 210u;
                for (size_t sb = 0; sb < 4u; ++sb) {
                    const uint8_t* blk = row_src + (sb0 + sb) * 210u;
                    const uint8_t* ql  = blk + 0;
                    const uint8_t* qh  = blk + 128;
                    const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
                    uint16_t d_bits = 0;
                    std::memcpy(&d_bits, blk + 208, 2);
                    const float df = f16_to_f32(d_bits);

                    for (int n = 0; n < 2; ++n) {
                        const uint8_t* qlp = ql + 64 * n;
                        const uint8_t* qhp = qh + 32 * n;
                        const int8_t*  scp = sc + 8 * n;
                        // 4 blocks of 32 elems: b_base + 0..3
                        const size_t b_base = sb * 8u + static_cast<size_t>(4 * n);
                        for (int k = 0; k < 4; ++k) {
                            const size_t b = b_base + static_cast<size_t>(k);
                            sc_even[b * 128u + r] = f32_to_f16(df * static_cast<float>(scp[2 * k + 0]));
                            sc_odd[b * 128u + r]  = f32_to_f16(df * static_cast<float>(scp[2 * k + 1]));
                        }
                        int8_t* q0 = qs_slab + ((b_base + 0u) * 128u + r) * 32u;
                        int8_t* q1 = qs_slab + ((b_base + 1u) * 128u + r) * 32u;
                        int8_t* q2 = qs_slab + ((b_base + 2u) * 128u + r) * 32u;
                        int8_t* q3 = qs_slab + ((b_base + 3u) * 128u + r) * 32u;
                        for (int l = 0; l < 32; ++l) {
                            q0[l] = static_cast<int8_t>(((qlp[l]      & 0x0Fu) | (((qhp[l] >> 0) & 3u) << 4)) - 32);
                            q1[l] = static_cast<int8_t>(((qlp[l + 32] & 0x0Fu) | (((qhp[l] >> 2) & 3u) << 4)) - 32);
                            q2[l] = static_cast<int8_t>(((qlp[l]      >> 4)    | (((qhp[l] >> 4) & 3u) << 4)) - 32);
                            q3[l] = static_cast<int8_t>(((qlp[l + 32] >> 4)    | (((qhp[l] >> 6) & 3u) << 4)) - 32);
                        }
                    }
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_pack_kquant_planar(asckit_kquant_kind_t kind,
                                                          int64_t              N,
                                                          int64_t              K,
                                                          const void*          src_ggml_kquant,
                                                          uint8_t*             dst_qs,
                                                          uint8_t*             dst_qh,
                                                          int8_t*              dst_sc,
                                                          int8_t*              dst_mn,
                                                          aclFloat16*          dst_d,
                                                          aclFloat16*          dst_ndm) {
    if (src_ggml_kquant == nullptr || dst_qs == nullptr || dst_sc == nullptr || dst_d == nullptr ||
        N <= 0 || K <= 0 || (K % 256) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    if (kind == ASCKIT_KQUANT_Q4_K) {
        if (dst_mn == nullptr || dst_ndm == nullptr) return ASCKIT_ERR_INVALID_ARG;
    } else if (kind == ASCKIT_KQUANT_Q5_K) {
        if (dst_qh == nullptr || dst_mn == nullptr || dst_ndm == nullptr) return ASCKIT_ERR_INVALID_ARG;
    } else if (kind == ASCKIT_KQUANT_Q6_K) {
        if (dst_qh == nullptr) return ASCKIT_ERR_INVALID_ARG;
    } else {
        return ASCKIT_ERR_INVALID_ARG;
    }

    const size_t nb  = static_cast<size_t>((N * K) / 256);
    const uint8_t* s = static_cast<const uint8_t*>(src_ggml_kquant);
    uint16_t* pd     = reinterpret_cast<uint16_t*>(dst_d);
    uint16_t* pndm   = reinterpret_cast<uint16_t*>(dst_ndm);

    if (kind == ASCKIT_KQUANT_Q4_K) {
        for (size_t i = 0; i < nb; ++i) {
            const uint8_t* blk = s + i * 144u;
            uint16_t d_bits = 0, dm_bits = 0;
            std::memcpy(&d_bits,  blk + 0, 2);
            std::memcpy(&dm_bits, blk + 2, 2);
            pd[i]   = d_bits;
            pndm[i] = dm_bits ^ 0x8000u;
            for (int j = 0; j < 8; ++j) {
                uint8_t sc = 0, m = 0;
                kquant_get_scale_min_k4(j, blk + 4, &sc, &m);
                dst_sc[i * 8u + j] = static_cast<int8_t>(sc);
                dst_mn[i * 8u + j] = static_cast<int8_t>(m);
            }
            std::memcpy(dst_qs + i * 128u, blk + 16, 128u);
        }
    } else if (kind == ASCKIT_KQUANT_Q5_K) {
        for (size_t i = 0; i < nb; ++i) {
            const uint8_t* blk = s + i * 176u;
            uint16_t d_bits = 0, dm_bits = 0;
            std::memcpy(&d_bits,  blk + 0, 2);
            std::memcpy(&dm_bits, blk + 2, 2);
            pd[i]   = d_bits;
            pndm[i] = dm_bits ^ 0x8000u;
            for (int j = 0; j < 8; ++j) {
                uint8_t sc = 0, m = 0;
                kquant_get_scale_min_k4(j, blk + 4, &sc, &m);
                dst_sc[i * 8u + j] = static_cast<int8_t>(sc);
                dst_mn[i * 8u + j] = static_cast<int8_t>(m);
            }
            std::memcpy(dst_qh + i * 32u,  blk + 16, 32u);
            std::memcpy(dst_qs + i * 128u, blk + 48, 128u);
        }
    } else {
        for (size_t i = 0; i < nb; ++i) {
            const uint8_t* blk = s + i * 210u;
            std::memcpy(dst_qs + i * 128u, blk + 0,   128u);
            std::memcpy(dst_qh + i * 64u,  blk + 128, 64u);
            std::memcpy(dst_sc + i * 16u,  blk + 192, 16u);
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk + 208, 2);
            pd[i] = d_bits;
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_ggml_unpack_kquant_planar(asckit_kquant_kind_t kind,
                                                            int64_t              N,
                                                            int64_t              K,
                                                            const uint8_t*       src_qs,
                                                            const uint8_t*       src_qh,
                                                            const int8_t*        src_sc,
                                                            const int8_t*        src_mn,
                                                            const aclFloat16*    src_d,
                                                            const aclFloat16*    src_ndm,
                                                            void*                dst_ggml_kquant) {
    if (dst_ggml_kquant == nullptr || src_qs == nullptr || src_sc == nullptr || src_d == nullptr ||
        N <= 0 || K <= 0 || (K % 256) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t nb  = static_cast<size_t>((N * K) / 256);
    uint8_t* d_out   = static_cast<uint8_t*>(dst_ggml_kquant);
    const uint16_t* pd   = reinterpret_cast<const uint16_t*>(src_d);
    const uint16_t* pndm = reinterpret_cast<const uint16_t*>(src_ndm);

    if (kind == ASCKIT_KQUANT_Q4_K) {
        if (src_mn == nullptr || src_ndm == nullptr) return ASCKIT_ERR_INVALID_ARG;
        for (size_t i = 0; i < nb; ++i) {
            uint8_t* blk = d_out + i * 144u;
            uint16_t d_bits  = pd[i];
            uint16_t dm_bits = pndm[i] ^ 0x8000u;
            std::memcpy(blk + 0, &d_bits, 2);
            std::memcpy(blk + 2, &dm_bits, 2);
            uint8_t sc[8], m[8];
            for (int j = 0; j < 8; ++j) {
                sc[j] = static_cast<uint8_t>(src_sc[i * 8u + j]);
                m[j]  = static_cast<uint8_t>(src_mn[i * 8u + j]);
            }
            kquant_set_scale_min_k4(sc, m, blk + 4);
            std::memcpy(blk + 16, src_qs + i * 128u, 128u);
        }
    } else if (kind == ASCKIT_KQUANT_Q5_K) {
        if (src_qh == nullptr || src_mn == nullptr || src_ndm == nullptr) return ASCKIT_ERR_INVALID_ARG;
        for (size_t i = 0; i < nb; ++i) {
            uint8_t* blk = d_out + i * 176u;
            uint16_t d_bits  = pd[i];
            uint16_t dm_bits = pndm[i] ^ 0x8000u;
            std::memcpy(blk + 0, &d_bits, 2);
            std::memcpy(blk + 2, &dm_bits, 2);
            uint8_t sc[8], m[8];
            for (int j = 0; j < 8; ++j) {
                sc[j] = static_cast<uint8_t>(src_sc[i * 8u + j]);
                m[j]  = static_cast<uint8_t>(src_mn[i * 8u + j]);
            }
            kquant_set_scale_min_k4(sc, m, blk + 4);
            std::memcpy(blk + 16, src_qh + i * 32u,  32u);
            std::memcpy(blk + 48, src_qs + i * 128u, 128u);
        }
    } else if (kind == ASCKIT_KQUANT_Q6_K) {
        if (src_qh == nullptr) return ASCKIT_ERR_INVALID_ARG;
        for (size_t i = 0; i < nb; ++i) {
            uint8_t* blk = d_out + i * 210u;
            std::memcpy(blk + 0,   src_qs + i * 128u, 128u);
            std::memcpy(blk + 128, src_qh + i * 64u,  64u);
            std::memcpy(blk + 192, src_sc + i * 16u,  16u);
            uint16_t d_bits = pd[i];
            std::memcpy(blk + 208, &d_bits, 2);
        }
    } else {
        return ASCKIT_ERR_INVALID_ARG;
    }
    return ASCKIT_OK;
}

}  // extern "C"
