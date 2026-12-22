#include "asckit/ops.h"

#include <cstdint>
#include <cstring>
#include <limits>

namespace {

constexpr size_t kQ8BlockSize  = 32;
constexpr size_t kQ8BlockBytes = sizeof(uint16_t) + kQ8BlockSize;  // 34B ggml block_q8_0

}  // namespace

extern "C" {

ASCKIT_API size_t asckit_f16_nz_bytes(int64_t rows, int64_t cols) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    const size_t r = static_cast<size_t>(rows);
    const size_t c = static_cast<size_t>(cols);
    if (r > std::numeric_limits<size_t>::max() - 15 ||
        c > std::numeric_limits<size_t>::max() - 15) {
        return 0;
    }
    const size_t r1 = (r + 15) / 16;
    const size_t c1 = (c + 15) / 16;
    if (r1 > std::numeric_limits<size_t>::max() / c1 / (256 * sizeof(uint16_t))) {
        return 0;
    }
    return c1 * r1 * 256 * sizeof(uint16_t);
}

ASCKIT_API asckit_status_t asckit_pack_f16_nz(int64_t           rows,
                                              int64_t           cols,
                                              const aclFloat16* src_nd,
                                              aclFloat16*       dst_nz) {
    if (src_nd == nullptr || dst_nz == nullptr || rows <= 0 || cols <= 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t M = static_cast<size_t>(rows);
    const size_t K = static_cast<size_t>(cols);
    const size_t nz_bytes = asckit_f16_nz_bytes(rows, cols);
    if (nz_bytes == 0) {
        return ASCKIT_ERR_OOM;
    }
    const size_t m1 = (M + 15) / 16;

    std::memset(dst_nz, 0, nz_bytes);
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src_nd);
    uint16_t*       d = reinterpret_cast<uint16_t*>(dst_nz);

    for (size_t m = 0; m < M; ++m) {
        const size_t mi = m / 16;
        const size_t mo = m % 16;
        const uint16_t* src_row = s + m * K;
        for (size_t k = 0; k < K; ++k) {
            const size_t ki = k / 16;
            const size_t ko = k % 16;
            d[((ki * m1 + mi) * 16 + mo) * 16 + ko] = src_row[k];
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_pack_f16_nz128_slab1024(int64_t           N,
                                                          int64_t           K,
                                                          const aclFloat16* src_nd,
                                                          aclFloat16*       dst_nz) {
    if (src_nd == nullptr || dst_nz == nullptr || N <= 0 || K <= 0 ||
        (N % 128) != 0 || (K % 1024) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles = static_cast<size_t>(N / 128);
    const size_t k_slabs = static_cast<size_t>(K / 1024);
    const size_t ku      = static_cast<size_t>(K);
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src_nd);
    uint16_t*       d = reinterpret_cast<uint16_t*>(dst_nz);

    // Layout: [N/128, K/1024, 64, 128, 16] (each 256KB slab is 100% linear contiguous!).
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128;
        for (size_t ks = 0; ks < k_slabs; ++ks) {
            const size_t k0 = ks * 1024;
            uint16_t* dst_slab = d + (nt * k_slabs + ks) * (128u * 1024u);
            for (size_t r = 0; r < 128; ++r) {
                const uint16_t* src_row = s + (n0 + r) * ku + k0;
                for (size_t kb = 0; kb < 64; ++kb) {
                    std::memcpy(dst_slab + (kb * 128u + r) * 16u,
                                src_row + kb * 16u,
                                16u * sizeof(uint16_t));
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_unpack_f16_nz128_slab1024(int64_t           N,
                                                            int64_t           K,
                                                            const aclFloat16* src_nz,
                                                            aclFloat16*       dst_nd) {
    if (src_nz == nullptr || dst_nd == nullptr || N <= 0 || K <= 0 ||
        (N % 128) != 0 || (K % 1024) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles = static_cast<size_t>(N / 128);
    const size_t k_slabs = static_cast<size_t>(K / 1024);
    const size_t ku      = static_cast<size_t>(K);
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src_nz);
    uint16_t*       d = reinterpret_cast<uint16_t*>(dst_nd);

    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128;
        for (size_t ks = 0; ks < k_slabs; ++ks) {
            const size_t k0 = ks * 1024;
            const uint16_t* src_slab = s + (nt * k_slabs + ks) * (128u * 1024u);
            for (size_t r = 0; r < 128; ++r) {
                uint16_t* dst_row = d + (n0 + r) * ku + k0;
                for (size_t kb = 0; kb < 64; ++kb) {
                    std::memcpy(dst_row + kb * 16u,
                                src_slab + (kb * 128u + r) * 16u,
                                16u * sizeof(uint16_t));
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_pack_q8_0_planar(int64_t     N,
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

ASCKIT_API asckit_status_t asckit_pack_q8_0_nz128_slab1024(int64_t     N,
                                                           int64_t     K,
                                                           const void* src_ggml_q8_0,
                                                           int8_t*     dst_qs_nz,
                                                           aclFloat16* dst_scales_nz) {
    if (src_ggml_q8_0 == nullptr || dst_qs_nz == nullptr || dst_scales_nz == nullptr ||
        N <= 0 || K <= 0 || (N % 128) != 0 || (K % 1024) != 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t n_tiles    = static_cast<size_t>(N / 128);
    const size_t k_slabs    = static_cast<size_t>(K / 1024);
    const size_t n_blocks_k = static_cast<size_t>(K / 32);
    const uint8_t* src      = static_cast<const uint8_t*>(src_ggml_q8_0);
    uint16_t*      sc_dst   = reinterpret_cast<uint16_t*>(dst_scales_nz);

    // qs:     [N/128, K/1024, 32, 2, 128, 16] int8  (exact match to F16 NZ128-slab1024!)
    // scales: [N/128, K/1024, 32, 128]        fp16
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128;
        for (size_t ks = 0; ks < k_slabs; ++ks) {
            const size_t slab_idx = nt * k_slabs + ks;
            int8_t*   qs_slab = dst_qs_nz + slab_idx * (128u * 1024u);
            uint16_t* sc_slab = sc_dst    + slab_idx * (32u * 128u);
            const size_t blk0 = ks * 32u;
            for (size_t r = 0; r < 128u; ++r) {
                const uint8_t* row_src = src + ((n0 + r) * n_blocks_k + blk0) * kQ8BlockBytes;
                for (size_t b = 0; b < 32u; ++b) {
                    const uint8_t* blk = row_src + b * kQ8BlockBytes;
                    uint16_t d_bits = 0;
                    std::memcpy(&d_bits, blk, sizeof(uint16_t));
                    sc_slab[b * 128u + r] = d_bits;
                    int8_t* q_dst_base = qs_slab + b * (2u * 128u * 16u) + r * 16u;
                    std::memcpy(q_dst_base,                 blk + 2,      16);
                    std::memcpy(q_dst_base + (128u * 16u),  blk + 2 + 16, 16);
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_unpack_q8_0_nz128_slab1024(int64_t           N,
                                                             int64_t           K,
                                                             const int8_t*     src_qs_nz,
                                                             const aclFloat16* src_scales_nz,
                                                             void*             dst_ggml_q8_0) {
    if (src_qs_nz == nullptr || src_scales_nz == nullptr || dst_ggml_q8_0 == nullptr ||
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
            const int8_t*   qs_slab = src_qs_nz + slab_idx * (128u * 1024u);
            const uint16_t* sc_slab = sc_src    + slab_idx * (32u * 128u);
            const size_t blk0 = ks * 32u;
            for (size_t r = 0; r < 128u; ++r) {
                uint8_t* row_dst = dst + ((n0 + r) * n_blocks_k + blk0) * kQ8BlockBytes;
                for (size_t b = 0; b < 32u; ++b) {
                    uint8_t* blk = row_dst + b * kQ8BlockBytes;
                    uint16_t d_bits = sc_slab[b * 128u + r];
                    std::memcpy(blk, &d_bits, sizeof(uint16_t));
                    const int8_t* q_src_base = qs_slab + b * (2u * 128u * 16u) + r * 16u;
                    std::memcpy(blk + 2,      q_src_base,                16);
                    std::memcpy(blk + 2 + 16, q_src_base + (128u * 16u), 16);
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_pack_q8_0_i8nz_slab1024(int64_t     N,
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

    // qs:     [N/128, K/1024, 32, 128, 32] int8  (exact INT8 Cube L1 FRACTAL_NZ C0=32!)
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

ASCKIT_API asckit_status_t asckit_unpack_q8_0_i8nz_slab1024(int64_t           N,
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

ASCKIT_API asckit_status_t asckit_pack_q4_0_i4nz_slab1024(int64_t     N,
                                                          int64_t     K,
                                                          const void* src_ggml_q4_0,
                                                          uint8_t*    dst_qs_i4nz,
                                                          aclFloat16* dst_scales_nz) {
    constexpr size_t kQ4BlockBytes = 18;  // 2B fp16 d + 16B packed nibbles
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
                        sc_half[bp * 128u + r]          = de;
                        sc_half[1024u + bp * 128u + r]  = do_;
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

ASCKIT_API asckit_status_t asckit_unpack_q4_0_i4nz_slab1024(int64_t           N,
                                                            int64_t           K,
                                                            const uint8_t*    src_qs_i4nz,
                                                            const aclFloat16* src_scales_nz,
                                                            void*             dst_ggml_q4_0) {
    constexpr size_t kQ4BlockBytes = 18;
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

}  // extern "C"
