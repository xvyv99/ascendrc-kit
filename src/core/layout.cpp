#include "asckit/core.h"

#include <cstdint>
#include <cstring>
#include <limits>

extern "C" {

ASCKIT_API size_t asckit_core_f16_nz_bytes(int64_t rows, int64_t cols) {
    if (rows <= 0 || cols <= 0) return 0;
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

ASCKIT_API asckit_status_t asckit_core_pack_f16_nz(int64_t           rows,
                                                   int64_t           cols,
                                                   const aclFloat16* src_nd,
                                                   aclFloat16*       dst_nz) {
    if (src_nd == nullptr || dst_nz == nullptr || rows <= 0 || cols <= 0) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    const size_t M = static_cast<size_t>(rows);
    const size_t K = static_cast<size_t>(cols);
    const size_t nz_bytes = asckit_core_f16_nz_bytes(rows, cols);
    if (nz_bytes == 0) return ASCKIT_ERR_OOM;
    const size_t m1 = (M + 15) / 16;

    std::memset(dst_nz, 0, nz_bytes);
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src_nd);
    uint16_t*       d = reinterpret_cast<uint16_t*>(dst_nz);
    for (size_t m = 0; m < M; ++m) {
        const size_t mi = m / 16, mo = m % 16;
        const uint16_t* src_row = s + m * K;
        for (size_t k = 0; k < K; ++k) {
            const size_t ki = k / 16, ko = k % 16;
            d[((ki * m1 + mi) * 16 + mo) * 16 + ko] = src_row[k];
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_core_pack_f16_nz128(int64_t           N,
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

    // Layout: [N/128, K/1024, 64, 128, 16] (each 256 KB slab is contiguous!).
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 128;
        for (size_t ks = 0; ks < k_slabs; ++ks) {
            const size_t k0 = ks * 1024;
            uint16_t* dst_slab = d + (nt * k_slabs + ks) * (128u * 1024u);
            for (size_t r = 0; r < 128; ++r) {
                const uint16_t* src_row = s + (n0 + r) * ku + k0;
                for (size_t kb = 0; kb < 64; ++kb) {
                    std::memcpy(dst_slab + (kb * 128u + r) * 16u,
                                src_row + kb * 16u, 16u * sizeof(uint16_t));
                }
            }
        }
    }
    return ASCKIT_OK;
}

ASCKIT_API asckit_status_t asckit_core_unpack_f16_nz128(int64_t           N,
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
                                src_slab + (kb * 128u + r) * 16u, 16u * sizeof(uint16_t));
                }
            }
        }
    }
    return ASCKIT_OK;
}

}  // extern "C"
