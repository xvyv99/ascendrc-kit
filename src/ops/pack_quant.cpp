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

}  // extern "C"
