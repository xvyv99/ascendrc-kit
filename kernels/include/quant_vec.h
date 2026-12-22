#pragma once

#include "kernel_operator.h"

namespace asckit::quant_vec {

// 4x-unrolled single-pass fused Q4 nibble unpack (unsigned [0..15] per byte)
// via dav-m300 vector intrinsics: zero mem_bar, zero PipeBarrier.
template <uint16_t NUM_GROUPS_OF_4>
__aicore__ inline void unpack_q4_u16_fused4(
    const AscendC::LocalTensor<uint16_t>& ubLo,
    const AscendC::LocalTensor<uint16_t>& ubHi,
    const AscendC::LocalTensor<uint16_t>& ubSrc,
    const AscendC::LocalTensor<uint16_t>& ubMask128) {
    __ubuf__ uint16_t* pLo = (__ubuf__ uint16_t*)ubLo.GetPhyAddr();
    __ubuf__ uint16_t* pHi = (__ubuf__ uint16_t*)ubHi.GetPhyAddr();
    __ubuf__ uint16_t* pS  = (__ubuf__ uint16_t*)ubSrc.GetPhyAddr();
    __ubuf__ uint16_t* pM  = (__ubuf__ uint16_t*)ubMask128.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u16 vM, s0, s1, s2, s3, l0, l1, l2, l3, h0, h1, h2, h3;
        uint32_t sreg = 128u;
        vector_bool preg = plt_b16(sreg, POST_UPDATE);
        vlds(vM, pM, 0, NORM);
        for (uint16_t j = 0; j < NUM_GROUPS_OF_4; ++j) {
            const uint32_t r = static_cast<uint32_t>(j) * 512u;
            vlds(s0, pS, r,         NORM);
            vlds(s1, pS, r + 128u,  NORM);
            vlds(s2, pS, r + 256u,  NORM);
            vlds(s3, pS, r + 384u,  NORM);
            vand(l0, s0, vM, preg, MODE_ZEROING);
            vand(l1, s1, vM, preg, MODE_ZEROING);
            vand(l2, s2, vM, preg, MODE_ZEROING);
            vand(l3, s3, vM, preg, MODE_ZEROING);
            vshrs(h0, s0, (int16_t)4, preg, MODE_ZEROING);
            vshrs(h1, s1, (int16_t)4, preg, MODE_ZEROING);
            vshrs(h2, s2, (int16_t)4, preg, MODE_ZEROING);
            vshrs(h3, s3, (int16_t)4, preg, MODE_ZEROING);
            vand(h0, h0, vM, preg, MODE_ZEROING);
            vand(h1, h1, vM, preg, MODE_ZEROING);
            vand(h2, h2, vM, preg, MODE_ZEROING);
            vand(h3, h3, vM, preg, MODE_ZEROING);
            vsts(l0, pLo, r,        NORM_B16, preg);
            vsts(l1, pLo, r + 128u, NORM_B16, preg);
            vsts(l2, pLo, r + 256u, NORM_B16, preg);
            vsts(l3, pLo, r + 384u, NORM_B16, preg);
            vsts(h0, pHi, r,        NORM_B16, preg);
            vsts(h1, pHi, r + 128u, NORM_B16, preg);
            vsts(h2, pHi, r + 256u, NORM_B16, preg);
            vsts(h3, pHi, r + 384u, NORM_B16, preg);
        }
    }
}

// Single-pass Q4 nibble unpack directly to SIGNED int8 [-8..+7] per byte!
// Eliminates Adds(-8.0f) + PipeBarrier completely:
//   b3 = (q & 0x0808) * 31  -> 0x00 or 0xF8 per byte (8*31=248<=255, zero carry!)
//   hi = 0xF8F8 - b3        -> 0xF8 if q<8, 0x00 if q>=8 (zero borrow!)
//   out = (q & 0x0707) | hi -> exact two's complement int8(q - 8) in [-8..+7].
template <uint16_t NUM_GROUPS_OF_4>
__aicore__ inline void unpack_q4_u16_signed4(
    const AscendC::LocalTensor<uint16_t>& ubLo,
    const AscendC::LocalTensor<uint16_t>& ubHi,
    const AscendC::LocalTensor<uint16_t>& ubSrc,
    const AscendC::LocalTensor<uint16_t>& ubConst512) {
    __ubuf__ uint16_t* pLo = (__ubuf__ uint16_t*)ubLo.GetPhyAddr();
    __ubuf__ uint16_t* pHi = (__ubuf__ uint16_t*)ubHi.GetPhyAddr();
    __ubuf__ uint16_t* pS  = (__ubuf__ uint16_t*)ubSrc.GetPhyAddr();
    __ubuf__ uint16_t* pC  = (__ubuf__ uint16_t*)ubConst512.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u16 v07, v08, vF8, v31, s, l, h, b3, t;
        uint32_t sreg = 128u;
        vector_bool preg = plt_b16(sreg, POST_UPDATE);
        vlds(v07, pC,        0, NORM);
        vlds(v08, pC + 128u, 0, NORM);
        vlds(vF8, pC + 256u, 0, NORM);
        vlds(v31, pC + 384u, 0, NORM);
        for (uint16_t j = 0; j < static_cast<uint16_t>(NUM_GROUPS_OF_4 * 4u); ++j) {
            const uint32_t r = static_cast<uint32_t>(j) * 128u;
            vlds(s, pS, r, NORM);
            vand(l,  s,  v07, preg, MODE_ZEROING);
            vand(b3, s,  v08, preg, MODE_ZEROING);
            vmul(t,  b3, v31, preg, MODE_ZEROING);
            vsub(t,  vF8, t,  preg, MODE_ZEROING);
            vor(l,   l,  t,   preg, MODE_ZEROING);
            vsts(l,  pLo, r, NORM_B16, preg);

            vshrs(h, s,  (int16_t)4, preg, MODE_ZEROING);
            vand(b3, h,  v08, preg, MODE_ZEROING);
            vand(h,  h,  v07, preg, MODE_ZEROING);
            vmul(t,  b3, v31, preg, MODE_ZEROING);
            vsub(t,  vF8, t,  preg, MODE_ZEROING);
            vor(h,   h,  t,   preg, MODE_ZEROING);
            vsts(h,  pHi, r, NORM_B16, preg);
        }
    }
}

// 4x-unrolled full-width 256B split: [128, 32] -> [2, 128, 16] half/uint16
// via dav-m300 vsldb(blkStride=2). 8x fewer instructions than Adds(mask=16).
__aicore__ inline void split_128x32_to_2x128x16_u16(
    const AscendC::LocalTensor<uint16_t>& ubDstLo,
    const AscendC::LocalTensor<uint16_t>& ubDstHi,
    const AscendC::LocalTensor<uint16_t>& ubSrc) {
    __ubuf__ uint16_t* pLo = (__ubuf__ uint16_t*)ubDstLo.GetPhyAddr();
    __ubuf__ uint16_t* pHi = (__ubuf__ uint16_t*)ubDstHi.GetPhyAddr();
    __ubuf__ uint16_t* pS  = (__ubuf__ uint16_t*)ubSrc.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u16 l0, l1, l2, l3, h0, h1, h2, h3;
        vector_bool preg = pset_b16(PAT_ALL);
        uint32_t sc = (2u << 16);
        for (uint16_t j = 0; j < 4u; ++j) {
            const uint32_t os = static_cast<uint32_t>(j) * 1024u;
            const uint32_t od = static_cast<uint32_t>(j) * 512u;
            vsldb(l0, pS + os,         sc, preg);
            vsldb(l1, pS + os + 256u,  sc, preg);
            vsldb(l2, pS + os + 512u,  sc, preg);
            vsldb(l3, pS + os + 768u,  sc, preg);
            vsldb(h0, pS + os + 16u,   sc, preg);
            vsldb(h1, pS + os + 272u,  sc, preg);
            vsldb(h2, pS + os + 528u,  sc, preg);
            vsldb(h3, pS + os + 784u,  sc, preg);
            vsts(l0, pLo, od,         NORM_B16, preg);
            vsts(l1, pLo, od + 128u,  NORM_B16, preg);
            vsts(l2, pLo, od + 256u,  NORM_B16, preg);
            vsts(l3, pLo, od + 384u,  NORM_B16, preg);
            vsts(h0, pHi, od,         NORM_B16, preg);
            vsts(h1, pHi, od + 128u,  NORM_B16, preg);
            vsts(h2, pHi, od + 256u,  NORM_B16, preg);
            vsts(h3, pHi, od + 384u,  NORM_B16, preg);
        }
    }
}

}  // namespace asckit::quant_vec
