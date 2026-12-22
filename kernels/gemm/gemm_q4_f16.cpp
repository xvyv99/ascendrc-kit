#include "kernel_operator.h"
#include "abi_params.h"

namespace {

// 4x-unrolled single-pass fused Q4 nibble unpack directly to SIGNED int8 [-8..+7] per byte!
// Eliminates Adds(-8.0f) + PipeBarrier completely:
//   b3 = (q & 0x0808) * 31  -> 0x00 or 0xF8 per byte (8*31=248<=255, zero carry!)
//   hi = 0xF8F8 - b3        -> 0xF8 if q<8, 0x00 if q>=8 (zero borrow!)
//   out = (q & 0x0707) | hi -> exact two's complement int8(q - 8) in [-8..+7]!
template <uint16_t NUM_GROUPS_OF_4>
__aicore__ inline void unpack_q4_u16_signed4(
    const AscendC::LocalTensor<uint16_t>& ubLo,
    const AscendC::LocalTensor<uint16_t>& ubHi,
    const AscendC::LocalTensor<uint16_t>& ubSrc,
    const AscendC::LocalTensor<uint16_t>& ubConst) {
    __ubuf__ uint16_t* pLo = (__ubuf__ uint16_t*)ubLo.GetPhyAddr();
    __ubuf__ uint16_t* pHi = (__ubuf__ uint16_t*)ubHi.GetPhyAddr();
    __ubuf__ uint16_t* pS  = (__ubuf__ uint16_t*)ubSrc.GetPhyAddr();
    __ubuf__ uint16_t* pC  = (__ubuf__ uint16_t*)ubConst.GetPhyAddr();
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
            // lo nibble (even block)
            vand(l,  s,  v07, preg, MODE_ZEROING);
            vand(b3, s,  v08, preg, MODE_ZEROING);
            vmul(t,  b3, v31, preg, MODE_ZEROING);
            vsub(t,  vF8, t,  preg, MODE_ZEROING);
            vor(l,   l,  t,   preg, MODE_ZEROING);
            vsts(l,  pLo, r, NORM_B16, preg);
            // hi nibble (odd block)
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

// 4x-unrolled full-width 256B split: [128, 32] -> [2, 128, 16] half/uint16 via dav-m300 vsldb(blkStride=2).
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

// Dequant one [128, 1024] Q4_0 i4nz slab directly into L1 B1 (FP16 NZ128-slab1024 layout).
// ZERO FP16 weight write/read to DDR! Double-buffered MTE2 || V || MTE3 using EVENT_ID2/3 only.
__aicore__ inline void dequant_q4_slab_to_b1(
    const AscendC::LocalTensor<half>&     b1_dst,
    const AscendC::GlobalTensor<uint16_t>& gQs,
    const AscendC::GlobalTensor<half>&    gSc,
    uint64_t slab_idx,
    const AscendC::LocalTensor<uint16_t>& ubQs_0,
    const AscendC::LocalTensor<uint16_t>& ubQs_1,
    const AscendC::LocalTensor<half>&     ubSc_0,
    const AscendC::LocalTensor<half>&     ubSc_1,
    const AscendC::LocalTensor<uint16_t>& ubLo_u16,
    const AscendC::LocalTensor<uint16_t>& ubHi_u16,
    const AscendC::LocalTensor<int8_t>&   ubLo_i8,
    const AscendC::LocalTensor<int8_t>&   ubHi_i8,
    const AscendC::LocalTensor<half>&     ubSc32,
    const AscendC::LocalTensor<half>&     ubTmp,
    const AscendC::LocalTensor<half>&     ubOut_0,
    const AscendC::LocalTensor<half>&     ubOut_1,
    const AscendC::LocalTensor<uint16_t>& ubMask) {
    constexpr uint32_t kPairs     = 2u;
    constexpr uint32_t kTileU16   = (kPairs * 128u * 32u) / 2u;  // 4096 uint16 = 8 KB
    constexpr uint32_t kParityEl  = kPairs * 128u * 32u;         // 8192 elems
    constexpr uint32_t kOutElems  = 2u * kParityEl;              // 16384 halfs = 32 KB
    constexpr uint32_t kScPerHalf = kPairs * 128u;               // 256 halfs

    const AscendC::BrcbRepeatParams brcb16_p(1, 8);
    const uint64_t slab_qs_base = slab_idx * (8u * kTileU16);
    const uint64_t slab_sc_base = slab_idx * (2u * 2048u);

    auto ubTmp_u16 = ubTmp.template ReinterpretCast<uint16_t>();

    // Issue chunk 0 prefetch immediately.
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::DataCopy(ubQs_0, gQs[slab_qs_base], kTileU16);
    AscendC::DataCopy(ubSc_0[0],          gSc[slab_sc_base],         kScPerHalf);
    AscendC::DataCopy(ubSc_0[kScPerHalf], gSc[slab_sc_base + 1024u], kScPerHalf);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

    for (uint32_t ci = 0u; ci < 8u; ++ci) {
        const uint32_t cur = ci & 1u;
        const event_t  ev  = cur ? EVENT_ID3 : EVENT_ID2;

        // Prefetch next chunk (ci+1) asynchronously on MTE2 while V processes ci.
        if (ci + 1u < 8u) {
            const uint32_t nci  = ci + 1u;
            const uint32_t nh   = nci >> 2u;
            const uint32_t nc   = nci & 3u;
            const uint32_t nsl  = nci & 1u;
            const event_t  nev  = nsl ? EVENT_ID3 : EVENT_ID2;
            const uint64_t nqs  = slab_qs_base + static_cast<uint64_t>(nci) * kTileU16;
            const uint64_t nsc  = slab_sc_base + static_cast<uint64_t>(nh) * 2048u + nc * kScPerHalf;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
            AscendC::DataCopy(nsl ? ubQs_1 : ubQs_0, gQs[nqs], kTileU16);
            auto lScN = nsl ? ubSc_1 : ubSc_0;
            AscendC::DataCopy(lScN[0],          gSc[nsc],         kScPerHalf);
            AscendC::DataCopy(lScN[kScPerHalf], gSc[nsc + 1024u], kScPerHalf);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
        }

        auto lQs  = cur ? ubQs_1  : ubQs_0;
        auto lSc  = cur ? ubSc_1  : ubSc_0;
        auto lOut = cur ? ubOut_1 : ubOut_0;
        auto lOut_u16 = lOut.template ReinterpretCast<uint16_t>();

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        unpack_q4_u16_signed4<8u>(ubLo_u16, ubHi_u16, lQs, ubMask);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
        AscendC::PipeBarrier<PIPE_V>();

        // Even parity: ZERO Adds(-8), 1x Brcb(1,8) (half the PAT_VL8 stores!), split then scale!
        AscendC::Cast(ubTmp, ubLo_i8, AscendC::RoundMode::CAST_NONE, kParityEl);
        AscendC::Brcb(ubSc32, lSc[0], static_cast<uint8_t>(kScPerHalf / 8u), brcb16_p);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t bp = 0u; bp < kPairs; ++bp) {
            const uint32_t dst_o = (2u * bp) * 4096u;
            split_128x32_to_2x128x16_u16(lOut_u16[dst_o], lOut_u16[dst_o + 2048u], ubTmp_u16[bp * 4096u]);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t bp = 0u; bp < kPairs; ++bp) {
            const uint32_t dst_o = (2u * bp) * 4096u;
            const uint32_t sc_o  = bp * 2048u;
            AscendC::Mul(lOut[dst_o],         lOut[dst_o],         ubSc32[sc_o], 2048u);
            AscendC::Mul(lOut[dst_o + 2048u], lOut[dst_o + 2048u], ubSc32[sc_o], 2048u);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Odd parity: same zero-Adds(-8), 1x Brcb(1,8) path!
        AscendC::Cast(ubTmp, ubHi_i8, AscendC::RoundMode::CAST_NONE, kParityEl);
        AscendC::Brcb(ubSc32, lSc[kScPerHalf], static_cast<uint8_t>(kScPerHalf / 8u), brcb16_p);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t bp = 0u; bp < kPairs; ++bp) {
            const uint32_t dst_o = (2u * bp + 1u) * 4096u;
            split_128x32_to_2x128x16_u16(lOut_u16[dst_o], lOut_u16[dst_o + 2048u], ubTmp_u16[bp * 4096u]);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t bp = 0u; bp < kPairs; ++bp) {
            const uint32_t dst_o = (2u * bp + 1u) * 4096u;
            const uint32_t sc_o  = bp * 2048u;
            AscendC::Mul(lOut[dst_o],         lOut[dst_o],         ubSc32[sc_o], 2048u);
            AscendC::Mul(lOut[dst_o + 2048u], lOut[dst_o + 2048u], ubSc32[sc_o], 2048u);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
        AscendC::DataCopy(b1_dst[ci * kOutElems], lOut, kOutElems);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
    }
}

// Dequant one [128, 1024] Q8_0 i8nz slab directly into L1 B1 (FP16 NZ128-slab1024 layout).
__aicore__ inline void dequant_q8_slab_to_b1(
    const AscendC::LocalTensor<half>&   b1_dst,
    const AscendC::GlobalTensor<int8_t>& gQs,
    const AscendC::GlobalTensor<half>&  gSc,
    uint64_t slab_idx,
    const AscendC::LocalTensor<int8_t>& ubQs_0,
    const AscendC::LocalTensor<int8_t>& ubQs_1,
    const AscendC::LocalTensor<half>&   ubSc_0,
    const AscendC::LocalTensor<half>&   ubSc_1,
    const AscendC::LocalTensor<half>&   ubSc32,
    const AscendC::LocalTensor<half>&   ubTmp,
    const AscendC::LocalTensor<half>&   ubOut_0,
    const AscendC::LocalTensor<half>&   ubOut_1) {
    constexpr uint32_t kTileB     = 4u;
    constexpr uint32_t kTileSc    = kTileB * 128u;   // 512 scales
    constexpr uint32_t kTileElems = kTileSc * 32u;   // 16384 elems

    const AscendC::BrcbRepeatParams brcb_p(2, 16);
    const uint64_t slab_qs_base = slab_idx * (8u * kTileElems);
    const uint64_t slab_sc_base = slab_idx * (8u * kTileSc);
    auto ubTmp_u16 = ubTmp.template ReinterpretCast<uint16_t>();

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::DataCopy(ubQs_0, gQs[slab_qs_base], kTileElems);
    AscendC::DataCopy(ubSc_0, gSc[slab_sc_base], kTileSc);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

    for (uint32_t ci = 0u; ci < 8u; ++ci) {
        const uint32_t cur = ci & 1u;
        const event_t  ev  = cur ? EVENT_ID3 : EVENT_ID2;

        if (ci + 1u < 8u) {
            const uint32_t nci = ci + 1u;
            const uint32_t nsl = nci & 1u;
            const event_t  nev = nsl ? EVENT_ID3 : EVENT_ID2;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
            AscendC::DataCopy(nsl ? ubQs_1 : ubQs_0, gQs[slab_qs_base + nci * kTileElems], kTileElems);
            AscendC::DataCopy(nsl ? ubSc_1 : ubSc_0, gSc[slab_sc_base + nci * kTileSc],    kTileSc);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
        }

        auto lQs  = cur ? ubQs_1  : ubQs_0;
        auto lSc  = cur ? ubSc_1  : ubSc_0;
        auto lOut = cur ? ubOut_1 : ubOut_0;
        auto lOut_u16 = lOut.template ReinterpretCast<uint16_t>();

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
        AscendC::Cast(ubTmp, lQs, AscendC::RoundMode::CAST_NONE, kTileElems);
        AscendC::Brcb(ubSc32[0],  lSc, static_cast<uint8_t>(kTileSc / 8u), brcb_p);
        AscendC::Brcb(ubSc32[16], lSc, static_cast<uint8_t>(kTileSc / 8u), brcb_p);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(ubTmp, ubTmp, ubSc32, kTileElems);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t b = 0u; b < kTileB; ++b) {
            split_128x32_to_2x128x16_u16(lOut_u16[b * 4096u], lOut_u16[b * 4096u + 2048u], ubTmp_u16[b * 4096u]);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
        AscendC::DataCopy(b1_dst[ci * kTileElems], lOut, kTileElems);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
    }
}

}  // namespace

// Fused Q4_0 i4nz-slab1024 -> FP16 Cube GEMM: C[M, N] = A_f16[M, K] * dequant(B_i4nz)^T.
// Requires M % 128 == 0, N % 128 == 0, K % 1024 == 0.
// Completely eliminates dqQ4 FP16 weight DDR write/read roundtrip!
extern "C" __global__ __aicore__ void asckit_k_gemm_q4_0_i4nz_f16(asckit_q8_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0u || N == 0u || K == 0u || (M % 128u) != 0u || (N % 128u) != 0u || (K % 1024u) != 0u) {
        return;
    }

    constexpr uint32_t BM         = 128u;
    constexpr uint32_t BN         = 128u;
    constexpr uint32_t BK         = 64u;
    constexpr uint32_t kSlab      = 1024u;
    constexpr uint32_t kSlabElems = BN * kSlab;     // 131072 halfs = 256 KB
    constexpr uint32_t kPerSlab   = kSlab / BK;     // 16
    constexpr uint16_t mB         = BM / 16u;       // 8
    constexpr uint16_t nB         = BN / 16u;       // 8
    constexpr uint16_t kB         = BK / 16u;       // 4

    constexpr uint32_t kTileU16   = 4096u;
    constexpr uint32_t kParityEl  = 8192u;
    constexpr uint32_t kOutElems  = 16384u;
    constexpr uint32_t kScPerHalf = 256u;

    const uint32_t mTiles = M / BM;
    const uint32_t nTiles = N / BN;
    const uint32_t nSlabs = K / kSlab;
    const uint32_t total_steps = nTiles * nSlabs;
    const bool ks_outer = (mTiles > 1u && nSlabs > 1u) &&
                          (static_cast<uint64_t>(M) * K > 2097152ull) &&
                          (static_cast<uint64_t>(M) * N <= 1048576ull);

    AscendC::GlobalTensor<half>     gA, gSc;
    AscendC::GlobalTensor<uint16_t> gQs;
    AscendC::GlobalTensor<float>    gC;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.A_f32)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(p.B_qs_i8)),
                        static_cast<uint64_t>(total_steps) * (8u * kTileU16));
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales_f16)),
                        static_cast<uint64_t>(total_steps) * 4096u);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C_f32)), static_cast<uint64_t>(M) * N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;

    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bSc, bUnp, bSc32, bTmp, bOut, bMask;

    // L1: 256(A1) + 512(B1[2]) = 768 KB <= 1 MB.
    // L0: 32(A2[2]) + 32(B2[2]) + 128(CO1[2]).
    // UB: 16(Qs[2]) + 2(Sc[2]) + 16(Unp) + 16(Sc32) + 16(Tmp) + 64(Out[2]) + 0.25 = 130.25 KB <= 248 KB.
    pipe.InitBuffer(bufA1, BM * kSlab * sizeof(half));
    pipe.InitBuffer(bufB1, 2 * kSlabElems * sizeof(half));
    pipe.InitBuffer(qA2,   2, BM * BK * sizeof(half));
    pipe.InitBuffer(qB2,   2, BK * BN * sizeof(half));
    pipe.InitBuffer(bufC,  2 * BM * BN * sizeof(float));

    pipe.InitBuffer(bQs,   2 * kTileU16 * sizeof(uint16_t));
    pipe.InitBuffer(bSc,   2 * 2u * kScPerHalf * sizeof(half));
    pipe.InitBuffer(bUnp,  2u * kTileU16 * sizeof(uint16_t));
    pipe.InitBuffer(bSc32, kParityEl * sizeof(half));
    pipe.InitBuffer(bTmp,  kParityEl * sizeof(half));
    pipe.InitBuffer(bOut,  2 * kOutElems * sizeof(half));
    pipe.InitBuffer(bMask, 512u * sizeof(uint16_t));

    auto a1       = bufA1.Get<half>();
    auto b1_0     = bufB1.Get<half>()[0];
    auto b1_1     = bufB1.Get<half>()[kSlabElems];
    auto c_0      = bufC.Get<float>()[0];
    auto c_1      = bufC.Get<float>()[BM * BN];

    auto ubQs_0   = bQs.Get<uint16_t>()[0];
    auto ubQs_1   = bQs.Get<uint16_t>()[kTileU16];
    auto ubSc_0   = bSc.Get<half>()[0];
    auto ubSc_1   = bSc.Get<half>()[2u * kScPerHalf];
    auto ubLo_u16 = bUnp.Get<uint16_t>()[0];
    auto ubHi_u16 = bUnp.Get<uint16_t>()[kTileU16];
    auto ubLo_i8  = bUnp.Get<int8_t>()[0];
    auto ubHi_i8  = bUnp.Get<int8_t>()[kParityEl];
    auto ubSc32   = bSc32.Get<half>();
    auto ubTmp    = bTmp.Get<half>();
    auto ubOut_0  = bOut.Get<half>()[0];
    auto ubOut_1  = bOut.Get<half>()[kOutElems];
    auto ubMask   = bMask.Get<uint16_t>();

    AscendC::Duplicate(ubMask[0],    static_cast<uint16_t>(0x0707u), 128u);
    AscendC::Duplicate(ubMask[128u], static_cast<uint16_t>(0x0808u), 128u);
    AscendC::Duplicate(ubMask[256u], static_cast<uint16_t>(0xF8F8u), 128u);
    AscendC::Duplicate(ubMask[384u], static_cast<uint16_t>(31u),     128u);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

    // Prologue: dequant slab 0 into b1_0!
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    dequant_q4_slab_to_b1(b1_0, gQs, gSc, 0u,
                          ubQs_0, ubQs_1, ubSc_0, ubSc_1,
                          ubLo_u16, ubHi_u16, ubLo_i8, ubHi_i8,
                          ubSc32, ubTmp, ubOut_0, ubOut_1, ubMask);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);

    uint32_t global_c_step = 0u;
    bool atomic_on = false;

    for (uint32_t step = 0u; step < total_steps; ++step) {
        const uint32_t nt  = ks_outer ? (step % nTiles) : (step / nSlabs);
        const uint32_t ks  = ks_outer ? (step / nTiles) : (step % nSlabs);
        const uint32_t cur = step & 1u;
        const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
        auto b1_cur = cur ? b1_1 : b1_0;

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(bev);

        const bool want_atomic = (ks > 0u);
        if (want_atomic != atomic_on) {
            AscendC::PipeBarrier<PIPE_FIX>();
            if (want_atomic) AscendC::SetAtomicAdd<float>();
            else             AscendC::SetAtomicNone();
            atomic_on = want_atomic;
        }

        for (uint32_t mt = 0u; mt < mTiles; ++mt) {
            const uint32_t m0 = mt * BM;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
            AscendC::Nd2NzParams ndA(1, BM, kSlab, 0, K, BM, 1, 0);
            AscendC::DataCopy(a1, gA[static_cast<uint64_t>(m0) * K + ks * kSlab], ndA);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

            const uint32_t cbuf = global_c_step & 1u;
            const event_t  cev  = cbuf ? EVENT_ID1 : EVENT_ID0;
            auto lC = cbuf ? c_1 : c_0;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cev);

            for (uint32_t lk = 0u; lk < kPerSlab; ++lk) {
                const uint32_t kb0 = lk * kB;
                auto a2 = qA2.template AllocTensor<half>();
                auto b2 = qB2.template AllocTensor<half>();
                for (uint16_t mi = 0; mi < mB; ++mi) {
                    AscendC::LoadData2DParams pA(mi, kB, mB, 0, 0, false, 0);
                    AscendC::LoadData(a2[mi * kB * 256], a1[kb0 * BM * 16], pA);
                }
                AscendC::LoadData2DParams pB(0, kB * nB, 1, 0, 0, false, 0);
                AscendC::LoadData(b2, b1_cur[kb0 * BN * 16], pB);
                qA2.EnQue(a2);
                qB2.EnQue(b2);
                a2 = qA2.template DeQue<half>();
                b2 = qB2.template DeQue<half>();
                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = BK;
                mp.cmatrixInitVal = (lk == 0u);
                AscendC::Mmad(lC, a2, b2, mp);
                qA2.FreeTensor(a2);
                qB2.FreeTensor(b2);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
            if (mt + 1u == mTiles) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(bev);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cev);

            // OVERLAP: While 16x Mmad runs on Cube, prefetch & dequant step+1 into b1_nxt!
            if (mt == 0u && step + 1u < total_steps) {
                const uint32_t nstep  = step + 1u;
                const uint32_t nnt    = ks_outer ? (nstep % nTiles) : (nstep / nSlabs);
                const uint32_t nks    = ks_outer ? (nstep / nTiles) : (nstep % nSlabs);
                const uint64_t nb_idx = static_cast<uint64_t>(nnt) * nSlabs + nks;
                const uint32_t nxt    = nstep & 1u;
                const event_t  nev    = nxt ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(nev);
                dequant_q4_slab_to_b1(nxt ? b1_1 : b1_0, gQs, gSc, nb_idx,
                                      ubQs_0, ubQs_1, ubSc_0, ubSc_1,
                                      ubLo_u16, ubHi_u16, ubLo_i8, ubHi_i8,
                                      ubSc32, ubTmp, ubOut_0, ubOut_1, ubMask);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(nev);
            }

            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cev);
            AscendC::FixpipeParams<float> fp;
            fp.cburstNum = nB; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = N;
            fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
            fp.quantParams.quantPre = QuantMode_t::NoQuant;
            AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + nt * BN], lC, fp);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cev);
            ++global_c_step;
        }
    }

    if (atomic_on) {
        AscendC::PipeBarrier<PIPE_FIX>();
        AscendC::SetAtomicNone();
    }
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
}

// Fused Q8_0 i8nz-slab1024 -> FP16 Cube GEMM: C[M, N] = A_f16[M, K] * dequant(B_i8nz)^T.
// Requires M % 128 == 0, N % 128 == 0, K % 1024 == 0.
extern "C" __global__ __aicore__ void asckit_k_gemm_q8_0_i8nz_f16(asckit_q8_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0u || N == 0u || K == 0u || (M % 128u) != 0u || (N % 128u) != 0u || (K % 1024u) != 0u) {
        return;
    }

    constexpr uint32_t BM         = 128u;
    constexpr uint32_t BN         = 128u;
    constexpr uint32_t BK         = 64u;
    constexpr uint32_t kSlab      = 1024u;
    constexpr uint32_t kSlabElems = BN * kSlab;     // 131072 halfs = 256 KB
    constexpr uint32_t kPerSlab   = kSlab / BK;     // 16
    constexpr uint16_t mB         = BM / 16u;       // 8
    constexpr uint16_t nB         = BN / 16u;       // 8
    constexpr uint16_t kB         = BK / 16u;       // 4

    constexpr uint32_t kTileSc    = 512u;
    constexpr uint32_t kTileElems = 16384u;

    const uint32_t mTiles = M / BM;
    const uint32_t nTiles = N / BN;
    const uint32_t nSlabs = K / kSlab;
    const uint32_t total_steps = nTiles * nSlabs;
    const bool ks_outer = (mTiles > 1u && nSlabs > 1u) &&
                          (static_cast<uint64_t>(M) * K > 2097152ull) &&
                          (static_cast<uint64_t>(M) * N <= 1048576ull);

    AscendC::GlobalTensor<half>   gA, gSc;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<float>  gC;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.A_f32)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs_i8)),
                        static_cast<uint64_t>(total_steps) * kSlabElems);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales_f16)),
                        static_cast<uint64_t>(total_steps) * 4096u);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C_f32)), static_cast<uint64_t>(M) * N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;

    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bSc, bSc32, bTmp, bOut;

    // UB: 32(Qs[2]) + 2(Sc[2]) + 32(Sc32) + 32(Tmp) + 64(Out[2]) = 162 KB <= 248 KB!
    pipe.InitBuffer(bufA1, BM * kSlab * sizeof(half));
    pipe.InitBuffer(bufB1, 2 * kSlabElems * sizeof(half));
    pipe.InitBuffer(qA2,   2, BM * BK * sizeof(half));
    pipe.InitBuffer(qB2,   2, BK * BN * sizeof(half));
    pipe.InitBuffer(bufC,  2 * BM * BN * sizeof(float));

    pipe.InitBuffer(bQs,   2 * kTileElems * sizeof(int8_t));
    pipe.InitBuffer(bSc,   2 * kTileSc * sizeof(half));
    pipe.InitBuffer(bSc32, kTileElems * sizeof(half));
    pipe.InitBuffer(bTmp,  kTileElems * sizeof(half));
    pipe.InitBuffer(bOut,  2 * kTileElems * sizeof(half));

    auto a1      = bufA1.Get<half>();
    auto b1_0    = bufB1.Get<half>()[0];
    auto b1_1    = bufB1.Get<half>()[kSlabElems];
    auto c_0     = bufC.Get<float>()[0];
    auto c_1     = bufC.Get<float>()[BM * BN];

    auto ubQs_0  = bQs.Get<int8_t>()[0];
    auto ubQs_1  = bQs.Get<int8_t>()[kTileElems];
    auto ubSc_0  = bSc.Get<half>()[0];
    auto ubSc_1  = bSc.Get<half>()[kTileSc];
    auto ubSc32  = bSc32.Get<half>();
    auto ubTmp   = bTmp.Get<half>();
    auto ubOut_0 = bOut.Get<half>()[0];
    auto ubOut_1 = bOut.Get<half>()[kTileElems];

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    dequant_q8_slab_to_b1(b1_0, gQs, gSc, 0u,
                          ubQs_0, ubQs_1, ubSc_0, ubSc_1,
                          ubSc32, ubTmp, ubOut_0, ubOut_1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);

    uint32_t global_c_step = 0u;
    bool atomic_on = false;

    for (uint32_t step = 0u; step < total_steps; ++step) {
        const uint32_t nt  = ks_outer ? (step % nTiles) : (step / nSlabs);
        const uint32_t ks  = ks_outer ? (step / nTiles) : (step % nSlabs);
        const uint32_t cur = step & 1u;
        const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
        auto b1_cur = cur ? b1_1 : b1_0;

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(bev);

        const bool want_atomic = (ks > 0u);
        if (want_atomic != atomic_on) {
            AscendC::PipeBarrier<PIPE_FIX>();
            if (want_atomic) AscendC::SetAtomicAdd<float>();
            else             AscendC::SetAtomicNone();
            atomic_on = want_atomic;
        }

        for (uint32_t mt = 0u; mt < mTiles; ++mt) {
            const uint32_t m0 = mt * BM;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
            AscendC::Nd2NzParams ndA(1, BM, kSlab, 0, K, BM, 1, 0);
            AscendC::DataCopy(a1, gA[static_cast<uint64_t>(m0) * K + ks * kSlab], ndA);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

            const uint32_t cbuf = global_c_step & 1u;
            const event_t  cev  = cbuf ? EVENT_ID1 : EVENT_ID0;
            auto lC = cbuf ? c_1 : c_0;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cev);

            for (uint32_t lk = 0u; lk < kPerSlab; ++lk) {
                const uint32_t kb0 = lk * kB;
                auto a2 = qA2.template AllocTensor<half>();
                auto b2 = qB2.template AllocTensor<half>();
                for (uint16_t mi = 0; mi < mB; ++mi) {
                    AscendC::LoadData2DParams pA(mi, kB, mB, 0, 0, false, 0);
                    AscendC::LoadData(a2[mi * kB * 256], a1[kb0 * BM * 16], pA);
                }
                AscendC::LoadData2DParams pB(0, kB * nB, 1, 0, 0, false, 0);
                AscendC::LoadData(b2, b1_cur[kb0 * BN * 16], pB);
                qA2.EnQue(a2);
                qB2.EnQue(b2);
                a2 = qA2.template DeQue<half>();
                b2 = qB2.template DeQue<half>();
                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = BK;
                mp.cmatrixInitVal = (lk == 0u);
                AscendC::Mmad(lC, a2, b2, mp);
                qA2.FreeTensor(a2);
                qB2.FreeTensor(b2);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
            if (mt + 1u == mTiles) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(bev);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cev);

            if (mt == 0u && step + 1u < total_steps) {
                const uint32_t nstep  = step + 1u;
                const uint32_t nnt    = ks_outer ? (nstep % nTiles) : (nstep / nSlabs);
                const uint32_t nks    = ks_outer ? (nstep / nTiles) : (nstep % nSlabs);
                const uint64_t nb_idx = static_cast<uint64_t>(nnt) * nSlabs + nks;
                const uint32_t nxt    = nstep & 1u;
                const event_t  nev    = nxt ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(nev);
                dequant_q8_slab_to_b1(nxt ? b1_1 : b1_0, gQs, gSc, nb_idx,
                                      ubQs_0, ubQs_1, ubSc_0, ubSc_1,
                                      ubSc32, ubTmp, ubOut_0, ubOut_1);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(nev);
            }

            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cev);
            AscendC::FixpipeParams<float> fp;
            fp.cburstNum = nB; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = N;
            fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
            fp.quantParams.quantPre = QuantMode_t::NoQuant;
            AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + nt * BN], lC, fp);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cev);
            ++global_c_step;
        }
    }

    if (atomic_on) {
        AscendC::PipeBarrier<PIPE_FIX>();
        AscendC::SetAtomicNone();
    }
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
}
