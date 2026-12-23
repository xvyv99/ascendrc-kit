#include "kernel_operator.h"
#include "abi_params.h"

namespace {

__aicore__ inline void quant_a_m4_to_l1(
    const AscendC::GlobalTensor<float>& gA,
    const AscendC::LocalTensor<int8_t>& a1,
    const AscendC::LocalTensor<float>&  ubAF32,
    const AscendC::LocalTensor<float>&  ubAbs,
    const AscendC::LocalTensor<half>&   ubAF16,
    const AscendC::LocalTensor<int8_t>& ubAI8,
    const AscendC::LocalTensor<int8_t>& ubANz,
    const AscendC::LocalTensor<float>&  ubAmax,
    uint32_t K, uint32_t kSlab, uint32_t m0, uint32_t mc,
    const AscendC::LocalTensor<float>& ubAScOut) {
    constexpr uint32_t BM = 16u;
    const uint32_t kSlabBlks = kSlab / 32u;
    const uint32_t nSlabs    = K / kSlab;
    const uint32_t n_blks    = K / 32u;

    for (uint32_t ks = 0u; ks < nSlabs; ++ks) {
        AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                           (kSlabBlks * BM * 32u) / 2u);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t m = 0u; m < mc; ++m) {
            AscendC::DataCopy(ubAF32, gA[static_cast<uint64_t>(m0 + m) * K + ks * kSlab], kSlab);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Abs(ubAbs, ubAF32, kSlab);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kSlabBlks), 1, 1, 4,
                                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t b = 0u; b < kSlabBlks; ++b) {
                const float amax = ubAmax.GetValue(b);
                const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                ubAScOut.SetValue(m * n_blks + ks * kSlabBlks + b, sc);
                AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kSlab);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kSlab);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyParams cp(static_cast<uint16_t>(kSlabBlks), 1, 0, static_cast<uint16_t>(BM - 1u));
            AscendC::DataCopy(ubANz[m * 32u], ubAI8, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopy(a1[ks * kSlabBlks * BM * 32u], ubANz, kSlabBlks * BM * 32u);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void unpack_q5k_compact_m16_slab512(
    const AscendC::LocalTensor<uint16_t>& ubP_q4,
    const AscendC::LocalTensor<uint32_t>& ubP_qh,
    const AscendC::LocalTensor<uint16_t>& ubLo_u16,
    const AscendC::LocalTensor<uint16_t>& ubHi_u16,
    const AscendC::LocalTensor<uint32_t>& ubLut) {
    __ubuf__ uint32_t* pQ4 = (__ubuf__ uint32_t*)ubP_q4.GetPhyAddr();
    __ubuf__ uint32_t* pQh = (__ubuf__ uint32_t*)ubP_qh.GetPhyAddr();
    __ubuf__ uint32_t* pLo = (__ubuf__ uint32_t*)ubLo_u16.GetPhyAddr();
    __ubuf__ uint32_t* pHi = (__ubuf__ uint32_t*)ubHi_u16.GetPhyAddr();
    __ubuf__ uint32_t* pL  = (__ubuf__ uint32_t*)ubLut.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u32 vqh, vq4, vlo, vhi, vm0f, vm0f4;
        vector_bool p32 = pset_b32(PAT_ALL);
        vdup(vm0f,  0x0Fu,       p32, MODE_ZEROING);
        vdup(vm0f4, 0x0F0F0F0Fu, p32, MODE_ZEROING);
        for (uint16_t c = 0u; c < 2048u; c += 64u) {
            vlds(vqh, pQh, c, NORM);
            #pragma unroll
            for (uint16_t l = 0u; l < 4u; ++l) {
                vector_u32 ne, no, be, bo;
                if (l == 0u) {
                    vand(ne, vqh, vm0f, p32);
                    vshrs(no, vqh, static_cast<int16_t>(4), p32, MODE_ZEROING);
                    vand(no, no, vm0f, p32);
                } else {
                    vshrs(ne, vqh, static_cast<int16_t>(l * 8u), p32, MODE_ZEROING);
                    vand(ne, ne, vm0f, p32);
                    vshrs(no, vqh, static_cast<int16_t>(l * 8u + 4u), p32, MODE_ZEROING);
                    vand(no, no, vm0f, p32);
                }
                const uint16_t wo = c * 4u + l * 64u;
                vlds(vq4, pQ4, wo, NORM);
                vand(vlo, vq4, vm0f4, p32);
                vshrs(vhi, vq4, static_cast<int16_t>(4), p32, MODE_ZEROING);
                vand(vhi, vhi, vm0f4, p32);
                vgather2(be, pL, ne, p32);
                vgather2(bo, pL, no, p32);
                vor(vlo, vlo, be, p32);
                vor(vhi, vhi, bo, p32);
                vsts(vlo, pLo, wo, NORM_B32, p32);
                vsts(vhi, pHi, wo, NORM_B32, p32);
            }
        }
    }
}

__aicore__ inline void q8_k8192_epilogue_mc(
    const AscendC::LocalTensor<float>& ubCF32,
    const AscendC::LocalTensor<float>& scf,
    const AscendC::LocalTensor<float>& ubASc,
    const AscendC::LocalTensor<float>& ubAcc,
    uint32_t mc, uint32_t nt_cnt, uint32_t ni, uint32_t n_blocks_k, uint32_t a_off_base) {
    __ubuf__ float* pC  = (__ubuf__ float*)ubCF32.GetPhyAddr();
    __ubuf__ float* pS  = (__ubuf__ float*)scf.GetPhyAddr();
    __ubuf__ float* pAS = (__ubuf__ float*)ubASc.GetPhyAddr();
    __ubuf__ float* pA  = (__ubuf__ float*)ubAcc.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 acc0, acc1, c0, c1, s0, s1, asc;
        vector_bool preg = pset_b32(PAT_ALL);
        for (uint16_t m = 0u; m < static_cast<uint16_t>(mc); ++m) {
            const uint32_t ao = (static_cast<uint32_t>(m) * nt_cnt + ni) * 128u;
            const uint32_t sb = static_cast<uint32_t>(m) * n_blocks_k + a_off_base;
            vlds(acc0, pA + ao,       0, NORM);
            vlds(acc1, pA + ao + 64u, 0, NORM);
            for (uint16_t i = 0u; i < 8u; ++i) {
                const uint32_t io = static_cast<uint32_t>(i) * 128u;
                const uint32_t cm = (static_cast<uint32_t>(i) * mc + static_cast<uint32_t>(m)) * 128u;
                vlds(asc, pAS, sb + i, BRC_B32);
                vlds(c0,  pC + cm,       0, NORM);
                vlds(c1,  pC + cm + 64u, 0, NORM);
                vlds(s0,  pS + io,       0, NORM);
                vlds(s1,  pS + io + 64u, 0, NORM);
                vmul(c0, c0, s0, preg, MODE_ZEROING);
                vmul(c1, c1, s1, preg, MODE_ZEROING);
                vmul(c0, c0, asc, preg, MODE_ZEROING);
                vmul(c1, c1, asc, preg, MODE_ZEROING);
                vadd(acc0, acc0, c0, preg, MODE_ZEROING);
                vadd(acc1, acc1, c1, preg, MODE_ZEROING);
            }
            vsts(acc0, pA + ao,       0, NORM_B32, preg);
            vsts(acc1, pA + ao + 64u, 0, NORM_B32, preg);
        }
    }
}

__aicore__ inline void q6k_s16_epilogue_mc(
    const AscendC::LocalTensor<float>& ubCF32,
    const AscendC::LocalTensor<float>& scf0,
    const AscendC::LocalTensor<float>& scf1,
    const AscendC::LocalTensor<float>& ubASc,
    const AscendC::LocalTensor<float>& ubAcc,
    uint32_t mc, uint32_t nt_cnt, uint32_t ni, uint32_t a_off_base) {
    __ubuf__ float* pC  = (__ubuf__ float*)ubCF32.GetPhyAddr();
    __ubuf__ float* pS0 = (__ubuf__ float*)scf0.GetPhyAddr();
    __ubuf__ float* pS1 = (__ubuf__ float*)scf1.GetPhyAddr();
    __ubuf__ float* pAS = (__ubuf__ float*)ubASc.GetPhyAddr();
    __ubuf__ float* pA  = (__ubuf__ float*)ubAcc.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 s0a, s0b, s1a, s1b, ca0, ca1, cb0, cb1, asc, acc0, acc1;
        vector_bool preg = pset_b32(PAT_ALL);
        for (uint16_t m = 0u; m < static_cast<uint16_t>(mc); ++m) {
            const uint32_t ao = (static_cast<uint32_t>(m) * nt_cnt + ni) * 128u;
            const uint32_t sb = static_cast<uint32_t>(m) * 128u + a_off_base;
            vlds(acc0, pA + ao,       0, NORM);
            vlds(acc1, pA + ao + 64u, 0, NORM);
            for (uint16_t i = 0u; i < 4u; ++i) {
                const uint32_t io  = static_cast<uint32_t>(i) * 128u;
                const uint32_t cm0 = (static_cast<uint32_t>(i) * mc + static_cast<uint32_t>(m)) * 128u;
                const uint32_t cm1 = ((4u + static_cast<uint32_t>(i)) * mc + static_cast<uint32_t>(m)) * 128u;
                vlds(s0a, pS0 + io,       0, NORM);
                vlds(s0b, pS0 + io + 64u, 0, NORM);
                vlds(s1a, pS1 + io,       0, NORM);
                vlds(s1b, pS1 + io + 64u, 0, NORM);
                vlds(asc, pAS, sb + i, BRC_B32);
                vlds(ca0, pC + cm0,       0, NORM);
                vlds(ca1, pC + cm0 + 64u, 0, NORM);
                vlds(cb0, pC + cm1,       0, NORM);
                vlds(cb1, pC + cm1 + 64u, 0, NORM);
                vmul(ca0, ca0, s0a, preg, MODE_ZEROING);
                vmul(ca1, ca1, s0b, preg, MODE_ZEROING);
                vmul(cb0, cb0, s1a, preg, MODE_ZEROING);
                vmul(cb1, cb1, s1b, preg, MODE_ZEROING);
                vadd(ca0, ca0, cb0, preg, MODE_ZEROING);
                vadd(ca1, ca1, cb1, preg, MODE_ZEROING);
                vmul(ca0, ca0, asc, preg, MODE_ZEROING);
                vmul(ca1, ca1, asc, preg, MODE_ZEROING);
                vadd(acc0, acc0, ca0, preg, MODE_ZEROING);
                vadd(acc1, acc1, ca1, preg, MODE_ZEROING);
            }
            vsts(acc0, pA + ao,       0, NORM_B32, preg);
            vsts(acc1, pA + ao + 64u, 0, NORM_B32, preg);
        }
    }
}

__aicore__ inline void q5k_epilogue_mc_g4(
    const AscendC::LocalTensor<float>& ubCF32,
    const AscendC::LocalTensor<float>& scf,
    const AscendC::LocalTensor<float>& mnf,
    const AscendC::LocalTensor<float>& ubASc,
    const AscendC::LocalTensor<float>& ubASum,
    const AscendC::LocalTensor<float>& ubAcc,
    uint32_t mc, uint32_t m0, uint32_t nt_cnt, uint32_t ni,
    uint32_t a_stride, uint32_t s_off) {
    __ubuf__ float* pC  = (__ubuf__ float*)ubCF32.GetPhyAddr();
    __ubuf__ float* pS  = (__ubuf__ float*)scf.GetPhyAddr();
    __ubuf__ float* pM  = (__ubuf__ float*)mnf.GetPhyAddr();
    __ubuf__ float* pAS = (__ubuf__ float*)ubASc.GetPhyAddr();
    __ubuf__ float* pAU = (__ubuf__ float*)ubASum.GetPhyAddr();
    __ubuf__ float* pA  = (__ubuf__ float*)ubAcc.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 acc0, acc1, c0, c1, s0, s1, m0v, m1v, asc, asum;
        vector_bool preg = pset_b32(PAT_ALL);
        for (uint16_t m = 0u; m < static_cast<uint16_t>(mc); ++m) {
            const uint32_t gm = m0 + static_cast<uint32_t>(m);
            const uint32_t ao = (gm * nt_cnt + ni) * 128u;
            const uint32_t sb = gm * a_stride + s_off;
            vlds(acc0, pA + ao,       0, NORM);
            vlds(acc1, pA + ao + 64u, 0, NORM);
            for (uint16_t i = 0u; i < 4u; ++i) {
                const uint32_t io = static_cast<uint32_t>(i) * 128u;
                const uint32_t cm = (static_cast<uint32_t>(i) * mc + static_cast<uint32_t>(m)) * 128u;
                vlds(asc,  pAS, sb + i, BRC_B32);
                vlds(asum, pAU, sb + i, BRC_B32);
                vlds(c0,   pC + cm,       0, NORM);
                vlds(c1,   pC + cm + 64u, 0, NORM);
                vlds(s0,   pS + io,       0, NORM);
                vlds(s1,   pS + io + 64u, 0, NORM);
                vlds(m0v,  pM + io,       0, NORM);
                vlds(m1v,  pM + io + 64u, 0, NORM);
                vmul(c0, c0, s0, preg, MODE_ZEROING);
                vmul(c1, c1, s1, preg, MODE_ZEROING);
                vmul(c0, c0, asc, preg, MODE_ZEROING);
                vmul(c1, c1, asc, preg, MODE_ZEROING);
                vmul(m0v, m0v, asum, preg, MODE_ZEROING);
                vmul(m1v, m1v, asum, preg, MODE_ZEROING);
                vadd(acc0, acc0, c0, preg, MODE_ZEROING);
                vadd(acc1, acc1, c1, preg, MODE_ZEROING);
                vadd(acc0, acc0, m0v, preg, MODE_ZEROING);
                vadd(acc1, acc1, m1v, preg, MODE_ZEROING);
            }
            vsts(acc0, pA + ao,       0, NORM_B32, preg);
            vsts(acc1, pA + ao + 64u, 0, NORM_B32, preg);
        }
    }
}

__aicore__ inline void q5k_epilogue_1row(
    const AscendC::LocalTensor<float>& ubCF32,
    const AscendC::LocalTensor<float>& scf,
    const AscendC::LocalTensor<float>& mnf,
    const AscendC::LocalTensor<float>& ubASc,
    const AscendC::LocalTensor<float>& ubASum,
    const AscendC::LocalTensor<float>& ubAcc,
    uint32_t acc_off, uint32_t sbase) {
    __ubuf__ float* pC  = (__ubuf__ float*)ubCF32.GetPhyAddr();
    __ubuf__ float* pS  = (__ubuf__ float*)scf.GetPhyAddr();
    __ubuf__ float* pM  = (__ubuf__ float*)mnf.GetPhyAddr();
    __ubuf__ float* pAS = (__ubuf__ float*)ubASc.GetPhyAddr();
    __ubuf__ float* pAU = (__ubuf__ float*)ubASum.GetPhyAddr();
    __ubuf__ float* pA  = (__ubuf__ float*)ubAcc.GetPhyAddr() + acc_off;
    __VEC_SCOPE__ {
        vector_f32 acc0, acc1, c0, c1, s0, s1, m0, m1, asc, asum;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(acc0, pA,       0, NORM);
        vlds(acc1, pA + 64u, 0, NORM);
        for (uint16_t i = 0u; i < 16u; ++i) {
            const uint32_t io = static_cast<uint32_t>(i) * 128u;
            vlds(asc,  pAS, sbase + i, BRC_B32);
            vlds(asum, pAU, sbase + i, BRC_B32);
            vlds(c0,   pC + io,       0, NORM);
            vlds(c1,   pC + io + 64u, 0, NORM);
            vlds(s0,   pS + io,       0, NORM);
            vlds(s1,   pS + io + 64u, 0, NORM);
            vlds(m0,   pM + io,       0, NORM);
            vlds(m1,   pM + io + 64u, 0, NORM);
            vmul(c0, c0, s0, preg, MODE_ZEROING);
            vmul(c1, c1, s1, preg, MODE_ZEROING);
            vmul(c0, c0, asc, preg, MODE_ZEROING);
            vmul(c1, c1, asc, preg, MODE_ZEROING);
            vmul(m0, m0, asum, preg, MODE_ZEROING);
            vmul(m1, m1, asum, preg, MODE_ZEROING);
            vadd(acc0, acc0, c0, preg, MODE_ZEROING);
            vadd(acc1, acc1, c1, preg, MODE_ZEROING);
            vadd(acc0, acc0, m0, preg, MODE_ZEROING);
            vadd(acc1, acc1, m1, preg, MODE_ZEROING);
        }
        vsts(acc0, pA,       0, NORM_B32, preg);
        vsts(acc1, pA + 64u, 0, NORM_B32, preg);
    }
}

}  // namespace

// ============================================================================
// Fast nz2nd=false Fixpipe row-offset + full-width kRow vector epilogue + M<->FIX/V overlap!
// Key insight: nz2ndEn=false burstLen=2u from lC[i*kTileC + m*16u] writes exact 512B contiguous
// row m (8 fractals x 16 i32), so ALL Cast/Mul/Add run at FULL 1024-elem width!
// ============================================================================

// High-M (17..1024) single-B-pass Q8_0 i8nz-s256 Cube GEMM (N%128==0, K==256).
// Pre-quantizes up to 128 A rows ONCE into L1 (32 KB), then streams B (2.1 MB for N=8192)
// EXACTLY ONCE per 128-row chunk (vs 8x re-reads when calling s256_m16!).
__aicore__ inline void gemm_q8_s256_mbig_impl(const asckit_quant_gemm_params_t& p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlab     = 256u;
    constexpr uint32_t kSlabBlks = 8u;
    constexpr uint32_t kSlabElem = BN * kSlab;      // 32768 int8 = 32 KB
    constexpr uint32_t kSlabSc   = kSlabBlks * BN;  // 1024
    constexpr uint32_t kTileC    = BM * BN;         // 2048 int32
    constexpr uint32_t kMaxMBlk  = 8u;              // 8 * 16 = 128 rows in L1
    constexpr uint32_t kMaxRows  = kMaxMBlk * BM;   // 128
    constexpr uint16_t nB        = BN / 16u;
    const uint32_t nTiles = N / BN;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * kSlabBlks);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TBuf<AscendC::TPosition::A2> bufA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    // UB: ScH(4)+ScF(8)+CI32(16)+CF32(16)+Out(8)+ASc(4)+Tmp(16) = 72 KB << 248 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bScF, bCI32, bCF32, bOut, bASc, bTmp;

    pipe.InitBuffer(bufA1, kMaxMBlk * kSlabBlks * BM * 32u);    // 32 KB
    pipe.InitBuffer(bufB1, 2u * kSlabElem);                     // 64 KB
    pipe.InitBuffer(bufA2, kSlabBlks * BM * 32u);               // 4 KB
    pipe.InitBuffer(qB2,   2, kSlabBlks * BN * 32u);            // 64 KB
    pipe.InitBuffer(bufC,  2u * kSlabBlks * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bScH,  2u * kSlabSc * sizeof(half));
    pipe.InitBuffer(bScF,  2u * kSlabSc * sizeof(float));
    pipe.InitBuffer(bCI32, 4u * kSlabSc * sizeof(int32_t));
    pipe.InitBuffer(bCF32, 4u * kSlabSc * sizeof(float));
    pipe.InitBuffer(bOut,  BM * BN * sizeof(float));
    pipe.InitBuffer(bASc,  kMaxRows * kSlabBlks * sizeof(float));
    pipe.InitBuffer(bTmp,  kSlabBlks * BM * 32u);

    auto a1     = bufA1.Get<int8_t>();
    auto b1_0   = bufB1.Get<int8_t>()[0];
    auto b1_1   = bufB1.Get<int8_t>()[kSlabElem];
    auto a2_cur = bufA2.Get<int8_t>();
    auto c_0    = bufC.Get<int32_t>()[0];
    auto c_1    = bufC.Get<int32_t>()[kSlabBlks * kTileC];
    auto ubScH0 = bScH.Get<half>()[0];
    auto ubScH1 = bScH.Get<half>()[kSlabSc];
    auto ubScF0 = bScF.Get<float>()[0];
    auto ubScF1 = bScF.Get<float>()[kSlabSc];
    auto ubCI32 = bCI32.Get<int32_t>();
    auto ubCF32 = bCF32.Get<float>();
    auto ubOut  = bOut.Get<float>();
    auto ubASc  = bASc.Get<float>();
    auto ubTmp  = bTmp.Get<int8_t>();

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB; fp1.burstLen = 2u; fp1.srcStride = 0u; fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    for (uint32_t m0_outer = 0u; m0_outer < M; m0_outer += kMaxRows) {
        const uint32_t m_tot  = (M - m0_outer < kMaxRows) ? (M - m0_outer) : kMaxRows;
        const uint32_t n_mblk = (m_tot + BM - 1u) / BM;

        for (uint32_t mb = 0u; mb < n_mblk; ++mb) {
            const uint32_t m_off = m0_outer + mb * BM;
            const uint32_t mc    = (m_tot - mb * BM < BM) ? (m_tot - mb * BM) : BM;
            quant_a_m4_to_l1(gA, a1[mb * kSlabBlks * BM * 32u],
                             ubCF32[0], ubCF32[256u], ubScH0,
                             ubScH1.template ReinterpretCast<int8_t>(),
                             ubTmp, ubCF32[512u],
                             K, kSlab, m_off, mc, ubASc[mb * BM * kSlabBlks]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(b1_0,   gQs[0], kSlabElem);
        AscendC::DataCopy(ubScH0, gSc[0], kSlabSc);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t nt = 0u; nt < nTiles; ++nt) {
            if (nt + 1u < nTiles) {
                const uint32_t nnt = nt + 1u, nsl = nnt & 1u;
                const event_t  nev = nsl ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                AscendC::DataCopy(nsl ? b1_1 : b1_0,   gQs[static_cast<uint64_t>(nnt) * kSlabElem], kSlabElem);
                AscendC::DataCopy(nsl ? ubScH1 : ubScH0, gSc[static_cast<uint64_t>(nnt) * kSlabSc],  kSlabSc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
            }
            const uint32_t cur = nt & 1u;
            const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
            auto b1_cur  = cur ? b1_1   : b1_0;
            auto sc_cur  = cur ? ubScH1 : ubScH0;
            auto scf_cur = cur ? ubScF1 : ubScF0;

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);
            auto b2 = qB2.template AllocTensor<int8_t>();
            AscendC::LoadData(b2, b1_cur,
                              AscendC::LoadData2DParams(0, static_cast<uint16_t>(kSlabBlks * nB), 1, 0, 0, false, 0));
            qB2.EnQue(b2);
            b2 = qB2.template DeQue<int8_t>();

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
            AscendC::Cast(scf_cur, sc_cur, AscendC::RoundMode::CAST_NONE, kSlabSc);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t mb = 0u; mb < n_mblk; ++mb) {
                const uint32_t mc = (m_tot - mb * BM < BM) ? (m_tot - mb * BM) : BM;
                AscendC::LoadData(a2_cur, a1[mb * kSlabBlks * BM * 32u],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kSlabBlks), 1, 0, 0, false, 0));
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                for (uint32_t b = 0u; b < kSlabBlks; ++b)
                    AscendC::Mmad(c_0[b * kTileC], a2_cur[b * BM * 32u], b2[b * BN * 32u], mp);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

                for (uint32_t m0 = 0u; m0 < mc; m0 += 4u) {
                    const uint32_t ms = (mc - m0 < 4u) ? (mc - m0) : 4u;
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    for (uint32_t m = 0u; m < ms; ++m)
                        for (uint32_t b = 0u; b < kSlabBlks; ++b)
                            AscendC::Fixpipe(ubCI32[m * kSlabSc + b * BN], c_0[b * kTileC + (m0 + m) * 16u], fp1);
                    if (m0 + 4u >= mc)
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                    AscendC::Cast(ubCF32, ubCI32, AscendC::RoundMode::CAST_NONE, ms * kSlabSc);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::PipeBarrier<PIPE_V>();

                    __ubuf__ float* pC  = (__ubuf__ float*)ubCF32.GetPhyAddr();
                    __ubuf__ float* pS  = (__ubuf__ float*)scf_cur.GetPhyAddr();
                    __ubuf__ float* pAS = (__ubuf__ float*)ubASc[mb * BM * kSlabBlks].GetPhyAddr();
                    __ubuf__ float* pO  = (__ubuf__ float*)ubOut.GetPhyAddr();
                    __VEC_SCOPE__ {
                        vector_f32 a0, a1v, c0v, c1v, s0, s1, asc;
                        vector_bool preg = pset_b32(PAT_ALL);
                        for (uint16_t m = 0u; m < static_cast<uint16_t>(ms); ++m) {
                            const uint32_t gm = m0 + static_cast<uint32_t>(m);
                            const uint32_t cm = static_cast<uint32_t>(m) * kSlabSc;
                            vdup(a0,  0.0f, preg, MODE_ZEROING);
                            vdup(a1v, 0.0f, preg, MODE_ZEROING);
                            for (uint16_t b = 0u; b < kSlabBlks; ++b) {
                                const uint32_t bo = static_cast<uint32_t>(b) * 128u;
                                vlds(asc, pAS, gm * kSlabBlks + b, BRC_B32);
                                vlds(c0v, pC + cm + bo,       0, NORM);
                                vlds(c1v, pC + cm + bo + 64u, 0, NORM);
                                vlds(s0,  pS + bo,            0, NORM);
                                vlds(s1,  pS + bo + 64u,      0, NORM);
                                vmul(c0v, c0v, s0,  preg, MODE_ZEROING);
                                vmul(c1v, c1v, s1,  preg, MODE_ZEROING);
                                vmul(c0v, c0v, asc, preg, MODE_ZEROING);
                                vmul(c1v, c1v, asc, preg, MODE_ZEROING);
                                vadd(a0,  a0,  c0v, preg, MODE_ZEROING);
                                vadd(a1v, a1v, c1v, preg, MODE_ZEROING);
                            }
                            vsts(a0,  pO + gm * 128u,       0, NORM_B32, preg);
                            vsts(a1v, pO + gm * 128u + 64u, 0, NORM_B32, preg);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                const uint32_t dst_gap = (N - BN) * 4u;
                AscendC::DataCopyPad(gC[static_cast<uint64_t>(m0_outer + mb * BM) * N + nt * BN], ubOut,
                                     AscendC::DataCopyExtParams{static_cast<uint16_t>(mc), BN * 4u, 0u, dst_gap, 0u});
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
            qB2.FreeTensor(b2);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    }
    (void)c_1;
}

// 1. Q8_0 i8nz-s256 weight-reuse Cube GEMM (M=1..16 fast, M=17..1024 single-B-pass, N%128==0, K==256)
extern "C" __global__ __aicore__ void asckit_k_gemm_q8_0_i8nz_s256_m16(asckit_quant_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0u || M > 1024u || N == 0u || (N % 128u) != 0u || K != 256u) return;
    if (M > 16u) {
        gemm_q8_s256_mbig_impl(p);
        return;
    }

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlab     = 256u;
    constexpr uint32_t kSlabBlks = 8u;
    constexpr uint32_t kSlabElem = BN * kSlab;
    constexpr uint32_t kSlabSc   = kSlabBlks * BN;     // 1024 (2 KB half / 4 KB float)
    constexpr uint32_t kTileC    = BM * BN;
    constexpr uint32_t kMaxMC    = 4u;
    constexpr uint32_t kMaxM     = 16u;
    constexpr uint32_t kNTB      = 8u;                 // 8 * 16 * 128 * 4 = 64 KB ubAcc
    constexpr uint16_t nB        = BN / 16u;
    const uint32_t nTiles = N / BN;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * kSlabBlks);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TBuf<AscendC::TPosition::A2> bufA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bScF, bAScB, bCI32, bCF32, bAcc, bASc;

    pipe.InitBuffer(bufA1, kSlabBlks * BM * 32u);
    pipe.InitBuffer(bufB1, 2 * kSlabElem);
    pipe.InitBuffer(bufA2, kSlabBlks * BM * 32u);
    pipe.InitBuffer(qB2,   2, kSlabBlks * BN * 32u);
    pipe.InitBuffer(bufC,  2 * kSlabBlks * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bScH,  2 * kSlabSc * sizeof(half));                    // 4 KB
    pipe.InitBuffer(bScF,  2 * kSlabSc * sizeof(float));                   // 8 KB
    pipe.InitBuffer(bAScB, kMaxM * kSlabSc * sizeof(float));               // 64 KB
    pipe.InitBuffer(bCI32, 2 * kMaxMC * kSlabSc * sizeof(int32_t));        // 32 KB
    pipe.InitBuffer(bCF32, kMaxMC * kSlabSc * sizeof(float));              // 16 KB
    pipe.InitBuffer(bAcc,  kNTB * kMaxM * BN * sizeof(float));             // 64 KB
    pipe.InitBuffer(bASc,  128u * sizeof(float));

    auto a1       = bufA1.Get<int8_t>();
    auto b1_0     = bufB1.Get<int8_t>()[0];
    auto b1_1     = bufB1.Get<int8_t>()[kSlabElem];
    auto a2_res   = bufA2.Get<int8_t>();
    auto c_0      = bufC.Get<int32_t>()[0];
    auto c_1      = bufC.Get<int32_t>()[kSlabBlks * kTileC];
    auto ubScH0   = bScH.Get<half>()[0];
    auto ubScH1   = bScH.Get<half>()[kSlabSc];
    auto ubScF0   = bScF.Get<float>()[0];
    auto ubScF1   = bScF.Get<float>()[kSlabSc];
    auto ubAScB   = bAScB.Get<float>();
    auto ubCI32_0 = bCI32.Get<int32_t>()[0];
    auto ubCI32_1 = bCI32.Get<int32_t>()[kMaxMC * kSlabSc];
    auto ubCF32   = bCF32.Get<float>();
    auto ubAcc    = bAcc.Get<float>();
    auto ubASc    = bASc.Get<float>();

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB; fp1.burstLen = 2u; fp1.srcStride = 0u; fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    for (uint32_t m0_outer = 0u; m0_outer < M; m0_outer += kMaxM) {
        const uint32_t m_cnt = (M - m0_outer < kMaxM) ? (M - m0_outer) : kMaxM;
        quant_a_m4_to_l1(gA, a1, ubScF0[0], ubScF0[256u], ubScH0,
                         ubScH1.template ReinterpretCast<int8_t>(),
                         ubAScB.template ReinterpretCast<int8_t>(), ubScF0[512u],
                         K, kSlab, m0_outer, m_cnt, ubASc);
        AscendC::LoadData(a2_res, a1,
                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kSlabBlks), 1, 0, 0, false, 0));
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t m = 0u; m < m_cnt; ++m)
            for (uint32_t b = 0u; b < kSlabBlks; ++b)
                AscendC::Duplicate(ubAScB[m * kSlabSc + b * BN], ubASc.GetValue(m * kSlabBlks + b), BN);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(b1_0,   gQs[0], kSlabElem);
        AscendC::DataCopy(ubScH0, gSc[0], kSlabSc);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t nb = 0u; nb < nTiles; nb += kNTB) {
            const uint32_t nt_cnt = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
            bool has_prev = false;
            uint32_t prev_cur = 0u, prev_ni = 0u;

            for (uint32_t ni = 0u; ni < nt_cnt; ++ni) {
                const uint32_t nt = nb + ni;
                if (nt + 1u < nTiles) {
                    const uint32_t nnt = nt + 1u, nsl = nnt & 1u;
                    const event_t  nev = nsl ? EVENT_ID1 : EVENT_ID0;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                    AscendC::DataCopy(nsl ? b1_1 : b1_0, gQs[static_cast<uint64_t>(nnt) * kSlabElem], kSlabElem);
                    AscendC::DataCopy(nsl ? ubScH1 : ubScH0, gSc[static_cast<uint64_t>(nnt) * kSlabSc], kSlabSc);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
                }
                const uint32_t cur = nt & 1u;
                const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
                auto b1_cur  = cur ? b1_1   : b1_0;
                auto sc_cur  = cur ? ubScH1 : ubScH0;
                auto scf_cur = cur ? ubScF1 : ubScF0;
                auto lC      = cur ? c_1    : c_0;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);
                auto b2 = qB2.template AllocTensor<int8_t>();
                AscendC::LoadData(b2, b1_cur,
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kSlabBlks * nB), 1, 0, 0, false, 0));
                qB2.EnQue(b2);
                b2 = qB2.template DeQue<int8_t>();
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(bev);
                AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                for (uint32_t b = 0u; b < kSlabBlks; ++b)
                    AscendC::Mmad(lC[b * kTileC], a2_res[b * BM * 32u], b2[b * BN * 32u], mp);
                qB2.FreeTensor(b2);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(bev);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
                AscendC::Cast(scf_cur, sc_cur, AscendC::RoundMode::CAST_NONE, kSlabSc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);

                if (has_prev) {
                    const event_t pev = prev_cur ? EVENT_ID1 : EVENT_ID0;
                    auto lCp     = prev_cur ? c_1      : c_0;
                    auto ci_prv  = prev_cur ? ubCI32_1 : ubCI32_0;
                    auto scf_prv = prev_cur ? ubScF1   : ubScF0;
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                    for (uint32_t m0 = 0u; m0 < m_cnt; m0 += kMaxMC) {
                        const uint32_t mc = (m_cnt - m0 < kMaxMC) ? (m_cnt - m0) : kMaxMC;
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                        for (uint32_t m = 0u; m < mc; ++m)
                            for (uint32_t b = 0u; b < kSlabBlks; ++b)
                                AscendC::Fixpipe(ci_prv[m * kSlabSc + b * BN], lCp[b * kTileC + (m0 + m) * 16u], fp1);
                        if (m0 + kMaxMC >= m_cnt)
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                        AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, mc * kSlabSc);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t m = 0u; m < mc; ++m)
                            AscendC::Mul(ubCF32[m * kSlabSc], ubCF32[m * kSlabSc], scf_prv, kSlabSc);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(ubCF32, ubCF32, ubAScB[m0 * kSlabSc], mc * kSlabSc);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t m = 0u; m < mc; ++m)
                            AscendC::Add(ubCF32[m * kSlabSc], ubCF32[m * kSlabSc], ubCF32[m * kSlabSc + 512u], 512u);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t m = 0u; m < mc; ++m)
                            AscendC::Add(ubCF32[m * kSlabSc], ubCF32[m * kSlabSc], ubCF32[m * kSlabSc + 256u], 256u);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t m = 0u; m < mc; ++m)
                            AscendC::Add(ubAcc[((m0 + m) * nt_cnt + prev_ni) * BN], ubCF32[m * kSlabSc], ubCF32[m * kSlabSc + 128u], 128u);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
                has_prev = true; prev_cur = cur; prev_ni = ni;
            }
            if (has_prev) {
                const event_t pev = prev_cur ? EVENT_ID1 : EVENT_ID0;
                auto lCp     = prev_cur ? c_1      : c_0;
                auto ci_prv  = prev_cur ? ubCI32_1 : ubCI32_0;
                auto scf_prv = prev_cur ? ubScF1   : ubScF0;
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                for (uint32_t m0 = 0u; m0 < m_cnt; m0 += kMaxMC) {
                    const uint32_t mc = (m_cnt - m0 < kMaxMC) ? (m_cnt - m0) : kMaxMC;
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                    for (uint32_t m = 0u; m < mc; ++m)
                        for (uint32_t b = 0u; b < kSlabBlks; ++b)
                            AscendC::Fixpipe(ci_prv[m * kSlabSc + b * BN], lCp[b * kTileC + (m0 + m) * 16u], fp1);
                    if (m0 + kMaxMC >= m_cnt)
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                    AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, mc * kSlabSc);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t m = 0u; m < mc; ++m)
                        AscendC::Mul(ubCF32[m * kSlabSc], ubCF32[m * kSlabSc], scf_prv, kSlabSc);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubCF32, ubCF32, ubAScB[m0 * kSlabSc], mc * kSlabSc);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t m = 0u; m < mc; ++m)
                        AscendC::Add(ubCF32[m * kSlabSc], ubCF32[m * kSlabSc], ubCF32[m * kSlabSc + 512u], 512u);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t m = 0u; m < mc; ++m)
                        AscendC::Add(ubCF32[m * kSlabSc], ubCF32[m * kSlabSc], ubCF32[m * kSlabSc + 256u], 256u);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t m = 0u; m < mc; ++m)
                        AscendC::Add(ubAcc[((m0 + m) * nt_cnt + prev_ni) * BN], ubCF32[m * kSlabSc], ubCF32[m * kSlabSc + 128u], 128u);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            // Contiguous nt_cnt * BN store per row m!
            for (uint32_t m = 0u; m < m_cnt; ++m)
                AscendC::DataCopy(gC[static_cast<uint64_t>(m0_outer + m) * N + nb * BN], ubAcc[m * nt_cnt * BN], nt_cnt * BN);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    }
}

// 2. Q8_0 i8nz-k8192 weight-reuse Cube GEMM (M=1..16, N%128==0, K%1024==0, K<=8192)
extern "C" __global__ __aicore__ void asckit_k_gemm_q8_0_i8nz_k8192_m16(asckit_quant_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    const uint32_t ldc = (p.reserved != 0u) ? p.reserved : N;
    if (M == 0u || M > 16u || N == 0u || (N % 128u) != 0u || K == 0u || (K % 1024u) != 0u || K > 8192u) return;

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlab     = 1024u;
    constexpr uint32_t kSlabBlks = 32u;
    constexpr uint32_t kSlabElem = BN * kSlab;
    constexpr uint32_t kSlabSc   = kSlabBlks * BN;
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kNG       = kSlabBlks / kBG;    // 4
    constexpr uint32_t kRow      = kBG * BN;           // 1024
    constexpr uint32_t kTileC    = BM * BN;
    constexpr uint32_t kMaxMC    = 4u;
    constexpr uint32_t kMaxM     = 16u;
    constexpr uint32_t kNTB      = 8u;
    constexpr uint16_t nB        = BN / 16u;

    const uint32_t nTiles      = N / BN;
    const uint32_t nSlabs      = K / kSlab;
    const uint32_t n_blocks_k  = K / 32u;
    const uint32_t total_steps = nTiles * nSlabs;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * n_blocks_k);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * ldc);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    // UB: ScH(16)+ScF(32)+AScB(64)+CI32(8)+CF32(4)+Acc(16)+ASc(0.5) = 140.5 KB <= 248 KB!
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bScF, bAScB, bCI32, bCF32, bAcc, bASc;

    pipe.InitBuffer(bufA1, BM * 8192u);
    pipe.InitBuffer(bufB1, 2 * kSlabElem);
    pipe.InitBuffer(qA2,   2, kSlabBlks * BM * 32u);
    pipe.InitBuffer(qB2,   2, kBG * BN * 32u);
    pipe.InitBuffer(bufC,  2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bScH,  2 * kSlabSc * sizeof(half));
    pipe.InitBuffer(bScF,  2 * kSlabSc * sizeof(float));
    pipe.InitBuffer(bAScB, kSlabBlks * BM * 32u);                          // 16 KB scratch for quant_a
    pipe.InitBuffer(bCI32, 2 * kMaxMC * kRow * sizeof(int32_t));           // 32 KB
    pipe.InitBuffer(bCF32, kMaxMC * kRow * sizeof(float));                 // 16 KB
    pipe.InitBuffer(bAcc,  kNTB * kMaxM * BN * sizeof(float));
    pipe.InitBuffer(bASc,  kMaxM * 256u * sizeof(float));                 // 16 KB

    auto a1       = bufA1.Get<int8_t>();
    auto b1_0     = bufB1.Get<int8_t>()[0];
    auto b1_1     = bufB1.Get<int8_t>()[kSlabElem];
    auto c_0      = bufC.Get<int32_t>()[0];
    auto c_1      = bufC.Get<int32_t>()[kBG * kTileC];
    auto ubScH0   = bScH.Get<half>()[0];
    auto ubScH1   = bScH.Get<half>()[kSlabSc];
    auto ubScF0   = bScF.Get<float>()[0];
    auto ubScF1   = bScF.Get<float>()[kSlabSc];
    auto ubAScB   = bAScB.Get<float>();
    auto ubCI32_0 = bCI32.Get<int32_t>()[0];
    auto ubCI32_1 = bCI32.Get<int32_t>()[kMaxMC * kRow];
    auto ubCF32   = bCF32.Get<float>();
    auto ubAcc    = bAcc.Get<float>();
    auto ubASc    = bASc.Get<float>();

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB; fp1.burstLen = 2u; fp1.srcStride = 0u; fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    for (uint32_t m0_outer = 0u; m0_outer < M; m0_outer += kMaxM) {
        const uint32_t m_cnt = (M - m0_outer < kMaxM) ? (M - m0_outer) : kMaxM;
        quant_a_m4_to_l1(gA, a1, ubScF0[0], ubScF0[1024u], ubScH0,
                         ubScH1.template ReinterpretCast<int8_t>(),
                         ubAScB.template ReinterpretCast<int8_t>(), ubScF0[2048u],
                         K, kSlab, m0_outer, m_cnt, ubASc);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(b1_0,   gQs[0], kSlabElem);
        AscendC::DataCopy(ubScH0, gSc[0], kSlabSc);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t g_step = 0u;
        for (uint32_t nb = 0u; nb < nTiles; nb += kNTB) {
            const uint32_t nt_cnt = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
            const uint32_t b_start = nb * nSlabs, b_end = (nb + nt_cnt) * nSlabs;
            AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * m_cnt * BN);
            AscendC::PipeBarrier<PIPE_V>();

            bool has_prev = false;
            uint32_t prev_sbuf = 0u, prev_gb = 0u, prev_ni = 0u, prev_ks = 0u, prev_scf_sl = 0u;

            for (uint32_t step = b_start; step < b_end; ++step) {
                if (step + 1u < total_steps) {
                    const uint32_t nstep = step + 1u, nsl = nstep & 1u;
                    const event_t  nev = nsl ? EVENT_ID1 : EVENT_ID0;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                    AscendC::DataCopy(nsl ? b1_1 : b1_0, gQs[static_cast<uint64_t>(nstep) * kSlabElem], kSlabElem);
                    AscendC::DataCopy(nsl ? ubScH1 : ubScH0, gSc[static_cast<uint64_t>(nstep) * kSlabSc], kSlabSc);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
                }
                const uint32_t ni = (step / nSlabs) - nb, ks = step % nSlabs, cur = step & 1u;
                const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
                auto b1_cur  = cur ? b1_1   : b1_0;
                auto sc_cur  = cur ? ubScH1 : ubScH0;
                auto scf_cur = cur ? ubScF1 : ubScF0;

                auto a2 = qA2.template AllocTensor<int8_t>();
                AscendC::LoadData(a2, a1[ks * kSlabBlks * BM * 32u],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kSlabBlks), 1, 0, 0, false, 0));
                qA2.EnQue(a2);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
                AscendC::Cast(scf_cur, sc_cur, AscendC::RoundMode::CAST_NONE, kSlabSc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);

                a2 = qA2.template DeQue<int8_t>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);

                for (uint32_t gb = 0u; gb < kNG; ++gb) {
                    const uint32_t sbuf = g_step & 1u;
                    const event_t  sev  = sbuf ? EVENT_ID1 : EVENT_ID0;
                    auto lC = sbuf ? c_1 : c_0;

                    auto b2 = qB2.template AllocTensor<int8_t>();
                    AscendC::LoadData(b2, b1_cur[gb * kBG * BN * 32u],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                    qB2.EnQue(b2);
                    b2 = qB2.template DeQue<int8_t>();
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(sev);
                    AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                    for (uint32_t i = 0u; i < kBG; ++i)
                        AscendC::Mmad(lC[i * kTileC], a2[(gb * kBG + i) * BM * 32u], b2[i * BN * 32u], mp);
                    qB2.FreeTensor(b2);
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(sev);

                    if (has_prev) {
                        const event_t pev = prev_sbuf ? EVENT_ID1 : EVENT_ID0;
                        auto lCp     = prev_sbuf ? c_1      : c_0;
                        auto ci_prv  = prev_sbuf ? ubCI32_1 : ubCI32_0;
                        auto scf_prv = prev_scf_sl ? ubScF1 : ubScF0;
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                        for (uint32_t m0 = 0u; m0 < m_cnt; m0 += kMaxMC) {
                            const uint32_t mc = (m_cnt - m0 < kMaxMC) ? (m_cnt - m0) : kMaxMC;
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                            AscendC::FixpipeParams<int32_t> fpmc;
                            fpmc.cburstNum = nB; fpmc.burstLen = static_cast<uint16_t>(mc * 2u);
                            fpmc.srcStride = 0u; fpmc.dstStride = BN;
                            fpmc.nz2ndParams.nz2ndEn = true; fpmc.nz2ndParams.originalNSize = BN; fpmc.nz2ndParams.ndNum = 1u;
                            for (uint32_t i = 0u; i < kBG; ++i)
                                AscendC::Fixpipe(ci_prv[i * mc * BN], lCp[i * kTileC + m0 * 16u], fpmc);
                            if (m0 + kMaxMC >= m_cnt)
                                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                            AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, mc * kRow);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                            AscendC::PipeBarrier<PIPE_V>();
                            q8_k8192_epilogue_mc(ubCF32, scf_prv[prev_gb * kRow], ubASc[m0 * n_blocks_k], ubAcc[m0 * nt_cnt * BN],
                                                 mc, nt_cnt, prev_ni, n_blocks_k, prev_ks * kSlabBlks + prev_gb * kBG);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    }
                    has_prev = true; prev_sbuf = sbuf; prev_gb = gb; prev_ni = ni; prev_ks = ks; prev_scf_sl = cur;
                    ++g_step;
                }
                qA2.FreeTensor(a2);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);
            }
            if (has_prev) {
                const event_t pev = prev_sbuf ? EVENT_ID1 : EVENT_ID0;
                auto lCp     = prev_sbuf ? c_1      : c_0;
                auto ci_prv  = prev_sbuf ? ubCI32_1 : ubCI32_0;
                auto scf_prv = prev_scf_sl ? ubScF1 : ubScF0;
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                for (uint32_t m0 = 0u; m0 < m_cnt; m0 += kMaxMC) {
                    const uint32_t mc = (m_cnt - m0 < kMaxMC) ? (m_cnt - m0) : kMaxMC;
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                    AscendC::FixpipeParams<int32_t> fpmc;
                    fpmc.cburstNum = nB; fpmc.burstLen = static_cast<uint16_t>(mc * 2u);
                    fpmc.srcStride = 0u; fpmc.dstStride = BN;
                    fpmc.nz2ndParams.nz2ndEn = true; fpmc.nz2ndParams.originalNSize = BN; fpmc.nz2ndParams.ndNum = 1u;
                    for (uint32_t i = 0u; i < kBG; ++i)
                        AscendC::Fixpipe(ci_prv[i * mc * BN], lCp[i * kTileC + m0 * 16u], fpmc);
                    if (m0 + kMaxMC >= m_cnt)
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                    AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, mc * kRow);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                    AscendC::PipeBarrier<PIPE_V>();
                    q8_k8192_epilogue_mc(ubCF32, scf_prv[prev_gb * kRow], ubASc[m0 * n_blocks_k], ubAcc[m0 * nt_cnt * BN],
                                         mc, nt_cnt, prev_ni, n_blocks_k, prev_ks * kSlabBlks + prev_gb * kBG);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t m = 0u; m < m_cnt; ++m)
                AscendC::DataCopy(gC[static_cast<uint64_t>(m0_outer + m) * ldc + nb * BN], ubAcc[m * nt_cnt * BN], nt_cnt * BN);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    }
}

// 3. Q6_K i8nz-s16 weight-reuse Cube GEMM (M=1..16, N%128==0, K%1024==0, K<=4096)
extern "C" __global__ __aicore__ void asckit_k_gemm_q6k_i8nz_s16_m16(asckit_quant_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0u || M > 16u || N == 0u || (N % 128u) != 0u || K == 0u || (K % 1024u) != 0u || K > 4096u) return;

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlab     = 1024u;
    constexpr uint32_t kSlabBlks = 32u;
    constexpr uint32_t kSlabElem = BN * kSlab;
    constexpr uint32_t kSlabSc16 = 2u * kSlabBlks * BN;
    constexpr uint32_t kBG       = 4u;
    constexpr uint32_t kNG       = kSlabBlks / kBG;
    constexpr uint32_t kRow      = kBG * BN;               // 512
    constexpr uint32_t kRow2     = 2u * kRow;              // 1024
    constexpr uint32_t kTileC    = BM * BN;
    constexpr uint32_t kMaxMC    = 4u;
    constexpr uint32_t kMaxM     = 16u;
    constexpr uint32_t kNTB      = 8u;
    constexpr uint16_t nB        = BN / 16u;

    const uint32_t nTiles      = N / BN;
    const uint32_t nSlabs      = K / kSlab;
    const uint32_t n_sc16_k    = K / 16u;
    const uint32_t total_steps = nTiles * nSlabs;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * n_sc16_k);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    // UB: ScH(32)+ScF(64)+AScB(64)+CI32(8)+CF32(4)+Acc(16)+ASc(0.5) = 188.5 KB <= 248 KB!
    // (Wait: for K<=2048 nSlabs<=2, AScB = mc * kSlabBlks * BN * 4 = 64 KB handles ALL K<=4096!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bScF, bAScB, bCI32, bCF32, bAcc, bASc;

    const uint32_t a1_half = nSlabs * kSlabBlks * BM * 32u;
    pipe.InitBuffer(bufA1, 2 * a1_half);
    pipe.InitBuffer(bufB1, 2 * kSlabElem);
    pipe.InitBuffer(qA2,   2, 2 * kBG * BM * 32u);
    pipe.InitBuffer(qB2,   2, kBG * BN * 32u);
    pipe.InitBuffer(bufC,  2 * 2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bScH,  2 * kSlabSc16 * sizeof(half));
    pipe.InitBuffer(bScF,  2 * kSlabSc16 * sizeof(float));
    pipe.InitBuffer(bAScB, kSlabBlks * BM * 32u);                          // 16 KB scratch for ubANzO
    pipe.InitBuffer(bCI32, 2 * kMaxMC * kRow2 * sizeof(int32_t));          // 32 KB
    pipe.InitBuffer(bCF32, kMaxMC * kRow2 * sizeof(float));                // 16 KB
    pipe.InitBuffer(bAcc,  kNTB * kMaxM * BN * sizeof(float));             // 64 KB
    pipe.InitBuffer(bASc,  kMaxM * 128u * sizeof(float));                  // 8 KB

    auto a1_even  = bufA1.Get<int8_t>()[0];
    auto a1_odd   = bufA1.Get<int8_t>()[a1_half];
    auto b1_0     = bufB1.Get<int8_t>()[0];
    auto b1_1     = bufB1.Get<int8_t>()[kSlabElem];
    auto c_0      = bufC.Get<int32_t>()[0];
    auto c_1      = bufC.Get<int32_t>()[2 * kBG * kTileC];
    auto ubScH0   = bScH.Get<half>()[0];
    auto ubScH1   = bScH.Get<half>()[kSlabSc16];
    auto ubScF0   = bScF.Get<float>()[0];
    auto ubScF1   = bScF.Get<float>()[kSlabSc16];
    auto ubAScB   = bAScB.Get<float>();
    auto ubCI32_0 = bCI32.Get<int32_t>()[0];
    auto ubCI32_1 = bCI32.Get<int32_t>()[kMaxMC * kRow2];
    auto ubCF32   = bCF32.Get<float>();
    auto ubAcc    = bAcc.Get<float>();
    auto ubASc    = bASc.Get<float>();

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB; fp1.burstLen = 2u; fp1.srcStride = 0u; fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    float a_sc[kMaxM * 128u];
    for (uint32_t m0_outer = 0u; m0_outer < M; m0_outer += kMaxM) {
        const uint32_t m_cnt = (M - m0_outer < kMaxM) ? (M - m0_outer) : kMaxM;
        {
            auto ubAF32 = ubScF0[0];
            auto ubAbs  = ubScF0[1024u];
            auto ubAF16 = ubScH0.template ReinterpretCast<half>();
            auto ubAI8  = ubScH1.template ReinterpretCast<int8_t>();
            auto ubANzE = ubScF0[2048u].template ReinterpretCast<int8_t>();
            auto ubANzO = ubAScB.template ReinterpretCast<int8_t>();
            for (uint32_t ks = 0u; ks < nSlabs; ++ks) {
                AscendC::Duplicate(ubANzE.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0), (kSlabBlks * BM * 32u) / 2u);
                AscendC::Duplicate(ubANzO.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0), (kSlabBlks * BM * 32u) / 2u);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t m = 0u; m < m_cnt; ++m) {
                    AscendC::DataCopy(ubAF32, gA[static_cast<uint64_t>(m0_outer + m) * K + ks * kSlab], kSlab);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Abs(ubAbs, ubAF32, kSlab);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceMax(ubASc, ubAbs, 32, static_cast<int32_t>(kSlabBlks), 1, 1, 4,
                                            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t b = 0u; b < kSlabBlks; ++b) {
                        const float amax = ubASc.GetValue(b);
                        const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        a_sc[m * 128u + ks * kSlabBlks + b] = sc;
                        AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kSlab);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kSlab);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t b = 0u; b < kSlabBlks; ++b) {
                        const uint32_t dst_b = b * BM * 32u + m * 32u;
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            ubANzE.SetValue(dst_b + l,       ubAI8.GetValue(b * 32u + l));
                            ubANzO.SetValue(dst_b + 16u + l, ubAI8.GetValue(b * 32u + 16u + l));
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopy(a1_even[ks * kSlabBlks * BM * 32u], ubANzE, kSlabBlks * BM * 32u);
                AscendC::DataCopy(a1_odd[ks * kSlabBlks * BM * 32u],  ubANzO, kSlabBlks * BM * 32u);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        // Store activation scales into UB once so __VEC_SCOPE__ can use BRC_B32 (zero Duplicate!).
        for (uint32_t m = 0u; m < m_cnt; ++m)
            for (uint32_t idx = 0u; idx < nSlabs * kSlabBlks; ++idx)
                ubASc.SetValue(m * 128u + idx, a_sc[m * 128u + idx]);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(b1_0,   gQs[0], kSlabElem);
        AscendC::DataCopy(ubScH0, gSc[0], kSlabSc16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t g_step = 0u;
        for (uint32_t nb = 0u; nb < nTiles; nb += kNTB) {
            const uint32_t nt_cnt = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
            const uint32_t b_start = nb * nSlabs, b_end = (nb + nt_cnt) * nSlabs;
            AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * m_cnt * BN);
            AscendC::PipeBarrier<PIPE_V>();

            bool has_prev = false;
            uint32_t prev_sbuf = 0u, prev_gb = 0u, prev_ni = 0u, prev_ks = 0u, prev_scf_sl = 0u;

            for (uint32_t step = b_start; step < b_end; ++step) {
                if (step + 1u < total_steps) {
                    const uint32_t nstep = step + 1u, nsl = nstep & 1u;
                    const event_t  nev = nsl ? EVENT_ID1 : EVENT_ID0;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                    AscendC::DataCopy(nsl ? b1_1 : b1_0, gQs[static_cast<uint64_t>(nstep) * kSlabElem], kSlabElem);
                    AscendC::DataCopy(nsl ? ubScH1 : ubScH0, gSc[static_cast<uint64_t>(nstep) * kSlabSc16], kSlabSc16);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
                }
                const uint32_t ni = (step / nSlabs) - nb, ks = step % nSlabs, cur = step & 1u;
                const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
                auto b1_cur  = cur ? b1_1   : b1_0;
                auto sc_cur  = cur ? ubScH1 : ubScH0;
                auto scf_cur = cur ? ubScF1 : ubScF0;
                const uint32_t a_blk_base = ks * kSlabBlks;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
                AscendC::Cast(scf_cur, sc_cur, AscendC::RoundMode::CAST_NONE, kSlabSc16);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);

                for (uint32_t gb = 0u; gb < kNG; ++gb) {
                    const uint32_t sbuf = g_step & 1u;
                    const event_t  sev  = sbuf ? EVENT_ID1 : EVENT_ID0;
                    auto lC = sbuf ? c_1 : c_0;

                    auto a2 = qA2.template AllocTensor<int8_t>();
                    auto b2 = qB2.template AllocTensor<int8_t>();
                    AscendC::LoadData(a2[0],              a1_even[(a_blk_base + gb * kBG) * BM * 32u],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG), 1, 0, 0, false, 0));
                    AscendC::LoadData(a2[kBG * BM * 32u], a1_odd[(a_blk_base  + gb * kBG) * BM * 32u],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG), 1, 0, 0, false, 0));
                    AscendC::LoadData(b2, b1_cur[gb * kBG * BN * 32u],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                    qA2.EnQue(a2); qB2.EnQue(b2);
                    a2 = qA2.template DeQue<int8_t>(); b2 = qB2.template DeQue<int8_t>();
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(sev);
                    AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                    for (uint32_t i = 0u; i < kBG; ++i) {
                        AscendC::Mmad(lC[i * kTileC],         a2[i * BM * 32u],         b2[i * BN * 32u], mp);
                        AscendC::Mmad(lC[(kBG + i) * kTileC], a2[(kBG + i) * BM * 32u], b2[i * BN * 32u], mp);
                    }
                    qA2.FreeTensor(a2); qB2.FreeTensor(b2);
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(sev);

                    if (has_prev) {
                        const event_t pev = prev_sbuf ? EVENT_ID1 : EVENT_ID0;
                        auto lCp     = prev_sbuf ? c_1      : c_0;
                        auto ci_prv  = prev_sbuf ? ubCI32_1 : ubCI32_0;
                        auto scf_prv = prev_scf_sl ? ubScF1 : ubScF0;
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                        for (uint32_t m0 = 0u; m0 < m_cnt; m0 += kMaxMC) {
                            const uint32_t mc = (m_cnt - m0 < kMaxMC) ? (m_cnt - m0) : kMaxMC;
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                            AscendC::FixpipeParams<int32_t> fpmc;
                            fpmc.cburstNum = nB; fpmc.burstLen = static_cast<uint16_t>(mc * 2u);
                            fpmc.srcStride = 0u; fpmc.dstStride = BN;
                            fpmc.nz2ndParams.nz2ndEn = true; fpmc.nz2ndParams.originalNSize = BN; fpmc.nz2ndParams.ndNum = 1u;
                            for (uint32_t i = 0u; i < kBG; ++i) {
                                AscendC::Fixpipe(ci_prv[i * mc * BN],          lCp[i * kTileC + m0 * 16u],         fpmc);
                                AscendC::Fixpipe(ci_prv[(kBG + i) * mc * BN],  lCp[(kBG + i) * kTileC + m0 * 16u], fpmc);
                            }
                            if (m0 + kMaxMC >= m_cnt)
                                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                            AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, mc * kRow2);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                            AscendC::PipeBarrier<PIPE_V>();
                            q6k_s16_epilogue_mc(ubCF32, scf_prv[prev_gb * kRow],
                                                scf_prv[kSlabBlks * BN + prev_gb * kRow],
                                                ubASc[m0 * 128u], ubAcc[m0 * nt_cnt * BN], mc, nt_cnt, prev_ni,
                                                prev_ks * kSlabBlks + prev_gb * kBG);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    }
                    has_prev = true; prev_sbuf = sbuf; prev_gb = gb; prev_ni = ni; prev_ks = ks; prev_scf_sl = cur;
                    ++g_step;
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);
            }
            if (has_prev) {
                const event_t pev = prev_sbuf ? EVENT_ID1 : EVENT_ID0;
                auto lCp     = prev_sbuf ? c_1      : c_0;
                auto ci_prv  = prev_sbuf ? ubCI32_1 : ubCI32_0;
                auto scf_prv = prev_scf_sl ? ubScF1 : ubScF0;
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                for (uint32_t m0 = 0u; m0 < m_cnt; m0 += kMaxMC) {
                    const uint32_t mc = (m_cnt - m0 < kMaxMC) ? (m_cnt - m0) : kMaxMC;
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                    AscendC::FixpipeParams<int32_t> fpmc;
                    fpmc.cburstNum = nB; fpmc.burstLen = static_cast<uint16_t>(mc * 2u);
                    fpmc.srcStride = 0u; fpmc.dstStride = BN;
                    fpmc.nz2ndParams.nz2ndEn = true; fpmc.nz2ndParams.originalNSize = BN; fpmc.nz2ndParams.ndNum = 1u;
                    for (uint32_t i = 0u; i < kBG; ++i) {
                        AscendC::Fixpipe(ci_prv[i * mc * BN],          lCp[i * kTileC + m0 * 16u],         fpmc);
                        AscendC::Fixpipe(ci_prv[(kBG + i) * mc * BN],  lCp[(kBG + i) * kTileC + m0 * 16u], fpmc);
                    }
                    if (m0 + kMaxMC >= m_cnt)
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                    AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, mc * kRow2);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                    AscendC::PipeBarrier<PIPE_V>();
                    q6k_s16_epilogue_mc(ubCF32, scf_prv[prev_gb * kRow],
                                        scf_prv[kSlabBlks * BN + prev_gb * kRow],
                                        ubASc[m0 * 128u], ubAcc[m0 * nt_cnt * BN], mc, nt_cnt, prev_ni,
                                        prev_ks * kSlabBlks + prev_gb * kBG);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t m = 0u; m < m_cnt; ++m)
                AscendC::DataCopy(gC[static_cast<uint64_t>(m0_outer + m) * N + nb * BN], ubAcc[m * nt_cnt * BN], nt_cnt * BN);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    }
}

// 4. Q5_K compact weight-reuse Cube GEMM (M=1..16, N%128==0, K%512==0, K<=4096)
extern "C" __global__ __aicore__ void asckit_k_gemm_q5k_compact_m16(asckit_quant_affine_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0u || M > 16u || N == 0u || (N % 128u) != 0u || K == 0u || (K % 512u) != 0u || K > 4096u) return;

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kHalfK    = 512u;
    constexpr uint32_t kHalfBlks = 16u;
    constexpr uint32_t kHalfQsB  = 40960u;
    constexpr uint32_t kHalfU16  = kHalfQsB / 2u;
    constexpr uint32_t kHalfI8   = kBG * BN * 32u;
    constexpr uint32_t kHalfSc   = kHalfBlks * BN;         // 2048 (4 KB half / 8 KB float)
    constexpr uint32_t kRow      = kBG * BN;               // 1024
    constexpr uint32_t kTileC    = BM * BN;
    constexpr uint32_t kNTB      = 8u;
    constexpr uint32_t kHalfASc  = 1024u;
    constexpr uint16_t nB        = BN / 16u;

    const uint32_t nTiles   = N / BN;
    const uint32_t nHalves  = K / 512u;
    const uint32_t a_stride = nHalves * kHalfBlks;
    const uint32_t kMaxMC_e = (nHalves <= 4u) ? 16u : 8u;
    const uint32_t kNTB_eff = (M <= 4u) ? kNTB : 2u;

    AscendC::GlobalTensor<float>    gA, gC;
    AscendC::GlobalTensor<uint16_t> gQs;
    AscendC::GlobalTensor<half>     gSc, gMn;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(nTiles) * nHalves * kHalfU16);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(nTiles) * nHalves * kHalfSc);
    gMn.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_mins)), static_cast<uint64_t>(nTiles) * nHalves * kHalfSc);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    // UB: P(80)+Unp(64)+ScH(8)+MnH(8)+ScF(16)+MnF(16)+CI32(16)+CF32(8)+Acc(16)+ASc(8)+Lut(0.06) = 240.06 KB <= 248 KB!
    AscendC::TBuf<AscendC::TPosition::VECCALC> bP, bUnp, bScH, bMnH, bScF, bMnF, bCI32, bCF32, bAcc, bASc, bLut;

    pipe.InitBuffer(bufA1, BM * 4096u);
    pipe.InitBuffer(bufB1, 2 * 2 * kHalfI8);
    pipe.InitBuffer(qA2,   2, kHalfBlks * BM * 32u);
    pipe.InitBuffer(qB2,   2, kHalfI8);
    pipe.InitBuffer(bufC,  2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bP,    2 * kHalfU16 * sizeof(uint16_t));
    pipe.InitBuffer(bUnp,  2 * kHalfI8);
    pipe.InitBuffer(bScH,  2 * kHalfSc * sizeof(half));
    pipe.InitBuffer(bMnH,  2 * kHalfSc * sizeof(half));
    pipe.InitBuffer(bScF,  2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bMnF,  2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bCI32, 2 * kHalfSc * sizeof(int32_t));
    pipe.InitBuffer(bCF32, kHalfSc * sizeof(float));
    pipe.InitBuffer(bAcc,  kNTB * 4u * BN * sizeof(float));
    pipe.InitBuffer(bASc,  2u * kHalfASc * sizeof(float));
    pipe.InitBuffer(bLut,  64u);

    auto a1       = bufA1.Get<int8_t>();
    auto b1_0     = bufB1.Get<int8_t>()[0];
    auto b1_1     = bufB1.Get<int8_t>()[2 * kHalfI8];
    auto c_0      = bufC.Get<int32_t>()[0];
    auto c_1      = bufC.Get<int32_t>()[kBG * kTileC];
    auto ubP_0    = bP.Get<uint16_t>()[0];
    auto ubP_1    = bP.Get<uint16_t>()[kHalfU16];
    auto ubUnp_i8 = bUnp.Get<int8_t>();
    auto ubLo_u16 = bUnp.Get<uint16_t>()[0];
    auto ubHi_u16 = bUnp.Get<uint16_t>()[16384u];
    auto ubScH_0  = bScH.Get<half>()[0];
    auto ubScH_1  = bScH.Get<half>()[kHalfSc];
    auto ubMnH_0  = bMnH.Get<half>()[0];
    auto ubMnH_1  = bMnH.Get<half>()[kHalfSc];
    auto ubScF_0  = bScF.Get<float>()[0];
    auto ubScF_1  = bScF.Get<float>()[kHalfSc];
    auto ubMnF_0  = bMnF.Get<float>()[0];
    auto ubMnF_1  = bMnF.Get<float>()[kHalfSc];
    auto ubCI32_0 = bCI32.Get<int32_t>()[0];
    auto ubCI32_1 = bCI32.Get<int32_t>()[kHalfSc];
    auto ubCF32   = bCF32.Get<float>();
    auto ubAcc    = bAcc.Get<float>();
    auto ubASc    = bASc.Get<float>();
    auto ubAScAll = ubASc[0];
    auto ubASumAll = ubASc[kHalfASc];
    auto ubLut    = bLut.Get<uint32_t>();

    for (uint32_t n = 0u; n < 16u; ++n) {
        uint32_t v = 0u;
        if (n & 1u) v |= 0x00000010u;
        if (n & 2u) v |= 0x00001000u;
        if (n & 4u) v |= 0x00100000u;
        if (n & 8u) v |= 0x10000000u;
        ubLut.SetValue(n, v);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB; fp1.burstLen = 2u; fp1.srcStride = 0u; fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    float a_sc_eo[kHalfASc];
    float a_sum_eo[kHalfASc];

    for (uint32_t m0 = 0u; m0 < M; m0 += kMaxMC_e) {
        const uint32_t mc = (M - m0 < kMaxMC_e) ? (M - m0) : kMaxMC_e;
        {
            auto ubAF32 = ubScF_0[0];
            auto ubAbs  = ubScF_0[512u];
            auto ubAF16 = ubUnp_i8.template ReinterpretCast<half>();
            auto ubAI8  = ubUnp_i8[1024u];
            auto ubANz  = ubUnp_i8[4096u];
            auto ubAmax = ubASc[0];
            auto ubAsum = ubASc[64u];
            for (uint32_t kh = 0u; kh < nHalves; ++kh) {
                AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0), (kHalfBlks * BM * 32u) / 2u);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t m = 0u; m < mc; ++m) {
                    AscendC::DataCopy(ubAF32, gA[static_cast<uint64_t>(m0 + m) * K + kh * kHalfK], kHalfK);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::WholeReduceSum(ubAsum, ubAF32, 32, static_cast<int32_t>(kHalfBlks), 1, 1, 4);
                    AscendC::Abs(ubAbs, ubAF32, kHalfK);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kHalfBlks), 1, 1, 4,
                                            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t b = 0u; b < kHalfBlks; ++b) {
                        const float amax = ubAmax.GetValue(b);
                        const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        const uint32_t eo = b & 1u, idx = b >> 1u;
                        a_sc_eo[m * a_stride + kh * kHalfBlks + eo * kBG + idx]  = sc;
                        a_sum_eo[m * a_stride + kh * kHalfBlks + eo * kBG + idx] = ubAsum.GetValue(b);
                        AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kHalfK);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kHalfK);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t b = 0u; b < kHalfBlks; ++b) {
                        const uint32_t eo = b & 1u, idx = b >> 1u;
                        AscendC::DataCopy(ubANz[(eo * kBG + idx) * BM * 32u + m * 32u], ubAI8[b * 32u], 32u);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopy(a1[kh * kHalfBlks * BM * 32u], ubANz, kHalfBlks * BM * 32u);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }

        // Copy activation scales and sums into UB for BRC_B32 in __VEC_SCOPE__.
        for (uint32_t m = 0u; m < mc; ++m) {
            for (uint32_t idx = 0u; idx < a_stride; ++idx) {
                ubAScAll.SetValue(m * a_stride + idx,  a_sc_eo[m * a_stride + idx]);
                ubASumAll.SetValue(m * a_stride + idx, a_sum_eo[m * a_stride + idx]);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        for (uint32_t nb = 0u; nb < nTiles; nb += kNTB_eff) {
            const uint32_t nt_cnt = (nTiles - nb < kNTB_eff) ? (nTiles - nb) : kNTB_eff;
            const uint32_t batch_steps = nHalves * nt_cnt;
            AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * mc * BN);
            AscendC::PipeBarrier<PIPE_V>();

            auto a2_cur = qA2.template AllocTensor<int8_t>();
            AscendC::LoadData(a2_cur, a1[0],
                              AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
            qA2.EnQue(a2_cur);

            {
                const uint64_t h0_idx = static_cast<uint64_t>(nb) * nHalves;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(ubP_0,   gQs[h0_idx * kHalfU16], kHalfU16);
                AscendC::DataCopy(ubScH_0, gSc[h0_idx * kHalfSc],  kHalfSc);
                AscendC::DataCopy(ubMnH_0, gMn[h0_idx * kHalfSc],  kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                if (batch_steps > 1u) {
                    const uint32_t nkh = 1u / nt_cnt, nni = 1u % nt_cnt;
                    const uint64_t nh_idx = static_cast<uint64_t>(nb + nni) * nHalves + nkh;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::DataCopy(ubP_1,   gQs[nh_idx * kHalfU16], kHalfU16);
                    AscendC::DataCopy(ubScH_1, gSc[nh_idx * kHalfSc],  kHalfSc);
                    AscendC::DataCopy(ubMnH_1, gMn[nh_idx * kHalfSc],  kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                unpack_q5k_compact_m16_slab512(ubP_0[0], ubP_0[16384u].template ReinterpretCast<uint32_t>(),
                                               ubLo_u16, ubHi_u16, ubLut);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
                AscendC::DataCopy(b1_0, ubUnp_i8, 2u * kHalfI8);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
                AscendC::Cast(ubScF_0, ubScH_0, AscendC::RoundMode::CAST_NONE, kHalfSc);
                AscendC::Cast(ubMnF_0, ubMnH_0, AscendC::RoundMode::CAST_NONE, kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }

            uint32_t loaded_kh = 0u;
            a2_cur = qA2.template DeQue<int8_t>();

            for (uint32_t step = 0u; step < batch_steps; ++step) {
                const uint32_t kh = step / nt_cnt, ni = step % nt_cnt, cur = step & 1u;
                const event_t  ev = cur ? EVENT_ID1 : EVENT_ID0;
                auto b1_cur  = cur ? b1_1    : b1_0;
                auto scf_cur = cur ? ubScF_1 : ubScF_0;
                auto mnf_cur = cur ? ubMnF_1 : ubMnF_0;

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ev);
                {
                    auto b2_0 = qB2.template AllocTensor<int8_t>();
                    AscendC::LoadData(b2_0, b1_cur[0],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                    qB2.EnQue(b2_0);
                    b2_0 = qB2.template DeQue<int8_t>();
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                    AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                    for (uint32_t i = 0u; i < kBG; ++i)
                        AscendC::Mmad(c_0[i * kTileC], a2_cur[i * BM * 32u], b2_0[i * BN * 32u], mp);
                    qB2.FreeTensor(b2_0);
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                }
                {
                    auto b2_1 = qB2.template AllocTensor<int8_t>();
                    AscendC::LoadData(b2_1, b1_cur[kHalfI8],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                    qB2.EnQue(b2_1);
                    b2_1 = qB2.template DeQue<int8_t>();
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                    AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                    for (uint32_t i = 0u; i < kBG; ++i)
                        AscendC::Mmad(c_1[i * kTileC], a2_cur[(kBG + i) * BM * 32u], b2_1[i * BN * 32u], mp);
                    qB2.FreeTensor(b2_1);
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev);

                const bool has_next  = (step + 1u < batch_steps);
                const uint32_t nstep = step + 1u;
                const uint32_t nkh   = has_next ? (nstep / nt_cnt) : kh;
                const uint32_t nxt   = nstep & 1u;
                const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
                const bool kh_switch = has_next && (nkh != loaded_kh);
                if (kh_switch) {
                    qA2.FreeTensor(a2_cur);
                    auto a2_nxt = qA2.template AllocTensor<int8_t>();
                    AscendC::LoadData(a2_nxt, a1[nkh * kHalfBlks * BM * 32u],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
                    qA2.EnQue(a2_nxt);
                }
                if (has_next) {
                    auto p_nxt   = nxt ? ubP_1   : ubP_0;
                    auto sch_nxt = nxt ? ubScH_1 : ubScH_0;
                    auto mnh_nxt = nxt ? ubMnH_1 : ubMnH_0;
                    auto scf_nxt = nxt ? ubScF_1 : ubScF_0;
                    auto mnf_nxt = nxt ? ubMnF_1 : ubMnF_0;
                    auto b1_nxt  = nxt ? b1_1    : b1_0;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(nev);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    unpack_q5k_compact_m16_slab512(p_nxt[0], p_nxt[16384u].template ReinterpretCast<uint32_t>(),
                                                   ubLo_u16, ubHi_u16, ubLut);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(nev);
                    AscendC::DataCopy(b1_nxt, ubUnp_i8, 2u * kHalfI8);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(nev);
                    AscendC::Cast(scf_nxt, sch_nxt, AscendC::RoundMode::CAST_NONE, kHalfSc);
                    AscendC::Cast(mnf_nxt, mnh_nxt, AscendC::RoundMode::CAST_NONE, kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(nev);
                    if (step + 2u < batch_steps) {
                        const uint32_t nnstep = step + 2u;
                        const uint32_t nnkh = nnstep / nt_cnt, nnni = nnstep % nt_cnt;
                        const uint64_t nnh_idx = static_cast<uint64_t>(nb + nnni) * nHalves + nnkh;
                        const uint32_t nnsl = nnstep & 1u;
                        const event_t  nnev = nnsl ? EVENT_ID1 : EVENT_ID0;
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nnev);
                        AscendC::DataCopy(nnsl ? ubP_1 : ubP_0,     gQs[nnh_idx * kHalfU16], kHalfU16);
                        AscendC::DataCopy(nnsl ? ubScH_1 : ubScH_0, gSc[nnh_idx * kHalfSc],  kHalfSc);
                        AscendC::DataCopy(nnsl ? ubMnH_1 : ubMnH_0, gMn[nnh_idx * kHalfSc],  kHalfSc);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nnev);
                    }
                }

                // Wait for Cube once, then either batched nz2ndEn=true mc_sub<=4 (M>=4)
                // or pipelined double-buffered Fixpipe(m) || Cast+VEC_SCOPE(m-1) (M<4)!
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                if (mc >= 4u) {
                    const uint32_t n_mblk = (mc + 3u) / 4u;
                    const uint32_t n_sub  = n_mblk * 4u;  // (mb, half, g2)
                    uint32_t prev_buf = 0u, prev_m0 = 0u, prev_mc = 0u, prev_half = 0u, prev_g = 0u;
                    bool has_p = false;
                    for (uint32_t sb = 0u; sb < n_sub; ++sb) {
                        const uint32_t cur_b = sb & 1u;
                        const event_t  bev   = cur_b ? EVENT_ID1 : EVENT_ID0;
                        auto ci_b = cur_b ? ubCI32_1 : ubCI32_0;
                        const uint32_t m_idx  = sb / 4u;
                        const uint32_t rem    = sb % 4u;
                        const uint32_t h_idx  = rem / 2u;
                        const uint32_t g_idx  = rem % 2u;
                        const uint32_t ms0    = m_idx * 4u;
                        const uint32_t msc    = (mc - ms0 < 4u) ? (mc - ms0) : 4u;
                        auto lCs = (h_idx == 0u) ? c_0 : c_1;
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(bev);
                        AscendC::FixpipeParams<int32_t> fpmc;
                        fpmc.cburstNum = nB; fpmc.burstLen = static_cast<uint16_t>(msc * 2u);
                        fpmc.srcStride = 0u; fpmc.dstStride = BN;
                        fpmc.nz2ndParams.nz2ndEn = true; fpmc.nz2ndParams.originalNSize = BN; fpmc.nz2ndParams.ndNum = 1u;
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            AscendC::Fixpipe(ci_b[i * msc * BN], lCs[(g_idx * 4u + i) * kTileC + ms0 * 16u], fpmc);
                        }
                        if (sb + 1u == n_sub) {
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(bev);

                        if (has_p) {
                            const event_t pev = prev_buf ? EVENT_ID1 : EVENT_ID0;
                            auto ci_p = prev_buf ? ubCI32_1 : ubCI32_0;
                            const uint32_t off_p = prev_half * kRow + prev_g * 512u;
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);
                            AscendC::Cast(ubCF32, ci_p, AscendC::RoundMode::CAST_NONE, prev_mc * 512u);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                            AscendC::PipeBarrier<PIPE_V>();
                            q5k_epilogue_mc_g4(ubCF32, scf_cur[off_p], mnf_cur[off_p],
                                               ubAScAll, ubASumAll, ubAcc,
                                               prev_mc, prev_m0, nt_cnt, ni,
                                               a_stride, kh * kHalfBlks + prev_half * kBG + prev_g * 4u);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        has_p = true; prev_buf = cur_b; prev_m0 = ms0; prev_mc = msc; prev_half = h_idx; prev_g = g_idx;
                    }
                    if (has_p) {
                        const event_t pev = prev_buf ? EVENT_ID1 : EVENT_ID0;
                        auto ci_p = prev_buf ? ubCI32_1 : ubCI32_0;
                        const uint32_t off_p = prev_half * kRow + prev_g * 512u;
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);
                        AscendC::Cast(ubCF32, ci_p, AscendC::RoundMode::CAST_NONE, prev_mc * 512u);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                        AscendC::PipeBarrier<PIPE_V>();
                        q5k_epilogue_mc_g4(ubCF32, scf_cur[off_p], mnf_cur[off_p],
                                           ubAScAll, ubASumAll, ubAcc,
                                           prev_mc, prev_m0, nt_cnt, ni,
                                           a_stride, kh * kHalfBlks + prev_half * kBG + prev_g * 4u);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                } else {
                {
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    for (uint32_t i = 0u; i < kBG; ++i) {
                        AscendC::Fixpipe(ubCI32_0[i * BN],        c_0[i * kTileC], fp1);
                        AscendC::Fixpipe(ubCI32_0[kRow + i * BN], c_1[i * kTileC], fp1);
                    }
                    if (mc == 1u) {
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                }
                for (uint32_t m = 0u; m < mc; ++m) {
                    const uint32_t cur_m = m & 1u;
                    const event_t  mev   = cur_m ? EVENT_ID1 : EVENT_ID0;
                    auto ci_m = cur_m ? ubCI32_1 : ubCI32_0;

                    if (m + 1u < mc) {
                        const uint32_t nxt_m = (m + 1u) & 1u;
                        const event_t  nmev  = nxt_m ? EVENT_ID1 : EVENT_ID0;
                        auto ci_nm = nxt_m ? ubCI32_1 : ubCI32_0;
                        const uint32_t moff = (m + 1u) * 16u;
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(nmev);
                        for (uint32_t i = 0u; i < kBG; ++i) {
                            AscendC::Fixpipe(ci_nm[i * BN],        c_0[i * kTileC + moff], fp1);
                            AscendC::Fixpipe(ci_nm[kRow + i * BN], c_1[i * kTileC + moff], fp1);
                        }
                        if (m + 2u == mc) {
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(nmev);
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(mev);
                    AscendC::Cast(ubCF32, ci_m, AscendC::RoundMode::CAST_NONE, kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(mev);
                    AscendC::PipeBarrier<PIPE_V>();
                    q5k_epilogue_1row(ubCF32, scf_cur, mnf_cur, ubAScAll, ubASumAll,
                                      ubAcc, (m * nt_cnt + ni) * BN, m * a_stride + kh * kHalfBlks);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                }
                if (kh_switch) {
                    a2_cur = qA2.template DeQue<int8_t>();
                    loaded_kh = nkh;
                }
            }
            qA2.FreeTensor(a2_cur);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            for (uint32_t m = 0u; m < mc; ++m)
                AscendC::DataCopy(gC[static_cast<uint64_t>(m0 + m) * N + nb * BN], ubAcc[m * nt_cnt * BN], nt_cnt * BN);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    }
}
