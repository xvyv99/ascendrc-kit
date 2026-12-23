#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"

namespace {

static constexpr uint32_t kQ8Block     = 32;
static constexpr uint32_t kQ8GemvChunk = 4096;  // multiple of 32

// High-throughput Q8_0 decode GEMV using UB FP16 dequant (Cast + dual Brcb + full-width Mul)
// + UB->L1 NZ scatter + FP16 Cube Mmad(16, BN, BK).
// Eliminates ALL Vector Mul(A)/BlockReduceSum/PairReduceSum/WholeReduceSum reductions!
// Requires M <= 16, N % BN == 0, K % kSlab == 0, K <= 4096.
template <uint32_t BN, uint32_t BK, uint32_t kSlab>
__aicore__ inline void gemv_q8_cube_t(
    const AscendC::GlobalTensor<float>&  gA,
    const AscendC::GlobalTensor<int8_t>& gQs,
    const AscendC::GlobalTensor<half>&   gSc,
    const AscendC::GlobalTensor<float>&  gC,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t BM         = 16;
    constexpr uint16_t nB         = BN / 16;
    constexpr uint16_t kB         = BK / 16;
    constexpr uint32_t kSlabKB    = kSlab / 16;
    constexpr uint32_t kSlabBlks  = kSlab / kQ8Block;
    constexpr uint32_t kSlabElems = BN * kSlab;
    constexpr uint32_t kSlabSc    = BN * kSlabBlks;
    constexpr uint32_t kPerSlab   = kSlab / BK;

    const uint32_t n_blocks_k  = K / kQ8Block;
    const uint32_t nTiles      = N / BN;
    const uint32_t nSlabs      = K / kSlab;
    const uint32_t total_steps = nTiles * nSlabs;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;

    AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bAF16, bANz, bC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bScH, bBF16, bSc32;

    // For BN=32, kSlab=1024:
    //   UB: 8+4+4+2 + 64(qs[2])+4(sc[2])+64(f16)+64(sc32) = 214 KB <= 248 KB.
    //   L1: 128(A1) + 128(B1) = 256 KB <= 1 MB.
    // For BN=32, kSlab=512:
    //   UB: 8+4+4+2 + 32(qs[2])+2(sc[2])+32(f16)+32(sc32) = 116 KB <= 248 KB.
    pipe.InitBuffer(bufA1, BM * 4096u * sizeof(half));
    pipe.InitBuffer(bufB1, 2 * kSlabElems * sizeof(half));
    pipe.InitBuffer(qA2,   2, BM * BK * sizeof(half));
    pipe.InitBuffer(qB2,   2, BK * BN * sizeof(half));
    pipe.InitBuffer(bufC,  2 * BM * BN * sizeof(float));

    pipe.InitBuffer(bAF32, BM * BK * sizeof(float));
    pipe.InitBuffer(bAF16, BM * BK * sizeof(half));
    pipe.InitBuffer(bANz,  BM * BK * sizeof(half));
    pipe.InitBuffer(bC,    BM * BN * sizeof(float));
    pipe.InitBuffer(bQs,   2 * kSlabElems * sizeof(int8_t));
    pipe.InitBuffer(bScH,  2 * kSlabSc * sizeof(half));
    pipe.InitBuffer(bBF16, kSlabElems * sizeof(half));
    pipe.InitBuffer(bSc32, kSlabElems * sizeof(half));

    auto a1       = bufA1.Get<half>();
    auto b1_all   = bufB1.Get<half>();
    auto b1_0     = b1_all[0];
    auto b1_1     = b1_all[kSlabElems];
    auto c_all    = bufC.Get<float>();
    auto c_0      = c_all[0];
    auto c_1      = c_all[BM * BN];
    auto ubAF32   = bAF32.Get<float>();
    auto ubAF16   = bAF16.Get<half>();
    auto ubANz    = bANz.Get<half>();
    auto ubC      = bC.Get<float>();
    auto ubQsAll  = bQs.Get<int8_t>();
    auto ubQs_0   = ubQsAll[0];
    auto ubQs_1   = ubQsAll[kSlabElems];
    auto ubScHAll = bScH.Get<half>();
    auto ubScH_0  = ubScHAll[0];
    auto ubScH_1  = ubScHAll[kSlabSc];
    auto ubBF16   = bBF16.Get<half>();
    auto ubSc32   = bSc32.Get<half>();

    // Prologue: pack A_f32[M, K] -> L1 NZ half once (rows M..15 zeroed).
    const uint32_t kTotalTiles = K / BK;
    for (uint32_t kt = 0; kt < kTotalTiles; ++kt) {
        const uint32_t k0 = kt * BK;
        AscendC::Duplicate(ubAF32, 0.0f, BM * BK);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t m = 0; m < M; ++m) {
            AscendC::DataCopy(ubAF32[m * BK], gA[static_cast<uint64_t>(m) * K + k0], BK);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_NONE, BM * BK);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t kb = 0; kb < kB; ++kb) {
            AscendC::DataCopyParams cp{BM, 1, kB - 1, 0};
            AscendC::DataCopy(ubANz[kb * BM * 16], ubAF16[kb * 16], cp);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(a1[kt * BM * BK], ubANz, BM * BK);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    const AscendC::BrcbRepeatParams brcb_p(2, 16);

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

    // Prefetch step 0 into slot 0.
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    if (nSlabs == 1u) {
        AscendC::DataCopy(ubQs_0, gQs[0], kSlabElems);
        AscendC::DataCopy(ubScH_0, gSc[0], kSlabSc);
    } else {
        AscendC::DataCopyParams cpQs(
            static_cast<uint16_t>(BN),
            static_cast<uint16_t>(kSlab / 32u),
            static_cast<uint16_t>((K - kSlab) / 32u),
            0);
        AscendC::DataCopyParams cpSc(
            static_cast<uint16_t>(BN),
            static_cast<uint16_t>((kSlabBlks * 2u) / 32u),
            static_cast<uint16_t>(((n_blocks_k - kSlabBlks) * 2u) / 32u),
            0);
        AscendC::DataCopy(ubQs_0, gQs[0], cpQs);
        AscendC::DataCopy(ubScH_0, gSc[0], cpSc);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    for (uint32_t step = 0; step < total_steps; ++step) {
        if (step + 1u < total_steps) {
            const uint32_t nstep = step + 1u;
            const uint32_t nnt   = nstep / nSlabs;
            const uint32_t nks   = nstep % nSlabs;
            const uint32_t nsl   = nstep & 1u;
            const event_t  nev   = nsl ? EVENT_ID1 : EVENT_ID0;
            const uint64_t nn0   = static_cast<uint64_t>(nnt) * BN;
            const uint64_t nk0   = static_cast<uint64_t>(nks) * kSlab;
            auto nQs = nsl ? ubQs_1  : ubQs_0;
            auto nSc = nsl ? ubScH_1 : ubScH_0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
            if (nSlabs == 1u) {
                AscendC::DataCopy(nQs, gQs[nn0 * K], kSlabElems);
                AscendC::DataCopy(nSc, gSc[nn0 * n_blocks_k], kSlabSc);
            } else {
                AscendC::DataCopyParams cpQs(
                    static_cast<uint16_t>(BN),
                    static_cast<uint16_t>(kSlab / 32u),
                    static_cast<uint16_t>((K - kSlab) / 32u),
                    0);
                AscendC::DataCopyParams cpSc(
                    static_cast<uint16_t>(BN),
                    static_cast<uint16_t>((kSlabBlks * 2u) / 32u),
                    static_cast<uint16_t>(((n_blocks_k - kSlabBlks) * 2u) / 32u),
                    0);
                AscendC::DataCopy(nQs, gQs[nn0 * K + nk0], cpQs);
                AscendC::DataCopy(nSc, gSc[nn0 * n_blocks_k + nks * kSlabBlks], cpSc);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
        }

        const uint32_t nt  = step / nSlabs;
        const uint32_t ks  = step % nSlabs;
        const uint32_t cur = step & 1u;
        const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
        auto lQs = cur ? ubQs_1  : ubQs_0;
        auto lSc = cur ? ubScH_1 : ubScH_0;

        // Fast full-width FP16 dequant in UB (identical to our 30.8 GB/s dequant_q8!).
        AscendC::Cast(ubBF16, lQs, AscendC::RoundMode::CAST_NONE, kSlabElems);
        for (uint32_t off_b = 0; off_b < kSlabSc; off_b += 1024u) {
            const uint32_t blk_cnt = (kSlabSc - off_b < 1024u) ? (kSlabSc - off_b) : 1024u;
            const uint8_t  rep     = static_cast<uint8_t>(blk_cnt / 8u);
            AscendC::Brcb(ubSc32[off_b * 32u],        lSc[off_b], rep, brcb_p);
            AscendC::Brcb(ubSc32[off_b * 32u + 16u],  lSc[off_b], rep, brcb_p);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(ubBF16, ubBF16, ubSc32, kSlabElems);
        AscendC::PipeBarrier<PIPE_ALL>();

        // Scatter dequantized [BN, kSlab] -> double-buffered L1 NZ [kSlab/16, BN, 16] on-chip!
        auto b1_cur = cur ? b1_1 : b1_0;
        for (uint32_t kb = 0; kb < kSlabKB; ++kb) {
            AscendC::DataCopyParams cpNz{
                static_cast<uint16_t>(BN),
                1,
                static_cast<uint16_t>(kSlabKB - 1u),
                0
            };
            AscendC::DataCopy(b1_cur[kb * BN * 16u], ubBF16[kb * 16u], cpNz);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        const uint32_t cbuf = nt & 1u;
        const event_t  cev  = cbuf ? EVENT_ID1 : EVENT_ID0;
        auto lC = cbuf ? c_1 : c_0;
        if (ks == 0u) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cev);
        }

        const uint32_t a_slab_kb = ks * kSlabKB;
        for (uint32_t lk = 0; lk < kPerSlab; ++lk) {
            const uint32_t lkb = lk * kB;
            auto a2 = qA2.template AllocTensor<half>();
            auto b2 = qB2.template AllocTensor<half>();
            AscendC::LoadData(a2, a1[(a_slab_kb + lkb) * BM * 16],
                              AscendC::LoadData2DParams(0, kB, 1, 0, 0, false, 0));
            AscendC::LoadData(b2, b1_cur[lkb * BN * 16],
                              AscendC::LoadData2DParams(0, kB * nB, 1, 0, 0, false, 0));
            qA2.EnQue(a2);
            qB2.EnQue(b2);
            a2 = qA2.template DeQue<half>();
            b2 = qB2.template DeQue<half>();
            AscendC::MmadParams mp;
            mp.m = BM; mp.n = BN; mp.k = BK;
            mp.cmatrixInitVal = (ks == 0u && lk == 0u);
            AscendC::Mmad(lC, a2, b2, mp);
            qA2.FreeTensor(a2);
            qB2.FreeTensor(b2);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        if (ks + 1u == nSlabs) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cev);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cev);

            AscendC::FixpipeParams<float> fp;
            fp.cburstNum = nB; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = BN;
            fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
            fp.quantParams.quantPre = QuantMode_t::NoQuant;
            AscendC::Fixpipe(ubC, lC, fp);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cev);
            AscendC::PipeBarrier<PIPE_ALL>();

            const uint32_t n0 = nt * BN;
            for (uint32_t m = 0; m < M; ++m) {
                AscendC::DataCopy(gC[static_cast<uint64_t>(m) * N + n0], ubC[m * BN], BN);
            }
            AscendC::PipeBarrier<PIPE_MTE3>();
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

// Double-buffered prescaled-FP16 zero-scalar decode GEMV fast path for planar Q8_0
// (K <= 4096, K % 512 == 0).
// Prescales A once per m so |A_f16| <= 1.0 (guaranteeing |q_i8 * a_f16| <= 127 and
// 32-element block sums <= 4064 << 65504 -> zero FP16 overflow).
// Runs Cast(i8->f16) + Mul(f16) + BlockReduceSum(f16) + PairReduceSum(f16) in 2x-wider
// FP16, then scales & reduces across K in exact FP32 on the 32x-smaller block tensor!
template <uint32_t RN, uint32_t MAX_K>
__aicore__ inline void gemv_q8_tiled_fast(
    const AscendC::GlobalTensor<float>&  gA,
    const AscendC::GlobalTensor<int8_t>& gQs,
    const AscendC::GlobalTensor<half>&   gSc,
    const AscendC::GlobalTensor<float>&  gC,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t kTileElems  = RN * MAX_K;           // 32768 elems
    constexpr uint32_t kMaxScElems = RN * (MAX_K / 32u);   // 1024 scales
    constexpr uint32_t kOutElems   = (RN > 64u) ? RN : 64u;

    const uint32_t n_blocks_k = K / kQ8Block;
    const uint32_t nTiles     = (N + RN - 1u) / RN;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bTmp, bAF16, bWork, bRedF;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bScH, bBF16, bRed16, bRed8, bRed32, bScF, bOut;
    // UB (RN=128, MAX_K=256):  1+1+0.5+4+0.25 + 64+4+64+4+2+4+4+1 = 159.75 KB <= 248 KB.
    // UB (RN=32,  MAX_K=1024): 4+4+2+4+0.25   + 64+4+64+4+2+4+4+0.5 = 160.75 KB <= 248 KB.
    // UB (RN=8,   MAX_K=4096): 16+16+8+4+0.25 + 64+4+64+4+2+4+4+0.5 = 190.75 KB <= 248 KB.
    pipe.InitBuffer(bAF32,  MAX_K * sizeof(float));
    pipe.InitBuffer(bTmp,   MAX_K * sizeof(float));
    pipe.InitBuffer(bAF16,  MAX_K * sizeof(half));
    pipe.InitBuffer(bWork,  1024 * sizeof(float));
    pipe.InitBuffer(bRedF,  64 * sizeof(float));
    pipe.InitBuffer(bQs,    2 * kTileElems * sizeof(int8_t));
    pipe.InitBuffer(bScH,   2 * kMaxScElems * sizeof(half));
    pipe.InitBuffer(bBF16,  kTileElems * sizeof(half));
    pipe.InitBuffer(bRed16, (kTileElems / 16u) * sizeof(half));
    pipe.InitBuffer(bRed8,  kMaxScElems * sizeof(half));
    pipe.InitBuffer(bRed32, kMaxScElems * sizeof(float));
    pipe.InitBuffer(bScF,   kMaxScElems * sizeof(float));
    pipe.InitBuffer(bOut,   2 * kOutElems * sizeof(float));

    auto ubAF32   = bAF32.Get<float>();
    auto ubTmp    = bTmp.Get<float>();
    auto ubA16    = bAF16.Get<half>();
    auto ubWork   = bWork.Get<float>();
    auto ubRedF   = bRedF.Get<float>();
    auto ubQsAll  = bQs.Get<int8_t>();
    auto ubQs_0   = ubQsAll[0];
    auto ubQs_1   = ubQsAll[kTileElems];
    auto ubScHAll = bScH.Get<half>();
    auto ubScH_0  = ubScHAll[0];
    auto ubScH_1  = ubScHAll[kMaxScElems];
    auto ubBF16   = bBF16.Get<half>();
    auto ubRed16  = bRed16.Get<half>();
    auto ubRed8   = bRed8.Get<half>();
    auto ubRed32  = bRed32.Get<float>();
    auto ubScF    = bScF.Get<float>();
    auto ubOutAll = bOut.Get<float>();
    auto ubOut_0  = ubOutAll[0];
    auto ubOut_1  = ubOutAll[kOutElems];

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

    uint32_t step = 0;

    for (uint32_t m = 0; m < M; ++m) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::DataCopy(ubAF32, gA[static_cast<uint64_t>(m) * K], K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        // Prescale A -> FP16 in [-1, 1] once per m (zero overflow risk).
        AscendC::Abs(ubTmp, ubAF32, K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax(ubRedF, ubTmp, ubWork, K);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        const float a_max   = ubRedF.GetValue(0);
        const float a_scale = (a_max > 0.0f) ? a_max : 1.0f;
        const float a_inv   = 1.0f / a_scale;
        AscendC::Muls(ubTmp, ubAF32, a_inv, K);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubA16, ubTmp, AscendC::RoundMode::CAST_RINT, K);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::PipeBarrier<PIPE_V>();

        // Prologue: prefetch tile 0 (qs + scales).
        const uint32_t rows0 = (N < RN) ? N : RN;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(ubQs_0,  gQs[0], rows0 * K);
        if ((rows0 * n_blocks_k) % 16u == 0u) {
            AscendC::DataCopy(ubScH_0, gSc[0], rows0 * n_blocks_k);
        } else {
            AscendC::DataCopyExtParams scP{1, rows0 * n_blocks_k * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<half> padS{true, 0, 0, static_cast<half>(0)};
            AscendC::DataCopyPad(ubScH_0, gSc[0], scP, padS);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t nt = 0; nt < nTiles; ++nt) {
            const uint32_t n0         = nt * RN;
            const uint32_t rows       = (N - n0 < RN) ? (N - n0) : RN;
            const uint32_t tile_elems = rows * K;
            const uint32_t cur        = nt & 1u;
            const event_t  cev        = cur ? EVENT_ID1 : EVENT_ID0;

            if (nt + 1u < nTiles) {
                const uint32_t nn0   = (nt + 1u) * RN;
                const uint32_t nrows = (N - nn0 < RN) ? (N - nn0) : RN;
                const uint32_t nxt   = (nt + 1u) & 1u;
                const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                AscendC::DataCopy(nxt ? ubQs_1  : ubQs_0,  gQs[static_cast<uint64_t>(nn0) * K],          nrows * K);
                if ((nrows * n_blocks_k) % 16u == 0u) {
                    AscendC::DataCopy(nxt ? ubScH_1 : ubScH_0, gSc[static_cast<uint64_t>(nn0) * n_blocks_k], nrows * n_blocks_k);
                } else {
                    AscendC::DataCopyExtParams scP{1, nrows * n_blocks_k * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<half> padS{true, 0, 0, static_cast<half>(0)};
                    AscendC::DataCopyPad(nxt ? ubScH_1 : ubScH_0, gSc[static_cast<uint64_t>(nn0) * n_blocks_k], scP, padS);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cev);
            auto ubQs  = cur ? ubQs_1  : ubQs_0;
            auto ubScH = cur ? ubScH_1 : ubScH_0;

            const uint32_t total_sc   = rows * n_blocks_k;
            const uint32_t sc_cnt_pad = asckit::hw::align_up_u32(total_sc, 64u);

            AscendC::Cast(ubBF16, ubQs, AscendC::RoundMode::CAST_NONE, tile_elems);
            AscendC::Cast(ubScF, ubScH, AscendC::RoundMode::CAST_NONE, sc_cnt_pad);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cev);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::Mul(ubBF16[r * K], ubBF16[r * K], ubA16, K);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // BlockReduceSum<half>: 128 halfs (8 blocks of 16) -> 8 halfs (16B = dstRepStride=1?
            // Use dstRepStride=1 for tightly packed 16-elem->1-elem output on dav-m300).
            const uint32_t r128 = tile_elems / 128u;
            for (uint32_t c0 = 0; c0 < r128; c0 += 240u) {
                const uint32_t cnt = (r128 - c0 < 240u) ? (r128 - c0) : 240u;
                AscendC::BlockReduceSum(ubRed16[c0 * 8u], ubBF16[c0 * 128u],
                                        static_cast<int32_t>(cnt), 128, 1, 1, 8);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // PairReduceSum<half>: 16->1 reduced by 2 -> 32->1 (exact Q8_0 block sums!).
            const uint32_t e16 = tile_elems / 16u;
            AscendC::PairReduceSum(ubRed8, ubRed16,
                                   static_cast<int32_t>((e16 + 127u) / 128u), 128, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();

            // Cast 32x-smaller block sums -> FP32, multiply scales & reduce K in exact FP32.
            AscendC::Cast(ubRed32, ubRed8, AscendC::RoundMode::CAST_NONE, sc_cnt_pad);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Mul(ubRed32, ubRed32, ubScF, sc_cnt_pad);
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t obuf = step & 1u;
            const event_t  oev  = obuf ? EVENT_ID1 : EVENT_ID0;
            auto ubOut = obuf ? ubOut_1 : ubOut_0;

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(oev);
            if (n_blocks_k <= 64u) {
                AscendC::WholeReduceSum(ubOut, ubRed32, static_cast<int32_t>(n_blocks_k),
                                        static_cast<int32_t>(rows), 1, 1,
                                        static_cast<int32_t>(n_blocks_k / 8u));
            } else {
                const uint32_t tail_blk = n_blocks_k - 64u;
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t base = r * n_blocks_k;
                    AscendC::Add(ubRed32[base], ubRed32[base], ubRed32[base + 64u], tail_blk);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(ubOut, ubRed32, 64, static_cast<int32_t>(rows),
                                        1, 1, static_cast<int32_t>(n_blocks_k / 8u));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(ubOut, ubOut, a_scale, kOutElems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(oev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(oev);

            AscendC::DataCopyExtParams outP{1, rows * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(gC[static_cast<uint64_t>(m) * N + n0], ubOut, outP);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(oev);
            ++step;
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
}

__aicore__ inline void dequant_q8_row_to_f32(
    const AscendC::LocalTensor<float>&   ub_f32,
    const AscendC::LocalTensor<half>&    ub_f16,
    const AscendC::LocalTensor<int8_t>&  ub_i8,
    const AscendC::LocalTensor<half>&    ub_sc_h,
    const AscendC::LocalTensor<float>&   ub_sc_f,
    const AscendC::GlobalTensor<int8_t>& g_qs,
    const AscendC::GlobalTensor<half>&   g_sc,
    uint64_t qs_offset,
    uint64_t sc_offset,
    uint32_t k_elems) {
    const uint32_t n_blocks = k_elems / kQ8Block;
    AscendC::DataCopyExtParams in_qs{1, k_elems, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int8_t> pad_qs{true, 0, 0, static_cast<int8_t>(0)};
    AscendC::DataCopyPad(ub_i8, g_qs[qs_offset], in_qs, pad_qs);

    AscendC::DataCopyExtParams in_sc{1, n_blocks * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<half> pad_sc{true, 0, 0, static_cast<half>(0)};
    AscendC::DataCopyPad(ub_sc_h, g_sc[sc_offset], in_sc, pad_sc);
    AscendC::PipeBarrier<PIPE_ALL>();

    const uint32_t k_pad  = asckit::hw::align_up_u32(k_elems, 64u);
    const uint32_t sc_pad = asckit::hw::align_up_u32(n_blocks, 64u);
    AscendC::Cast(ub_f16, ub_i8, AscendC::RoundMode::CAST_NONE, k_pad);
    AscendC::Cast(ub_sc_f, ub_sc_h, AscendC::RoundMode::CAST_NONE, sc_pad);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Cast(ub_f32, ub_f16, AscendC::RoundMode::CAST_NONE, k_pad);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const float s = ub_sc_f.GetValue(b);
        AscendC::Muls(ub_f32[b * kQ8Block], ub_f32[b * kQ8Block], s, kQ8Block);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}  // namespace

// Native INT8 Cube Q8_0 decode GEMV (M <= 16, N % 128 == 0, K % 1024 == 0, K <= 4096).
// B_qs layout: [N/128, K/1024, 32, 128, 32] int8  (direct 1D 128KB GM->L1 DMA, ZERO UB round-trip!)
// B_sc layout: [N/128, K/1024, 32, 128]     fp16
// Uses kBGroup=4 batched Mmad(16,128,32) -> Fixpipe(CO1->UB) -> FP32 scale+acc,
// overlapping MTE2(GM->L1) continuously with zero PIPE_ALL in the hot loop!
extern "C" __global__ __aicore__ void asckit_k_gemv_q8_0_i8nz(asckit_quant_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0 || N == 0 || K == 0) return;

    constexpr uint32_t BM         = 16;
    constexpr uint32_t BN         = 128;
    constexpr uint32_t kSlab      = 1024;
    constexpr uint32_t kSlabBlks  = kSlab / 32u;          // 32
    constexpr uint32_t kSlabElem  = BN * kSlab;           // 131072 bytes (128 KB)
    constexpr uint32_t kSlabSc    = kSlabBlks * BN;       // 4096 halfs (8 KB)
    constexpr uint32_t kBGroup    = 4;                    // 4 Mmad(16,128,32) batched per Fixpipe sync
    constexpr uint32_t kGroupsSlb = kSlabBlks / kBGroup;  // 8
    constexpr uint32_t kTileC     = BM * BN;              // 2048
    constexpr uint16_t nB         = BN / 16u;             // 8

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
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    // Ultra-fast M == 1 path:
    //   - Entire A_q (<= 64 KB for K <= 4096) resident in L0A (ZERO LoadData/TQue on A in hot loop!)
    //   - TQue<B2, 2> with kBG=8 (1 single 32 KB LoadData per 8 b-blocks -> 8x fewer TQue ops!)
    //   - Double-buffered CO1 (2 x 64 KB = 128 KB) + row-0-only 512B Fixpipe
    //   - Pre-broadcast ubAScBrcb (1 single Mul(4096) per slab -> 32x fewer Muls!)
    if (M == 1u) {
        constexpr uint32_t kBG  = 8u;                     // 8 * 4KB = 32KB L0B (x2 = 64KB), 8 * 8KB = 64KB CO1 (x2 = 128KB)
        constexpr uint32_t kNG  = kSlabBlks / kBG;        // 4 groups per 128KB slab
        constexpr uint32_t kRow = kBG * BN;               // 1024 floats (4 KB)
        constexpr uint32_t kNTB = 16u;                    // 8 KB ubAcc batch (16x fewer gC stalls!)

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
        AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
        AscendC::TBuf<AscendC::TPosition::A2>  bufA2;
        AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
        AscendC::TBuf<AscendC::TPosition::CO1> bufC;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bScF, bAScBrcb, bCI32, bCF32, bAcc, bASc;

        // L1: 64(A1) + 256(B1[2]) = 320 KB.
        // L0: nSlabs*16(A2) <= 64, B2[2]=64, CO1[2]=128.
        // UB: 16(scH[2]) + 32(scF[2]) + 64(aScBrcb) + 8(CI32[2]) + 4(CF32) + 8(Acc) + 1(ASc) = 133 KB <= 248 KB!
        pipe.InitBuffer(bufA1,    BM * 4096u * sizeof(int8_t));
        pipe.InitBuffer(bufB1,    2 * kSlabElem * sizeof(int8_t));
        pipe.InitBuffer(bufA2,    nSlabs * kSlabBlks * BM * 32u * sizeof(int8_t));
        pipe.InitBuffer(qB2,      2, kBG * BN * 32u * sizeof(int8_t));
        pipe.InitBuffer(bufC,     2 * kBG * kTileC * sizeof(int32_t));

        pipe.InitBuffer(bScH,     2 * kSlabSc * sizeof(half));
        pipe.InitBuffer(bScF,     2 * kSlabSc * sizeof(float));
        pipe.InitBuffer(bAScBrcb, nSlabs * kSlabSc * sizeof(float));
        pipe.InitBuffer(bCI32,    2 * kRow * sizeof(int32_t));
        pipe.InitBuffer(bCF32,    kRow * sizeof(float));
        pipe.InitBuffer(bAcc,     kNTB * BN * sizeof(float));
        pipe.InitBuffer(bASc,     128u * sizeof(float));

        auto a1        = bufA1.Get<int8_t>();
        auto b1_all    = bufB1.Get<int8_t>();
        auto b1_0      = b1_all[0];
        auto b1_1      = b1_all[kSlabElem];
        auto a2_res    = bufA2.Get<int8_t>();
        auto c_all     = bufC.Get<int32_t>();
        auto c_0       = c_all[0];
        auto c_1       = c_all[kBG * kTileC];
        auto ubScH0    = bScH.Get<half>()[0];
        auto ubScH1    = bScH.Get<half>()[kSlabSc];
        auto ubScF0    = bScF.Get<float>()[0];
        auto ubScF1    = bScF.Get<float>()[kSlabSc];
        auto ubAScBrcb = bAScBrcb.Get<float>();
        auto ubCI32_0  = bCI32.Get<int32_t>()[0];
        auto ubCI32_1  = bCI32.Get<int32_t>()[kRow];
        auto ubCF32    = bCF32.Get<float>();
        auto ubAcc     = bAcc.Get<float>();
        auto ubASc     = bASc.Get<float>();

        {
            auto ubAF32 = ubScF0[0];
            auto ubAbs  = ubScF0[1024u];
            auto ubAF16 = ubScH0.template ReinterpretCast<half>();
            auto ubAI8  = ubScH1.template ReinterpretCast<int8_t>();
            auto ubANz  = ubAScBrcb.template ReinterpretCast<int8_t>();
            auto ubAmax = ubASc;
            float a_sc_s[128];

            for (uint32_t ks = 0; ks < nSlabs; ++ks) {
                AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                                   (kSlabBlks * BM * 32u) / 2u);
                AscendC::DataCopy(ubAF32, gA[ks * kSlab], kSlab);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Abs(ubAbs, ubAF32, kSlab);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kSlabBlks), 1, 1, 4,
                                        AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t b = 0; b < kSlabBlks; ++b) {
                    const float amax = ubAmax.GetValue(b);
                    const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    a_sc_s[ks * kSlabBlks + b] = sc;
                    AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kSlab);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kSlab);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyParams cp(static_cast<uint16_t>(kSlabBlks), 1, 0, static_cast<uint16_t>(BM - 1u));
                AscendC::DataCopy(ubANz, ubAI8, cp);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(a1[ks * kSlabBlks * BM * 32u], ubANz, kSlabBlks * BM * 32u);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::LoadData(a2_res, a1,
                              AscendC::LoadData2DParams(0, static_cast<uint16_t>(nSlabs * kSlabBlks), 1, 0, 0, false, 0));
            for (uint32_t ks = 0; ks < nSlabs; ++ks) {
                for (uint32_t b = 0; b < kSlabBlks; ++b) {
                    AscendC::Duplicate(ubAScBrcb[ks * kSlabSc + b * BN], a_sc_s[ks * kSlabBlks + b], BN);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        AscendC::FixpipeParams<int32_t> fp1;
        fp1.cburstNum = nB;
        fp1.burstLen  = 2u;
        fp1.srcStride = 0u;
        fp1.dstStride = 0u;
        fp1.nz2ndParams.nz2ndEn = false;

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

        uint32_t g_step = 0;

        for (uint32_t nb = 0; nb < nTiles; nb += kNTB) {
            const uint32_t nt_cnt = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
            const uint32_t b_start = nb * nSlabs;
            const uint32_t b_end   = (nb + nt_cnt) * nSlabs;
            AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * BN);
            AscendC::PipeBarrier<PIPE_V>();

            bool has_prev = false;
            uint32_t prev_sbuf = 0u, prev_gb = 0u, prev_ni = 0u, prev_scf_sl = 0u;

            for (uint32_t step = b_start; step < b_end; ++step) {
                if (step + 1u < total_steps) {
                    const uint32_t nstep = step + 1u;
                    const uint32_t nsl   = nstep & 1u;
                    const event_t  nev   = nsl ? EVENT_ID1 : EVENT_ID0;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                    AscendC::DataCopy(nsl ? b1_1 : b1_0,
                                      gQs[static_cast<uint64_t>(nstep) * kSlabElem], kSlabElem);
                    AscendC::DataCopy(nsl ? ubScH1 : ubScH0,
                                      gSc[static_cast<uint64_t>(nstep) * kSlabSc],   kSlabSc);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
                }

                const uint32_t ni  = (step / nSlabs) - nb;
                const uint32_t ks  = step % nSlabs;
                const uint32_t cur = step & 1u;
                const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
                auto b1_cur  = cur ? b1_1   : b1_0;
                auto sc_cur  = cur ? ubScH1 : ubScH0;
                auto scf_cur = cur ? ubScF1 : ubScF0;
                const uint32_t a_blk_base = ks * kSlabBlks;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
                AscendC::Cast(scf_cur, sc_cur, AscendC::RoundMode::CAST_NONE, kSlabSc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(scf_cur, scf_cur, ubAScBrcb[ks * kSlabSc], kSlabSc);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);

                for (uint32_t gb = 0; gb < kNG; ++gb) {
                    const uint32_t sbuf = g_step & 1u;
                    const event_t  sev  = sbuf ? EVENT_ID1 : EVENT_ID0;
                    auto lC = sbuf ? c_1 : c_0;

                    auto b2 = qB2.template AllocTensor<int8_t>();
                    AscendC::LoadData(b2, b1_cur[gb * kBG * BN * 32u],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                    qB2.EnQue(b2);
                    b2 = qB2.template DeQue<int8_t>();

                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(sev);
                    AscendC::MmadParams mp;
                    mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                    for (uint32_t i = 0; i < kBG; ++i) {
                        const uint32_t b = gb * kBG + i;
                        AscendC::Mmad(lC[i * kTileC], a2_res[(a_blk_base + b) * BM * 32u], b2[i * BN * 32u], mp);
                    }
                    qB2.FreeTensor(b2);
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(sev);

                    if (has_prev) {
                        const event_t pev = prev_sbuf ? EVENT_ID1 : EVENT_ID0;
                        auto lCp     = prev_sbuf ? c_1      : c_0;
                        auto ci_prv  = prev_sbuf ? ubCI32_1 : ubCI32_0;
                        auto scf_prv = prev_scf_sl ? ubScF1 : ubScF0;
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                        for (uint32_t i = 0; i < kBG; ++i) {
                            AscendC::Fixpipe(ci_prv[i * BN], lCp[i * kTileC], fp1);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                        AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, kRow);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(ubCF32, ubCF32, scf_prv[prev_gb * kRow], kRow);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u], 512u);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u], 256u);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[128u], 128u);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(ubAcc[prev_ni * BN], ubAcc[prev_ni * BN], ubCF32[0], 128u);
                    }
                    has_prev    = true;
                    prev_sbuf   = sbuf;
                    prev_gb     = gb;
                    prev_ni     = ni;
                    prev_scf_sl = cur;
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
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                for (uint32_t i = 0; i < kBG; ++i) {
                    AscendC::Fixpipe(ci_prv[i * BN], lCp[i * kTileC], fp1);
                }
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, kRow);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubCF32, ubCF32, scf_prv[prev_gb * kRow], kRow);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u], 512u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u], 256u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[128u], 128u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubAcc[prev_ni * BN], ubAcc[prev_ni * BN], ubCF32[0], 128u);
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gC[nb * BN], ubAcc, nt_cnt * BN);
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
        return;
    }

    // Fast M=2..16 weight-reuse Cube path (mc<=4 chunks, kBG=8, nz2nd=false, batched FIX_S, M<->FIX/V overlap).
    // Replaces slow 16-row 32KB Fixpipe with zero overlap (~0.88 ms -> ~0.38 ms on 2048x4096 M=2!).
    if (M >= 2u && M <= 16u && (N % 128u) == 0u && (K % 1024u) == 0u && K <= 4096u) {
        constexpr uint32_t kBG    = 8u;
        constexpr uint32_t kNG    = kSlabBlks / kBG;  // 4
        constexpr uint32_t kRow   = kBG * BN;         // 1024
        constexpr uint32_t kMaxMC = 4u;
        constexpr uint32_t kNTB   = 8u;

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::A1> bufA1;
        AscendC::TBuf<AscendC::TPosition::B1> bufB1;
        AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
        AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
        AscendC::TBuf<AscendC::TPosition::CO1> bufC;
        // UB: ScH(16)+ScF(32)+AScB(64)+CI32(32)+CF32(16)+Acc(16)+ASc(1) = 177 KB <= 248 KB!
        AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bScF, bAScB, bCI32, bCF32, bAcc, bASc;

        pipe.InitBuffer(bufA1, BM * 4096u * sizeof(int8_t));
        pipe.InitBuffer(bufB1, 2 * kSlabElem * sizeof(int8_t));
        pipe.InitBuffer(qA2,   2, kSlabBlks * BM * 32u * sizeof(int8_t));
        pipe.InitBuffer(qB2,   2, kBG * BN * 32u * sizeof(int8_t));
        pipe.InitBuffer(bufC,  2 * kBG * kTileC * sizeof(int32_t));

        pipe.InitBuffer(bScH,  2 * kSlabSc * sizeof(half));
        pipe.InitBuffer(bScF,  2 * kSlabSc * sizeof(float));
        pipe.InitBuffer(bAScB, kMaxMC * kSlabSc * sizeof(float));
        pipe.InitBuffer(bCI32, 2 * kMaxMC * kRow * sizeof(int32_t));
        pipe.InitBuffer(bCF32, kMaxMC * kRow * sizeof(float));
        pipe.InitBuffer(bAcc,  kNTB * kMaxMC * BN * sizeof(float));
        pipe.InitBuffer(bASc,  128u * sizeof(float));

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

        float a_sc[kMaxMC * 128u];
        for (uint32_t m0 = 0u; m0 < M; m0 += kMaxMC) {
            const uint32_t mc = (M - m0 < kMaxMC) ? (M - m0) : kMaxMC;
            {
                auto ubAF32 = ubScF0[0];
                auto ubAbs  = ubScF0[1024u];
                auto ubAF16 = ubScH0.template ReinterpretCast<half>();
                auto ubAI8  = ubScH1.template ReinterpretCast<int8_t>();
                auto ubANz  = ubAScB.template ReinterpretCast<int8_t>();
                for (uint32_t ks = 0u; ks < nSlabs; ++ks) {
                    AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                                       (kSlabBlks * BM * 32u) / 2u);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t m = 0u; m < mc; ++m) {
                        AscendC::DataCopy(ubAF32, gA[static_cast<uint64_t>(m0 + m) * K + ks * kSlab], kSlab);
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
                        AscendC::DataCopyParams cp(static_cast<uint16_t>(kSlabBlks), 1, 0, static_cast<uint16_t>(BM - 1u));
                        AscendC::DataCopy(ubANz[m * 32u], ubAI8, cp);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    AscendC::DataCopy(a1[ks * kSlabBlks * BM * 32u], ubANz, kSlabBlks * BM * 32u);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }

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
            uint32_t brcb_ks = 999u;
            for (uint32_t nb = 0u; nb < nTiles; nb += kNTB) {
                const uint32_t nt_cnt = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
                const uint32_t b_start = nb * nSlabs, b_end = (nb + nt_cnt) * nSlabs;
                AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * mc * BN);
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
                            if (prev_ks != brcb_ks) {
                                for (uint32_t m = 0u; m < mc; ++m)
                                    for (uint32_t b = 0u; b < kSlabBlks; ++b)
                                        AscendC::Duplicate(ubAScB[m * kSlabSc + b * BN], a_sc[m * 128u + prev_ks * kSlabBlks + b], BN);
                                brcb_ks = prev_ks;
                            }
                            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                            for (uint32_t m = 0u; m < mc; ++m)
                                for (uint32_t i = 0u; i < kBG; ++i)
                                    AscendC::Fixpipe(ci_prv[m * kRow + i * BN], lCp[i * kTileC + m * 16u], fp1);
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);
                            AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, mc * kRow);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                            AscendC::PipeBarrier<PIPE_V>();
                            for (uint32_t m = 0u; m < mc; ++m)
                                AscendC::Mul(ubCF32[m * kRow], ubCF32[m * kRow], scf_prv[prev_gb * kRow], kRow);
                            AscendC::PipeBarrier<PIPE_V>();
                            for (uint32_t m = 0u; m < mc; ++m)
                                AscendC::Mul(ubCF32[m * kRow], ubCF32[m * kRow], ubAScB[m * kSlabSc + prev_gb * kRow], kRow);
                            AscendC::PipeBarrier<PIPE_V>();
                            for (uint32_t m = 0u; m < mc; ++m)
                                AscendC::Add(ubCF32[m * kRow], ubCF32[m * kRow], ubCF32[m * kRow + 512u], 512u);
                            AscendC::PipeBarrier<PIPE_V>();
                            for (uint32_t m = 0u; m < mc; ++m)
                                AscendC::Add(ubCF32[m * kRow], ubCF32[m * kRow], ubCF32[m * kRow + 256u], 256u);
                            AscendC::PipeBarrier<PIPE_V>();
                            for (uint32_t m = 0u; m < mc; ++m)
                                AscendC::Add(ubCF32[m * kRow], ubCF32[m * kRow], ubCF32[m * kRow + 128u], 128u);
                            AscendC::PipeBarrier<PIPE_V>();
                            for (uint32_t m = 0u; m < mc; ++m)
                                AscendC::Add(ubAcc[(m * nt_cnt + prev_ni) * BN], ubAcc[(m * nt_cnt + prev_ni) * BN], ubCF32[m * kRow], 128u);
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
                    if (prev_ks != brcb_ks) {
                        for (uint32_t m = 0u; m < mc; ++m)
                            for (uint32_t b = 0u; b < kSlabBlks; ++b)
                                AscendC::Duplicate(ubAScB[m * kSlabSc + b * BN], a_sc[m * 128u + prev_ks * kSlabBlks + b], BN);
                        brcb_ks = prev_ks;
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                    for (uint32_t m = 0u; m < mc; ++m)
                        for (uint32_t i = 0u; i < kBG; ++i)
                            AscendC::Fixpipe(ci_prv[m * kRow + i * BN], lCp[i * kTileC + m * 16u], fp1);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);
                    AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, mc * kRow);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t m = 0u; m < mc; ++m)
                        AscendC::Mul(ubCF32[m * kRow], ubCF32[m * kRow], scf_prv[prev_gb * kRow], kRow);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t m = 0u; m < mc; ++m)
                        AscendC::Mul(ubCF32[m * kRow], ubCF32[m * kRow], ubAScB[m * kSlabSc + prev_gb * kRow], kRow);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t m = 0u; m < mc; ++m)
                        AscendC::Add(ubCF32[m * kRow], ubCF32[m * kRow], ubCF32[m * kRow + 512u], 512u);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t m = 0u; m < mc; ++m)
                        AscendC::Add(ubCF32[m * kRow], ubCF32[m * kRow], ubCF32[m * kRow + 256u], 256u);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t m = 0u; m < mc; ++m)
                        AscendC::Add(ubCF32[m * kRow], ubCF32[m * kRow], ubCF32[m * kRow + 128u], 128u);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t m = 0u; m < mc; ++m)
                        AscendC::Add(ubAcc[(m * nt_cnt + prev_ni) * BN], ubAcc[(m * nt_cnt + prev_ni) * BN], ubCF32[m * kRow], 128u);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                for (uint32_t m = 0u; m < mc; ++m)
                    AscendC::DataCopy(gC[static_cast<uint64_t>(m0 + m) * N + nb * BN], ubAcc[m * nt_cnt * BN], nt_cnt * BN);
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
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bScF, bCI32, bCF32, bAcc, bASc;

    // L1: 64KB(A1) + 256KB(B1[2]) = 320KB <= 1MB.
    // L0: 1KB(A2[2]) + 8KB(B2[2]) + 64KB(CO1[2]) <= limits.
    // UB: 16(scH[2]) + 16(scF) + 32(CI32) + 32(CF32) + 8(Acc) + 8(ASc) = 112KB <= 248KB.
    pipe.InitBuffer(bufA1, BM * 4096u * sizeof(int8_t));
    pipe.InitBuffer(bufB1, 2 * kSlabElem * sizeof(int8_t));
    pipe.InitBuffer(qA2,   2, BM * 32u * sizeof(int8_t));
    pipe.InitBuffer(qB2,   2, 32u * BN * sizeof(int8_t));
    pipe.InitBuffer(bufC,  2 * kBGroup * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bScH,  2 * kSlabSc * sizeof(half));
    pipe.InitBuffer(bScF,  kSlabSc * sizeof(float));
    pipe.InitBuffer(bCI32, kBGroup * kTileC * sizeof(int32_t));
    pipe.InitBuffer(bCF32, kBGroup * kTileC * sizeof(float));
    pipe.InitBuffer(bAcc,  kTileC * sizeof(float));
    pipe.InitBuffer(bASc,  BM * 128u * sizeof(float));

    auto a1      = bufA1.Get<int8_t>();
    auto b1_all  = bufB1.Get<int8_t>();
    auto b1_0    = b1_all[0];
    auto b1_1    = b1_all[kSlabElem];
    auto c_all   = bufC.Get<int32_t>();
    auto c_0     = c_all[0];
    auto c_1     = c_all[kBGroup * kTileC];
    auto ubScH0  = bScH.Get<half>()[0];
    auto ubScH1  = bScH.Get<half>()[kSlabSc];
    auto ubScF   = bScF.Get<float>();
    auto ubCI32  = bCI32.Get<int32_t>();
    auto ubCF32  = bCF32.Get<float>();
    auto ubAcc   = bAcc.Get<float>();
    auto ubASc   = bASc.Get<float>();

    // Prologue: quantize A_f32[M, K] per block-32 -> L1 NZ int8 [K/32, 16, 32] + ubASc[M, K/32].
    // Alias scratch into ubCI32/ubCF32 (64 KB total).
    {
        auto ubAF32 = ubCF32[0];                        // 16 KB (max K=4096)
        auto ubAbs  = ubCF32[4096u];                    // 16 KB
        auto ubANz  = ubCI32.template ReinterpretCast<int8_t>();  // 16 KB per slab (32*16*32)
        auto ubAF16 = ubScF.template ReinterpretCast<half>();     // 8 KB
        auto ubAI8  = ubScH0.template ReinterpretCast<int8_t>();  // 4 KB
        auto ubAmax = ubScH1.template ReinterpretCast<float>();   // 0.5 KB (128 floats)

        for (uint32_t ks = 0; ks < nSlabs; ++ks) {
            AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0), (kSlabBlks * BM * 32u) / 2u);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t k0 = ks * kSlab;
                AscendC::DataCopy(ubAF32, gA[static_cast<uint64_t>(m) * K + k0], kSlab);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Abs(ubAbs, ubAF32, kSlab);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kSlabBlks), 1, 1, 4,
                                        AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t b = 0; b < kSlabBlks; ++b) {
                    const float amax = ubAmax.GetValue(b);
                    const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    ubASc.SetValue(m * n_blocks_k + ks * kSlabBlks + b, sc);
                    AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kSlab);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kSlab);
                AscendC::PipeBarrier<PIPE_V>();
                // Scatter [kSlabBlks, 32] -> ubANz[b, m, 32] (1 block = 32B).
                AscendC::DataCopyParams cp(static_cast<uint16_t>(kSlabBlks), 1, 0, static_cast<uint16_t>(BM - 1u));
                AscendC::DataCopy(ubANz[m * 32u], ubAI8, cp);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopy(a1[ks * kSlabBlks * BM * 32u], ubANz, kSlabBlks * BM * 32u);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    AscendC::FixpipeParams<int32_t> fp;
    fp.cburstNum = nB;
    fp.burstLen  = BM * 2u;
    fp.srcStride = 0;
    fp.dstStride = BN;
    fp.nz2ndParams.nz2ndEn       = true;
    fp.nz2ndParams.originalNSize = BN;
    fp.nz2ndParams.ndNum         = 1;

    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    // Prefetch slab 0: 100% linear 1D 128KB qs GM->L1 + 8KB scales GM->UB!
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopy(b1_0,   gQs[0], kSlabElem);
    AscendC::DataCopy(ubScH0, gSc[0], kSlabSc);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    const uint32_t active_elems = M * BN;

    for (uint32_t step = 0; step < total_steps; ++step) {
        if (step + 1u < total_steps) {
            const uint32_t nstep = step + 1u;
            const uint32_t nsl   = nstep & 1u;
            const event_t  nev   = nsl ? EVENT_ID1 : EVENT_ID0;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
            AscendC::DataCopy(nsl ? b1_1 : b1_0,
                              gQs[static_cast<uint64_t>(nstep) * kSlabElem], kSlabElem);
            AscendC::DataCopy(nsl ? ubScH1 : ubScH0,
                              gSc[static_cast<uint64_t>(nstep) * kSlabSc],   kSlabSc);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
        }

        const uint32_t nt  = step / nSlabs;
        const uint32_t ks  = step % nSlabs;
        const uint32_t cur = step & 1u;
        const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
        auto b1_cur = cur ? b1_1 : b1_0;
        auto sc_cur = cur ? ubScH1 : ubScH0;
        const uint32_t a_blk_base = ks * kSlabBlks;

        // Cast whole slab's 4096 FP16 scales -> FP32 once!
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
        AscendC::Cast(ubScF, sc_cur, AscendC::RoundMode::CAST_NONE, kSlabSc);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);

        if (ks == 0u) {
            AscendC::Duplicate(ubAcc, 0.0f, active_elems);
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);

        for (uint32_t gb = 0; gb < kGroupsSlb; ++gb) {
            const uint32_t gbuf = gb & 1u;
            const event_t  gev  = gbuf ? EVENT_ID1 : EVENT_ID0;
            auto lC = gbuf ? c_1 : c_0;

            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(gev);
            for (uint32_t i = 0; i < kBGroup; ++i) {
                const uint32_t b = gb * kBGroup + i;
                auto a2 = qA2.template AllocTensor<int8_t>();
                auto b2 = qB2.template AllocTensor<int8_t>();
                AscendC::LoadData(a2, a1[(a_blk_base + b) * BM * 32u],
                                  AscendC::LoadData2DParams(0, 1, 1, 0, 0, false, 0));
                AscendC::LoadData(b2, b1_cur[b * BN * 32u],
                                  AscendC::LoadData2DParams(0, nB, 1, 0, 0, false, 0));
                qA2.EnQue(a2);
                qB2.EnQue(b2);
                a2 = qA2.template DeQue<int8_t>();
                b2 = qB2.template DeQue<int8_t>();
                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                AscendC::Mmad(lC[i * kTileC], a2, b2, mp);
                qA2.FreeTensor(a2);
                qB2.FreeTensor(b2);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(gev);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(gev);

            // Ensure V finished reading ubCI32 before Fixpipe overwrites it (ZERO PIPE_ALL!).
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0; i < kBGroup; ++i) {
                AscendC::Fixpipe(ubCI32[i * kTileC], lC[i * kTileC], fp);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(gev);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(gev);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(gev);

            for (uint32_t i = 0; i < kBGroup; ++i) {
                const uint32_t b = gb * kBGroup + i;
                AscendC::Cast(ubCF32[i * kTileC], ubCI32[i * kTileC], AscendC::RoundMode::CAST_NONE, active_elems);
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < kBGroup; ++i) {
                const uint32_t b = gb * kBGroup + i;
                auto cf = ubCF32[i * kTileC];
                auto bs = ubScF[b * BN];
                for (uint32_t m = 0; m < M; ++m) {
                    const float sa = ubASc.GetValue(m * n_blocks_k + a_blk_base + b);
                    AscendC::Muls(cf[m * BN], cf[m * BN], sa, BN);
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t m = 0; m < M; ++m) {
                    AscendC::Mul(cf[m * BN], cf[m * BN], bs, BN);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < kBGroup; ++i) {
                AscendC::Add(ubAcc, ubAcc, ubCF32[i * kTileC], active_elems);
                if (i + 1u < kBGroup) AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);

        if (ks + 1u == nSlabs) {
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            const uint32_t n0 = nt * BN;
            for (uint32_t m = 0; m < M; ++m) {
                AscendC::DataCopy(gC[static_cast<uint64_t>(m) * N + n0], ubAcc[m * BN], BN);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

// Chunked prescaled-FP16 planar Q8_0 GEMV for large K > 4096 (requires K % 512 == 0).
template <uint32_t RN, uint32_t CHUNK>
__aicore__ inline void gemv_q8_tiled_chunked(
    const AscendC::GlobalTensor<float>&  gA,
    const AscendC::GlobalTensor<int8_t>& gQs,
    const AscendC::GlobalTensor<half>&   gSc,
    const AscendC::GlobalTensor<float>&  gC,
    uint32_t M, uint32_t N, uint32_t K, uint32_t ldc) {
    constexpr uint32_t kTileElems  = RN * CHUNK;
    constexpr uint32_t kMaxScElems = RN * (CHUNK / 32u);
    constexpr uint32_t kOutElems   = 64u;
    constexpr uint32_t kMaxReuseM  = 16u;
    const uint32_t n_blocks_k = K / kQ8Block;
    const uint32_t nTiles     = (N + RN - 1u) / RN;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bTmp, bAF16, bWork, bRedF;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bScH, bBF16, bRed16, bRed8, bRed32, bScF, bAcc, bOut;
    pipe.InitBuffer(bAF32,  CHUNK * sizeof(float));
    pipe.InitBuffer(bTmp,   CHUNK * sizeof(float));
    pipe.InitBuffer(bAF16,  CHUNK * sizeof(half));
    pipe.InitBuffer(bWork,  1024 * sizeof(float));
    pipe.InitBuffer(bRedF,  64 * sizeof(float));
    pipe.InitBuffer(bQs,    2 * kTileElems * sizeof(int8_t));
    pipe.InitBuffer(bScH,   2 * kMaxScElems * sizeof(half));
    pipe.InitBuffer(bBF16,  kTileElems * sizeof(half));
    pipe.InitBuffer(bRed16, (kTileElems / 16u) * sizeof(half));
    pipe.InitBuffer(bRed8,  kMaxScElems * sizeof(half));
    pipe.InitBuffer(bRed32, kMaxScElems * sizeof(float));
    pipe.InitBuffer(bScF,   kMaxScElems * sizeof(float));
    pipe.InitBuffer(bAcc,   kMaxReuseM * kOutElems * sizeof(float));
    pipe.InitBuffer(bOut,   kOutElems * sizeof(float));

    auto ubAF32   = bAF32.Get<float>();
    auto ubTmp    = bTmp.Get<float>();
    auto ubA16    = bAF16.Get<half>();
    auto ubWork   = bWork.Get<float>();
    auto ubRedF   = bRedF.Get<float>();
    auto ubQs_0   = bQs.Get<int8_t>()[0];
    auto ubQs_1   = bQs.Get<int8_t>()[kTileElems];
    auto ubScH_0  = bScH.Get<half>()[0];
    auto ubScH_1  = bScH.Get<half>()[kMaxScElems];
    auto ubBF16   = bBF16.Get<half>();
    auto ubRed16  = bRed16.Get<half>();
    auto ubRed8   = bRed8.Get<half>();
    auto ubRed32  = bRed32.Get<float>();
    auto ubScF    = bScF.Get<float>();
    auto ubAcc    = bAcc.Get<float>();
    auto ubOut    = bOut.Get<float>();

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

    // Weight-reuse path for small M <= 16: read each weight chunk (gQs, gSc) ONCE across all M rows!
    for (uint32_t m0 = 0; m0 < M; m0 += kMaxReuseM) {
        const uint32_t mc = (M - m0 < kMaxReuseM) ? (M - m0) : kMaxReuseM;
        for (uint32_t nt = 0; nt < nTiles; ++nt) {
            const uint32_t n0   = nt * RN;
            const uint32_t rows = (N - n0 < RN) ? (N - n0) : RN;
            AscendC::Duplicate(ubAcc, 0.0f, mc * kOutElems);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t k0 = 0; k0 < K; k0 += CHUNK) {
                const uint32_t cur_k      = (K - k0 < CHUNK) ? (K - k0) : CHUNK;
                const uint32_t cur_blk    = cur_k / kQ8Block;
                const uint32_t tile_elems = rows * cur_k;
                const uint32_t total_sc   = rows * cur_blk;
                const uint32_t sc_pad     = asckit::hw::align_up_u32(total_sc, 64u);
                const uint32_t sl         = (k0 / CHUNK) & 1u;
                const event_t  ev         = sl ? EVENT_ID1 : EVENT_ID0;
                auto ubQs  = sl ? ubQs_1  : ubQs_0;
                auto ubScH = sl ? ubScH_1 : ubScH_0;

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev);
                AscendC::DataCopyParams cpQs{
                    static_cast<uint16_t>(rows),
                    static_cast<uint16_t>(cur_k / 32u),
                    static_cast<uint16_t>((K - cur_k) / 32u),
                    0
                };
                AscendC::DataCopyParams cpSc{
                    static_cast<uint16_t>(rows),
                    static_cast<uint16_t>((cur_blk * 2u) / 32u),
                    static_cast<uint16_t>(((n_blocks_k - cur_blk) * 2u) / 32u),
                    0
                };
                AscendC::DataCopy(ubQs,  gQs[static_cast<uint64_t>(n0) * K + k0], cpQs);
                AscendC::DataCopy(ubScH, gSc[static_cast<uint64_t>(n0) * n_blocks_k + (k0 / kQ8Block)], cpSc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);

                AscendC::Cast(ubScF, ubScH, AscendC::RoundMode::CAST_NONE, sc_pad);
                AscendC::PipeBarrier<PIPE_V>();

                for (uint32_t mi = 0; mi < mc; ++mi) {
                    const uint32_t m = m0 + mi;
                    if (mi > 0u) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    }
                    AscendC::DataCopy(ubAF32, gA[static_cast<uint64_t>(m) * K + k0], cur_k);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

                    // Prescale chunk A -> FP16 in [-1, 1] (zero overflow risk).
                    AscendC::Abs(ubTmp, ubAF32, cur_k);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::ReduceMax(ubRedF, ubTmp, ubWork, cur_k);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    const float a_max   = ubRedF.GetValue(0);
                    const float a_scale = (a_max > 0.0f) ? a_max : 1.0f;
                    const float a_inv   = 1.0f / a_scale;
                    AscendC::Muls(ubTmp, ubAF32, a_inv, cur_k);
                    if (mi + 1u < mc) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubA16, ubTmp, AscendC::RoundMode::CAST_RINT, cur_k);

                    AscendC::Cast(ubBF16, ubQs, AscendC::RoundMode::CAST_NONE, tile_elems);
                    AscendC::PipeBarrier<PIPE_V>();

                    for (uint32_t r = 0; r < rows; ++r) {
                        AscendC::Mul(ubBF16[r * cur_k], ubBF16[r * cur_k], ubA16, cur_k);
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    const uint32_t r128 = tile_elems / 128u;
                    for (uint32_t c0 = 0; c0 < r128; c0 += 240u) {
                        const uint32_t cnt = (r128 - c0 < 240u) ? (r128 - c0) : 240u;
                        AscendC::BlockReduceSum(ubRed16[c0 * 8u], ubBF16[c0 * 128u],
                                                static_cast<int32_t>(cnt), 128, 1, 1, 8);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    const uint32_t e16 = tile_elems / 16u;
                    AscendC::PairReduceSum(ubRed8, ubRed16,
                                           static_cast<int32_t>((e16 + 127u) / 128u), 128, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubRed32, ubRed8, AscendC::RoundMode::CAST_NONE, sc_pad);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubRed32, ubRed32, ubScF, sc_pad);
                    AscendC::PipeBarrier<PIPE_V>();

                    if (cur_blk <= 64u) {
                        AscendC::WholeReduceSum(ubOut, ubRed32, static_cast<int32_t>(cur_blk),
                                                static_cast<int32_t>(rows), 1, 1,
                                                static_cast<int32_t>(cur_blk / 8u));
                    } else {
                        const uint32_t tail_blk = cur_blk - 64u;
                        for (uint32_t r = 0; r < rows; ++r) {
                            const uint32_t base = r * cur_blk;
                            AscendC::Add(ubRed32[base], ubRed32[base], ubRed32[base + 64u], tail_blk);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::WholeReduceSum(ubOut, ubRed32, 64, static_cast<int32_t>(rows),
                                                1, 1, static_cast<int32_t>(cur_blk / 8u));
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(ubOut, ubOut, a_scale, kOutElems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubAcc[mi * kOutElems], ubAcc[mi * kOutElems], ubOut, kOutElems);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyExtParams outP{1, rows * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            for (uint32_t mi = 0; mi < mc; ++mi) {
                AscendC::DataCopyPad(gC[static_cast<uint64_t>(m0 + mi) * ldc + n0], ubAcc[mi * kOutElems], outP);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_q8_0_planar(asckit_quant_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    const uint32_t ldc = (p.reserved != 0u) ? p.reserved : N;
    if (M == 0 || N == 0 || K == 0) {
        return;
    }
    const uint32_t n_blocks_k = K / kQ8Block;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * n_blocks_k);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * ldc);

    if ((K % 256u == 0) && K <= 4096u) {
        if (K <= 256u) {
            gemv_q8_tiled_fast<128, 256>(gA, gQs, gSc, gC, M, N, K);
            return;
        } else if (K <= 512u) {
            gemv_q8_tiled_fast<64, 512>(gA, gQs, gSc, gC, M, N, K);
            return;
        } else if (K <= 1024u) {
            gemv_q8_tiled_fast<32, 1024>(gA, gQs, gSc, gC, M, N, K);
            return;
        } else if (K <= 2048u) {
            gemv_q8_tiled_fast<16, 2048>(gA, gQs, gSc, gC, M, N, K);
            return;
        } else {
            gemv_q8_tiled_fast<8, 4096>(gA, gQs, gSc, gC, M, N, K);
            return;
        }
    }
    if (M == 1u && N > 0u && N <= 4u && K == 8192u) {
        constexpr uint32_t kMaxR = 4u;
        constexpr uint32_t kK    = 8192u;
        constexpr uint32_t kBlks = kK / 32u;  // 256
        const uint32_t tile_elems = N * kK;
        const uint32_t total_sc   = N * kBlks;
        const uint32_t sc_pad     = asckit::hw::align_up_u32(total_sc, 64u);

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bTmp, bA16, bQs, bBF16, bScH, bScF;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bRed16, bRed8, bRed32, bWork, bRedF, bOut;
        // Total UB: 32+32+16+32+64+2+4+4+2+4+4+0.25+0.25 = 196.5 KB <= 248 KB
        pipe.InitBuffer(bAF32,  kK * sizeof(float));
        pipe.InitBuffer(bTmp,   kK * sizeof(float));
        pipe.InitBuffer(bA16,   kK * sizeof(half));
        pipe.InitBuffer(bQs,    kMaxR * kK * sizeof(int8_t));
        pipe.InitBuffer(bBF16,  kMaxR * kK * sizeof(half));
        pipe.InitBuffer(bScH,   kMaxR * kBlks * sizeof(half));
        pipe.InitBuffer(bScF,   kMaxR * kBlks * sizeof(float));
        pipe.InitBuffer(bRed16, (kMaxR * kK / 16u) * sizeof(half));
        pipe.InitBuffer(bRed8,  kMaxR * kBlks * sizeof(half));
        pipe.InitBuffer(bRed32, kMaxR * kBlks * sizeof(float));
        pipe.InitBuffer(bWork,  1024u * sizeof(float));
        pipe.InitBuffer(bRedF,  64u * sizeof(float));
        pipe.InitBuffer(bOut,   64u * sizeof(float));

        auto ubAF32  = bAF32.Get<float>();
        auto ubTmp   = bTmp.Get<float>();
        auto ubA16   = bA16.Get<half>();
        auto ubQs    = bQs.Get<int8_t>();
        auto ubBF16  = bBF16.Get<half>();
        auto ubScH   = bScH.Get<half>();
        auto ubScF   = bScF.Get<float>();
        auto ubRed16 = bRed16.Get<half>();
        auto ubRed8  = bRed8.Get<half>();
        auto ubRed32 = bRed32.Get<float>();
        auto ubWork  = bWork.Get<float>();
        auto ubRedF  = bRedF.Get<float>();
        auto ubOut   = bOut.Get<float>();

        // Issue ALL 3 GM->UB DMAs back-to-back in ONE shot!
        AscendC::DataCopy(ubAF32, gA[0],  kK);
        AscendC::DataCopy(ubQs,   gQs[0], tile_elems);
        AscendC::DataCopy(ubScH,  gSc[0], total_sc);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Abs(ubTmp, ubAF32, kK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax(ubRedF, ubTmp, ubWork, kK);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        const float a_max   = ubRedF.GetValue(0);
        const float a_scale = (a_max > 0.0f) ? a_max : 1.0f;
        const float a_inv   = 1.0f / a_scale;

        AscendC::Muls(ubTmp, ubAF32, a_inv, kK);
        AscendC::Cast(ubScF, ubScH, AscendC::RoundMode::CAST_NONE, sc_pad);
        AscendC::Cast(ubBF16, ubQs, AscendC::RoundMode::CAST_NONE, tile_elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubA16, ubTmp, AscendC::RoundMode::CAST_RINT, kK);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r = 0u; r < N; ++r) {
            AscendC::Mul(ubBF16[r * kK], ubBF16[r * kK], ubA16, kK);
        }
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t r128 = tile_elems / 128u;
        for (uint32_t c0 = 0u; c0 < r128; c0 += 240u) {
            const uint32_t cnt = (r128 - c0 < 240u) ? (r128 - c0) : 240u;
            AscendC::BlockReduceSum(ubRed16[c0 * 8u], ubBF16[c0 * 128u],
                                    static_cast<int32_t>(cnt), 128, 1, 1, 8);
        }
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t e16 = tile_elems / 16u;
        AscendC::PairReduceSum(ubRed8, ubRed16,
                               static_cast<int32_t>((e16 + 127u) / 128u), 128, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubRed32, ubRed8, AscendC::RoundMode::CAST_NONE, sc_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ubRed32, ubRed32, ubScF, sc_pad);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r = 0u; r < N; ++r) {
            const uint32_t b = r * kBlks;
            AscendC::Add(ubRed32[b], ubRed32[b], ubRed32[b + 128u], 128u);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r = 0u; r < N; ++r) {
            const uint32_t b = r * kBlks;
            AscendC::Add(ubRed32[b], ubRed32[b], ubRed32[b + 64u], 64u);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(ubOut, ubRed32, 64, static_cast<int32_t>(N),
                                1, 1, static_cast<int32_t>(kBlks / 8u));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubOut, ubOut, a_scale, 64u);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(gC[0], ubOut,
                             AscendC::DataCopyExtParams{1u, N * static_cast<uint32_t>(sizeof(float)), 0u, 0u, 0u});
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
    if ((K % 512u == 0) && K > 4096u) {
        gemv_q8_tiled_chunked<8, 4096>(gA, gQs, gSc, gC, M, N, K, ldc);
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bA, bI8, bF16, bF32, bScH, bScF, bProd, bRed, bWork, bOut;

    pipe.InitBuffer(bA,    kQ8GemvChunk * sizeof(float));
    pipe.InitBuffer(bI8,   kQ8GemvChunk * sizeof(int8_t));
    pipe.InitBuffer(bF16,  kQ8GemvChunk * sizeof(half));
    pipe.InitBuffer(bF32,  kQ8GemvChunk * sizeof(float));
    pipe.InitBuffer(bScH,  256 * sizeof(half));
    pipe.InitBuffer(bScF,  256 * sizeof(float));
    pipe.InitBuffer(bProd, kQ8GemvChunk * sizeof(float));
    pipe.InitBuffer(bRed,  64 * sizeof(float));
    pipe.InitBuffer(bWork, 1024 * sizeof(float));
    pipe.InitBuffer(bOut,  64 * sizeof(float));

    auto ubA    = bA.Get<float>();
    auto ubI8   = bI8.Get<int8_t>();
    auto ubF16  = bF16.Get<half>();
    auto ubF32  = bF32.Get<float>();
    auto ubScH  = bScH.Get<half>();
    auto ubScF  = bScF.Get<float>();
    auto ubProd = bProd.Get<float>();
    auto ubRed  = bRed.Get<float>();
    auto ubWork = bWork.Get<float>();
    auto ubOut  = bOut.Get<float>();

    if (K <= kQ8GemvChunk) {
        const uint32_t k_pad = asckit::hw::align_up_u32(K, 64u);
        for (uint32_t m = 0; m < M; ++m) {
            AscendC::Duplicate(ubA, 0.0f, k_pad);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyExtParams inA{1, K * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> padA{true, 0, 0, 0.0f};
            AscendC::DataCopyPad(ubA, gA[static_cast<uint64_t>(m) * K], inA, padA);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t n = 0; n < N; ++n) {
                dequant_q8_row_to_f32(ubF32, ubF16, ubI8, ubScH, ubScF, gQs, gSc,
                                      static_cast<uint64_t>(n) * K,
                                      static_cast<uint64_t>(n) * n_blocks_k, K);
                AscendC::Mul(ubProd, ubF32, ubA, k_pad);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::ReduceSum(ubRed, ubProd, ubWork, K);
                AscendC::PipeBarrier<PIPE_ALL>();
                ubOut.SetValue(0, ubRed.GetValue(0));
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyExtParams outP{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(gC[static_cast<uint64_t>(m) * N + n], ubOut, outP);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    } else {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (uint32_t k0 = 0; k0 < K; k0 += kQ8GemvChunk) {
                    const uint32_t rem   = (K - k0 < kQ8GemvChunk) ? (K - k0) : kQ8GemvChunk;
                    const uint32_t k_pad = asckit::hw::align_up_u32(rem, 64u);
                    AscendC::Duplicate(ubA, 0.0f, k_pad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyExtParams inA{1, rem * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<float> padA{true, 0, 0, 0.0f};
                    AscendC::DataCopyPad(ubA, gA[static_cast<uint64_t>(m) * K + k0], inA, padA);
                    dequant_q8_row_to_f32(ubF32, ubF16, ubI8, ubScH, ubScF, gQs, gSc,
                                          static_cast<uint64_t>(n) * K + k0,
                                          static_cast<uint64_t>(n) * n_blocks_k + (k0 / kQ8Block), rem);
                    AscendC::Mul(ubProd, ubF32, ubA, k_pad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::ReduceSum(ubRed, ubProd, ubWork, rem);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    acc += ubRed.GetValue(0);
                }
                ubOut.SetValue(0, acc);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyExtParams outP{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(gC[static_cast<uint64_t>(m) * N + n], ubOut, outP);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}
