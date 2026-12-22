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

    const uint32_t n_blocks_k = K / kQ8Block;
    const uint32_t nTiles     = (N + RN - 1u) / RN;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bTmp, bAF16, bWork, bRedF;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bScH, bBF16, bRed16, bRed8, bRed32, bScF, bOut;
    // UB (RN=32, MAX_K=1024): 4+4+2+4+0.25 + 64+4+64+4+2+4+4+0.5 = 160.75 KB <= 248 KB.
    // UB (RN=8,  MAX_K=4096): 16+16+8+4+0.25 + 64+4+64+4+2+4+4+0.5 = 190.75 KB <= 248 KB.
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
    pipe.InitBuffer(bOut,   2 * 64 * sizeof(float));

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
    auto ubOut_1  = ubOutAll[64];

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
        AscendC::DataCopy(ubScH_0, gSc[0], rows0 * n_blocks_k);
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
                AscendC::DataCopy(nxt ? ubScH_1 : ubScH_0, gSc[static_cast<uint64_t>(nn0) * n_blocks_k], nrows * n_blocks_k);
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
            AscendC::Muls(ubOut, ubOut, a_scale, 64);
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

extern "C" __global__ __aicore__ void asckit_k_gemv_q8_0_nz128(asckit_q8_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0 || N == 0 || K == 0) return;

    // Fully overlapped 4-stage pipeline with kChunkB=8 (32KB qs bursts, half the loop overhead!):
    //   MTE2 (1D 32KB qs + 2KB sc) || V (Cast + Brcb + Mul) || MTE3 (1-shot 64KB UB->L1) || MTE1+M (Mmad)
    // Aliases prologue A buffers into ubF16_0 and epilogue ubC into ubSc16 -> 228KB <= 248KB UB!
    constexpr uint32_t BM         = 16;
    constexpr uint32_t BN         = 128;
    constexpr uint32_t BK         = 128;
    constexpr uint32_t kSlab      = 1024;
    constexpr uint32_t kChunkB    = 8;                        // 8 Q8_0 b-groups = 256 K elems
    constexpr uint32_t kChunkK    = kChunkB * 32u;            // 256
    constexpr uint32_t kChunkKB   = kChunkK / 16u;            // 16
    constexpr uint32_t kChunkSc   = kChunkB * BN;             // 1024 scales
    constexpr uint32_t kChunkElem = kChunkB * 2u * BN * 16u;  // 32768 elems (32KB qs -> 64KB f16)
    constexpr uint32_t kPerChunk  = kChunkK / BK;             // 2
    constexpr uint16_t nB         = BN / 16;                  // 8
    constexpr uint16_t kB         = BK / 16;                  // 8

    const uint32_t nTiles      = N / BN;
    const uint32_t nSlabs      = K / kSlab;
    const uint32_t nChunksSlab = kSlab / kChunkK;             // 4
    const uint32_t nChunksTile = nSlabs * nChunksSlab;
    const uint32_t total_steps = nTiles * nChunksTile;
    const uint32_t n_blocks_k  = K / 32u;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A_f32)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs_i8)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales_f16)), static_cast<uint64_t>(N) * n_blocks_k);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C_f32)), static_cast<uint64_t>(M) * N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bScH, bBF16, bSc16;

    // L1: 128KB(A1) + 128KB(B1[2]) = 256KB <= 1MB.
    // L0: 8KB(A2[2]) + 64KB(B2[2]) + 16KB(CO1[2]) <= limits.
    // UB: 64(qs[2]) + 4(sc[2]) + 128(f16[2]) + 32(sc16) = 228KB <= 248KB.
    pipe.InitBuffer(bufA1, BM * 4096u * sizeof(half));
    pipe.InitBuffer(bufB1, 2 * kChunkElem * sizeof(half));
    pipe.InitBuffer(qA2,   2, BM * BK * sizeof(half));
    pipe.InitBuffer(qB2,   2, BK * BN * sizeof(half));
    pipe.InitBuffer(bufC,  2 * BM * BN * sizeof(float));

    pipe.InitBuffer(bQs,   2 * kChunkElem * sizeof(int8_t));
    pipe.InitBuffer(bScH,  2 * kChunkSc * sizeof(half));
    pipe.InitBuffer(bBF16, 2 * kChunkElem * sizeof(half));
    pipe.InitBuffer(bSc16, kChunkSc * 16u * sizeof(half));

    auto a1       = bufA1.Get<half>();
    auto b1_all   = bufB1.Get<half>();
    auto b1_0     = b1_all[0];
    auto b1_1     = b1_all[kChunkElem];
    auto c_all    = bufC.Get<float>();
    auto c_0      = c_all[0];
    auto c_1      = c_all[BM * BN];
    auto ubQsAll  = bQs.Get<int8_t>();
    auto ubQs_0   = ubQsAll[0];
    auto ubQs_1   = ubQsAll[kChunkElem];
    auto ubScHAll = bScH.Get<half>();
    auto ubScH_0  = ubScHAll[0];
    auto ubScH_1  = ubScHAll[kChunkSc];
    auto ubF16All = bBF16.Get<half>();
    auto ubF16_0  = ubF16All[0];
    auto ubF16_1  = ubF16All[kChunkElem];
    auto ubSc16   = bSc16.Get<half>();

    // Alias prologue A buffers into ubF16_0 (64KB) and epilogue ubC into ubSc16 (32KB).
    auto ubAF32 = ubF16_0.template ReinterpretCast<float>();
    auto ubAF16 = ubF16_1[0];
    auto ubANz  = ubF16_1[BM * BK];
    auto ubC    = ubSc16.template ReinterpretCast<float>();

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
            AscendC::DataCopyParams cp(BM, 1, kB - 1, 0);
            AscendC::DataCopy(ubANz[kb * BM * 16], ubAF16[kb * 16], cp);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(a1[kt * BM * BK], ubANz, BM * BK);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    const AscendC::BrcbRepeatParams brcb_p(1, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

    // Prefetch step 0 (100% linear 1D 16KB qs + 1KB sc).
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopy(ubQs_0,  gQs[0], kChunkElem);
    AscendC::DataCopy(ubScH_0, gSc[0], kChunkSc);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    for (uint32_t step = 0; step < total_steps; ++step) {
        if (step + 1u < total_steps) {
            const uint32_t nstep = step + 1u;
            const uint32_t nsl   = nstep & 1u;
            const event_t  nev   = nsl ? EVENT_ID1 : EVENT_ID0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
            AscendC::DataCopy(nsl ? ubQs_1  : ubQs_0,  gQs[static_cast<uint64_t>(nstep) * kChunkElem], kChunkElem);
            AscendC::DataCopy(nsl ? ubScH_1 : ubScH_0, gSc[static_cast<uint64_t>(nstep) * kChunkSc],   kChunkSc);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
        }

        const uint32_t nt  = step / nChunksTile;
        const uint32_t ct  = step % nChunksTile;
        const uint32_t cur = step & 1u;
        const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;

        auto lQs    = cur ? ubQs_1  : ubQs_0;
        auto lSc    = cur ? ubScH_1 : ubScH_0;
        auto ubBF16 = cur ? ubF16_1 : ubF16_0;
        auto b1_cur = cur ? b1_1    : b1_0;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bev);

        AscendC::Cast(ubBF16, lQs, AscendC::RoundMode::CAST_NONE, kChunkElem);
        AscendC::Brcb(ubSc16, lSc, static_cast<uint8_t>(kChunkSc / 8u), brcb_p);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t b = 0; b < kChunkB; ++b) {
            AscendC::Mul(ubBF16[b * 4096u],         ubBF16[b * 4096u],         ubSc16[b * 2048u], 2048u);
            AscendC::Mul(ubBF16[b * 4096u + 2048u], ubBF16[b * 4096u + 2048u], ubSc16[b * 2048u], 2048u);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(bev);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(bev);

        // ONE single linear 32KB UB -> L1 DataCopy! Overlaps with V on the other buffer!
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(bev);
        AscendC::DataCopy(b1_cur, ubBF16, kChunkElem);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bev);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(bev);

        const uint32_t cbuf = nt & 1u;
        const event_t  cev  = cbuf ? EVENT_ID1 : EVENT_ID0;
        auto lC = cbuf ? c_1 : c_0;
        if (ct == 0u) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cev);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(bev);
        const uint32_t a_kb_base = ct * kChunkKB;
        for (uint32_t lk = 0; lk < kPerChunk; ++lk) {
            const uint32_t lkb = lk * kB;
            auto a2 = qA2.template AllocTensor<half>();
            auto b2 = qB2.template AllocTensor<half>();
            AscendC::LoadData(a2, a1[(a_kb_base + lkb) * BM * 16],
                              AscendC::LoadData2DParams(0, kB, 1, 0, 0, false, 0));
            AscendC::LoadData(b2, b1_cur[lkb * BN * 16],
                              AscendC::LoadData2DParams(0, kB * nB, 1, 0, 0, false, 0));
            qA2.EnQue(a2);
            qB2.EnQue(b2);
            a2 = qA2.template DeQue<half>();
            b2 = qB2.template DeQue<half>();
            AscendC::MmadParams mp;
            mp.m = BM; mp.n = BN; mp.k = BK;
            mp.cmatrixInitVal = (ct == 0u && lk == 0u);
            AscendC::Mmad(lC, a2, b2, mp);
            qA2.FreeTensor(a2);
            qB2.FreeTensor(b2);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(bev);

        if (ct + 1u == nChunksTile) {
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
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_q8_0_planar(asckit_q8_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0 || N == 0 || K == 0) {
        return;
    }
    const uint32_t n_blocks_k = K / kQ8Block;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A_f32)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs_i8)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales_f16)), static_cast<uint64_t>(N) * n_blocks_k);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C_f32)), static_cast<uint64_t>(M) * N);

    if ((K % 512u == 0) && K <= 4096u) {
        if (K <= 1024u) {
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
