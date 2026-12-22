#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"

namespace {

// Bandwidth-bound decode GEMV fast path for M in [1..4]:
//   C[M, N] = A_f32[M, K] * B_nk_f16[N, K]^T
// For aligned K <= 4096 (K % 64 == 0):
//   - Keeps A_f32 resident in UB across all N rows.
//   - Tiles RN weight rows per burst (16 for K<=1024, 8 for K<=2048, 4 for K<=4096).
//   - Double-buffers MTE2 (B_f16 GM->UB) || Vector (Cast+Mul+TreeReduce) || MTE3 (out UB->GM).
//   - Zero scalar GetValue/SetValue and zero PIPE_ALL in the hot N loop.
static constexpr uint32_t kGemvChunk = 4096;

template <uint32_t DMA_RN, uint32_t PROC_RN, uint32_t MAX_K>
__aicore__ inline void gemv_f16_tiled_fast(
    const AscendC::GlobalTensor<float>& gA,
    const AscendC::GlobalTensor<half>&  gB,
    const AscendC::GlobalTensor<float>& gC,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t kDmaElems  = DMA_RN * MAX_K;
    constexpr uint32_t kProcElems = PROC_RN * MAX_K;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bB16, bBF32, bRedA, bRedB, bOut;
    // UB: MAX_K*4 + 2*kDmaElems*2 + kProcElems*4 + 8KB + 4KB + 512B <= 209 KB (of 248 KB).
    pipe.InitBuffer(bAF32, MAX_K * sizeof(float));
    pipe.InitBuffer(bB16,  2 * kDmaElems * sizeof(half));
    pipe.InitBuffer(bBF32, kProcElems * sizeof(float));
    pipe.InitBuffer(bRedA, 2048 * sizeof(float));
    pipe.InitBuffer(bRedB, 1024 * sizeof(float));
    pipe.InitBuffer(bOut,  2 * 64 * sizeof(float));

    auto ubA      = bAF32.Get<float>();
    auto ubB16All = bB16.Get<half>();
    auto ubB16_0  = ubB16All[0];
    auto ubB16_1  = ubB16All[kDmaElems];
    auto ubBF32   = bBF32.Get<float>();
    auto ubRedA   = bRedA.Get<float>();
    auto ubRedB   = bRedB.Get<float>();
    auto ubOutAll = bOut.Get<float>();
    auto ubOut_0  = ubOutAll[0];
    auto ubOut_1  = ubOutAll[64];

    const uint32_t nTiles = (N + DMA_RN - 1u) / DMA_RN;

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

    uint32_t step = 0;

    for (uint32_t m = 0; m < M; ++m) {
        // Load A[m, :] once per m (K <= MAX_K, 32B aligned).
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::DataCopy(ubA, gA[static_cast<uint64_t>(m) * K], K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        // Prologue: prefetch first B tile into slot 0.
        const uint32_t rows0 = (N < DMA_RN) ? N : DMA_RN;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(ubB16_0, gB[0], rows0 * K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t nt = 0; nt < nTiles; ++nt) {
            const uint32_t n0   = nt * DMA_RN;
            const uint32_t rows = (N - n0 < DMA_RN) ? (N - n0) : DMA_RN;
            const uint32_t cur  = nt & 1u;
            const event_t  cev  = cur ? EVENT_ID1 : EVENT_ID0;

            // Prefetch next B tile while Vector processes current tile.
            if (nt + 1u < nTiles) {
                const uint32_t nn0   = (nt + 1u) * DMA_RN;
                const uint32_t nrows = (N - nn0 < DMA_RN) ? (N - nn0) : DMA_RN;
                const uint32_t nxt   = (nt + 1u) & 1u;
                const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                AscendC::DataCopy(nxt ? ubB16_1 : ubB16_0,
                                  gB[static_cast<uint64_t>(nn0) * K], nrows * K);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cev);
            auto ubB16 = cur ? ubB16_1 : ubB16_0;

            const uint32_t obuf = step & 1u;
            const event_t  oev  = obuf ? EVENT_ID1 : EVENT_ID0;
            auto ubOut = obuf ? ubOut_1 : ubOut_0;
            const uint32_t chunks_per_row = K / 64u;

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(oev);

            for (uint32_t sub = 0; sub < rows; sub += PROC_RN) {
                const uint32_t srows      = (rows - sub < PROC_RN) ? (rows - sub) : PROC_RN;
                const uint32_t tile_elems = srows * K;

                AscendC::Cast(ubBF32, ubB16[sub * K], AscendC::RoundMode::CAST_NONE, tile_elems);
                AscendC::PipeBarrier<PIPE_V>();

                for (uint32_t r = 0; r < srows; ++r) {
                    AscendC::Mul(ubBF32[r * K], ubBF32[r * K], ubA, K);
                }
                AscendC::PipeBarrier<PIPE_V>();

                const uint32_t r64 = tile_elems / 64u;
                for (uint32_t c0 = 0; c0 < r64; c0 += 240u) {
                    const uint32_t cnt = (r64 - c0 < 240u) ? (r64 - c0) : 240u;
                    AscendC::BlockReduceSum(ubRedA[c0 * 8u], ubBF32[c0 * 64u],
                                            static_cast<int32_t>(cnt), 64, 1, 1, 8);
                }
                AscendC::PipeBarrier<PIPE_V>();

                const uint32_t e8 = tile_elems / 8u;
                AscendC::PairReduceSum(ubRedB, ubRedA, static_cast<int32_t>((e8 + 63u) / 64u), 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                const uint32_t e4 = e8 / 2u;
                AscendC::PairReduceSum(ubRedA, ubRedB, static_cast<int32_t>((e4 + 63u) / 64u), 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                const uint32_t e2 = e4 / 2u;
                AscendC::PairReduceSum(ubRedB, ubRedA, static_cast<int32_t>((e2 + 63u) / 64u), 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                if (chunks_per_row % 8u == 0 && chunks_per_row <= 64u) {
                    AscendC::WholeReduceSum(ubOut[sub], ubRedB, static_cast<int32_t>(chunks_per_row),
                                            static_cast<int32_t>(srows), 1, 1,
                                            static_cast<int32_t>(chunks_per_row / 8u));
                } else {
                    for (uint32_t r = 0; r < srows; ++r) {
                        AscendC::WholeReduceSum(ubOut[sub + r], ubRedB[r * chunks_per_row],
                                                static_cast<int32_t>(chunks_per_row), 1, 1, 1, 8);
                    }
                }
                if (sub + PROC_RN < rows) {
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cev);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(oev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(oev);

            AscendC::DataCopyExtParams outP{1, rows * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(gC[static_cast<uint64_t>(m) * N + n0], ubOut, outP);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(oev);
            ++step;
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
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

__aicore__ inline void gemv_f16_generic(
    const AscendC::GlobalTensor<float>& gA,
    const AscendC::GlobalTensor<half>&  gB,
    const AscendC::GlobalTensor<float>& gC,
    uint32_t M, uint32_t N, uint32_t K) {
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bBF16, bBF32, bProd, bRed, bWork, bOut;

    pipe.InitBuffer(bAF32, kGemvChunk * sizeof(float));
    pipe.InitBuffer(bBF16, kGemvChunk * sizeof(half));
    pipe.InitBuffer(bBF32, kGemvChunk * sizeof(float));
    pipe.InitBuffer(bProd, kGemvChunk * sizeof(float));
    pipe.InitBuffer(bRed,  64 * sizeof(float));
    pipe.InitBuffer(bWork, 1024 * sizeof(float));
    pipe.InitBuffer(bOut,  64 * sizeof(float));

    auto ubA    = bAF32.Get<float>();
    auto ubBF16 = bBF16.Get<half>();
    auto ubBF32 = bBF32.Get<float>();
    auto ubProd = bProd.Get<float>();
    auto ubRed  = bRed.Get<float>();
    auto ubWork = bWork.Get<float>();
    auto ubOut  = bOut.Get<float>();

    if (K <= kGemvChunk) {
        const uint32_t kPad = asckit::hw::align_up_u32(K, 64u);
        for (uint32_t m = 0; m < M; ++m) {
            AscendC::Duplicate(ubA, 0.0f, kPad);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyExtParams inA{1, K * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> padA{true, 0, 0, 0.0f};
            AscendC::DataCopyPad(ubA, gA[static_cast<uint64_t>(m) * K], inA, padA);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t n = 0; n < N; ++n) {
                AscendC::DataCopyExtParams inB{1, K * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<half> padB{true, 0, 0, static_cast<half>(0)};
                AscendC::DataCopyPad(ubBF16, gB[static_cast<uint64_t>(n) * K], inB, padB);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(ubBF32, ubBF16, AscendC::RoundMode::CAST_NONE, kPad);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Mul(ubProd, ubBF32, ubA, kPad);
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
                for (uint32_t k0 = 0; k0 < K; k0 += kGemvChunk) {
                    const uint32_t rem  = (K - k0 < kGemvChunk) ? (K - k0) : kGemvChunk;
                    const uint32_t kPad = asckit::hw::align_up_u32(rem, 64u);
                    AscendC::Duplicate(ubA, 0.0f, kPad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyExtParams inA{1, rem * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<float> padA{true, 0, 0, 0.0f};
                    AscendC::DataCopyPad(ubA, gA[static_cast<uint64_t>(m) * K + k0], inA, padA);
                    AscendC::DataCopyExtParams inB{1, rem * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<half> padB{true, 0, 0, static_cast<half>(0)};
                    AscendC::DataCopyPad(ubBF16, gB[static_cast<uint64_t>(n) * K + k0], inB, padB);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(ubBF32, ubBF16, AscendC::RoundMode::CAST_NONE, kPad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Mul(ubProd, ubBF32, ubA, kPad);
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

}  // namespace

// Fast double-buffered decode GEMV for small power-of-2 K in {64, 128, 256}
// (covers Qwen3 attention Q@K^T K=128 and P@V K=256).
// Zero PIPE_ALL, zero scalar GetValue/SetValue: Cast -> Mul -> BlockReduceSum -> WholeReduceSum.
template <uint32_t RN, uint32_t MAX_K>
__aicore__ inline void gemv_f16_small_k(
    const AscendC::GlobalTensor<float>& gA,
    const AscendC::GlobalTensor<half>&  gB,
    const AscendC::GlobalTensor<float>& gC,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t kTileElems = RN * MAX_K;  // 32 * 256 = 8192 elems

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bB16, bBF32, bRedA, bOut;
    pipe.InitBuffer(bAF32, MAX_K * sizeof(float));
    pipe.InitBuffer(bB16,  2 * kTileElems * sizeof(half));
    pipe.InitBuffer(bBF32, kTileElems * sizeof(float));
    pipe.InitBuffer(bRedA, (kTileElems / 8u) * sizeof(float));
    pipe.InitBuffer(bOut,  2 * 64 * sizeof(float));

    auto ubA      = bAF32.Get<float>();
    auto ubB16All = bB16.Get<half>();
    auto ubB16_0  = ubB16All[0];
    auto ubB16_1  = ubB16All[kTileElems];
    auto ubBF32   = bBF32.Get<float>();
    auto ubRedA   = bRedA.Get<float>();
    auto ubOutAll = bOut.Get<float>();
    auto ubOut_0  = ubOutAll[0];
    auto ubOut_1  = ubOutAll[64];

    const uint32_t nTiles = (N + RN - 1u) / RN;
    const uint32_t red_per_row = K / 8u;  // 8 (K=64), 16 (K=128), 32 (K=256)

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

    uint32_t step = 0;

    for (uint32_t m = 0; m < M; ++m) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::DataCopy(ubA, gA[static_cast<uint64_t>(m) * K], K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        const uint32_t rows0 = (N < RN) ? N : RN;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(ubB16_0, gB[0], rows0 * K);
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
                AscendC::DataCopy(nxt ? ubB16_1 : ubB16_0,
                                  gB[static_cast<uint64_t>(nn0) * K], nrows * K);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cev);
            auto ubB16 = cur ? ubB16_1 : ubB16_0;

            AscendC::Cast(ubBF32, ubB16, AscendC::RoundMode::CAST_NONE, tile_elems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cev);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::Mul(ubBF32[r * K], ubBF32[r * K], ubA, K);
            }
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t r64 = tile_elems / 64u;
            for (uint32_t c0 = 0; c0 < r64; c0 += 240u) {
                const uint32_t cnt = (r64 - c0 < 240u) ? (r64 - c0) : 240u;
                AscendC::BlockReduceSum(ubRedA[c0 * 8u], ubBF32[c0 * 64u],
                                        static_cast<int32_t>(cnt), 64, 1, 1, 8);
            }
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t obuf = step & 1u;
            const event_t  oev  = obuf ? EVENT_ID1 : EVENT_ID0;
            auto ubOut = obuf ? ubOut_1 : ubOut_0;

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(oev);
            AscendC::WholeReduceSum(ubOut, ubRedA, static_cast<int32_t>(red_per_row),
                                    static_cast<int32_t>(rows), 1, 1,
                                    static_cast<int32_t>(red_per_row / 8u));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(oev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(oev);

            AscendC::DataCopyExtParams outP{1, rows * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(gC[static_cast<uint64_t>(m) * N + n0], ubOut, outP);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(oev);
            ++step;
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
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

// Peak-bandwidth Cube decode GEMV for M in [1..16], N % BN == 0, K % kSlab == 0, K <= 8192 (kSlab<=1024) / 4096.
// Template-specialized for contiguous nSlabs==1 loads (zero Nd2Nz stride gap!):
//   - K==1024: BN=128, BK=128, kSlab=1024 (256KB x 2 in L1)
//   - K==2048: BN=64,  BK=128, kSlab=2048 (256KB x 2 in L1)
//   - K==3072: BN=64,  BK=128, kSlab=3072 (384KB x 2 + 128KB A1 = 896KB in L1)
// Uses exact pipe-pair events (MTE1_M / M_MTE1) inside the lk loop so MTE2 prefetch
// runs 100% asynchronously in parallel with MTE1 + Mmad!
template <uint32_t BN, uint32_t BK, uint32_t kSlab, bool B_IS_NZ = false>
__aicore__ inline void gemv_f16_cube_t(
    const AscendC::GlobalTensor<float>& gA,
    const AscendC::GlobalTensor<half>&  gB,
    const AscendC::GlobalTensor<float>& gC,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t BM      = 16;
    constexpr uint16_t nB      = BN / 16;
    constexpr uint16_t kB      = BK / 16;
    constexpr uint32_t kSlabKB = kSlab / 16;
    constexpr uint32_t kPerSlab = kSlab / BK;

    const uint32_t nTiles = N / BN;
    const uint32_t nSlabs = K / kSlab;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bAF16, bANz, bC;

    constexpr uint32_t kMaxA1K = (kSlab <= 1024u) ? 8192u : 4096u;
    pipe.InitBuffer(bufA1, BM * kMaxA1K * sizeof(half));
    pipe.InitBuffer(bufB1, 2 * BN * kSlab * sizeof(half));
    pipe.InitBuffer(qA2,   2, BM * BK * sizeof(half));
    pipe.InitBuffer(qB2,   2, BK * BN * sizeof(half));
    pipe.InitBuffer(bufC,  2 * BM * BN * sizeof(float));
    pipe.InitBuffer(bAF32, BM * BK * sizeof(float));
    pipe.InitBuffer(bAF16, BM * BK * sizeof(half));
    pipe.InitBuffer(bANz,  BM * BK * sizeof(half));
    pipe.InitBuffer(bC,    BM * BN * sizeof(float));

    auto a1     = bufA1.Get<half>();
    auto b1_all = bufB1.Get<half>();
    auto b1_0   = b1_all[0];
    auto b1_1   = b1_all[BN * kSlab];
    auto c_all  = bufC.Get<float>();
    auto c_0    = c_all[0];
    auto c_1    = c_all[BM * BN];

    auto ubAF32 = bAF32.Get<float>();
    auto ubAF16 = bAF16.Get<half>();
    auto ubANz  = bANz.Get<half>();
    auto ubC    = bC.Get<float>();

    // Prologue: pack A_f32[M, K] -> L1 NZ half [K/16, 16, 16] once (rows M..15 zeroed).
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

    const uint32_t total_steps = nTiles * nSlabs;
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

    // Prefetch step 0 (nt=0, ks=0) into L1 slot 0.
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    if constexpr (B_IS_NZ) {
        AscendC::DataCopy(b1_0, gB[0], BN * kSlab);
    } else {
        AscendC::Nd2NzParams ndB0(1, BN, kSlab, 0, K, BN, 1, 0);
        AscendC::DataCopy(b1_0, gB[0], ndB0);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

    for (uint32_t step = 0; step < total_steps; ++step) {
        const uint32_t nt  = step / nSlabs;
        const uint32_t ks  = step % nSlabs;
        const uint32_t cur = step & 1u;
        const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;

        if (step + 1u < total_steps) {
            const uint32_t nstep = step + 1u;
            const uint32_t nnt   = nstep / nSlabs;
            const uint32_t nks   = nstep % nSlabs;
            const uint32_t nxt   = nstep & 1u;
            const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
            if constexpr (B_IS_NZ) {
                AscendC::DataCopy(nxt ? b1_1 : b1_0,
                                  gB[static_cast<uint64_t>(nstep) * (BN * kSlab)], BN * kSlab);
            } else {
                AscendC::Nd2NzParams ndBn(1, BN, kSlab, 0, K, BN, 1, 0);
                AscendC::DataCopy(nxt ? b1_1 : b1_0,
                                  gB[static_cast<uint64_t>(nnt * BN) * K + nks * kSlab], ndBn);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
        }

        const uint32_t cbuf = nt & 1u;
        const event_t  cev  = cbuf ? EVENT_ID1 : EVENT_ID0;
        auto lC = cbuf ? c_1 : c_0;

        if (ks == 0u) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cev);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);
        auto b1_cur = cur ? b1_1 : b1_0;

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
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);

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

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

__aicore__ inline void gemv_f16_cube(
    const AscendC::GlobalTensor<float>& gA,
    const AscendC::GlobalTensor<half>&  gB,
    const AscendC::GlobalTensor<float>& gC,
    uint32_t M, uint32_t N, uint32_t K) {
    if (K == 1024u && (N % 128u == 0)) {
        gemv_f16_cube_t<128, 128, 1024>(gA, gB, gC, M, N, K);
    } else if (K == 2048u && (N % 64u == 0)) {
        gemv_f16_cube_t<64, 128, 2048>(gA, gB, gC, M, N, K);
    } else if (K == 3072u && (N % 64u == 0)) {
        gemv_f16_cube_t<64, 128, 3072>(gA, gB, gC, M, N, K);
    } else {
        gemv_f16_cube_t<128, 64, 1024>(gA, gB, gC, M, N, K);
    }
}

extern "C" __global__ __aicore__ void asckit_k_gemv_f16_f32(asckit_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0 || N == 0 || K == 0) {
        return;
    }

    AscendC::GlobalTensor<float> gA, gC;
    AscendC::GlobalTensor<half>  gB;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B)),  static_cast<uint64_t>(N) * K);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    if ((p.flags & (1u << 2)) != 0u && M <= 16u && (N % 128u == 0) && (K % 1024u == 0) && K <= 8192u) {
        gemv_f16_cube_t<128, 128, 1024, true>(gA, gB, gC, M, N, K);
        return;
    }

    if (M <= 16u && (N % 128u == 0) && (K % 1024u == 0) && K <= 8192u) {
        gemv_f16_cube(gA, gB, gC, M, N, K);
        return;
    }

    if (K == 64u || K == 128u || K == 256u) {
        gemv_f16_small_k<32, 256>(gA, gB, gC, M, N, K);
        return;
    }

    if ((K % 512u == 0) && K <= 4096u) {
        if (K <= 1024u) {
            gemv_f16_tiled_fast<32, 16, 1024>(gA, gB, gC, M, N, K);
            return;
        } else if (K <= 2048u) {
            gemv_f16_tiled_fast<16, 8, 2048>(gA, gB, gC, M, N, K);
            return;
        } else {
            gemv_f16_tiled_fast<8, 4, 4096>(gA, gB, gC, M, N, K);
            return;
        }
    }
    gemv_f16_generic(gA, gB, gC, M, N, K);
}

// Double-buffered vectorized FP32 GEMV (NO_AUTO_SYNC bundle):
// C[M, N] = A[M, K] * B[N, K]^T (M <= 16, K % 64 == 0, K <= 4096).
template <uint32_t RN, uint32_t MAX_K>
__aicore__ inline void gemv_f32_tiled(
    const AscendC::GlobalTensor<float>& gA,
    const AscendC::GlobalTensor<float>& gB,
    const AscendC::GlobalTensor<float>& gC,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t kTileElems = RN * MAX_K;
    constexpr uint32_t kMaxReuseM = (MAX_K <= 2048u) ? 4u : 1u;
    const uint32_t nTiles      = (N + RN - 1u) / RN;
    const uint32_t red_per_row = K / 8u;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bA, bB, bProd, bRed, bOut;
    pipe.InitBuffer(bA,    kMaxReuseM * MAX_K * sizeof(float));
    pipe.InitBuffer(bB,    2 * kTileElems * sizeof(float));
    pipe.InitBuffer(bProd, kTileElems * sizeof(float));
    pipe.InitBuffer(bRed,  (kTileElems / 8u) * sizeof(float));
    pipe.InitBuffer(bOut,  2 * 64 * sizeof(float));

    auto ubA     = bA.Get<float>();
    auto ubB_0   = bB.Get<float>()[0];
    auto ubB_1   = bB.Get<float>()[kTileElems];
    auto ubProd  = bProd.Get<float>();
    auto ubRed   = bRed.Get<float>();
    auto ubOut_0 = bOut.Get<float>()[0];
    auto ubOut_1 = bOut.Get<float>()[64];

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

    uint32_t step = 0u;
    for (uint32_t m0 = 0u; m0 < M; m0 += kMaxReuseM) {
        const uint32_t mc = (M - m0 < kMaxReuseM) ? (M - m0) : kMaxReuseM;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        for (uint32_t mi = 0u; mi < mc; ++mi) {
            AscendC::DataCopy(ubA[mi * MAX_K], gA[static_cast<uint64_t>(m0 + mi) * K], K);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        const uint32_t rows0 = (N < RN) ? N : RN;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(ubB_0, gB[0], rows0 * K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t nt = 0u; nt < nTiles; ++nt) {
            const uint32_t n0   = nt * RN;
            const uint32_t rows = (N - n0 < RN) ? (N - n0) : RN;
            const uint32_t cur  = nt & 1u;
            const event_t  cev  = cur ? EVENT_ID1 : EVENT_ID0;

            if (nt + 1u < nTiles) {
                const uint32_t nn0   = (nt + 1u) * RN;
                const uint32_t nrows = (N - nn0 < RN) ? (N - nn0) : RN;
                const uint32_t nxt   = (nt + 1u) & 1u;
                const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                AscendC::DataCopy(nxt ? ubB_1 : ubB_0,
                                  gB[static_cast<uint64_t>(nn0) * K], nrows * K);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cev);
            auto ubB = cur ? ubB_1 : ubB_0;
            for (uint32_t mi = 0u; mi < mc; ++mi) {
                auto ubAm = ubA[mi * MAX_K];
                for (uint32_t r = 0u; r < rows; ++r) {
                    AscendC::Mul(ubProd[r * K], ubB[r * K], ubAm, K);
                }
                AscendC::PipeBarrier<PIPE_V>();

                const uint32_t chunks = (rows * K) / 64u;
                for (uint32_t c0 = 0u; c0 < chunks; c0 += 240u) {
                    const uint32_t cnt = (chunks - c0 < 240u) ? (chunks - c0) : 240u;
                    AscendC::BlockReduceSum(ubRed[c0 * 8u], ubProd[c0 * 64u],
                                            static_cast<int32_t>(cnt), 64, 1, 1, 8);
                }
                AscendC::PipeBarrier<PIPE_V>();

                const uint32_t obuf = step & 1u;
                const event_t  oev  = obuf ? EVENT_ID1 : EVENT_ID0;
                auto ubOut = obuf ? ubOut_1 : ubOut_0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(oev);

                if (red_per_row <= 64u) {
                    AscendC::WholeReduceSum(ubOut, ubRed, static_cast<int32_t>(red_per_row),
                                            static_cast<int32_t>(rows), 1, 1,
                                            static_cast<int32_t>(red_per_row / 8u));
                } else {
                    const uint32_t stride_blk = red_per_row / 8u;
                    for (uint32_t r = 0u; r < rows; ++r) {
                        const uint32_t rb = r * red_per_row;
                        for (uint32_t off = 64u; off < red_per_row; off += 64u) {
                            const uint32_t cnt = (red_per_row - off < 64u) ? (red_per_row - off) : 64u;
                            AscendC::Add(ubRed[rb], ubRed[rb], ubRed[rb + off], cnt);
                            if (off + 64u < red_per_row) AscendC::PipeBarrier<PIPE_V>();
                        }
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(ubOut, ubRed, 64, static_cast<int32_t>(rows),
                                            1, 1, static_cast<int32_t>(stride_blk));
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(oev);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(oev);
                AscendC::DataCopyExtParams outP{1, rows * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(gC[static_cast<uint64_t>(m0 + mi) * N + n0], ubOut, outP);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(oev);
                ++step;
                if (mi + 1u < mc) AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cev);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_f32_f32(asckit_gemm_params_t p) {
    if (p.M == 0u || p.N == 0u || p.K == 0u || (p.K % 64u) != 0u || p.K > 4096u) return;
    AscendC::GlobalTensor<float> gA, gB, gC;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(p.M) * p.K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.B)), static_cast<uint64_t>(p.N) * p.K);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(p.M) * p.N);
    if (p.K <= 1024u)      gemv_f32_tiled<16, 1024>(gA, gB, gC, p.M, p.N, p.K);
    else if (p.K <= 2048u) gemv_f32_tiled<8,  2048>(gA, gB, gC, p.M, p.N, p.K);
    else                   gemv_f32_tiled<4,  4096>(gA, gB, gC, p.M, p.N, p.K);
}

template <uint32_t RN, uint32_t MAX_K>
__aicore__ inline void gemv_f16_bhead_impl(const asckit_gqa_gemv_params_t& p) {
    constexpr uint32_t kTileElems = RN * MAX_K;  // 8192 elems
    constexpr uint32_t kMaxR2     = 8u;

    const uint32_t N          = p.N;
    const uint32_t K          = p.K;
    const uint32_t n_kv_heads = p.n_kv_heads;
    const uint32_t r2         = p.n_heads / n_kv_heads;
    const uint32_t nTiles     = (N + RN - 1u) / RN;
    const uint32_t red_per_row = K / 8u;

    AscendC::GlobalTensor<float> gA, gC;
    AscendC::GlobalTensor<half>  gB;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)),
                       static_cast<uint64_t>(p.n_heads) * p.stride_a + K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B)),
                       static_cast<uint64_t>(n_kv_heads) * p.stride_b + static_cast<uint64_t>(N) * K);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)),
                       static_cast<uint64_t>(p.n_heads) * p.stride_c + N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bA, bB16, bBF32, bRed64, bOut;
    pipe.InitBuffer(bA,     kMaxR2 * MAX_K * sizeof(float));
    pipe.InitBuffer(bB16,   2 * kTileElems * sizeof(half));
    pipe.InitBuffer(bBF32,  kTileElems * sizeof(float));
    pipe.InitBuffer(bRed64, RN * 64u * sizeof(float));
    pipe.InitBuffer(bOut,   2 * kMaxR2 * RN * sizeof(float));

    auto ubA      = bA.Get<float>();
    auto ubB16All = bB16.Get<half>();
    auto ubB16_0  = ubB16All[0];
    auto ubB16_1  = ubB16All[kTileElems];
    auto ubBF32   = bBF32.Get<float>();
    auto ubRed64  = bRed64.Get<float>();
    auto ubOutAll = bOut.Get<float>();
    auto ubOut_0  = ubOutAll[0];
    auto ubOut_1  = ubOutAll[kMaxR2 * RN];

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

    uint32_t step = 0;

    for (uint32_t kv = 0; kv < n_kv_heads; ++kv) {
        const uint32_t h0 = kv * r2;
        const uint64_t b_base = static_cast<uint64_t>(kv) * p.stride_b;

        // Load all `r2` Q heads sharing this KV head once!
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        for (uint32_t g = 0; g < r2; ++g) {
            AscendC::DataCopy(ubA[g * MAX_K], gA[static_cast<uint64_t>(h0 + g) * p.stride_a], K);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        const uint32_t rows0 = (N < RN) ? N : RN;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(ubB16_0, gB[b_base], rows0 * K);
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
                AscendC::DataCopy(nxt ? ubB16_1 : ubB16_0,
                                  gB[b_base + static_cast<uint64_t>(nn0) * K], nrows * K);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cev);
            auto ubB16 = cur ? ubB16_1 : ubB16_0;

            // Cast KV tile FP16 -> FP32 ONCE and reuse across all `r2` Q heads!
            AscendC::Cast(ubBF32, ubB16, AscendC::RoundMode::CAST_NONE, tile_elems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cev);
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t obuf = step & 1u;
            const event_t  oev  = obuf ? EVENT_ID1 : EVENT_ID0;
            auto ubOut = obuf ? ubOut_1 : ubOut_0;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(oev);

            const uint32_t kChunks = K / 64u;
            __ubuf__ float* pB   = (__ubuf__ float*)ubBF32.GetPhyAddr();
            __ubuf__ float* pRed = (__ubuf__ float*)ubRed64.GetPhyAddr();

            // Zero-mem_bar fused dot-fold: K -> 64 floats per row, then 1 WholeReduceSum per head,
            // and 1 batched 2D burst DataCopyPad per tile!
            for (uint32_t g = 0; g < r2; ++g) {
                __ubuf__ float* pQ = (__ubuf__ float*)ubA[g * MAX_K].GetPhyAddr();
                __VEC_SCOPE__ {
                    vector_bool preg = pset_b32(PAT_ALL);
                    if (kChunks == 4u) {
                        vector_f32 q0, q1, q2, q3;
                        vlds(q0, pQ,        0, NORM);
                        vlds(q1, pQ + 64u,  0, NORM);
                        vlds(q2, pQ + 128u, 0, NORM);
                        vlds(q3, pQ + 192u, 0, NORM);
                        for (uint16_t r = 0; r < rows; ++r) {
                            const uint32_t bo = static_cast<uint32_t>(r) * 256u;
                            vector_f32 b0, b1, b2, b3, acc, t;
                            vlds(b0, pB + bo,        0, NORM);
                            vlds(b1, pB + bo + 64u,  0, NORM);
                            vlds(b2, pB + bo + 128u, 0, NORM);
                            vlds(b3, pB + bo + 192u, 0, NORM);
                            vmul(acc, b0, q0, preg, MODE_ZEROING);
                            vmul(t,   b1, q1, preg, MODE_ZEROING);
                            vadd(acc, acc, t, preg, MODE_ZEROING);
                            vmul(t,   b2, q2, preg, MODE_ZEROING);
                            vadd(acc, acc, t, preg, MODE_ZEROING);
                            vmul(t,   b3, q3, preg, MODE_ZEROING);
                            vadd(acc, acc, t, preg, MODE_ZEROING);
                            vsts(acc, pRed + static_cast<uint32_t>(r) * 64u, 0, NORM_B32, preg);
                        }
                    } else if (kChunks == 2u) {
                        vector_f32 q0, q1;
                        vlds(q0, pQ,       0, NORM);
                        vlds(q1, pQ + 64u, 0, NORM);
                        for (uint16_t r = 0; r < rows; ++r) {
                            const uint32_t bo = static_cast<uint32_t>(r) * 128u;
                            vector_f32 b0, b1, acc, t;
                            vlds(b0, pB + bo,       0, NORM);
                            vlds(b1, pB + bo + 64u, 0, NORM);
                            vmul(acc, b0, q0, preg, MODE_ZEROING);
                            vmul(t,   b1, q1, preg, MODE_ZEROING);
                            vadd(acc, acc, t, preg, MODE_ZEROING);
                            vsts(acc, pRed + static_cast<uint32_t>(r) * 64u, 0, NORM_B32, preg);
                        }
                    } else {
                        for (uint16_t r = 0; r < rows; ++r) {
                            const uint32_t bo = static_cast<uint32_t>(r) * K;
                            vector_f32 b0, q0, acc, t;
                            vlds(b0, pB + bo, 0, NORM);
                            vlds(q0, pQ,      0, NORM);
                            vmul(acc, b0, q0, preg, MODE_ZEROING);
                            for (uint32_t kc = 1u; kc < kChunks; ++kc) {
                                vlds(b0, pB + bo + kc * 64u, 0, NORM);
                                vlds(q0, pQ + kc * 64u,      0, NORM);
                                vmul(t, b0, q0, preg, MODE_ZEROING);
                                vadd(acc, acc, t, preg, MODE_ZEROING);
                            }
                            vsts(acc, pRed + static_cast<uint32_t>(r) * 64u, 0, NORM_B32, preg);
                        }
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(ubOut[g * RN], ubRed64, 64, static_cast<int32_t>(rows), 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(oev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(oev);

            const uint32_t row_bytes = rows * static_cast<uint32_t>(sizeof(float));
            if (r2 > 1u && ((row_bytes & 31u) == 0u) && (p.stride_c >= rows) &&
                (((p.stride_c - rows) * sizeof(float)) <= 0xFFFFFFFFu)) {
                // Single 2D strided burst writes all r2 heads at once!
                AscendC::DataCopyExtParams outP(
                    static_cast<uint16_t>(r2), row_bytes,
                    (RN * static_cast<uint32_t>(sizeof(float))) - row_bytes,
                    static_cast<uint32_t>((p.stride_c - rows) * sizeof(float)), 0);
                AscendC::DataCopyPad(gC[static_cast<uint64_t>(h0) * p.stride_c + n0], ubOut, outP);
            } else {
                AscendC::DataCopyExtParams outP(1, row_bytes, 0, 0, 0);
                for (uint32_t g = 0; g < r2; ++g) {
                    AscendC::DataCopyPad(gC[static_cast<uint64_t>(h0 + g) * p.stride_c + n0],
                                         ubOut[g * RN], outP);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(oev);
            ++step;
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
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

extern "C" __global__ __aicore__ void asckit_k_gemv_f16_f32_bhead(asckit_gqa_gemv_params_t p) {
    if (p.N == 0 || p.K == 0 || p.n_heads == 0 || p.n_kv_heads == 0) return;
    if (p.K <= 256u) {
        gemv_f16_bhead_impl<32, 256>(p);
    } else {
        gemv_f16_bhead_impl<16, 512>(p);
    }
}
