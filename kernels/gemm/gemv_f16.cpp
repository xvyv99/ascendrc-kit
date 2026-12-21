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
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

    uint32_t step = 0;

    for (uint32_t m = 0; m < M; ++m) {
        // Load A[m, :] once per m (K <= MAX_K, 32B aligned).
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
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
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

    if ((K % 64u == 0) && K <= 4096u) {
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
