#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"

namespace {

static constexpr uint32_t kQ8Block     = 32;
static constexpr uint32_t kQ8GemvChunk = 4096;  // multiple of 32

// Double-buffered zero-scalar decode GEMV fast path for planar Q8_0 (K <= 4096, K % 512 == 0).
// Overlaps MTE2 (qs + scales GM->UB) || Vector (Cast + Mul + BlockReduceSum + 2xPairReduceSum
// + Mul(scales) + WholeReduceSum) || MTE3 (out UB->GM).
template <uint32_t RN, uint32_t MAX_K>
__aicore__ inline void gemv_q8_tiled_fast(
    const AscendC::GlobalTensor<float>&  gA,
    const AscendC::GlobalTensor<int8_t>& gQs,
    const AscendC::GlobalTensor<half>&   gSc,
    const AscendC::GlobalTensor<float>&  gC,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t kTileElems  = RN * MAX_K;           // 16384 elems
    constexpr uint32_t kMaxScElems = RN * (MAX_K / 32u);   // 512 scales

    const uint32_t n_blocks_k = K / kQ8Block;
    const uint32_t nTiles     = (N + RN - 1u) / RN;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bA, bQs, bScH, bBF16, bBF32, bScF, bRed8, bRed4, bRed2, bOut;
    // UB: MAX_K*4 + 2*16KB(qs) + 2*1KB(scH) + 32KB(f16) + 64KB(f32) + 2KB + 8KB + 4KB + 2KB + 512B <= 171 KB.
    pipe.InitBuffer(bA,    MAX_K * sizeof(float));
    pipe.InitBuffer(bQs,   2 * kTileElems * sizeof(int8_t));
    pipe.InitBuffer(bScH,  2 * kMaxScElems * sizeof(half));
    pipe.InitBuffer(bBF16, kTileElems * sizeof(half));
    pipe.InitBuffer(bBF32, kTileElems * sizeof(float));
    pipe.InitBuffer(bScF,  kMaxScElems * sizeof(float));
    pipe.InitBuffer(bRed8, 2048 * sizeof(float));
    pipe.InitBuffer(bRed4, 1024 * sizeof(float));
    pipe.InitBuffer(bRed2, 512 * sizeof(float));
    pipe.InitBuffer(bOut,  2 * 64 * sizeof(float));

    auto ubA      = bA.Get<float>();
    auto ubQsAll  = bQs.Get<int8_t>();
    auto ubQs_0   = ubQsAll[0];
    auto ubQs_1   = ubQsAll[kTileElems];
    auto ubScHAll = bScH.Get<half>();
    auto ubScH_0  = ubScHAll[0];
    auto ubScH_1  = ubScHAll[kMaxScElems];
    auto ubBF16   = bBF16.Get<half>();
    auto ubBF32   = bBF32.Get<float>();
    auto ubScF    = bScF.Get<float>();
    auto ubRed8   = bRed8.Get<float>();
    auto ubRed4   = bRed4.Get<float>();
    auto ubRed2   = bRed2.Get<float>();
    auto ubOutAll = bOut.Get<float>();
    auto ubOut_0  = ubOutAll[0];
    auto ubOut_1  = ubOutAll[64];

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

    uint32_t step = 0;

    for (uint32_t m = 0; m < M; ++m) {
        AscendC::DataCopy(ubA, gA[static_cast<uint64_t>(m) * K], K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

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

            AscendC::Cast(ubBF32, ubBF16, AscendC::RoundMode::CAST_NONE, tile_elems);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::Mul(ubBF32[r * K], ubBF32[r * K], ubA, K);
            }
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t r64 = tile_elems / 64u;
            for (uint32_t c0 = 0; c0 < r64; c0 += 240u) {
                const uint32_t cnt = (r64 - c0 < 240u) ? (r64 - c0) : 240u;
                AscendC::BlockReduceSum(ubRed8[c0 * 8u], ubBF32[c0 * 64u],
                                        static_cast<int32_t>(cnt), 64, 1, 1, 8);
            }
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t e8 = tile_elems / 8u;
            AscendC::PairReduceSum(ubRed4, ubRed8, static_cast<int32_t>((e8 + 63u) / 64u), 64, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t e4 = e8 / 2u;
            AscendC::PairReduceSum(ubRed2, ubRed4, static_cast<int32_t>((e4 + 63u) / 64u), 64, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Mul(ubRed2, ubRed2, ubScF, sc_cnt_pad);
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t obuf = step & 1u;
            const event_t  oev  = obuf ? EVENT_ID1 : EVENT_ID0;
            auto ubOut = obuf ? ubOut_1 : ubOut_0;

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(oev);
            if (n_blocks_k <= 64u) {
                AscendC::WholeReduceSum(ubOut, ubRed2, static_cast<int32_t>(n_blocks_k),
                                        static_cast<int32_t>(rows), 1, 1,
                                        static_cast<int32_t>(n_blocks_k / 8u));
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t base = r * n_blocks_k;
                    AscendC::Add(ubRed2[base], ubRed2[base], ubRed2[base + 64u], 64u);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(ubOut, ubRed2, 64, static_cast<int32_t>(rows),
                                        1, 1, static_cast<int32_t>(n_blocks_k / 8u));
            }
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
            gemv_q8_tiled_fast<16, 1024>(gA, gQs, gSc, gC, M, N, K);
            return;
        } else if (K <= 2048u) {
            gemv_q8_tiled_fast<8, 2048>(gA, gQs, gSc, gC, M, N, K);
            return;
        } else {
            gemv_q8_tiled_fast<4, 4096>(gA, gQs, gSc, gC, M, N, K);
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
