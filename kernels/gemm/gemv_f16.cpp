#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"

namespace {

// Bandwidth-bound decode GEMV fast path for M in [1..4]:
//   C[M, N] = A_f32[M, K] * B_nk_f16[N, K]^T
// Keeps A_f32 resident in UB across all N weight rows (when K <= 4096),
// streaming each B row from GM exactly once with zero Cube padding waste.
static constexpr uint32_t kGemvChunk = 4096;

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_gemv_f16_f32(asckit_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0 || N == 0 || K == 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bBF16, bBF32, bProd, bRed, bWork, bOut;

    // UB usage: 4096 * (4 + 2 + 4 + 4 + 4) + 256 = ~74 KB <= 248 KB.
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

    AscendC::GlobalTensor<float> gA, gC;
    AscendC::GlobalTensor<half>  gB;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B)),  static_cast<uint64_t>(N) * K);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    // Fast path when full K fits in a single UB chunk (covers hidden sizes up to 4096):
    // load A[m, :] once per m and stream B[n, :] across all N!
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
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubProd, ubBF32, ubA, kPad);
                AscendC::PipeBarrier<PIPE_V>();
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
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubProd, ubBF32, ubA, kPad);
                    AscendC::PipeBarrier<PIPE_V>();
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
