#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"

namespace {

static constexpr uint32_t kQ8Block     = 32;
static constexpr uint32_t kQ8GemvChunk = 4096;  // multiple of 32

// Helper: dequantize a single row chunk of planar Q8_0 (int8 qs + fp16 scales)
// into FP32 inside UB: ubF32[kb*32 .. kb*32+31] = float(scale[kb]) * float(qs[kb*32..]).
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
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ub_f32, ub_f16, AscendC::RoundMode::CAST_NONE, k_pad);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const float s = ub_sc_f.GetValue(b);
        AscendC::Muls(ub_f32[b * kQ8Block], ub_f32[b * kQ8Block], s, kQ8Block);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

// Decode GEMV fast path (M in 1..4) for planar Q8_0 weights:
//   C_f32[M, N] = A_f32[M, K] * dequant(B_qs[N, K], B_scales[N, K/32])^T
// Requires K % 32 == 0. Keeps A[m, :] resident in UB when K <= 4096.
extern "C" __global__ __aicore__ void asckit_k_gemv_q8_0_planar(asckit_q8_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0 || N == 0 || K == 0) {
        return;
    }
    const uint32_t n_blocks_k = K / kQ8Block;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bA, bI8, bF16, bF32, bScH, bScF, bProd, bRed, bWork, bOut;

    // UB usage: ~82 KB <= 248 KB.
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

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A_f32)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs_i8)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales_f16)), static_cast<uint64_t>(N) * n_blocks_k);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C_f32)), static_cast<uint64_t>(M) * N);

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

// Prefill fused dequant + FP16 Cube GEMM for planar Q8_0 weights (BM=64, BN=64, BK=64):
//   Reads B_qs (1 B/elem) + B_scales (2 B/32 elem), dequantizes in UB -> L1 NZ half,
//   casts A_f32 -> L1 NZ half, accumulates full K in L0C FP32.
extern "C" __global__ __aicore__ void asckit_k_gemm_q8_0_planar(asckit_q8_gemm_params_t p) {
    constexpr uint32_t BM = 64, BN = 64, BK = 64;
    constexpr uint16_t mB = BM / 16, nB = BN / 16, kB = BK / 16;
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0 || N == 0 || K == 0) {
        return;
    }
    const uint32_t n_blocks_k = K / kQ8Block;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 1>  qA1;
    AscendC::TQue<AscendC::QuePosition::B1, 1>  qB1;
    AscendC::TQue<AscendC::QuePosition::A2, 1>  qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 1>  qB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> qCO1;
    AscendC::TBuf<AscendC::TPosition::VECCALC>  bAF32, bAF16, bBI8, bBF16, bBF32, bBNd, bBNz, bScH, bScF, bC;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A_f32)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs_i8)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales_f16)), static_cast<uint64_t>(N) * n_blocks_k);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C_f32)), static_cast<uint64_t>(M) * N);

    pipe.InitBuffer(qA1,  1, BM * BK * sizeof(half));
    pipe.InitBuffer(qB1,  1, BN * BK * sizeof(half));
    pipe.InitBuffer(qA2,  1, BM * BK * sizeof(half));
    pipe.InitBuffer(qB2,  1, BN * BK * sizeof(half));
    pipe.InitBuffer(qCO1, 1, BM * BN * sizeof(float));

    pipe.InitBuffer(bAF32, BM * BK * sizeof(float));   // 16 KB
    pipe.InitBuffer(bAF16, BM * BK * sizeof(half));    // 8 KB
    pipe.InitBuffer(bBI8,  BN * BK * sizeof(int8_t));  // 4 KB
    pipe.InitBuffer(bBF16, BN * BK * sizeof(half));    // 8 KB
    pipe.InitBuffer(bBF32, BN * BK * sizeof(float));   // 16 KB
    pipe.InitBuffer(bBNd,  BN * BK * sizeof(half));    // 8 KB
    pipe.InitBuffer(bBNz,  BN * BK * sizeof(half));    // 8 KB
    // Keep scale row stride at 16 halfs (32B) so every DataCopyPad UB dst address is 32B-aligned.
    pipe.InitBuffer(bScH,  BN * 16 * sizeof(half));    // 2 KB
    pipe.InitBuffer(bScF,  BN * 16 * sizeof(float));   // 4 KB
    pipe.InitBuffer(bC,    BM * BN * sizeof(float));   // 16 KB

    auto ubAF32 = bAF32.Get<float>();
    auto ubAF16 = bAF16.Get<half>();
    auto ubBI8  = bBI8.Get<int8_t>();
    auto ubBF16 = bBF16.Get<half>();
    auto ubBF32 = bBF32.Get<float>();
    auto ubBNd  = bBNd.Get<half>();
    auto ubBNz  = bBNz.Get<half>();
    auto ubScH  = bScH.Get<half>();
    auto ubScF  = bScF.Get<float>();
    auto ubC    = bC.Get<float>();

    for (uint32_t m0 = 0; m0 < M; m0 += BM) {
        const uint32_t mRem = (M - m0 < BM) ? (M - m0) : BM;
        for (uint32_t n0 = 0; n0 < N; n0 += BN) {
            const uint32_t nRem = (N - n0 < BN) ? (N - n0) : BN;
            auto lC = qCO1.template AllocTensor<float>();

            for (uint32_t k0 = 0; k0 < K; k0 += BK) {
                const uint32_t kRem = (K - k0 < BK) ? (K - k0) : BK;
                const uint32_t sc_cnt = kRem / kQ8Block;  // 1 or 2

                // Prologue A: FP32 -> UB Cast(FP16) -> L1 NZ.
                AscendC::Duplicate(ubAF32, 0.0f, BM * BK);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t r = 0; r < mRem; ++r) {
                    AscendC::DataCopyExtParams in_p{1, kRem * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<float> pad_p{true, 0, 0, 0.0f};
                    AscendC::DataCopyPad(ubAF32[r * BK], gA[static_cast<uint64_t>(m0 + r) * K + k0], in_p, pad_p);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_NONE, BM * BK);
                AscendC::PipeBarrier<PIPE_ALL>();

                auto a1 = qA1.template AllocTensor<half>();
                for (uint32_t kb = 0; kb < kB; ++kb) {
                    AscendC::DataCopyParams cp{BM, 1, kB - 1, 0};
                    AscendC::DataCopy(a1[kb * BM * 16], ubAF16[kb * 16], cp);
                }
                qA1.EnQue(a1);

                // Prologue B: Q8_0_PLANAR -> UB dequant(FP32->FP16) -> L1 NZ [kB, nB, 16, 16].
                AscendC::Duplicate(ubBI8.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0), (BN * BK) / 2);
                AscendC::Duplicate(ubScH.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), BN * 16);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t r = 0; r < nRem; ++r) {
                    AscendC::DataCopyExtParams in_qs{1, kRem, 0, 0, 0};
                    AscendC::DataCopyPadExtParams<int8_t> pad_qs{true, 0, 0, static_cast<int8_t>(0)};
                    AscendC::DataCopyPad(ubBI8[r * BK], gQs[static_cast<uint64_t>(n0 + r) * K + k0], in_qs, pad_qs);

                    AscendC::DataCopyExtParams in_sc{1, sc_cnt * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<half> pad_sc{true, 0, 0, static_cast<half>(0)};
                    AscendC::DataCopyPad(ubScH[r * 16], gSc[static_cast<uint64_t>(n0 + r) * n_blocks_k + (k0 / kQ8Block)], in_sc, pad_sc);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(ubBF16, ubBI8, AscendC::RoundMode::CAST_NONE, BN * BK);
                AscendC::Cast(ubScF, ubScH, AscendC::RoundMode::CAST_NONE, BN * 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubBF32, ubBF16, AscendC::RoundMode::CAST_NONE, BN * BK);
                AscendC::PipeBarrier<PIPE_ALL>();

                for (uint32_t r = 0; r < nRem; ++r) {
                    const float s0 = ubScF.GetValue(r * 16 + 0);
                    AscendC::Muls(ubBF32[r * BK], ubBF32[r * BK], s0, kQ8Block);
                    if (sc_cnt > 1) {
                        const float s1 = ubScF.GetValue(r * 16 + 1);
                        AscendC::Muls(ubBF32[r * BK + kQ8Block], ubBF32[r * BK + kQ8Block], s1, kQ8Block);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubBNd, ubBF32, AscendC::RoundMode::CAST_NONE, BN * BK);
                AscendC::PipeBarrier<PIPE_ALL>();

                for (uint32_t kb = 0; kb < kB; ++kb) {
                    AscendC::DataCopyParams cp{BN, 1, kB - 1, 0};
                    AscendC::DataCopy(ubBNz[kb * BN * 16], ubBNd[kb * 16], cp);
                }
                AscendC::PipeBarrier<PIPE_ALL>();

                auto b1 = qB1.template AllocTensor<half>();
                AscendC::DataCopy(b1, ubBNz, BN * BK);
                qB1.EnQue(b1);

                a1 = qA1.template DeQue<half>();
                b1 = qB1.template DeQue<half>();
                auto a2 = qA2.template AllocTensor<half>();
                auto b2 = qB2.template AllocTensor<half>();
                for (uint16_t mi = 0; mi < mB; ++mi) {
                    AscendC::LoadData(a2[mi * kB * 256], a1,
                                      AscendC::LoadData2DParams(mi, kB, mB, 0, 0, false, 0));
                }
                AscendC::LoadData(b2, b1, AscendC::LoadData2DParams(0, kB * nB, 1, 0, 0, false, 0));
                qA2.EnQue(a2);
                qB2.EnQue(b2);
                qA1.FreeTensor(a1);
                qB1.FreeTensor(b1);

                a2 = qA2.template DeQue<half>();
                b2 = qB2.template DeQue<half>();
                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = BK; mp.cmatrixInitVal = (k0 == 0);
                AscendC::Mmad(lC, a2, b2, mp);
                qA2.FreeTensor(a2);
                qB2.FreeTensor(b2);
            }

            qCO1.EnQue(lC);
            lC = qCO1.template DeQue<float>();

            AscendC::FixpipeParams<float> fp;
            fp.cburstNum = nB; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = BN;
            fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
            AscendC::Fixpipe(ubC, lC, fp);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0; r < mRem; ++r) {
                AscendC::DataCopyExtParams out_p{1, nRem * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(gC[static_cast<uint64_t>(m0 + r) * N + n0], ubC[r * BN], out_p);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            qCO1.FreeTensor(lC);
        }
    }
}
