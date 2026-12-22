#include "kernel_operator.h"
#include "abi_params.h"

namespace {

static constexpr uint32_t kQ8Block = 32;

// Fast prefill fused dequant + FP16 Cube GEMM (BM=128, BN=128, BK=64) with N-outer
// L1-resident dequantized B slab: each [128, K] weight tile is loaded via 2D burst DMA
// and dequantized into L1 NZ FP16 ONCE per nTile, then reused across all mTiles.
// Requires M % 128 == 0, N % 128 == 0, K % 64 == 0, K <= 1024.
__aicore__ inline void gemm_q8_fast128(const asckit_q8_gemm_params_t& p) {
    constexpr uint32_t BM = 128, BN = 128, BK = 64;
    constexpr uint16_t mB = BM / 16, nB = BN / 16, kB = BK / 16;
    constexpr uint32_t kMaxSlabK = 1024;
    const uint32_t M = p.M, N = p.N, K = p.K;
    const uint32_t n_blocks_k = K / kQ8Block;
    const uint32_t mTiles = M / BM;
    const uint32_t nTiles = N / BN;
    const uint32_t kTiles = K / BK;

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
    AscendC::TBuf<AscendC::TPosition::A2>  bufA2;
    AscendC::TBuf<AscendC::TPosition::B2>  bufB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bAF32, bAF16, bBI8, bBF16, bBF32, bBNz, bScH, bScF;

    pipe.InitBuffer(bufA1, BM * BK * sizeof(half));           // 16 KB
    pipe.InitBuffer(bufB1, BN * kMaxSlabK * sizeof(half));    // 256 KB
    pipe.InitBuffer(bufA2, BM * BK * sizeof(half));           // 16 KB
    pipe.InitBuffer(bufB2, BN * BK * sizeof(half));           // 16 KB
    pipe.InitBuffer(bufC,  BM * BN * sizeof(float));          // 64 KB

    pipe.InitBuffer(bAF32, BM * BK * sizeof(float));          // 32 KB
    pipe.InitBuffer(bAF16, BM * BK * sizeof(half));           // 16 KB
    pipe.InitBuffer(bBI8,  BN * BK * sizeof(int8_t));         // 8 KB
    pipe.InitBuffer(bBF16, BN * BK * sizeof(half));           // 16 KB
    pipe.InitBuffer(bBF32, BN * BK * sizeof(float));          // 32 KB
    pipe.InitBuffer(bBNz,  BN * BK * sizeof(half));           // 16 KB
    pipe.InitBuffer(bScH,  BN * (kMaxSlabK / 32u) * sizeof(half));   // 8 KB
    pipe.InitBuffer(bScF,  BN * (kMaxSlabK / 32u) * sizeof(float));  // 16 KB
    // Total UB: 144 KB <= 248 KB; Total L1: 272 KB <= 1 MB.

    auto a1     = bufA1.Get<half>();
    auto b1_res = bufB1.Get<half>();
    auto a2     = bufA2.Get<half>();
    auto b2     = bufB2.Get<half>();
    auto lC     = bufC.Get<float>();

    auto ubAF32 = bAF32.Get<float>();
    auto ubAF16 = bAF16.Get<half>();
    auto ubBI8  = bBI8.Get<int8_t>();
    auto ubBF16 = bBF16.Get<half>();
    auto ubBF32 = bBF32.Get<float>();
    auto ubBNz  = bBNz.Get<half>();
    auto ubScH  = bScH.Get<half>();
    auto ubScF  = bScF.Get<float>();

    const uint16_t qs_src_stride = static_cast<uint16_t>((K - BK) / 32u);
    const uint16_t af_src_stride = static_cast<uint16_t>(((K - BK) * 4u) / 32u);

    for (uint32_t nt = 0; nt < nTiles; ++nt) {
        const uint32_t n0 = nt * BN;

        // 1. Load all scales for [n0:n0+128, 0:n_blocks_k] in ONE burst DMA and cast to FP32.
        AscendC::DataCopy(ubScH, gSc[static_cast<uint64_t>(n0) * n_blocks_k], BN * n_blocks_k);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(ubScF, ubScH, AscendC::RoundMode::CAST_NONE, BN * n_blocks_k);
        AscendC::PipeBarrier<PIPE_ALL>();

        // 2. Dequantize B[n0:n0+128, 0:K] -> L1 NZ half slab ONCE per nTile.
        for (uint32_t kt = 0; kt < kTiles; ++kt) {
            const uint32_t k0  = kt * BK;
            const uint32_t kb0 = kt * kB;
            const uint32_t sc_col = k0 / kQ8Block;

            AscendC::DataCopyParams cpQs;
            cpQs.blockCount = BN;
            cpQs.blockLen   = 2;  // 64 int8 = 64B = 2 blocks
            cpQs.srcStride  = qs_src_stride;
            cpQs.dstStride  = 0;
            AscendC::DataCopy(ubBI8, gQs[static_cast<uint64_t>(n0) * K + k0], cpQs);
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::Cast(ubBF16, ubBI8, AscendC::RoundMode::CAST_NONE, BN * BK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubBF32, ubBF16, AscendC::RoundMode::CAST_NONE, BN * BK);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t r = 0; r < BN; ++r) {
                const uint32_t sbase = r * n_blocks_k + sc_col;
                const float s0 = ubScF.GetValue(sbase + 0u);
                const float s1 = ubScF.GetValue(sbase + 1u);
                AscendC::Muls(ubBF32[r * BK],            ubBF32[r * BK],            s0, kQ8Block);
                AscendC::Muls(ubBF32[r * BK + kQ8Block], ubBF32[r * BK + kQ8Block], s1, kQ8Block);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubBF16, ubBF32, AscendC::RoundMode::CAST_NONE, BN * BK);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t kb = 0; kb < kB; ++kb) {
                AscendC::DataCopyParams cp{BN, 1, kB - 1, 0};
                AscendC::DataCopy(ubBNz[kb * BN * 16], ubBF16[kb * 16], cp);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(b1_res[kb0 * BN * 16], ubBNz, BN * BK);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // 3. Multiply dequantized B slab against every M tile (zig-zag for L2 A reuse).
        for (uint32_t mi_step = 0; mi_step < mTiles; ++mi_step) {
            const uint32_t mt = (nt & 1u) ? (mTiles - 1u - mi_step) : mi_step;
            const uint32_t m0 = mt * BM;

            for (uint32_t kt = 0; kt < kTiles; ++kt) {
                const uint32_t k0  = kt * BK;
                const uint32_t kb0 = kt * kB;

                AscendC::DataCopyParams cpA;
                cpA.blockCount = BM;
                cpA.blockLen   = 8;  // 64 float = 256B = 8 blocks
                cpA.srcStride  = af_src_stride;
                cpA.dstStride  = 0;
                AscendC::DataCopy(ubAF32, gA[static_cast<uint64_t>(m0) * K + k0], cpA);
                AscendC::PipeBarrier<PIPE_ALL>();

                AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_NONE, BM * BK);
                AscendC::PipeBarrier<PIPE_ALL>();

                for (uint32_t kb = 0; kb < kB; ++kb) {
                    AscendC::DataCopyParams cp{BM, 1, kB - 1, 0};
                    AscendC::DataCopy(a1[kb * BM * 16], ubAF16[kb * 16], cp);
                }
                AscendC::PipeBarrier<PIPE_ALL>();

                for (uint16_t mi = 0; mi < mB; ++mi) {
                    AscendC::LoadData(a2[mi * kB * 256], a1,
                                      AscendC::LoadData2DParams(mi, kB, mB, 0, 0, false, 0));
                }
                AscendC::LoadData(b2, b1_res[kb0 * BN * 16],
                                  AscendC::LoadData2DParams(0, kB * nB, 1, 0, 0, false, 0));
                AscendC::PipeBarrier<PIPE_ALL>();

                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = BK; mp.cmatrixInitVal = (kt == 0);
                AscendC::Mmad(lC, a2, b2, mp);
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            AscendC::FixpipeParams<float> fp;
            fp.cburstNum = nB; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = N;
            fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
            fp.quantParams.quantPre = QuantMode_t::NoQuant;
            AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + n0], lC, fp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

}  // namespace

// Prefill fused dequant + FP16 Cube GEMM for planar Q8_0 weights.
extern "C" __global__ __aicore__ void asckit_k_gemm_q8_0_planar(asckit_q8_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0 || N == 0 || K == 0) {
        return;
    }

    if ((M % 128u == 0) && (N % 128u == 0) && (K % 64u == 0) && (K <= 1024u)) {
        gemm_q8_fast128(p);
        return;
    }

    constexpr uint32_t BM = 64, BN = 64, BK = 64;
    constexpr uint16_t mB = BM / 16, nB = BN / 16, kB = BK / 16;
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

    pipe.InitBuffer(bAF32, BM * BK * sizeof(float));
    pipe.InitBuffer(bAF16, BM * BK * sizeof(half));
    pipe.InitBuffer(bBI8,  BN * BK * sizeof(int8_t));
    pipe.InitBuffer(bBF16, BN * BK * sizeof(half));
    pipe.InitBuffer(bBF32, BN * BK * sizeof(float));
    pipe.InitBuffer(bBNd,  BN * BK * sizeof(half));
    pipe.InitBuffer(bBNz,  BN * BK * sizeof(half));
    pipe.InitBuffer(bScH,  BN * 16 * sizeof(half));
    pipe.InitBuffer(bScF,  BN * 16 * sizeof(float));
    pipe.InitBuffer(bC,    BM * BN * sizeof(float));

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
                const uint32_t sc_cnt = kRem / kQ8Block;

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
