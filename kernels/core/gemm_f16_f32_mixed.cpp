#include "kernel_operator.h"
#include "abi_params.h"

namespace {

static constexpr uint32_t kFlagTransB = 1u << 1;

// Fused prologue GEMM: A (FP32 [M, K]) -> UB Cast(FP16) -> L1 (NZ) -> Mmad(B FP16) -> C (FP32 [M, N]).
// Zero intermediate GM allocation or roundtrip.
template <int BM, int BN, int BK>
__aicore__ inline void gemm_f16_f32_mixed_impl(const asckit_gemm_params_t& p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    const bool transB = (p.flags & kFlagTransB) != 0;
    const float alpha = p.alpha;
    const float beta  = p.beta;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 1>  qA1;
    AscendC::TQue<AscendC::QuePosition::B1, 1>  qB1;
    AscendC::TQue<AscendC::QuePosition::A2, 1>  qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 1>  qB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> qCO1;
    AscendC::TBuf<AscendC::TPosition::VECCALC>  bAF32, bAF16, bBNd, bBNz, bC, bPrev;

    AscendC::GlobalTensor<float> gA, gC;
    AscendC::GlobalTensor<half>  gB;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B)),  static_cast<uint64_t>(K) * N);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    pipe.InitBuffer(qA1,  1, BM * BK * sizeof(half));
    pipe.InitBuffer(qB1,  1, BK * BN * sizeof(half));
    pipe.InitBuffer(qA2,  1, BM * BK * sizeof(half));
    pipe.InitBuffer(qB2,  1, BK * BN * sizeof(half));
    pipe.InitBuffer(qCO1, 1, BM * BN * sizeof(float));

    pipe.InitBuffer(bAF32, BM * BK * sizeof(float));   // 16 KB
    pipe.InitBuffer(bAF16, BM * BK * sizeof(half));    // 8 KB
    pipe.InitBuffer(bBNd,  BN * BK * sizeof(half));    // 8 KB
    pipe.InitBuffer(bBNz,  BN * BK * sizeof(half));    // 8 KB
    pipe.InitBuffer(bC,    BM * BN * sizeof(float));   // 16 KB
    pipe.InitBuffer(bPrev, BM * BN * sizeof(float));   // 16 KB

    auto ubAF32 = bAF32.Get<float>();
    auto ubAF16 = bAF16.Get<half>();
    auto ubBNd  = bBNd.Get<half>();
    auto ubBNz  = bBNz.Get<half>();
    auto ubC    = bC.Get<float>();
    auto ubPrev = bPrev.Get<float>();

    constexpr uint16_t mB = BM / 16;
    constexpr uint16_t nB = BN / 16;
    constexpr uint16_t kB = BK / 16;
    const bool fast_b = (!transB && (N % 16 == 0)) || (transB && (K % 16 == 0));

    for (uint32_t m0 = 0; m0 < M; m0 += BM) {
        const uint32_t mRem = (M - m0 < static_cast<uint32_t>(BM)) ? (M - m0) : static_cast<uint32_t>(BM);
        for (uint32_t n0 = 0; n0 < N; n0 += BN) {
            const uint32_t nRem = (N - n0 < static_cast<uint32_t>(BN)) ? (N - n0) : static_cast<uint32_t>(BN);
            auto lC = qCO1.template AllocTensor<float>();

            for (uint32_t k0 = 0; k0 < K; k0 += BK) {
                const uint32_t kRem = (K - k0 < static_cast<uint32_t>(BK)) ? (K - k0) : static_cast<uint32_t>(BK);

                // Prologue fusion: A(F32 GM) -> UB(F32) -> Cast(F16) -> UB->L1(NZ).
                AscendC::Duplicate(ubAF32, 0.0f, BM * BK);
                AscendC::PipeBarrier<PIPE_ALL>();
                const uint32_t row_bytes_a = kRem * static_cast<uint32_t>(sizeof(float));
                for (uint32_t r = 0; r < mRem; ++r) {
                    AscendC::DataCopyExtParams in_p{1, row_bytes_a, 0, 0, 0};
                    AscendC::DataCopyPadExtParams<float> pad_p{true, 0, 0, 0.0f};
                    AscendC::DataCopyPad(ubAF32[r * BK], gA[static_cast<uint64_t>(m0 + r) * K + k0], in_p, pad_p);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                const uint32_t k_f32_end = (kRem + 7u) & ~7u;
                if (kRem < k_f32_end) {
                    for (uint32_t r = 0; r < mRem; ++r) {
                        for (uint32_t c = kRem; c < k_f32_end; ++c) {
                            ubAF32.SetValue(r * BK + c, 0.0f);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_NONE, BM * BK);
                AscendC::PipeBarrier<PIPE_ALL>();

                auto a1 = qA1.template AllocTensor<half>();
                for (uint32_t kb = 0; kb < kB; ++kb) {
                    AscendC::DataCopyParams cp;
                    cp.blockCount = BM;
                    cp.blockLen   = 1;
                    cp.srcStride  = kB - 1;
                    cp.dstStride  = 0;
                    AscendC::DataCopy(a1[kb * BM * 16], ubAF16[kb * 16], cp);
                }
                qA1.EnQue(a1);

                // Load B(F16) -> L1(NZ).
                auto b1 = qB1.template AllocTensor<half>();
                if (fast_b && nRem == static_cast<uint32_t>(BN) && kRem == static_cast<uint32_t>(BK)) {
                    if (!transB) {
                        AscendC::Nd2NzParams ndB(1, BK, BN, 0, N, BK, 1, 0);
                        AscendC::DataCopy(b1, gB[static_cast<uint64_t>(k0) * N + n0], ndB);
                    } else {
                        AscendC::Nd2NzParams ndB(1, BN, BK, 0, K, BN, 1, 0);
                        AscendC::DataCopy(b1, gB[static_cast<uint64_t>(n0) * K + k0], ndB);
                    }
                } else {
                    const uint32_t rows = transB ? nRem : kRem;
                    const uint32_t cols = transB ? kRem : nRem;
                    const uint32_t ld   = transB ? K : N;
                    const uint32_t r0   = transB ? n0 : k0;
                    const uint32_t c0   = transB ? k0 : n0;
                    AscendC::Duplicate(ubBNd.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), BN * BK);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t r = 0; r < rows; ++r) {
                        AscendC::DataCopyExtParams in_p{1, cols * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
                        AscendC::DataCopyPadExtParams<half> pad_p{true, 0, 0, static_cast<half>(0)};
                        AscendC::DataCopyPad(ubBNd[r * 64], gB[static_cast<uint64_t>(r0 + r) * ld + c0], in_p, pad_p);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const uint32_t c_f16_end = (cols + 15u) & ~15u;
                    if (cols < c_f16_end) {
                        auto ub_u16 = ubBNd.template ReinterpretCast<uint16_t>();
                        for (uint32_t r = 0; r < rows; ++r) {
                            for (uint32_t c = cols; c < c_f16_end; ++c) {
                                ub_u16.SetValue(r * 64 + c, static_cast<uint16_t>(0));
                            }
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t cb = 0; cb < 4; ++cb) {
                        AscendC::DataCopyParams cp;
                        cp.blockCount = 64;
                        cp.blockLen   = 1;
                        cp.srcStride  = 3;
                        cp.dstStride  = 0;
                        AscendC::DataCopy(ubBNz[cb * 64 * 16], ubBNd[cb * 16], cp);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(b1, ubBNz, BN * BK);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                qB1.EnQue(b1);

                a1 = qA1.template DeQue<half>();
                b1 = qB1.template DeQue<half>();
                auto a2 = qA2.template AllocTensor<half>();
                auto b2 = qB2.template AllocTensor<half>();
                for (uint16_t mi = 0; mi < mB; ++mi) {
                    AscendC::LoadData2DParams pA(mi, kB, mB, 0, 0, false, 0);
                    AscendC::LoadData(a2[mi * kB * 256], a1, pA);
                }
                if (!transB) {
                    for (uint16_t ki = 0; ki < kB; ++ki) {
                        AscendC::LoadData2DParams pB(ki, nB, kB, 0, 0, true, 0);
                        AscendC::LoadData(b2[ki * nB * 256], b1, pB);
                    }
                } else {
                    AscendC::LoadData2DParams pB(0, kB * nB, 1, 0, 0, false, 0);
                    AscendC::LoadData(b2, b1, pB);
                }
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

            const bool direct_out = (alpha == 1.0f) && (beta == 0.0f) &&
                                    (mRem == static_cast<uint32_t>(BM)) &&
                                    (nRem == static_cast<uint32_t>(BN)) &&
                                    (N % 16 == 0);
            if (direct_out) {
                AscendC::FixpipeParams<float> fp;
                fp.cburstNum = nB;
                fp.burstLen  = BM * 2;
                fp.srcStride = 0;
                fp.dstStride = N;
                fp.nz2ndParams.nz2ndEn       = true;
                fp.nz2ndParams.originalNSize = BN;
                fp.nz2ndParams.ndNum         = 1;
                AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + n0], lC, fp);
            } else {
                AscendC::FixpipeParams<float> fp;
                fp.cburstNum = nB;
                fp.burstLen  = BM * 2;
                fp.srcStride = 0;
                fp.dstStride = BN;
                fp.nz2ndParams.nz2ndEn       = true;
                fp.nz2ndParams.originalNSize = BN;
                fp.nz2ndParams.ndNum         = 1;
                AscendC::Fixpipe(ubC, lC, fp);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (alpha != 1.0f) {
                    AscendC::Muls(ubC, ubC, alpha, BM * BN);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (beta != 0.0f) {
                    for (uint32_t r = 0; r < mRem; ++r) {
                        AscendC::DataCopyExtParams in_p{1, nRem * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                        AscendC::DataCopyPadExtParams<float> pad_p{true, 0, 0, 0.0f};
                        AscendC::DataCopyPad(ubPrev[r * BN], gC[static_cast<uint64_t>(m0 + r) * N + n0], in_p, pad_p);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Muls(ubPrev, ubPrev, beta, BM * BN);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubC, ubC, ubPrev, BM * BN);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                for (uint32_t r = 0; r < mRem; ++r) {
                    AscendC::DataCopyExtParams out_p{1, nRem * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                    AscendC::DataCopyPad(gC[static_cast<uint64_t>(m0 + r) * N + n0], ubC[r * BN], out_p);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            qCO1.FreeTensor(lC);
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_gemm_f16_f32_mixed(asckit_gemm_params_t p) {
    gemm_f16_f32_mixed_impl<64, 64, 64>(p);
}
