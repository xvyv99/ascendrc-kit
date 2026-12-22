#include "kernel_operator.h"
#include "abi_params.h"

namespace {

static constexpr uint32_t kFlagTransA = 1u << 0;
static constexpr uint32_t kFlagTransB = 1u << 1;

// Load a row-major int8 tile [src_rows, src_cols] into UB (zero-padded to [64, 64]),
// optionally transposing into [dst_rows=64, dst_cols=64], then pack into L1 NZ [2, 64, 32] (C0=32).
__aicore__ inline void load_i8_tile_to_l1_nz(
    const AscendC::LocalTensor<int8_t>&  l1_dst,
    const AscendC::GlobalTensor<int8_t>& g_src,
    const AscendC::LocalTensor<int8_t>&  ub_raw,
    const AscendC::LocalTensor<int8_t>&  ub_mat,
    const AscendC::LocalTensor<int8_t>&  ub_nz,
    uint32_t row0, uint32_t col0,
    uint32_t rows, uint32_t cols,
    uint32_t ld,
    bool do_transpose) {
    constexpr uint32_t T = 64;
    AscendC::Duplicate(ub_raw.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0), (T * T) / 2);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t r = 0; r < rows; ++r) {
        AscendC::DataCopyExtParams in_p{1, cols, 0, 0, 0};
        AscendC::DataCopyPadExtParams<int8_t> pad_p{true, 0, 0, static_cast<int8_t>(0)};
        AscendC::DataCopyPad(ub_raw[r * T], g_src[(row0 + r) * ld + col0], in_p, pad_p);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    // Zero trailing bytes in the last 32B block (DataCopyPad may leak GM tail bytes on dav-m300).
    const uint32_t cols_blk_end = (cols + 31u) & ~31u;
    if (cols < cols_blk_end) {
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = cols; c < cols_blk_end; ++c) {
                ub_raw.SetValue(r * T + c, static_cast<int8_t>(0));
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    const AscendC::LocalTensor<int8_t>& src_mat = do_transpose ? ub_mat : ub_raw;
    if (do_transpose) {
        for (uint32_t r = 0; r < T; ++r) {
            for (uint32_t c = 0; c < T; ++c) {
                ub_mat.SetValue(c * T + r, ub_raw.GetValue(r * T + c));
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Pack [64, 64] row-major -> NZ [K/32=2, 64, 32] (32B = 32 int8 per block).
    for (uint32_t cb = 0; cb < 2; ++cb) {
        AscendC::DataCopyParams cp;
        cp.blockCount = T;
        cp.blockLen   = 1;  // 32 int8 = 32B
        cp.srcStride  = 1;  // skip next 32B block
        cp.dstStride  = 0;
        AscendC::DataCopy(ub_nz[cb * T * 32], src_mat[cb * 32], cp);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::DataCopy(l1_dst, ub_nz, T * T);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Output mode: 0 = INT32, 1 = FP32 (single-kernel CO1->UB->Cast->GM), 2 = FP16 (DEQF16).
template <int OUT_MODE>
__aicore__ inline void gemm_i8_impl(const asckit_gemm_params_t& p) {
    constexpr uint32_t BM = 64, BN = 64, BK = 64;
    const uint32_t M = p.M, N = p.N, K = p.K;
    const bool transA = (p.flags & kFlagTransA) != 0;
    const bool transB = (p.flags & kFlagTransB) != 0;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 1>  qA1;
    AscendC::TQue<AscendC::QuePosition::B1, 1>  qB1;
    AscendC::TQue<AscendC::QuePosition::A2, 1>  qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 1>  qB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> qCO1;
    AscendC::TBuf<AscendC::TPosition::VECCALC>  bRaw, bMat, bNz, bCI32, bCF32, bCF16;

    AscendC::GlobalTensor<int8_t> gA, gB;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B)), static_cast<uint64_t>(K) * N);

    pipe.InitBuffer(qA1,  1, BM * BK);
    pipe.InitBuffer(qB1,  1, BN * BK);
    pipe.InitBuffer(qA2,  1, BM * BK);
    pipe.InitBuffer(qB2,  1, BN * BK);
    pipe.InitBuffer(qCO1, 1, BM * BN * sizeof(int32_t));
    pipe.InitBuffer(bRaw,  BM * BK);
    pipe.InitBuffer(bMat,  BM * BK);
    pipe.InitBuffer(bNz,   BM * BK);
    pipe.InitBuffer(bCI32, BM * BN * sizeof(int32_t));
    pipe.InitBuffer(bCF32, BM * BN * sizeof(float));
    pipe.InitBuffer(bCF16, BM * BN * sizeof(half));

    auto ubRaw  = bRaw.Get<int8_t>();
    auto ubMat  = bMat.Get<int8_t>();
    auto ubNz   = bNz.Get<int8_t>();
    auto ubCI32 = bCI32.Get<int32_t>();
    auto ubCF32 = bCF32.Get<float>();
    auto ubCF16 = bCF16.Get<half>();

    const bool fast_a = !transA && (K % 32 == 0);
    const bool fast_b = transB && (K % 32 == 0);

    for (uint32_t m0 = 0; m0 < M; m0 += BM) {
        const uint32_t mRem = (M - m0 < BM) ? (M - m0) : BM;
        for (uint32_t n0 = 0; n0 < N; n0 += BN) {
            const uint32_t nRem = (N - n0 < BN) ? (N - n0) : BN;
            auto lC = qCO1.template AllocTensor<int32_t>();

            for (uint32_t k0 = 0; k0 < K; k0 += BK) {
                const uint32_t kRem = (K - k0 < BK) ? (K - k0) : BK;

                auto a1 = qA1.template AllocTensor<int8_t>();
                if (fast_a && mRem == BM && kRem == BK) {
                    AscendC::Nd2NzParams ndA(1, BM, BK, 0, K, BM, 1, 0);
                    AscendC::DataCopy(a1, gA[static_cast<uint64_t>(m0) * K + k0], ndA);
                } else if (!transA) {
                    load_i8_tile_to_l1_nz(a1, gA, ubRaw, ubMat, ubNz, m0, k0, mRem, kRem, K, false);
                } else {
                    load_i8_tile_to_l1_nz(a1, gA, ubRaw, ubMat, ubNz, k0, m0, kRem, mRem, M, true);
                }
                qA1.EnQue(a1);

                auto b1 = qB1.template AllocTensor<int8_t>();
                if (fast_b && nRem == BN && kRem == BK) {
                    AscendC::Nd2NzParams ndB(1, BN, BK, 0, K, BN, 1, 0);
                    AscendC::DataCopy(b1, gB[static_cast<uint64_t>(n0) * K + k0], ndB);
                } else if (transB) {
                    load_i8_tile_to_l1_nz(b1, gB, ubRaw, ubMat, ubNz, n0, k0, nRem, kRem, K, false);
                } else {
                    load_i8_tile_to_l1_nz(b1, gB, ubRaw, ubMat, ubNz, k0, n0, kRem, nRem, N, true);
                }
                qB1.EnQue(b1);

                a1 = qA1.template DeQue<int8_t>();
                b1 = qB1.template DeQue<int8_t>();
                auto a2 = qA2.template AllocTensor<int8_t>();
                auto b2 = qB2.template AllocTensor<int8_t>();

                for (uint16_t mi = 0; mi < 4; ++mi) {
                    AscendC::LoadData(a2[mi * 2 * 512], a1,
                                      AscendC::LoadData2DParams(mi, 2, 4, 0, 0, false, 0));
                }
                AscendC::LoadData(b2, b1, AscendC::LoadData2DParams(0, 8, 1, 0, 0, false, 0));
                qA2.EnQue(a2);
                qB2.EnQue(b2);
                qA1.FreeTensor(a1);
                qB1.FreeTensor(b1);

                a2 = qA2.template DeQue<int8_t>();
                b2 = qB2.template DeQue<int8_t>();
                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = BK; mp.cmatrixInitVal = (k0 == 0);
                AscendC::Mmad(lC, a2, b2, mp);
                qA2.FreeTensor(a2);
                qB2.FreeTensor(b2);
            }

            qCO1.EnQue(lC);
            lC = qCO1.template DeQue<int32_t>();

            if constexpr (OUT_MODE == 0) {
                AscendC::GlobalTensor<int32_t> gC;
                gC.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);
                if (mRem == BM && nRem == BN && (N % 16 == 0)) {
                    AscendC::FixpipeParams<int32_t> fp;
                    fp.cburstNum = 4; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = N;
                    fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
                    AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + n0], lC, fp);
                } else {
                    AscendC::FixpipeParams<int32_t> fp;
                    fp.cburstNum = 4; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = BN;
                    fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
                    AscendC::Fixpipe(ubCI32, lC, fp);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t r = 0; r < mRem; ++r) {
                        AscendC::DataCopyExtParams out_p{1, nRem * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
                        AscendC::DataCopyPad(gC[static_cast<uint64_t>(m0 + r) * N + n0], ubCI32[r * BN], out_p);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            } else if constexpr (OUT_MODE == 1) {
                // Single-kernel INT8 -> CO1 -> UB -> Cast(I32->F32) -> GM (zero old CastI32ToF32Custom limits).
                AscendC::GlobalTensor<float> gC;
                gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);
                AscendC::FixpipeParams<int32_t> fp;
                fp.cburstNum = 4; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = BN;
                fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
                AscendC::Fixpipe(ubCI32, lC, fp);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(ubCF32, ubCI32, AscendC::RoundMode::CAST_NONE, BM * BN);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t r = 0; r < mRem; ++r) {
                    AscendC::DataCopyExtParams out_p{1, nRem * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                    AscendC::DataCopyPad(gC[static_cast<uint64_t>(m0 + r) * N + n0], ubCF32[r * BN], out_p);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                // Hardware Fixpipe DEQF16 scalar dequantization directly to FP16.
                AscendC::GlobalTensor<half> gC;
                gC.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);
                if (mRem == BM && nRem == BN && (N % 16 == 0)) {
                    AscendC::FixpipeParams<int32_t> fp;
                    fp.cburstNum = 4; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = N;
                    fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
                    fp.quantParams.quantPre  = QuantMode_t::DEQF16;
                    fp.quantParams.deqScalar = static_cast<uint64_t>(p.deq_bits);
                    AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + n0], lC, fp);
                } else {
                    AscendC::FixpipeParams<int32_t> fp;
                    fp.cburstNum = 4; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = BN;
                    fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
                    fp.quantParams.quantPre  = QuantMode_t::DEQF16;
                    fp.quantParams.deqScalar = static_cast<uint64_t>(p.deq_bits);
                    AscendC::Fixpipe(ubCF16, lC, fp);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t r = 0; r < mRem; ++r) {
                        AscendC::DataCopyExtParams out_p{1, nRem * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
                        AscendC::DataCopyPad(gC[static_cast<uint64_t>(m0 + r) * N + n0], ubCF16[r * BN], out_p);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }

            qCO1.FreeTensor(lC);
        }
    }
}

}  // namespace

// Peak-oriented INT8 GEMM (BM=128, BN=128, BK=256) with L1-resident A slab +
// double-buffered L1 B slab (K <= 2048, total L1 = 256+512 = 768 KB <= 1 MB) +
// full ping-pong L0A (64 KB), L0B (64 KB), L0C (128 KB).
// Requires M % 128 == 0, N % 128 == 0, K % 256 == 0, K <= 2048, transA == 0, transB == 1.
extern "C" __global__ __aicore__ void asckit_k_gemm_i8_i32_fast128(asckit_gemm_params_t p) {
    constexpr uint32_t BM = 128, BN = 128, BK = 256;
    constexpr uint16_t mB = BM / 16;    // 8
    constexpr uint16_t nB = BN / 16;    // 8
    constexpr uint16_t kB32 = BK / 32;  // 8
    constexpr uint32_t kMaxSlabK = 2048;

    const uint32_t M = p.M, N = p.N, K = p.K;
    AscendC::GlobalTensor<int8_t>  gA, gB;
    AscendC::GlobalTensor<int32_t> gC;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B)), static_cast<uint64_t>(N) * K);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TBuf<AscendC::TPosition::A2>  bufA2;
    AscendC::TBuf<AscendC::TPosition::B2>  bufB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;

    pipe.InitBuffer(bufA1, BM * kMaxSlabK);
    pipe.InitBuffer(bufB1, 2 * BN * kMaxSlabK);
    pipe.InitBuffer(bufA2, 2 * BM * BK);
    pipe.InitBuffer(bufB2, 2 * BN * BK);
    pipe.InitBuffer(bufC,  2 * BM * BN * sizeof(int32_t));

    auto a1     = bufA1.Get<int8_t>();
    auto b1_all = bufB1.Get<int8_t>();
    auto a2_all = bufA2.Get<int8_t>();
    auto b2_all = bufB2.Get<int8_t>();
    auto c_all  = bufC.Get<int32_t>();

    auto b1_0 = b1_all[0];
    auto b1_1 = b1_all[BN * kMaxSlabK];
    auto a2_0 = a2_all[0];
    auto a2_1 = a2_all[BM * BK];
    auto b2_0 = b2_all[0];
    auto b2_1 = b2_all[BN * BK];
    auto c_0  = c_all[0];
    auto c_1  = c_all[BM * BN];

    const uint32_t mTiles = M / BM;
    const uint32_t nTiles = N / BN;
    const uint32_t kTiles = K / BK;

    // Pre-open ping-pong flags for MTE2<->MTE1 (B slabs) and FIX<->M (L0C).
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);

    uint32_t global_c_step = 0;

    for (uint32_t mt = 0; mt < mTiles; ++mt) {
        const uint32_t m0 = mt * BM;
        AscendC::Nd2NzParams ndA(1, BM, K, 0, K, BM, 1, 0);
        AscendC::DataCopy(a1, gA[static_cast<uint64_t>(m0) * K], ndA);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

        // Prologue: prefetch first B tile in zig-zag order into L1 slot 0.
        const uint32_t nt0 = (mt & 1u) ? (nTiles - 1u) : 0u;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::Nd2NzParams ndB0(1, BN, K, 0, K, BN, 1, 0);
        AscendC::DataCopy(b1_0, gB[static_cast<uint64_t>(nt0 * BN) * K], ndB0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

        for (uint32_t ni = 0; ni < nTiles; ++ni) {
            const uint32_t nt   = (mt & 1u) ? (nTiles - 1u - ni) : ni;
            const uint32_t n0   = nt * BN;
            const uint32_t bbuf = ni & 1u;
            const event_t  bev  = bbuf ? EVENT_ID1 : EVENT_ID0;

            if (ni + 1u < nTiles) {
                const uint32_t nnt = (mt & 1u) ? (nTiles - 1u - (ni + 1u)) : (ni + 1u);
                const uint32_t nb  = (ni + 1u) & 1u;
                const event_t  nev = nb ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                AscendC::Nd2NzParams ndBn(1, BN, K, 0, K, BN, 1, 0);
                AscendC::DataCopy(nb ? b1_1 : b1_0,
                                  gB[static_cast<uint64_t>(nnt * BN) * K], ndBn);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);
            auto b1 = bbuf ? b1_1 : b1_0;

            const uint32_t cbuf = global_c_step & 1u;
            const event_t  cev  = cbuf ? EVENT_ID1 : EVENT_ID0;
            auto lC = cbuf ? c_1 : c_0;

            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cev);

            for (uint32_t kt = 0; kt < kTiles; ++kt) {
                const uint32_t kb0 = kt * kB32;
                for (uint16_t mi = 0; mi < mB; ++mi) {
                    AscendC::LoadData(a2_0[mi * kB32 * 512], a1[kb0 * BM * 32],
                                      AscendC::LoadData2DParams(mi, kB32, mB, 0, 0, false, 0));
                }
                AscendC::LoadData(b2_0, b1[kb0 * BN * 32],
                                  AscendC::LoadData2DParams(0, kB32 * nB, 1, 0, 0, false, 0));
                AscendC::PipeBarrier<PIPE_ALL>();

                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = BK; mp.cmatrixInitVal = (kt == 0);
                AscendC::Mmad(lC, a2_0, b2_0, mp);
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cev);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cev);

            AscendC::FixpipeParams<int32_t> fp;
            fp.cburstNum = nB; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = N;
            fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
            AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + n0], lC, fp);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cev);
            ++global_c_step;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    }

    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
}

extern "C" __global__ __aicore__ void asckit_k_gemm_i8_i32(asckit_gemm_params_t p) {
    gemm_i8_impl<0>(p);
}

extern "C" __global__ __aicore__ void asckit_k_gemm_i8_f32(asckit_gemm_params_t p) {
    gemm_i8_impl<1>(p);
}

extern "C" __global__ __aicore__ void asckit_k_gemm_i8_f16_deq(asckit_gemm_params_t p) {
    gemm_i8_impl<2>(p);
}
