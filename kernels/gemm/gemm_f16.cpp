#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"

namespace {

static constexpr uint32_t kFlagTransA = 1u << 0;
static constexpr uint32_t kFlagTransB = 1u << 1;
static constexpr uint32_t kFlagBIsNz  = 1u << 2;

// Load a row-major tile [rows, cols] (with GM stride `ld`) into UB, zero-padded to [rowsPad, colsPad],
// then scatter into L1 NZ [colsPad/16, rowsPad, 16]. Handles arbitrary odd shapes safely.
template <typename T>
__aicore__ inline void load_tile_to_l1_nz(
    const AscendC::LocalTensor<T>&  l1_dst,
    const AscendC::GlobalTensor<T>& g_src,
    const AscendC::LocalTensor<T>&  ub_nd,
    const AscendC::LocalTensor<T>&  ub_nz,
    uint32_t row0, uint32_t col0,
    uint32_t rows, uint32_t cols,
    uint32_t rows_pad, uint32_t cols_pad,
    uint32_t ld) {
    // Zero full padded UB tile before loading partial data.
    const uint32_t pad_elems = rows_pad * cols_pad;
    AscendC::Duplicate(ub_nd.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), pad_elems);
    AscendC::PipeBarrier<PIPE_ALL>();

    const uint32_t bytes_per_row = cols * sizeof(T);
    const uint32_t block_gap     = (ld - cols) * sizeof(T);
    for (uint32_t r = 0; r < rows; ++r) {
        AscendC::DataCopyExtParams in_p{1, bytes_per_row, 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> pad_p{true, 0, 0, static_cast<T>(0)};
        AscendC::DataCopyPad(ub_nd[r * cols_pad], g_src[(row0 + r) * ld + col0], in_p, pad_p);
    }
    (void)block_gap;
    AscendC::PipeBarrier<PIPE_ALL>();

    // DataCopyPad on dav-m300 may leak trailing bytes inside the last 32B block from GM
    // when bytes_per_row is not 32B-aligned. Explicitly zero [cols, align_up(cols, 16)).
    const uint32_t cols_blk_end = asckit::hw::align_up_u32(cols, 16u);
    if (cols < cols_blk_end) {
        auto ub_u16 = ub_nd.template ReinterpretCast<uint16_t>();
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = cols; c < cols_blk_end; ++c) {
                ub_u16.SetValue(r * cols_pad + c, static_cast<uint16_t>(0));
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Pack ND [rows_pad, cols_pad] -> NZ [cols_pad/16, rows_pad, 16] inside UB (32B aligned blocks).
    const uint32_t c_blocks = cols_pad / 16;
    for (uint32_t cb = 0; cb < c_blocks; ++cb) {
        AscendC::DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(rows_pad);
        cp.blockLen   = 1;  // 16 elems * 2B = 32B = 1 block
        cp.srcStride  = static_cast<uint16_t>((c_blocks - 1));
        cp.dstStride  = 0;
        AscendC::DataCopy(ub_nz[cb * rows_pad * 16], ub_nd[cb * 16], cp);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::DataCopy(l1_dst, ub_nz, pad_elems);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename InT, typename OutT, int BM, int BN, int BK>
__aicore__ inline void gemm_16bit_generic(const asckit_gemm_params_t& p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    const bool transA = (p.flags & kFlagTransA) != 0;
    const bool transB = (p.flags & kFlagTransB) != 0;
    const float alpha = p.alpha;
    const float beta  = p.beta;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 1>  qA1;
    AscendC::TQue<AscendC::QuePosition::B1, 1>  qB1;
    AscendC::TQue<AscendC::QuePosition::A2, 1>  qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 1>  qB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> qCO1;
    AscendC::TBuf<AscendC::TPosition::VECCALC>  bUbNd, bUbNz, bUbC, bUbPrev, bUbOut;

    AscendC::GlobalTensor<InT>  gA, gB;
    AscendC::GlobalTensor<OutT> gC;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(static_cast<uintptr_t>(p.B)), static_cast<uint64_t>(K) * N);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    pipe.InitBuffer(qA1,  1, BM * BK * sizeof(InT));
    pipe.InitBuffer(qB1,  1, BK * BN * sizeof(InT));
    pipe.InitBuffer(qA2,  1, BM * BK * sizeof(InT));
    pipe.InitBuffer(qB2,  1, BK * BN * sizeof(InT));
    pipe.InitBuffer(qCO1, 1, BM * BN * sizeof(float));
    pipe.InitBuffer(bUbNd,   BM * BK * sizeof(InT));
    pipe.InitBuffer(bUbNz,   BM * BK * sizeof(InT));
    pipe.InitBuffer(bUbC,    BM * BN * sizeof(float));
    pipe.InitBuffer(bUbPrev, BM * BN * sizeof(float));
    pipe.InitBuffer(bUbOut,  BM * BN * sizeof(InT));

    auto ubNd   = bUbNd.Get<InT>();
    auto ubNz   = bUbNz.Get<InT>();
    auto ubC    = bUbC.Get<float>();
    auto ubPrev = bUbPrev.Get<float>();
    auto ubOut  = bUbOut.Get<OutT>();

    const uint16_t mB = BM / 16;
    const uint16_t nB = BN / 16;
    const uint16_t kB = BK / 16;

    const bool fast_a = !transA && (K % 16 == 0);
    const bool fast_b = (!transB && (N % 16 == 0)) || (transB && (K % 16 == 0));

    for (uint32_t m0 = 0; m0 < M; m0 += BM) {
        const uint32_t mRem = (M - m0 < static_cast<uint32_t>(BM)) ? (M - m0) : static_cast<uint32_t>(BM);
        for (uint32_t n0 = 0; n0 < N; n0 += BN) {
            const uint32_t nRem = (N - n0 < static_cast<uint32_t>(BN)) ? (N - n0) : static_cast<uint32_t>(BN);
            auto lC = qCO1.template AllocTensor<float>();

            for (uint32_t k0 = 0; k0 < K; k0 += BK) {
                const uint32_t kRem = (K - k0 < static_cast<uint32_t>(BK)) ? (K - k0) : static_cast<uint32_t>(BK);

                auto a1 = qA1.template AllocTensor<InT>();
                if (fast_a && mRem == static_cast<uint32_t>(BM) && kRem == static_cast<uint32_t>(BK)) {
                    AscendC::Nd2NzParams ndA(1, BM, BK, 0, K, BM, 1, 0);
                    AscendC::DataCopy(a1, gA[static_cast<uint64_t>(m0) * K + k0], ndA);
                } else if (!transA) {
                    load_tile_to_l1_nz(a1, gA, ubNd, ubNz, m0, k0, mRem, kRem, BM, BK, K);
                } else {
                    load_tile_to_l1_nz(a1, gA, ubNd, ubNz, k0, m0, kRem, mRem, BK, BM, M);
                }
                qA1.EnQue(a1);

                auto b1 = qB1.template AllocTensor<InT>();
                if (fast_b && nRem == static_cast<uint32_t>(BN) && kRem == static_cast<uint32_t>(BK)) {
                    if (!transB) {
                        AscendC::Nd2NzParams ndB(1, BK, BN, 0, N, BK, 1, 0);
                        AscendC::DataCopy(b1, gB[static_cast<uint64_t>(k0) * N + n0], ndB);
                    } else {
                        AscendC::Nd2NzParams ndB(1, BN, BK, 0, K, BN, 1, 0);
                        AscendC::DataCopy(b1, gB[static_cast<uint64_t>(n0) * K + k0], ndB);
                    }
                } else if (!transB) {
                    load_tile_to_l1_nz(b1, gB, ubNd, ubNz, k0, n0, kRem, nRem, BK, BN, N);
                } else {
                    load_tile_to_l1_nz(b1, gB, ubNd, ubNz, n0, k0, nRem, kRem, BN, BK, K);
                }
                qB1.EnQue(b1);

                a1 = qA1.template DeQue<InT>();
                b1 = qB1.template DeQue<InT>();
                auto a2 = qA2.template AllocTensor<InT>();
                auto b2 = qB2.template AllocTensor<InT>();

                if (!transA) {
                    for (uint16_t mi = 0; mi < mB; ++mi) {
                        AscendC::LoadData2DParams pA(mi, kB, mB, 0, 0, false, 0);
                        AscendC::LoadData(a2[mi * kB * 256], a1, pA);
                    }
                } else {
                    for (uint16_t mi = 0; mi < mB; ++mi) {
                        AscendC::LoadData2DParams pA(0, kB, 1, 0, 0, true, 0);
                        AscendC::LoadData(a2[mi * kB * 256], a1[mi * kB * 256], pA);
                    }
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

                a2 = qA2.template DeQue<InT>();
                b2 = qB2.template DeQue<InT>();
                AscendC::MmadParams mp;
                mp.m = BM;
                mp.n = BN;
                mp.k = BK;
                mp.cmatrixInitVal = (k0 == 0);
                AscendC::Mmad(lC, a2, b2, mp);
                qA2.FreeTensor(a2);
                qB2.FreeTensor(b2);
            }

            qCO1.EnQue(lC);
            lC = qCO1.template DeQue<float>();

            const bool direct_out = (sizeof(OutT) == sizeof(float)) &&
                                    (alpha == 1.0f) && (beta == 0.0f) &&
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
                fp.quantParams.quantPre      = QuantMode_t::NoQuant;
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
                fp.quantParams.quantPre      = QuantMode_t::NoQuant;
                AscendC::Fixpipe(ubC, lC, fp);
                AscendC::PipeBarrier<PIPE_ALL>();

                if (alpha != 1.0f) {
                    AscendC::Muls(ubC, ubC, alpha, BM * BN);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (beta != 0.0f) {
                    if constexpr (sizeof(OutT) == sizeof(float)) {
                        for (uint32_t r = 0; r < mRem; ++r) {
                            AscendC::DataCopyExtParams in_p{1, nRem * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                            AscendC::DataCopyPadExtParams<float> pad_p{true, 0, 0, 0.0f};
                            AscendC::DataCopyPad(ubPrev[r * BN], gC[static_cast<uint64_t>(m0 + r) * N + n0], in_p, pad_p);
                        }
                    } else {
                        auto ubPrevHalf = ubOut.template ReinterpretCast<OutT>();
                        for (uint32_t r = 0; r < mRem; ++r) {
                            AscendC::DataCopyExtParams in_p{1, nRem * static_cast<uint32_t>(sizeof(OutT)), 0, 0, 0};
                            AscendC::DataCopyPadExtParams<OutT> pad_p{true, 0, 0, static_cast<OutT>(0)};
                            AscendC::DataCopyPad(ubPrevHalf[r * BN], gC[static_cast<uint64_t>(m0 + r) * N + n0], in_p, pad_p);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(ubPrev, ubPrevHalf, AscendC::RoundMode::CAST_NONE, BM * BN);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Muls(ubPrev, ubPrev, beta, BM * BN);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubC, ubC, ubPrev, BM * BN);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                if constexpr (sizeof(OutT) == sizeof(float)) {
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t r = 0; r < mRem; ++r) {
                        AscendC::DataCopyExtParams out_p{1, nRem * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                        AscendC::DataCopyPad(gC[static_cast<uint64_t>(m0 + r) * N + n0], ubC[r * BN], out_p);
                    }
                } else {
                    AscendC::Cast(ubOut, ubC, AscendC::RoundMode::CAST_RINT, BM * BN);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t r = 0; r < mRem; ++r) {
                        AscendC::DataCopyExtParams out_p{1, nRem * static_cast<uint32_t>(sizeof(OutT)), 0, 0, 0};
                        AscendC::DataCopyPad(gC[static_cast<uint64_t>(m0 + r) * N + n0], ubOut[r * BN], out_p);
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            qCO1.FreeTensor(lC);
        }
    }
}

// Peak-oriented 128x128x64 path with L1-resident A slab + double-buffered L1 B slab
// (when K <= 1024, TRANS_B=true) + manual SetFlag/WaitFlag ping-pong across
// MTE2, MTE1, Cube, and Fixpipe (double-buffered L0A/L0B/L0C).
// Requires M % 128 == 0, N % 128 == 0, K % 64 == 0, alpha == 1, beta == 0, transA == 0.
template <typename InT, typename OutT, bool TRANS_B, QuantMode_t QMODE, bool B_IS_NZ = false>
__aicore__ inline void gemm_16bit_fast128(const asckit_gemm_params_t& p) {
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr uint16_t mB = BM / 16;   // 8
    constexpr uint16_t nB = BN / 16;   // 8
    constexpr uint16_t kB = BK / 16;   // 4
    const uint32_t M = p.M, N = p.N, K = p.K;

    AscendC::GlobalTensor<InT>  gA, gB;
    AscendC::GlobalTensor<OutT> gC;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(static_cast<uintptr_t>(p.B)), static_cast<uint64_t>(K) * N);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    AscendC::TPipe pipe;

    // L1-resident slab fast path for TRANS_B && K <= 1024:
    //   A_slab = 128 * 1024 * 2B = 256 KB
    //   B_slab[2] = 2 * 128 * 1024 * 2B = 512 KB  (total L1 = 768 KB <= 1 MB)
    //   L0A[2] = 32 KB, L0B[2] = 32 KB, L0C[2] = 128 KB.
    if constexpr (TRANS_B) {
        if (K <= 1024) {
            constexpr uint32_t kMaxSlabK = 1024;
            AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
            AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
            AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
            AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
            AscendC::TBuf<AscendC::TPosition::CO1> bufC;

            pipe.InitBuffer(bufA1, BM * kMaxSlabK * sizeof(InT));
            pipe.InitBuffer(bufB1, 2 * BN * kMaxSlabK * sizeof(InT));
            pipe.InitBuffer(qA2,   2, BM * BK * sizeof(InT));
            pipe.InitBuffer(qB2,   2, BK * BN * sizeof(InT));
            pipe.InitBuffer(bufC,  2 * BM * BN * sizeof(float));

            auto a1     = bufA1.Get<InT>();
            auto b1_all = bufB1.Get<InT>();
            auto c_all  = bufC.Get<float>();

            auto b1_0 = b1_all[0];
            auto b1_1 = b1_all[BN * kMaxSlabK];
            auto c_0  = c_all[0];
            auto c_1  = c_all[BM * BN];

            const uint32_t mTiles = M / BM;
            const uint32_t nTiles = N / BN;
            const uint32_t kTiles = K / BK;

            // Pre-open ping-pong flags for MTE2<->MTE1 (slabs) and FIX<->M (L0C).
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);

            uint32_t global_c_step = 0;

            // N-outer L2-friendly path: when M > 128 and A fits comfortably in 4 MB L2 (<= 2M elems = 4 MB? Use <= 1M elems = 2 MB),
            // keep B[nt] resident in L1 (256 KB) and double-buffer A[mt] (512 KB) with zig-zag mt scan.
            // Cuts DDR B reloads by mTiles (e.g. 4x on pp=512, 8x on 1024^3 -> 1x!).
            const bool n_outer = (M > 128u) && (N >= 128u) && (static_cast<uint64_t>(M) * K <= 1048576ull);

            if (n_outer) {
                // Reinterpret bufA1 (256 KB) as b1_res and bufB1 (512 KB) as a1_db[2].
                auto b1_res = a1;
                auto a1_0   = b1_all[0];
                auto a1_1   = b1_all[BM * kMaxSlabK];

                for (uint32_t nt = 0; nt < nTiles; ++nt) {
                    const uint32_t n0 = nt * BN;
                    // Load entire B[n0:n0+128, 0:K] once per N tile (reused across all mTiles).
                    if constexpr (B_IS_NZ) {
                        AscendC::DataCopy(b1_res, gB[static_cast<uint64_t>(n0) * K], BN * K);
                    } else {
                        AscendC::Nd2NzParams ndB(1, BN, K, 0, K, BN, 1, 0);
                        AscendC::DataCopy(b1_res, gB[static_cast<uint64_t>(n0) * K], ndB);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

                    const uint32_t mt0 = (nt & 1u) ? (mTiles - 1u) : 0u;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                    AscendC::Nd2NzParams ndA0(1, BM, K, 0, K, BM, 1, 0);
                    AscendC::DataCopy(a1_0, gA[static_cast<uint64_t>(mt0 * BM) * K], ndA0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

                    for (uint32_t mi_step = 0; mi_step < mTiles; ++mi_step) {
                        const uint32_t mt   = (nt & 1u) ? (mTiles - 1u - mi_step) : mi_step;
                        const uint32_t m0   = mt * BM;
                        const uint32_t abuf = mi_step & 1u;
                        const event_t  aev  = abuf ? EVENT_ID1 : EVENT_ID0;

                        if (mi_step + 1 < mTiles) {
                            const uint32_t nmt = (nt & 1u) ? (mTiles - 1u - (mi_step + 1u)) : (mi_step + 1u);
                            const uint32_t na  = (mi_step + 1u) & 1u;
                            const event_t  nev = na ? EVENT_ID1 : EVENT_ID0;
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                            AscendC::Nd2NzParams ndAn(1, BM, K, 0, K, BM, 1, 0);
                            AscendC::DataCopy(na ? a1_1 : a1_0,
                                              gA[static_cast<uint64_t>(nmt * BM) * K], ndAn);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                        }

                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(aev);
                        auto a1_cur = abuf ? a1_1 : a1_0;

                        const uint32_t cbuf = global_c_step & 1u;
                        const event_t  cev  = cbuf ? EVENT_ID1 : EVENT_ID0;
                        auto lC = cbuf ? c_1 : c_0;

                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cev);

                        for (uint32_t kt = 0; kt < kTiles; ++kt) {
                            const uint32_t kb0 = kt * kB;
                            auto a2 = qA2.template AllocTensor<InT>();
                            auto b2 = qB2.template AllocTensor<InT>();
                            for (uint16_t mi = 0; mi < mB; ++mi) {
                                AscendC::LoadData2DParams pA(mi, kB, mB, 0, 0, false, 0);
                                AscendC::LoadData(a2[mi * kB * 256], a1_cur[kb0 * BM * 16], pA);
                            }
                            AscendC::LoadData2DParams pB(0, kB * nB, 1, 0, 0, false, 0);
                            AscendC::LoadData(b2, b1_res[kb0 * BN * 16], pB);
                            qA2.EnQue(a2);
                            qB2.EnQue(b2);
                            a2 = qA2.template DeQue<InT>();
                            b2 = qB2.template DeQue<InT>();
                            AscendC::MmadParams mp;
                            mp.m = BM;
                            mp.n = BN;
                            mp.k = BK;
                            mp.cmatrixInitVal = (kt == 0);
                            AscendC::Mmad(lC, a2, b2, mp);
                            qA2.FreeTensor(a2);
                            qB2.FreeTensor(b2);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(aev);
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cev);
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cev);

                        AscendC::FixpipeParams<float> fp;
                        fp.cburstNum = nB;
                        fp.burstLen  = BM * 2;
                        fp.srcStride = 0;
                        fp.dstStride = N;
                        fp.nz2ndParams.nz2ndEn       = true;
                        fp.nz2ndParams.originalNSize = BN;
                        fp.nz2ndParams.ndNum         = 1;
                        fp.quantParams.quantPre      = QMODE;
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
                return;
            }

            for (uint32_t mt = 0; mt < mTiles; ++mt) {
                const uint32_t m0 = mt * BM;
                // Load entire A[m0:m0+128, 0:K] once per M tile (reused across all nTiles).
                AscendC::Nd2NzParams ndA(1, BM, K, 0, K, BM, 1, 0);
                AscendC::DataCopy(a1, gA[static_cast<uint64_t>(m0) * K], ndA);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

                // Prologue: prefetch first B tile in zig-zag order into L1 slot 0.
                const uint32_t nt0 = (mt & 1u) ? (nTiles - 1u) : 0u;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                if constexpr (B_IS_NZ) {
                    AscendC::DataCopy(b1_0, gB[static_cast<uint64_t>(nt0 * BN) * K], BN * K);
                } else {
                    AscendC::Nd2NzParams ndB0(1, BN, K, 0, K, BN, 1, 0);
                    AscendC::DataCopy(b1_0, gB[static_cast<uint64_t>(nt0 * BN) * K], ndB0);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

                for (uint32_t ni = 0; ni < nTiles; ++ni) {
                    const uint32_t nt   = (mt & 1u) ? (nTiles - 1u - ni) : ni;
                    const uint32_t n0   = nt * BN;
                    const uint32_t bbuf = ni & 1u;
                    const event_t  bev  = bbuf ? EVENT_ID1 : EVENT_ID0;

                    if (ni + 1 < nTiles) {
                        const uint32_t nnt = (mt & 1u) ? (nTiles - 1u - (ni + 1u)) : (ni + 1u);
                        const uint32_t nb  = (ni + 1u) & 1u;
                        const event_t  nev = nb ? EVENT_ID1 : EVENT_ID0;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                        if constexpr (B_IS_NZ) {
                            AscendC::DataCopy(nb ? b1_1 : b1_0,
                                              gB[static_cast<uint64_t>(nnt * BN) * K], BN * K);
                        } else {
                            AscendC::Nd2NzParams ndBn(1, BN, K, 0, K, BN, 1, 0);
                            AscendC::DataCopy(nb ? b1_1 : b1_0,
                                              gB[static_cast<uint64_t>(nnt * BN) * K], ndBn);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);
                    auto b1 = bbuf ? b1_1 : b1_0;

                    const uint32_t cbuf = global_c_step & 1u;
                    const event_t  cev  = cbuf ? EVENT_ID1 : EVENT_ID0;
                    auto lC = cbuf ? c_1 : c_0;

                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cev);

                    for (uint32_t kt = 0; kt < kTiles; ++kt) {
                        const uint32_t kb0 = kt * kB;
                        auto a2 = qA2.template AllocTensor<InT>();
                        auto b2 = qB2.template AllocTensor<InT>();
                        for (uint16_t mi = 0; mi < mB; ++mi) {
                            AscendC::LoadData2DParams pA(mi, kB, mB, 0, 0, false, 0);
                            AscendC::LoadData(a2[mi * kB * 256], a1[kb0 * BM * 16], pA);
                        }
                        AscendC::LoadData2DParams pB(0, kB * nB, 1, 0, 0, false, 0);
                        AscendC::LoadData(b2, b1[kb0 * BN * 16], pB);
                        qA2.EnQue(a2);
                        qB2.EnQue(b2);
                        a2 = qA2.template DeQue<InT>();
                        b2 = qB2.template DeQue<InT>();
                        AscendC::MmadParams mp;
                        mp.m = BM;
                        mp.n = BN;
                        mp.k = BK;
                        mp.cmatrixInitVal = (kt == 0);
                        AscendC::Mmad(lC, a2, b2, mp);
                        qA2.FreeTensor(a2);
                        qB2.FreeTensor(b2);
                    }

                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cev);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cev);

                    AscendC::FixpipeParams<float> fp;
                    fp.cburstNum = nB;
                    fp.burstLen  = BM * 2;
                    fp.srcStride = 0;
                    fp.dstStride = N;
                    fp.nz2ndParams.nz2ndEn       = true;
                    fp.nz2ndParams.originalNSize = BN;
                    fp.nz2ndParams.ndNum         = 1;
                    fp.quantParams.quantPre      = QMODE;
                    AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + n0], lC, fp);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cev);
                    ++global_c_step;
                }
                // Wait for last B slab DMA? Already consumed! Wait MTE1->MTE2 before next mTile.
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
            }

            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
            return;
        }
    }

    // Fast L1-slab 1D linear DataCopy path for pre-packed NZ128-slab1024 with K > 1024 (e.g. down_proj K=3072).
    if constexpr (TRANS_B && B_IS_NZ) {
        constexpr uint32_t kSlab = 1024;
        constexpr uint32_t kPerSlab = kSlab / BK;  // 16
        const uint32_t mTiles = M / BM;
        const uint32_t nTiles = N / BN;
        const uint32_t nSlabs = K / kSlab;

        AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
        AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
        AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
        AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
        AscendC::TBuf<AscendC::TPosition::CO1> bufC;
        pipe.InitBuffer(bufA1, BM * kSlab * sizeof(InT));
        pipe.InitBuffer(bufB1, 2 * BN * kSlab * sizeof(InT));
        pipe.InitBuffer(qA2,   2, BM * BK * sizeof(InT));
        pipe.InitBuffer(qB2,   2, BK * BN * sizeof(InT));
        pipe.InitBuffer(bufC,  2 * BM * BN * sizeof(float));

        auto a1     = bufA1.Get<InT>();
        auto b1_all = bufB1.Get<InT>();
        auto b1_0   = b1_all[0];
        auto b1_1   = b1_all[BN * kSlab];
        auto c_all  = bufC.Get<float>();
        auto c_0    = c_all[0];
        auto c_1    = c_all[BM * BN];

        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

        // Fast N-outer / K-slab-outer path for M >= 256: reads every B slab EXACTLY 1x from DDR!
        // Accumulates partial K slabs in L2-resident gC using Fixpipe SetAtomicAdd<float>().
        if constexpr (QMODE == QuantMode_t::NoQuant) {
            if (mTiles > 1u && nSlabs > 1u) {
                constexpr uint32_t kSlabElems = BN * kSlab;
                const uint32_t total_steps = nTiles * nSlabs;
                // Choose ks_outer when A > 4 MB and C <= 4 MB (e.g. 1.7B pp512 down_proj: M=512, N=2048, K=6144),
                // so A[:, ks] (1 MB) and C (4 MB) stay L2-resident while B is streamed once!
                // Otherwise choose nt_outer (A <= 4 MB, C strip [M, 128] = 256 KB stays L2-resident).
                const bool ks_outer = (static_cast<uint64_t>(M) * K > 2097152ull) &&
                                      (static_cast<uint64_t>(M) * N <= 1048576ull);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);

                const uint32_t nt0 = 0u;
                const uint32_t ks0 = 0u;
                const uint64_t b_idx0 = static_cast<uint64_t>(nt0) * nSlabs + ks0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                AscendC::DataCopy(b1_0, gB[b_idx0 * kSlabElems], kSlabElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

                uint32_t global_c_step = 0u;
                bool atomic_on = false;

                for (uint32_t step = 0u; step < total_steps; ++step) {
                    const uint32_t nt  = ks_outer ? (step % nTiles) : (step / nSlabs);
                    const uint32_t ks  = ks_outer ? (step / nTiles) : (step % nSlabs);
                    const uint32_t cur = step & 1u;
                    const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
                    auto b1_cur = cur ? b1_1 : b1_0;

                    const bool want_atomic = (ks > 0u);
                    if (want_atomic != atomic_on) {
                        AscendC::PipeBarrier<PIPE_FIX>();
                        if (want_atomic) {
                            AscendC::SetAtomicAdd<float>();
                        } else {
                            AscendC::SetAtomicNone();
                        }
                        atomic_on = want_atomic;
                    }

                    for (uint32_t mt = 0u; mt < mTiles; ++mt) {
                        const uint32_t m0 = mt * BM;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
                        AscendC::Nd2NzParams ndA(1, BM, kSlab, 0, K, BM, 1, 0);
                        AscendC::DataCopy(a1, gA[static_cast<uint64_t>(m0) * K + ks * kSlab], ndA);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

                        if (mt == 0u && step + 1u < total_steps) {
                            const uint32_t nstep  = step + 1u;
                            const uint32_t nnt    = ks_outer ? (nstep % nTiles) : (nstep / nSlabs);
                            const uint32_t nks    = ks_outer ? (nstep / nTiles) : (nstep % nSlabs);
                            const uint64_t nb_idx = static_cast<uint64_t>(nnt) * nSlabs + nks;
                            const uint32_t nxt    = nstep & 1u;
                            const event_t  nev    = nxt ? EVENT_ID1 : EVENT_ID0;
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                            AscendC::DataCopy(nxt ? b1_1 : b1_0, gB[nb_idx * kSlabElems], kSlabElems);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                        }

                        if (mt == 0u) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

                        const uint32_t cbuf = global_c_step & 1u;
                        const event_t  cev  = cbuf ? EVENT_ID1 : EVENT_ID0;
                        auto lC = cbuf ? c_1 : c_0;
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cev);

                        for (uint32_t lk = 0u; lk < kPerSlab; ++lk) {
                            const uint32_t kb0 = lk * kB;
                            auto a2 = qA2.template AllocTensor<InT>();
                            auto b2 = qB2.template AllocTensor<InT>();
                            for (uint16_t mi = 0; mi < mB; ++mi) {
                                AscendC::LoadData2DParams pA(mi, kB, mB, 0, 0, false, 0);
                                AscendC::LoadData(a2[mi * kB * 256], a1[kb0 * BM * 16], pA);
                            }
                            AscendC::LoadData2DParams pB(0, kB * nB, 1, 0, 0, false, 0);
                            AscendC::LoadData(b2, b1_cur[kb0 * BN * 16], pB);
                            qA2.EnQue(a2);
                            qB2.EnQue(b2);
                            a2 = qA2.template DeQue<InT>();
                            b2 = qB2.template DeQue<InT>();
                            AscendC::MmadParams mp;
                            mp.m = BM; mp.n = BN; mp.k = BK;
                            mp.cmatrixInitVal = (lk == 0u);
                            AscendC::Mmad(lC, a2, b2, mp);
                            qA2.FreeTensor(a2);
                            qB2.FreeTensor(b2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);

                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cev);
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cev);
                        AscendC::FixpipeParams<float> fp;
                        fp.cburstNum = nB; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = N;
                        fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
                        fp.quantParams.quantPre = QMODE;
                        AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + nt * BN], lC, fp);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cev);
                        ++global_c_step;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);
                }

                if (atomic_on) {
                    AscendC::PipeBarrier<PIPE_FIX>();
                    AscendC::SetAtomicNone();
                }
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
                return;
            }
        }

        // Clean mTiles-outer, nTiles-middle, nSlabs-inner loop (1D linear B slabs, zero L0C spill!).
        for (uint32_t mt = 0; mt < mTiles; ++mt) {
            const uint32_t m0 = mt * BM;
            const uint32_t total_steps = nTiles * nSlabs;

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            AscendC::DataCopy(b1_0, gB[0], BN * kSlab);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

            for (uint32_t step = 0; step < total_steps; ++step) {
                const uint32_t nt  = step / nSlabs;
                const uint32_t ks  = step % nSlabs;
                const uint32_t cur = step & 1u;
                const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;

                if (step + 1u < total_steps) {
                    const uint32_t nstep = step + 1u;
                    const uint32_t nxt   = nstep & 1u;
                    const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                    AscendC::DataCopy(nxt ? b1_1 : b1_0,
                                      gB[static_cast<uint64_t>(nstep) * (BN * kSlab)], BN * kSlab);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                }

                // Load A[m0:m0+128, ks*1024:(ks+1)*1024] into a1 (L1).
                AscendC::Nd2NzParams ndA(1, BM, kSlab, 0, K, BM, 1, 0);
                AscendC::DataCopy(a1, gA[static_cast<uint64_t>(m0) * K + ks * kSlab], ndA);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

                const uint32_t cbuf = nt & 1u;
                const event_t  cev  = cbuf ? EVENT_ID1 : EVENT_ID0;
                auto lC = cbuf ? c_1 : c_0;
                if (ks == 0u) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cev);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);
                auto b1_cur = cur ? b1_1 : b1_0;
                for (uint32_t lk = 0; lk < kPerSlab; ++lk) {
                    const uint32_t kb0 = lk * kB;
                    auto a2 = qA2.template AllocTensor<InT>();
                    auto b2 = qB2.template AllocTensor<InT>();
                    for (uint16_t mi = 0; mi < mB; ++mi) {
                        AscendC::LoadData2DParams pA(mi, kB, mB, 0, 0, false, 0);
                        AscendC::LoadData(a2[mi * kB * 256], a1[kb0 * BM * 16], pA);
                    }
                    AscendC::LoadData2DParams pB(0, kB * nB, 1, 0, 0, false, 0);
                    AscendC::LoadData(b2, b1_cur[kb0 * BN * 16], pB);
                    qA2.EnQue(a2);
                    qB2.EnQue(b2);
                    a2 = qA2.template DeQue<InT>();
                    b2 = qB2.template DeQue<InT>();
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
                    fp.cburstNum = nB; fp.burstLen = BM * 2; fp.srcStride = 0; fp.dstStride = N;
                    fp.nz2ndParams.nz2ndEn = true; fp.nz2ndParams.originalNSize = BN; fp.nz2ndParams.ndNum = 1;
                    fp.quantParams.quantPre = QMODE;
                    AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + nt * BN], lC, fp);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cev);
                }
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
        return;
    }

    // Fallback aligned 128x128x64 double-buffered path (non-transB or K > 1024).
    constexpr int BUF = 2;
    AscendC::TQue<AscendC::QuePosition::A1, BUF> qA1;
    AscendC::TQue<AscendC::QuePosition::B1, BUF> qB1;
    AscendC::TQue<AscendC::QuePosition::A2, BUF> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, BUF> qB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 2>  qCO1;

    pipe.InitBuffer(qA1,  BUF, BM * BK * sizeof(InT));
    pipe.InitBuffer(qB1,  BUF, BK * BN * sizeof(InT));
    pipe.InitBuffer(qA2,  BUF, BM * BK * sizeof(InT));
    pipe.InitBuffer(qB2,  BUF, BK * BN * sizeof(InT));
    pipe.InitBuffer(qCO1, 2,   BM * BN * sizeof(float));

    for (uint32_t m0 = 0; m0 < M; m0 += BM) {
        for (uint32_t n0 = 0; n0 < N; n0 += BN) {
            auto lC = qCO1.template AllocTensor<float>();
            for (uint32_t k0 = 0; k0 < K; k0 += BK) {
                auto a1 = qA1.template AllocTensor<InT>();
                auto b1 = qB1.template AllocTensor<InT>();
                AscendC::Nd2NzParams ndA(1, BM, BK, 0, K, BM, 1, 0);
                AscendC::DataCopy(a1, gA[static_cast<uint64_t>(m0) * K + k0], ndA);
                if constexpr (!TRANS_B) {
                    AscendC::Nd2NzParams ndB(1, BK, BN, 0, N, BK, 1, 0);
                    AscendC::DataCopy(b1, gB[static_cast<uint64_t>(k0) * N + n0], ndB);
                } else {
                    AscendC::Nd2NzParams ndB(1, BN, BK, 0, K, BN, 1, 0);
                    AscendC::DataCopy(b1, gB[static_cast<uint64_t>(n0) * K + k0], ndB);
                }
                qA1.EnQue(a1);
                qB1.EnQue(b1);

                a1 = qA1.template DeQue<InT>();
                b1 = qB1.template DeQue<InT>();
                auto a2 = qA2.template AllocTensor<InT>();
                auto b2 = qB2.template AllocTensor<InT>();

                for (uint16_t mi = 0; mi < mB; ++mi) {
                    AscendC::LoadData2DParams pA(mi, kB, mB, 0, 0, false, 0);
                    AscendC::LoadData(a2[mi * kB * 256], a1, pA);
                }
                if constexpr (!TRANS_B) {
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

                a2 = qA2.template DeQue<InT>();
                b2 = qB2.template DeQue<InT>();
                AscendC::MmadParams mp;
                mp.m = BM;
                mp.n = BN;
                mp.k = BK;
                mp.cmatrixInitVal = (k0 == 0);
                AscendC::Mmad(lC, a2, b2, mp);
                qA2.FreeTensor(a2);
                qB2.FreeTensor(b2);
            }
            qCO1.EnQue(lC);
            lC = qCO1.template DeQue<float>();
            AscendC::FixpipeParams<float> fp;
            fp.cburstNum = nB;
            fp.burstLen  = BM * 2;
            fp.srcStride = 0;
            fp.dstStride = N;
            fp.nz2ndParams.nz2ndEn       = true;
            fp.nz2ndParams.originalNSize = BN;
            fp.nz2ndParams.ndNum         = 1;
            fp.quantParams.quantPre      = QMODE;
            AscendC::Fixpipe(gC[static_cast<uint64_t>(m0) * N + n0], lC, fp);
            qCO1.FreeTensor(lC);
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_gemm_f16_f32(asckit_gemm_params_t p) {
    gemm_16bit_generic<half, float, 64, 64, 64>(p);
}

extern "C" __global__ __aicore__ void asckit_k_gemm_f16_f16(asckit_gemm_params_t p) {
    gemm_16bit_generic<half, half, 64, 64, 64>(p);
}

extern "C" __global__ __aicore__ void asckit_k_gemm_f16_f32_fast128(asckit_gemm_params_t p) {
    if ((p.flags & kFlagBIsNz) != 0) {
        gemm_16bit_fast128<half, float, true, QuantMode_t::NoQuant, true>(p);
    } else if ((p.flags & kFlagTransB) != 0) {
        gemm_16bit_fast128<half, float, true, QuantMode_t::NoQuant, false>(p);
    } else {
        gemm_16bit_fast128<half, float, false, QuantMode_t::NoQuant, false>(p);
    }
}

extern "C" __global__ __aicore__ void asckit_k_gemm_f16_f16_fast128(asckit_gemm_params_t p) {
    if ((p.flags & kFlagTransB) != 0) {
        gemm_16bit_fast128<half, half, true, QuantMode_t::F322F16>(p);
    } else {
        gemm_16bit_fast128<half, half, false, QuantMode_t::F322F16>(p);
    }
}

extern "C" __global__ __aicore__ void asckit_k_gemm_bf16_f32(asckit_gemm_params_t p) {
    gemm_16bit_generic<bfloat16_t, float, 64, 64, 64>(p);
}

extern "C" __global__ __aicore__ void asckit_k_gemm_bf16_bf16(asckit_gemm_params_t p) {
    gemm_16bit_generic<bfloat16_t, bfloat16_t, 64, 64, 64>(p);
}
