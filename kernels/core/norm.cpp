#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"
#include "vec_math.h"

namespace {

static constexpr uint32_t kFlagHasW        = 1u << 0;
static constexpr uint32_t kFlagHasB        = 1u << 1;
static constexpr uint32_t kFlagHasOutSum   = 1u << 3;

static constexpr uint32_t kMaxFastCols = 4096;

__aicore__ inline bool is_pow2_ge64(uint32_t x) {
    return x >= 64u && x <= 4096u && ((x & (x - 1u)) == 0u);
}

__aicore__ inline void load_f32(const AscendC::LocalTensor<float>& dst,
                                const AscendC::GlobalTensor<float>& src,
                                uint64_t offset, uint32_t count) {
    if ((count % 8u) == 0 && (offset % 8u) == 0) {
        AscendC::DataCopy(dst, src[offset], count);
    } else {
        AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{true, 0, 0, 0.0f};
        AscendC::DataCopyPad(dst, src[offset], p, pad);
    }
}

__aicore__ inline void store_f32(const AscendC::GlobalTensor<float>& dst,
                                 uint64_t offset,
                                 const AscendC::LocalTensor<float>& src,
                                 uint32_t count) {
    if ((count % 8u) == 0 && (offset % 8u) == 0) {
        AscendC::DataCopy(dst[offset], src, count);
    } else {
        AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(dst[offset], src, p);
    }
}

__aicore__ inline float sum_row_f32(const AscendC::LocalTensor<float>& src,
                                    const AscendC::LocalTensor<float>& redA,
                                    const AscendC::LocalTensor<float>& redB,
                                    uint32_t cpad) {
    AscendC::ReduceSum(redA, src, redB, static_cast<int32_t>(cpad));
    AscendC::PipeBarrier<PIPE_ALL>();
    return redA.GetValue(0);
}

// Fast batched row-sum for rn rows x cols where cols is a power of 2 in [64, 4096].
// Outputs row_sums[0..rn-1] contiguously using BlockReduceSum -> PairReduceSum -> WholeReduceSum.
__aicore__ inline void sum_rows_pow2_f32(const AscendC::LocalTensor<float>& row_sums,
                                         const AscendC::LocalTensor<float>& src,
                                         const AscendC::LocalTensor<float>& tmpA,
                                         const AscendC::LocalTensor<float>& tmpB,
                                         uint32_t rn,
                                         uint32_t cols) {
    if (cols == 64u) {
        AscendC::WholeReduceSum(row_sums, src, 64, static_cast<int32_t>(rn), 1, 1, 8);
        return;
    }
    // BlockReduceSum reduces each 8-element block -> 1 float (8x shrinkage).
    const uint32_t total_elems = rn * cols;
    const uint32_t r64 = total_elems / 64u;
    for (uint32_t c0 = 0; c0 < r64; c0 += 240u) {
        const uint32_t cnt = (r64 - c0 < 240u) ? (r64 - c0) : 240u;
        AscendC::BlockReduceSum(tmpA[c0 * 8u], src[c0 * 64u],
                                static_cast<int32_t>(cnt), 64, 1, 1, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();

    uint32_t cur_cols = cols / 8u;
    bool in_a = true;

    while (cur_cols > 64u) {
        const auto& cur = in_a ? tmpA : tmpB;
        const auto& nxt = in_a ? tmpB : tmpA;
        const uint32_t n_elems = rn * cur_cols;
        const uint32_t pr = n_elems / 64u;
        for (uint32_t c0 = 0; c0 < pr; c0 += 240u) {
            const uint32_t cnt = (pr - c0 < 240u) ? (pr - c0) : 240u;
            AscendC::PairReduceSum(nxt[c0 * 32u], cur[c0 * 64u],
                                   static_cast<int32_t>(cnt), 64, 1, 1, 8);
        }
        AscendC::PipeBarrier<PIPE_V>();
        cur_cols /= 2u;
        in_a = !in_a;
    }

    const auto& last = in_a ? tmpA : tmpB;
    if (cur_cols == 64u) {
        AscendC::WholeReduceSum(row_sums, last, 64, static_cast<int32_t>(rn), 1, 1, 8);
    } else if (cur_cols == 32u) {
        AscendC::WholeReduceSum(row_sums, last, 32, static_cast<int32_t>(rn), 1, 1, 4);
    } else if (cur_cols == 16u) {
        AscendC::WholeReduceSum(row_sums, last, 16, static_cast<int32_t>(rn), 1, 1, 2);
    } else {  // cur_cols == 8u
        AscendC::WholeReduceSum(row_sums, last, 8, static_cast<int32_t>(rn), 1, 1, 1);
    }
}

template <bool FUSED_ADD>
__aicore__ inline void rms_norm_impl(const asckit_norm_params_t& p) {
    const uint32_t rows = p.rows;
    const uint32_t cols = p.cols;
    if (rows == 0 || cols == 0) return;

    const bool has_w       = (p.flags & kFlagHasW) != 0;
    const bool has_out_sum = FUSED_ADD && ((p.flags & kFlagHasOutSum) != 0);
    const uint32_t w_rows_raw = (p.flags >> 16);
    const uint32_t w_rows  = (w_rows_raw == 0u) ? 1u : w_rows_raw;
    const float eps        = p.eps;
    const float inv_cols   = 1.0f / static_cast<float>(static_cast<int32_t>(cols));

    AscendC::GlobalTensor<float> gX, gR, gW, gOutN, gOutS;
    const uint64_t total = static_cast<uint64_t>(rows) * cols;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.x)), total);
    gOutN.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_norm)), total);
    if (has_w) gW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.w)), static_cast<uint64_t>(w_rows) * cols);
    if constexpr (FUSED_ADD) {
        gR.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.residual)), total);
        if (has_out_sum) gOutS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_sum)), total);
    }

    // Batched fast path for power-of-2 cols in [64, 4096] (covers Qwen3 128, 1024, 2048, 4096).
    if (is_pow2_ge64(cols)) {
        const uint32_t tile_rn = (16384u / cols > 64u) ? 64u : (16384u / cols);
        const uint32_t max_rn  = (tile_rn < rows) ? tile_rn : rows;
        const uint32_t max_el  = max_rn * cols;
        const uint32_t rn_pad  = asckit::hw::align_up_u32(max_rn, 64u);

        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::VECIN, 2>  qX;
        AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qOut;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bR, bW, bSq, bTmpA, bTmpB, bSum, bInvS, bT1, bT2, bBrcb;

        // UB budget at max_el=16384 (64 KB):
        //   FUSED_ADD=false: 2*64K + 64K + 8K + 4K = ~204 KB <= 248 KB (use 8192 for safety).
        const uint32_t safe_el = (FUSED_ADD ? 4096u : 8192u);
        const uint32_t srn_raw = safe_el / cols;
        const uint32_t srn     = (srn_raw == 0u) ? 1u : ((srn_raw > 64u) ? 64u : srn_raw);
        const uint32_t sel     = srn * cols;
        const uint32_t srn_pad = asckit::hw::align_up_u32(srn, 64u);
        const uint32_t tmp_el  = (sel / 8u < 64u) ? 64u : (sel / 8u);

        const uint32_t w_cap   = (has_w && w_rows > 1u && w_rows <= srn && (srn % w_rows) == 0u &&
                                  (w_rows * cols) <= 8192u) ? w_rows : 1u;

        pipe.InitBuffer(qX,    2, sel * sizeof(float));
        pipe.InitBuffer(qOut,  2, sel * sizeof(float));
        pipe.InitBuffer(bSq,   sel * sizeof(float));
        pipe.InitBuffer(bW,    w_cap * cols * sizeof(float));
        pipe.InitBuffer(bTmpA, tmp_el * sizeof(float));
        pipe.InitBuffer(bTmpB, tmp_el * sizeof(float));
        pipe.InitBuffer(bSum,  srn_pad * sizeof(float));
        pipe.InitBuffer(bInvS, srn_pad * sizeof(float));
        pipe.InitBuffer(bT1,   srn_pad * sizeof(float));
        pipe.InitBuffer(bT2,   srn_pad * sizeof(float));
        pipe.InitBuffer(bBrcb, srn_pad * 8u * sizeof(float));
        if constexpr (FUSED_ADD) {
            pipe.InitBuffer(bR, sel * sizeof(float));
        }

        auto ubW    = bW.Get<float>();
        auto ubSq   = bSq.Get<float>();
        auto ubTmpA = bTmpA.Get<float>();
        auto ubTmpB = bTmpB.Get<float>();
        auto ubSum  = bSum.Get<float>();
        auto ubInvS = bInvS.Get<float>();
        auto ubT1   = bT1.Get<float>();
        auto ubT2   = bT2.Get<float>();
        auto ubBrcb = bBrcb.Get<float>();
        const AscendC::BrcbRepeatParams brcb_p(1, 8);

        if (has_w) {
            AscendC::DataCopy(ubW, gW[0], w_cap * cols);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        (void)max_el; (void)rn_pad;

        for (uint32_t r0 = 0; r0 < rows; r0 += srn) {
            const uint32_t rn  = (rows - r0 < srn) ? (rows - r0) : srn;
            const uint32_t el  = rn * cols;
            const uint64_t off = static_cast<uint64_t>(r0) * cols;

            auto lX = qX.AllocTensor<float>();
            AscendC::DataCopy(lX, gX[off], el);
            if constexpr (FUSED_ADD) {
                AscendC::DataCopy(bR.Get<float>(), gR[off], el);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Add(lX, lX, bR.Get<float>(), el);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (has_out_sum) {
                    AscendC::DataCopy(gOutS[off], lX, el);
                }
            }
            qX.EnQue(lX);
            lX = qX.template DeQue<float>();

            AscendC::Mul(ubSq, lX, lX, el);
            AscendC::PipeBarrier<PIPE_V>();

            sum_rows_pow2_f32(ubSum, ubSq, ubTmpA, ubTmpB, rn, cols);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Muls(ubSum, ubSum, inv_cols, srn_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(ubSum, ubSum, eps, srn_pad);
            AscendC::PipeBarrier<PIPE_V>();
            asckit::vec::rsqrt_nr_f32(ubInvS, ubSum, ubT1, ubT2, srn_pad);
            AscendC::PipeBarrier<PIPE_V>();

            auto lOut = qOut.AllocTensor<float>();
            asckit::vec::mul_row_brc_pow2_f32(lOut, lX, ubInvS, cols, rn);
            if (has_w) {
                AscendC::PipeBarrier<PIPE_V>();
                if (w_cap > 1u) {
                    if (srn == w_cap) {
                        AscendC::Mul(lOut, lOut, ubW, el);
                    } else {
                        for (uint32_t rr = 0u; rr < rn; rr += w_cap) {
                            const uint32_t cnt = (rn - rr < w_cap) ? (rn - rr) : w_cap;
                            AscendC::Mul(lOut[rr * cols], lOut[rr * cols], ubW, cnt * cols);
                        }
                    }
                } else {
                    asckit::vec::mul_row_vec_pow2_f32(lOut, lOut, ubW, cols, rn);
                }
            }
            qOut.EnQue(lOut);
            qX.FreeTensor(lX);

            lOut = qOut.template DeQue<float>();
            AscendC::DataCopy(gOutN[off], lOut, el);
            qOut.FreeTensor(lOut);
        }
        return;
    }

    if (cols <= kMaxFastCols) {
        const uint32_t cpad = asckit::hw::align_up_u32(cols, 64u);
        const uint32_t cols_blk_end = asckit::hw::align_up_u32(cols, 8u);

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bR, bW, bSq, bRedA, bRedB, bInvS, bT1, bT2;
        pipe.InitBuffer(bX,    cpad * sizeof(float));
        pipe.InitBuffer(bSq,   cpad * sizeof(float));
        pipe.InitBuffer(bW,    cpad * sizeof(float));
        pipe.InitBuffer(bRedA, 256 * sizeof(float));
        pipe.InitBuffer(bRedB, cpad * sizeof(float));
        pipe.InitBuffer(bInvS, 64 * sizeof(float));
        pipe.InitBuffer(bT1,   64 * sizeof(float));
        pipe.InitBuffer(bT2,   64 * sizeof(float));
        if constexpr (FUSED_ADD) {
            pipe.InitBuffer(bR, cpad * sizeof(float));
        }

        auto ubX    = bX.Get<float>();
        auto ubSq   = bSq.Get<float>();
        auto ubW    = bW.Get<float>();
        auto ubRedA = bRedA.Get<float>();
        auto ubRedB = bRedB.Get<float>();
        auto ubInvS = bInvS.Get<float>();
        auto ubT1   = bT1.Get<float>();
        auto ubT2   = bT2.Get<float>();

        if (has_w) {
            AscendC::Duplicate(ubW, 0.0f, cpad);
            AscendC::PipeBarrier<PIPE_ALL>();
            load_f32(ubW, gW, 0, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        for (uint32_t r = 0; r < rows; ++r) {
            const uint64_t off = static_cast<uint64_t>(r) * cols;
            if (cols < cpad) {
                AscendC::Duplicate(ubX, 0.0f, cpad);
                if constexpr (FUSED_ADD) AscendC::Duplicate(bR.Get<float>(), 0.0f, cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            load_f32(ubX, gX, off, cols);
            if constexpr (FUSED_ADD) {
                load_f32(bR.Get<float>(), gR, off, cols);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            if (cols < cols_blk_end) {
                for (uint32_t c = cols; c < cols_blk_end; ++c) {
                    ubX.SetValue(c, 0.0f);
                    if constexpr (FUSED_ADD) bR.Get<float>().SetValue(c, 0.0f);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            if constexpr (FUSED_ADD) {
                AscendC::Add(ubX, ubX, bR.Get<float>(), cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (has_out_sum) {
                    store_f32(gOutS, off, ubX, cols);
                }
            }

            AscendC::Mul(ubSq, ubX, ubX, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            const float sum_sq = sum_row_f32(ubSq, ubRedA, ubRedB, cpad);
            const float var    = sum_sq * inv_cols + eps;

            ubRedA.SetValue(0, var);
            AscendC::PipeBarrier<PIPE_ALL>();
            asckit::vec::rsqrt_nr_f32(ubInvS, ubRedA, ubT1, ubT2, 64u);
            AscendC::PipeBarrier<PIPE_ALL>();
            const float rstd = ubInvS.GetValue(0);

            AscendC::Muls(ubSq, ubX, rstd, cpad);
            if (has_w) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubSq, ubSq, ubW, cpad);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            store_f32(gOutN, off, ubSq, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    // Large cols > 4096 fallback: two-pass tiled reduction.
    static constexpr uint32_t kChunk = 4096;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bR, bW, bSq, bRedA, bRedB, bInvS, bT1, bT2;
    pipe.InitBuffer(bX,    kChunk * sizeof(float));
    pipe.InitBuffer(bSq,   kChunk * sizeof(float));
    pipe.InitBuffer(bW,    kChunk * sizeof(float));
    pipe.InitBuffer(bRedA, 256 * sizeof(float));
    pipe.InitBuffer(bRedB, kChunk * sizeof(float));
    pipe.InitBuffer(bInvS, 64 * sizeof(float));
    pipe.InitBuffer(bT1,   64 * sizeof(float));
    pipe.InitBuffer(bT2,   64 * sizeof(float));
    if constexpr (FUSED_ADD) pipe.InitBuffer(bR, kChunk * sizeof(float));

    auto ubX    = bX.Get<float>();
    auto ubSq   = bSq.Get<float>();
    auto ubW    = bW.Get<float>();
    auto ubRedA = bRedA.Get<float>();
    auto ubRedB = bRedB.Get<float>();
    auto ubInvS = bInvS.Get<float>();
    auto ubT1   = bT1.Get<float>();
    auto ubT2   = bT2.Get<float>();

    for (uint32_t r = 0; r < rows; ++r) {
        const uint64_t row_off = static_cast<uint64_t>(r) * cols;
        float sum_sq = 0.0f;
        for (uint32_t c0 = 0; c0 < cols; c0 += kChunk) {
            const uint32_t cnt  = (cols - c0 < kChunk) ? (cols - c0) : kChunk;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            if (cnt < cpad) {
                AscendC::Duplicate(ubX, 0.0f, cpad);
                if constexpr (FUSED_ADD) AscendC::Duplicate(bR.Get<float>(), 0.0f, cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            load_f32(ubX, gX, row_off + c0, cnt);
            if constexpr (FUSED_ADD) load_f32(bR.Get<float>(), gR, row_off + c0, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
            const uint32_t blk_end = asckit::hw::align_up_u32(cnt, 8u);
            if (cnt < blk_end) {
                for (uint32_t i = cnt; i < blk_end; ++i) {
                    ubX.SetValue(i, 0.0f);
                    if constexpr (FUSED_ADD) bR.Get<float>().SetValue(i, 0.0f);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if constexpr (FUSED_ADD) {
                AscendC::Add(ubX, ubX, bR.Get<float>(), cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (has_out_sum) store_f32(gOutS, row_off + c0, ubX, cnt);
            }
            AscendC::Mul(ubSq, ubX, ubX, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            sum_sq += sum_row_f32(ubSq, ubRedA, ubRedB, cpad);
        }

        ubRedA.SetValue(0, sum_sq * inv_cols + eps);
        AscendC::PipeBarrier<PIPE_ALL>();
        asckit::vec::rsqrt_nr_f32(ubInvS, ubRedA, ubT1, ubT2, 64u);
        AscendC::PipeBarrier<PIPE_ALL>();
        const float rstd = ubInvS.GetValue(0);

        for (uint32_t c0 = 0; c0 < cols; c0 += kChunk) {
            const uint32_t cnt  = (cols - c0 < kChunk) ? (cols - c0) : kChunk;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            if constexpr (FUSED_ADD) {
                if (has_out_sum) {
                    load_f32(ubX, gOutS, row_off + c0, cnt);
                } else {
                    load_f32(ubX, gX, row_off + c0, cnt);
                    load_f32(bR.Get<float>(), gR, row_off + c0, cnt);
                }
            } else {
                load_f32(ubX, gX, row_off + c0, cnt);
            }
            if (has_w) load_f32(ubW, gW, c0, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
            if constexpr (FUSED_ADD) {
                if (!has_out_sum) {
                    AscendC::Add(ubX, ubX, bR.Get<float>(), cpad);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            AscendC::Muls(ubSq, ubX, rstd, cpad);
            if (has_w) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubSq, ubSq, ubW, cpad);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            store_f32(gOutN, row_off + c0, ubSq, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_rms_norm_f32(asckit_norm_params_t p) {
    rms_norm_impl<false>(p);
}

extern "C" __global__ __aicore__ void asckit_k_add_rms_norm_f32(asckit_norm_params_t p) {
    rms_norm_impl<true>(p);
}

extern "C" __global__ __aicore__ void asckit_k_sum_rows_f32(asckit_norm_params_t p) {
    const uint32_t rows = p.rows;
    const uint32_t cols = p.cols;
    if (rows == 0u || cols == 0u) return;

    const uint64_t total = static_cast<uint64_t>(rows) * cols;
    AscendC::GlobalTensor<float> gX, gOut;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.x)), total);
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_norm)), rows);

    AscendC::TPipe pipe;
    if (cols == 4u) {
        constexpr uint32_t kTileRows = 1024u;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bA, bS;
        pipe.InitBuffer(bX, kTileRows * 4u * sizeof(float));
        pipe.InitBuffer(bA, kTileRows * 2u * sizeof(float));
        pipe.InitBuffer(bS, kTileRows * sizeof(float));
        auto ubX = bX.Get<float>();
        auto ubA = bA.Get<float>();
        auto ubS = bS.Get<float>();
        for (uint32_t r0 = 0u; r0 < rows; r0 += kTileRows) {
            const uint32_t rn = (rows - r0 < kTileRows) ? (rows - r0) : kTileRows;
            const uint32_t n4 = asckit::hw::align_up_u32(rn * 4u, 64u);
            if (rn * 4u < n4) {
                AscendC::Duplicate(ubX, 0.0f, n4);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            load_f32(ubX, gX, static_cast<uint64_t>(r0) * 4u, rn * 4u);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::PairReduceSum(ubA, ubX, static_cast<int32_t>(n4 / 64u), 64, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            const uint32_t n2 = asckit::hw::align_up_u32(rn * 2u, 64u);
            AscendC::PairReduceSum(ubS, ubA, static_cast<int32_t>(n2 / 64u), 64, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            store_f32(gOut, r0, ubS, rn);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    if (is_pow2_ge64(cols)) {
        const uint32_t kTileElems = 8192u;
        const uint32_t rn_max = (kTileElems / cols > 255u) ? 255u : (kTileElems / cols);
        AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bA, bB, bS;
        pipe.InitBuffer(bX, kTileElems * sizeof(float));
        pipe.InitBuffer(bA, 2048u * sizeof(float));
        pipe.InitBuffer(bB, 2048u * sizeof(float));
        pipe.InitBuffer(bS, 256u * sizeof(float));
        auto ubX = bX.Get<float>();
        auto ubA = bA.Get<float>();
        auto ubB = bB.Get<float>();
        auto ubS = bS.Get<float>();

        for (uint32_t r0 = 0u; r0 < rows; r0 += rn_max) {
            const uint32_t rn = (rows - r0 < rn_max) ? (rows - r0) : rn_max;
            AscendC::DataCopy(ubX, gX[static_cast<uint64_t>(r0) * cols], rn * cols);
            AscendC::PipeBarrier<PIPE_ALL>();
            sum_rows_pow2_f32(ubS, ubX, ubA, ubB, rn, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
            store_f32(gOut, r0, ubS, rn);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    constexpr uint32_t kChunk = 4096u;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bA, bB;
    pipe.InitBuffer(bX, kChunk * sizeof(float));
    pipe.InitBuffer(bA, 512u * sizeof(float));
    pipe.InitBuffer(bB, 512u * sizeof(float));
    auto ubX = bX.Get<float>();
    auto ubA = bA.Get<float>();
    auto ubB = bB.Get<float>();

    for (uint32_t r = 0u; r < rows; ++r) {
        const uint64_t row_off = static_cast<uint64_t>(r) * cols;
        float sum = 0.0f;
        for (uint32_t c0 = 0u; c0 < cols; c0 += kChunk) {
            const uint32_t cnt  = (cols - c0 < kChunk) ? (cols - c0) : kChunk;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            if (cnt < cpad) {
                AscendC::Duplicate(ubX, 0.0f, cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            load_f32(ubX, gX, row_off + c0, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
            const uint32_t blk_end = asckit::hw::align_up_u32(cnt, 8u);
            if (cnt < blk_end) {
                for (uint32_t i = cnt; i < blk_end; ++i) ubX.SetValue(i, 0.0f);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            sum += sum_row_f32(ubX, ubA, ubB, cpad);
        }
        gOut.SetValue(r, sum);
    }
}

// Row-wise L2 normalization (GGML_OP_L2_NORM, FP32):
//   dst[r, c] = x[r, c] / max(sqrt(sum_j x[r, j]^2), eps)
extern "C" __global__ __aicore__ void asckit_k_l2_norm_f32(asckit_norm_params_t p) {
    const uint32_t rows = p.rows;
    const uint32_t cols = p.cols;
    if (rows == 0u || cols == 0u) return;

    const float eps  = p.eps;
    const float eps2 = eps * eps;
    const uint64_t total = static_cast<uint64_t>(rows) * cols;

    AscendC::GlobalTensor<float> gX, gOut;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.x)), total);
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_norm)), total);

    constexpr uint32_t kChunk = 4096u;
    AscendC::TPipe pipe;

    // Fast batched power-of-2 path (e.g. cols == 128 in Qwen3.5/Qwen4 GDN q/k norm!).
    if (is_pow2_ge64(cols)) {
        const uint32_t kTileElems = 8192u;
        const uint32_t rn_max = (kTileElems / cols > 255u) ? 255u : (kTileElems / cols);
        AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bSq, bA, bB, bSc, bT1, bT2;
        pipe.InitBuffer(bX,  kTileElems * sizeof(float));
        pipe.InitBuffer(bSq, kTileElems * sizeof(float));
        pipe.InitBuffer(bA,  2048u * sizeof(float));
        pipe.InitBuffer(bB,  2048u * sizeof(float));
        pipe.InitBuffer(bSc, 256u * sizeof(float));
        pipe.InitBuffer(bT1, 256u * sizeof(float));
        pipe.InitBuffer(bT2, 256u * sizeof(float));
        auto ubX   = bX.Get<float>();
        auto ubSq  = bSq.Get<float>();
        auto ubA   = bA.Get<float>();
        auto ubB   = bB.Get<float>();
        auto ubSc  = bSc.Get<float>();
        auto ubT1  = bT1.Get<float>();
        auto ubT2  = bT2.Get<float>();

        for (uint32_t r0 = 0u; r0 < rows; r0 += rn_max) {
            const uint32_t rn = (rows - r0 < rn_max) ? (rows - r0) : rn_max;
            const uint32_t n  = rn * cols;
            const uint64_t off = static_cast<uint64_t>(r0) * cols;
            AscendC::DataCopy(ubX, gX[off], n);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mul(ubSq, ubX, ubX, n);
            AscendC::PipeBarrier<PIPE_V>();
            sum_rows_pow2_f32(ubSc, ubSq, ubA, ubB, rn, cols);
            const uint32_t rpad = asckit::hw::align_up_u32(rn, 64u);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0u; r < rn; ++r) {
                const float v = ubSc.GetValue(r);
                ubA.SetValue(r, (v > eps2) ? v : eps2);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            asckit::vec::rsqrt_nr_f32(ubSc, ubA, ubT1, ubT2, rpad);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (eps2 == 0.0f) {
                for (uint32_t r = 0u; r < rn; ++r) {
                    if (ubA.GetValue(r) == 0.0f) ubSc.SetValue(r, 0.0f);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            asckit::vec::mul_row_brc_pow2_f32(ubX, ubX, ubSc, cols, rn);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gOut[off], ubX, n);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    // General path: any rows, any cols.
    AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bSq, bRedA, bRedB, bInvS, bT1, bT2;
    pipe.InitBuffer(bX,    kChunk * sizeof(float));
    pipe.InitBuffer(bSq,   kChunk * sizeof(float));
    pipe.InitBuffer(bRedA, 512u * sizeof(float));
    pipe.InitBuffer(bRedB, 512u * sizeof(float));
    pipe.InitBuffer(bInvS, 64u * sizeof(float));
    pipe.InitBuffer(bT1,   64u * sizeof(float));
    pipe.InitBuffer(bT2,   64u * sizeof(float));
    auto ubX    = bX.Get<float>();
    auto ubSq   = bSq.Get<float>();
    auto ubRedA = bRedA.Get<float>();
    auto ubRedB = bRedB.Get<float>();
    auto ubInvS = bInvS.Get<float>();
    auto ubT1   = bT1.Get<float>();
    auto ubT2   = bT2.Get<float>();

    for (uint32_t r = 0u; r < rows; ++r) {
        const uint64_t row_off = static_cast<uint64_t>(r) * cols;
        float sum_sq = 0.0f;
        for (uint32_t c0 = 0u; c0 < cols; c0 += kChunk) {
            const uint32_t cnt  = (cols - c0 < kChunk) ? (cols - c0) : kChunk;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            AscendC::Duplicate(ubX, 0.0f, cpad);
            AscendC::PipeBarrier<PIPE_ALL>();
            load_f32(ubX, gX, row_off + c0, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
            const uint32_t blk_end = asckit::hw::align_up_u32(cnt, 8u);
            if (cnt < blk_end) {
                for (uint32_t i = cnt; i < blk_end; ++i) {
                    ubX.SetValue(i, 0.0f);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::Mul(ubSq, ubX, ubX, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            sum_sq += sum_row_f32(ubSq, ubRedA, ubRedB, cpad);
        }
        const float denom2 = (sum_sq > eps2) ? sum_sq : eps2;
        float scale = 0.0f;
        if (denom2 > 0.0f) {
            ubRedA.SetValue(0, denom2);
            AscendC::PipeBarrier<PIPE_ALL>();
            asckit::vec::rsqrt_nr_f32(ubInvS, ubRedA, ubT1, ubT2, 64u);
            AscendC::PipeBarrier<PIPE_ALL>();
            scale = ubInvS.GetValue(0);
        }
        for (uint32_t c0 = 0u; c0 < cols; c0 += kChunk) {
            const uint32_t cnt  = (cols - c0 < kChunk) ? (cols - c0) : kChunk;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            load_f32(ubX, gX, row_off + c0, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Muls(ubSq, ubX, scale, cpad);
            AscendC::PipeBarrier<PIPE_ALL>();
            store_f32(gOut, row_off + c0, ubSq, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

extern "C" __global__ __aicore__ void asckit_k_layer_norm_f32(asckit_norm_params_t p) {
    const uint32_t rows = p.rows;
    const uint32_t cols = p.cols;
    if (rows == 0 || cols == 0) return;

    const bool has_w = (p.flags & kFlagHasW) != 0;
    const bool has_b = (p.flags & kFlagHasB) != 0;
    const float eps  = p.eps;
    const float inv_cols = 1.0f / static_cast<float>(static_cast<int32_t>(cols));
    const uint64_t total = static_cast<uint64_t>(rows) * cols;

    AscendC::GlobalTensor<float> gX, gW, gB, gOut;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.x)), total);
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_norm)), total);
    if (has_w) gW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.w)), cols);
    if (has_b) gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.b)), cols);

    const uint32_t kBufCols = (cols <= kMaxFastCols) ? cols : kMaxFastCols;
    const uint32_t cpad_max = asckit::hw::align_up_u32(kBufCols, 64u);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bW, bB, bY, bRedA, bRedB, bInvS, bT1, bT2;
    pipe.InitBuffer(bX,    cpad_max * sizeof(float));
    pipe.InitBuffer(bY,    cpad_max * sizeof(float));
    pipe.InitBuffer(bW,    cpad_max * sizeof(float));
    pipe.InitBuffer(bB,    cpad_max * sizeof(float));
    pipe.InitBuffer(bRedA, 256 * sizeof(float));
    pipe.InitBuffer(bRedB, cpad_max * sizeof(float));
    pipe.InitBuffer(bInvS, 64 * sizeof(float));
    pipe.InitBuffer(bT1,   64 * sizeof(float));
    pipe.InitBuffer(bT2,   64 * sizeof(float));

    auto ubX    = bX.Get<float>();
    auto ubY    = bY.Get<float>();
    auto ubW    = bW.Get<float>();
    auto ubB    = bB.Get<float>();
    auto ubRedA = bRedA.Get<float>();
    auto ubRedB = bRedB.Get<float>();
    auto ubInvS = bInvS.Get<float>();
    auto ubT1   = bT1.Get<float>();
    auto ubT2   = bT2.Get<float>();

    if (cols <= kMaxFastCols) {
        const uint32_t cpad = cpad_max;
        const uint32_t blk_end = asckit::hw::align_up_u32(cols, 8u);
        if (has_w) { load_f32(ubW, gW, 0, cols); }
        if (has_b) { load_f32(ubB, gB, 0, cols); }
        if (has_w || has_b) AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t r = 0; r < rows; ++r) {
            const uint64_t off = static_cast<uint64_t>(r) * cols;
            if (cols < cpad) {
                AscendC::Duplicate(ubX, 0.0f, cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            load_f32(ubX, gX, off, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (cols < blk_end) {
                for (uint32_t c = cols; c < blk_end; ++c) ubX.SetValue(c, 0.0f);
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            const float mean = sum_row_f32(ubX, ubRedA, ubRedB, cpad) * inv_cols;
            AscendC::Adds(ubY, ubX, -mean, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (cols < cpad) {
                for (uint32_t c = cols; c < cpad; ++c) ubY.SetValue(c, 0.0f);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::Mul(ubX, ubY, ubY, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            const float var = sum_row_f32(ubX, ubRedA, ubRedB, cpad) * inv_cols + eps;

            ubRedA.SetValue(0, var);
            AscendC::PipeBarrier<PIPE_ALL>();
            asckit::vec::rsqrt_nr_f32(ubInvS, ubRedA, ubT1, ubT2, 64u);
            AscendC::PipeBarrier<PIPE_ALL>();
            const float rstd = ubInvS.GetValue(0);

            AscendC::Muls(ubY, ubY, rstd, cpad);
            if (has_w) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubY, ubY, ubW, cpad);
            }
            if (has_b) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubY, ubY, ubB, cpad);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            store_f32(gOut, off, ubY, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            const uint64_t row_off = static_cast<uint64_t>(r) * cols;
            float sum = 0.0f;
            for (uint32_t c0 = 0; c0 < cols; c0 += kMaxFastCols) {
                const uint32_t cnt  = (cols - c0 < kMaxFastCols) ? (cols - c0) : kMaxFastCols;
                const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
                if (cnt < cpad) { AscendC::Duplicate(ubX, 0.0f, cpad); AscendC::PipeBarrier<PIPE_ALL>(); }
                load_f32(ubX, gX, row_off + c0, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
                const uint32_t blk_end = asckit::hw::align_up_u32(cnt, 8u);
                if (cnt < blk_end) { for (uint32_t c = cnt; c < blk_end; ++c) ubX.SetValue(c, 0.0f); AscendC::PipeBarrier<PIPE_ALL>(); }
                sum += sum_row_f32(ubX, ubRedA, ubRedB, cpad);
            }
            const float mean = sum * inv_cols;

            float sum_sq = 0.0f;
            for (uint32_t c0 = 0; c0 < cols; c0 += kMaxFastCols) {
                const uint32_t cnt  = (cols - c0 < kMaxFastCols) ? (cols - c0) : kMaxFastCols;
                const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
                load_f32(ubX, gX, row_off + c0, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Adds(ubY, ubX, -mean, cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (cnt < cpad) { for (uint32_t c = cnt; c < cpad; ++c) ubY.SetValue(c, 0.0f); AscendC::PipeBarrier<PIPE_ALL>(); }
                AscendC::Mul(ubX, ubY, ubY, cpad);
                AscendC::PipeBarrier<PIPE_V>();
                sum_sq += sum_row_f32(ubX, ubRedA, ubRedB, cpad);
            }
            ubRedA.SetValue(0, sum_sq * inv_cols + eps);
            AscendC::PipeBarrier<PIPE_ALL>();
            asckit::vec::rsqrt_nr_f32(ubInvS, ubRedA, ubT1, ubT2, 64u);
            AscendC::PipeBarrier<PIPE_ALL>();
            const float rstd = ubInvS.GetValue(0);

            for (uint32_t c0 = 0; c0 < cols; c0 += kMaxFastCols) {
                const uint32_t cnt  = (cols - c0 < kMaxFastCols) ? (cols - c0) : kMaxFastCols;
                const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
                load_f32(ubX, gX, row_off + c0, cnt);
                if (has_w) load_f32(ubW, gW, c0, cnt);
                if (has_b) load_f32(ubB, gB, c0, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Adds(ubY, ubX, -mean, cpad);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubY, ubY, rstd, cpad);
                if (has_w) { AscendC::PipeBarrier<PIPE_V>(); AscendC::Mul(ubY, ubY, ubW, cpad); }
                if (has_b) { AscendC::PipeBarrier<PIPE_V>(); AscendC::Add(ubY, ubY, ubB, cpad); }
                AscendC::PipeBarrier<PIPE_ALL>();
                store_f32(gOut, row_off + c0, ubY, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}
