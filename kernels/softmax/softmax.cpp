#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"
#include "vec_math.h"

namespace {

static constexpr uint32_t kFlagHasMask = 1u << 0;
static constexpr uint32_t kFlagMaskF16 = 1u << 1;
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

__aicore__ inline void load_mask_as_f32(const AscendC::LocalTensor<float>& dst_f32,
                                        const AscendC::LocalTensor<half>&  tmp_f16,
                                        uint64_t mask_addr,
                                        uint64_t offset,
                                        uint32_t count,
                                        uint32_t cpad,
                                        bool mask_is_f16,
                                        uint64_t total_mask_elems) {
    if (mask_is_f16) {
        AscendC::GlobalTensor<half> gM;
        gM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(mask_addr)), total_mask_elems);
        if ((count % 16u) == 0 && (offset % 16u) == 0) {
            AscendC::DataCopy(tmp_f16, gM[offset], count);
        } else {
            AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(count * sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<half> pad{true, 0, 0, static_cast<half>(0)};
            AscendC::DataCopyPad(tmp_f16, gM[offset], p, pad);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(dst_f32, tmp_f16, AscendC::RoundMode::CAST_NONE, cpad);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        AscendC::GlobalTensor<float> gM;
        gM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(mask_addr)), total_mask_elems);
        load_f32(dst_f32, gM, offset, count);
        AscendC::PipeBarrier<PIPE_ALL>();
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

__aicore__ inline void max_rows_pow2_f32(const AscendC::LocalTensor<float>& row_max,
                                         const AscendC::LocalTensor<float>& src,
                                         const AscendC::LocalTensor<float>& tmpA,
                                         uint32_t rn,
                                         uint32_t cols) {
    if (cols == 64u) {
        AscendC::WholeReduceMax(row_max, src, 64, static_cast<int32_t>(rn), 1, 1, 8,
                                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        return;
    }
    const uint32_t chunks = cols / 64u;
    if (chunks < 8u) {
        // cols in {128, 256} -> chunks in {2, 4}.
        // WholeReduceMax srcRepStride unit is 32B (8 floats), so reduce each 64-elem
        // column slice into its own 64-float-aligned lane across all rn rows, then Max.
        const uint32_t rn_pad = asckit::hw::align_up_u32(rn, 64u);
        const int32_t  srs    = static_cast<int32_t>(cols / 8u);
        for (uint32_t c = 0; c < chunks; ++c) {
            AscendC::WholeReduceMax(tmpA[c * rn_pad], src[c * 64u], 64, static_cast<int32_t>(rn), 1, 1, srs,
                                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(row_max, tmpA[0], tmpA[rn_pad], rn);
        for (uint32_t c = 2u; c < chunks; ++c) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max(row_max, row_max, tmpA[c * rn_pad], rn);
        }
        return;
    }
    const uint32_t r64 = rn * chunks;
    for (uint32_t c0 = 0; c0 < r64; c0 += 240u) {
        const uint32_t cnt = (r64 - c0 < 240u) ? (r64 - c0) : 240u;
        AscendC::WholeReduceMax(tmpA[c0], src[c0 * 64u], 64, static_cast<int32_t>(cnt), 1, 1, 8,
                                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
    }
    AscendC::PipeBarrier<PIPE_V>();
    // chunks in {8, 16, 32, 64} -> exact multiple of 8 floats!
    AscendC::WholeReduceMax(row_max, tmpA, static_cast<int32_t>(chunks), static_cast<int32_t>(rn), 1, 1,
                            static_cast<int32_t>(chunks / 8u),
                            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
}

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
        const uint32_t pr = (rn * cur_cols) / 64u;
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
    const int32_t srs = static_cast<int32_t>(cur_cols / 8u);
    AscendC::WholeReduceSum(row_sums, last, static_cast<int32_t>(cur_cols),
                            static_cast<int32_t>(rn), 1, 1, srs);
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_softmax_f32(asckit_softmax_params_t p) {
    const uint32_t rows = p.rows;
    const uint32_t cols = p.cols;
    if (rows == 0 || cols == 0) return;

    const bool has_mask    = (p.flags & kFlagHasMask) != 0;
    const bool mask_is_f16 = (p.flags & kFlagMaskF16) != 0;
    const uint32_t mrows   = (has_mask && p.mask_rows > 0) ? p.mask_rows : 1u;
    const float scale      = p.scale;
    const uint64_t total   = static_cast<uint64_t>(rows) * cols;
    const uint64_t mtotal  = static_cast<uint64_t>(mrows) * cols;

    AscendC::GlobalTensor<float> gX, gD;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.x)), total);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)), total);

    // Batched fast path for power-of-2 cols in [64, 4096] (covers Qwen3 seq=64..4096).
    if (is_pow2_ge64(cols)) {
        const uint32_t safe_el = has_mask ? 8192u : 8192u;
        const uint32_t srn_raw = safe_el / cols;
        const uint32_t srn     = (srn_raw == 0u) ? 1u : ((srn_raw > 64u) ? 64u : srn_raw);
        const uint32_t sel     = srn * cols;
        const uint32_t srn_pad = asckit::hw::align_up_u32(srn, 64u);
        const uint32_t tmp_el  = (sel / 8u < 64u) ? 64u : (sel / 8u);

        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::VECIN, 2>  qX;
        AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qD;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bM, bMH, bTmpA, bTmpB, bMax, bSum, bInvS, bTmp, bBrcb;

        // UB budget: qX=2*32K, qD=2*32K, bM=32K, bMH=16K, bTmpA/B=8K, bBrcb=2K -> ~186 KB <= 248 KB.
        pipe.InitBuffer(qX,    2, sel * sizeof(float));
        pipe.InitBuffer(qD,    2, sel * sizeof(float));
        pipe.InitBuffer(bTmpA, tmp_el * sizeof(float));
        pipe.InitBuffer(bTmpB, tmp_el * sizeof(float));
        pipe.InitBuffer(bMax,  srn_pad * sizeof(float));
        pipe.InitBuffer(bSum,  srn_pad * sizeof(float));
        pipe.InitBuffer(bInvS, srn_pad * sizeof(float));
        pipe.InitBuffer(bTmp,  srn_pad * sizeof(float));
        pipe.InitBuffer(bBrcb, srn_pad * 8u * sizeof(float));
        if (has_mask) {
            pipe.InitBuffer(bM, sel * sizeof(float));
            if (mask_is_f16) pipe.InitBuffer(bMH, sel * sizeof(half));
        }

        auto ubTmpA = bTmpA.Get<float>();
        auto ubTmpB = bTmpB.Get<float>();
        auto ubMax  = bMax.Get<float>();
        auto ubSum  = bSum.Get<float>();
        auto ubInvS = bInvS.Get<float>();
        auto ubTmp  = bTmp.Get<float>();
        auto ubBrcb = bBrcb.Get<float>();
        const AscendC::BrcbRepeatParams brcb_p(1, 8);

        for (uint32_t r0 = 0; r0 < rows; r0 += srn) {
            const uint32_t rn  = (rows - r0 < srn) ? (rows - r0) : srn;
            const uint32_t el  = rn * cols;
            const uint64_t off = static_cast<uint64_t>(r0) * cols;

            auto lX = qX.AllocTensor<float>();
            AscendC::DataCopy(lX, gX[off], el);
            qX.EnQue(lX);
            lX = qX.template DeQue<float>();

            if (scale != 1.0f) {
                AscendC::Muls(lX, lX, scale, el);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (has_mask) {
                auto ubM = bM.Get<float>();
                // Load mask rows matching [r0, r0+rn): contiguous when (r0 % mrows) + rn <= mrows.
                const uint32_t mstart = r0 % mrows;
                if (mrows == 1u) {
                    if (mask_is_f16) {
                        AscendC::GlobalTensor<half> gM;
                        gM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.mask)), mtotal);
                        AscendC::DataCopy(bMH.Get<half>(), gM[0], cols);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(ubM, bMH.Get<half>(), AscendC::RoundMode::CAST_NONE, cols);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        AscendC::GlobalTensor<float> gM;
                        gM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.mask)), mtotal);
                        AscendC::DataCopy(ubM, gM[0], cols);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t i = 0; i < rn; ++i) {
                        AscendC::Add(lX[i * cols], lX[i * cols], ubM, cols);
                    }
                } else if (mstart + rn <= mrows) {
                    if (mask_is_f16) {
                        AscendC::GlobalTensor<half> gM;
                        gM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.mask)), mtotal);
                        AscendC::DataCopy(bMH.Get<half>(), gM[static_cast<uint64_t>(mstart) * cols], el);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(ubM, bMH.Get<half>(), AscendC::RoundMode::CAST_NONE, el);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        AscendC::GlobalTensor<float> gM;
                        gM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.mask)), mtotal);
                        AscendC::DataCopy(ubM, gM[static_cast<uint64_t>(mstart) * cols], el);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    AscendC::Add(lX, lX, ubM, el);
                } else {
                    for (uint32_t i = 0; i < rn; ++i) {
                        const uint64_t moff = static_cast<uint64_t>((r0 + i) % mrows) * cols;
                        if (mask_is_f16) {
                            AscendC::GlobalTensor<half> gM;
                            gM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.mask)), mtotal);
                            AscendC::DataCopy(bMH.Get<half>()[i * cols], gM[moff], cols);
                        } else {
                            AscendC::GlobalTensor<float> gM;
                            gM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.mask)), mtotal);
                            AscendC::DataCopy(ubM[i * cols], gM[moff], cols);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (mask_is_f16) {
                        AscendC::Cast(ubM, bMH.Get<half>(), AscendC::RoundMode::CAST_NONE, el);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Add(lX, lX, ubM, el);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            // 1. Batched row max -> broadcast to 8-float blocks (ZERO GetValue / ZERO PIPE_ALL!)
            max_rows_pow2_f32(ubMax, lX, ubTmpA, rn, cols);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(ubBrcb, ubMax, static_cast<uint8_t>(srn_pad / 8u), brcb_p);
            AscendC::PipeBarrier<PIPE_V>();

            // 2. Subtract row max & single vector Exp across all rn * cols elements!
            auto lD = qD.AllocTensor<float>();
            const uint32_t c_chunks = cols / 64u;
            if (cols <= 1024u) {
                const AscendC::BinaryRepeatParams bp(1, 1, 0,
                                                     static_cast<uint8_t>(cols / 8u),
                                                     static_cast<uint8_t>(cols / 8u), 1);
                for (uint32_t c = 0; c < c_chunks; ++c) {
                    AscendC::Sub(lD[c * 64u], lX[c * 64u], ubBrcb, 64u,
                                 static_cast<uint8_t>(rn), bp);
                }
            } else {
                const AscendC::BinaryRepeatParams bp(1, 1, 0, 8, 8, 0);
                for (uint32_t i = 0; i < rn; ++i) {
                    AscendC::Sub(lD[i * cols], lX[i * cols], ubBrcb[i * 8u], 64u,
                                 static_cast<uint8_t>(c_chunks), bp);
                }
            }
            qX.FreeTensor(lX);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(lD, lD, el);
            AscendC::PipeBarrier<PIPE_V>();

            // 3. Batched row sum + single vector NR reciprocal + Brcb!
            sum_rows_pow2_f32(ubSum, lD, ubTmpA, ubTmpB, rn, cols);
            AscendC::PipeBarrier<PIPE_V>();
            asckit::vec::reciprocal_nr_f32(ubInvS, ubSum, ubTmp, srn_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(ubBrcb, ubInvS, static_cast<uint8_t>(srn_pad / 8u), brcb_p);
            AscendC::PipeBarrier<PIPE_V>();

            // 4. Scale & burst store (ZERO GetValue!)
            if (cols <= 1024u) {
                const AscendC::BinaryRepeatParams bp(1, 1, 0,
                                                     static_cast<uint8_t>(cols / 8u),
                                                     static_cast<uint8_t>(cols / 8u), 1);
                for (uint32_t c = 0; c < c_chunks; ++c) {
                    AscendC::Mul(lD[c * 64u], lD[c * 64u], ubBrcb, 64u,
                                 static_cast<uint8_t>(rn), bp);
                }
            } else {
                const AscendC::BinaryRepeatParams bp(1, 1, 0, 8, 8, 0);
                for (uint32_t i = 0; i < rn; ++i) {
                    AscendC::Mul(lD[i * cols], lD[i * cols], ubBrcb[i * 8u], 64u,
                                 static_cast<uint8_t>(c_chunks), bp);
                }
            }
            qD.EnQue(lD);
            lD = qD.template DeQue<float>();
            AscendC::DataCopy(gD[off], lD, el);
            qD.FreeTensor(lD);
        }
        return;
    }

    const uint32_t kBufCols = (cols <= kMaxFastCols) ? cols : kMaxFastCols;
    const uint32_t cpad_max = asckit::hw::align_up_u32(kBufCols, 64u);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bM, bMH, bY, bRedA, bRedB, bInvS, bTmp;
    pipe.InitBuffer(bX,    cpad_max * sizeof(float));
    pipe.InitBuffer(bY,    cpad_max * sizeof(float));
    pipe.InitBuffer(bRedA, 256 * sizeof(float));
    pipe.InitBuffer(bRedB, cpad_max * sizeof(float));
    pipe.InitBuffer(bInvS, 64 * sizeof(float));
    pipe.InitBuffer(bTmp,  64 * sizeof(float));
    if (has_mask) {
        pipe.InitBuffer(bM, cpad_max * sizeof(float));
        if (mask_is_f16) pipe.InitBuffer(bMH, cpad_max * sizeof(half));
    }

    auto ubX    = bX.Get<float>();
    auto ubY    = bY.Get<float>();
    auto ubRedA = bRedA.Get<float>();
    auto ubRedB = bRedB.Get<float>();
    auto ubInvS = bInvS.Get<float>();
    auto ubTmp  = bTmp.Get<float>();

    if (cols <= kMaxFastCols) {
        const uint32_t cpad = cpad_max;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint64_t off = static_cast<uint64_t>(r) * cols;
            load_f32(ubX, gX, off, cols);
            AscendC::PipeBarrier<PIPE_ALL>();

            if (scale != 1.0f) {
                AscendC::Muls(ubX, ubX, scale, cpad);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (has_mask) {
                auto ubM  = bM.Get<float>();
                auto ubMH = mask_is_f16 ? bMH.Get<half>() : AscendC::LocalTensor<half>();
                const uint64_t moff = static_cast<uint64_t>(r % mrows) * cols;
                load_mask_as_f32(ubM, ubMH, p.mask, moff, cols, cpad, mask_is_f16, mtotal);
                AscendC::Add(ubX, ubX, ubM, cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            if (cols < cpad) {
                for (uint32_t c = cols; c < cpad; ++c) ubX.SetValue(c, -3.402823466e+38f);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::ReduceMax(ubRedA, ubX, ubRedB, static_cast<int32_t>(cpad));
            AscendC::PipeBarrier<PIPE_ALL>();
            const float row_max = ubRedA.GetValue(0);

            AscendC::Adds(ubY, ubX, -row_max, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(ubY, ubY, cpad);
            AscendC::PipeBarrier<PIPE_ALL>();

            if (cols < cpad) {
                for (uint32_t c = cols; c < cpad; ++c) ubY.SetValue(c, 0.0f);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::ReduceSum(ubRedA, ubY, ubRedB, static_cast<int32_t>(cpad));
            AscendC::PipeBarrier<PIPE_ALL>();
            const float sum_exp = ubRedA.GetValue(0);

            ubRedA.SetValue(0, sum_exp);
            AscendC::PipeBarrier<PIPE_ALL>();
            asckit::vec::reciprocal_nr_f32(ubInvS, ubRedA, ubTmp, 64u);
            AscendC::PipeBarrier<PIPE_ALL>();
            const float inv_sum = ubInvS.GetValue(0);

            AscendC::Muls(ubY, ubY, inv_sum, cpad);
            AscendC::PipeBarrier<PIPE_ALL>();
            store_f32(gD, off, ubY, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    // Large cols > 4096: three-pass stable softmax.
    for (uint32_t r = 0; r < rows; ++r) {
        const uint64_t row_off  = static_cast<uint64_t>(r) * cols;
        const uint64_t mrow_off = static_cast<uint64_t>(r % mrows) * cols;
        float row_max = -3.402823466e+38f;

        for (uint32_t c0 = 0; c0 < cols; c0 += kMaxFastCols) {
            const uint32_t cnt  = (cols - c0 < kMaxFastCols) ? (cols - c0) : kMaxFastCols;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            load_f32(ubX, gX, row_off + c0, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (scale != 1.0f) { AscendC::Muls(ubX, ubX, scale, cpad); AscendC::PipeBarrier<PIPE_V>(); }
            if (has_mask) {
                auto ubM  = bM.Get<float>();
                auto ubMH = mask_is_f16 ? bMH.Get<half>() : AscendC::LocalTensor<half>();
                load_mask_as_f32(ubM, ubMH, p.mask, mrow_off + c0, cnt, cpad, mask_is_f16, mtotal);
                AscendC::Add(ubX, ubX, ubM, cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if (cnt < cpad) {
                for (uint32_t c = cnt; c < cpad; ++c) ubX.SetValue(c, -3.402823466e+38f);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::ReduceMax(ubRedA, ubX, ubRedB, static_cast<int32_t>(cpad));
            AscendC::PipeBarrier<PIPE_ALL>();
            const float m = ubRedA.GetValue(0);
            if (m > row_max) row_max = m;
        }

        float sum_exp = 0.0f;
        for (uint32_t c0 = 0; c0 < cols; c0 += kMaxFastCols) {
            const uint32_t cnt  = (cols - c0 < kMaxFastCols) ? (cols - c0) : kMaxFastCols;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            load_f32(ubX, gX, row_off + c0, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (scale != 1.0f) { AscendC::Muls(ubX, ubX, scale, cpad); AscendC::PipeBarrier<PIPE_V>(); }
            if (has_mask) {
                auto ubM  = bM.Get<float>();
                auto ubMH = mask_is_f16 ? bMH.Get<half>() : AscendC::LocalTensor<half>();
                load_mask_as_f32(ubM, ubMH, p.mask, mrow_off + c0, cnt, cpad, mask_is_f16, mtotal);
                AscendC::Add(ubX, ubX, ubM, cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::Adds(ubY, ubX, -row_max, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(ubY, ubY, cpad);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (cnt < cpad) {
                for (uint32_t c = cnt; c < cpad; ++c) ubY.SetValue(c, 0.0f);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::ReduceSum(ubRedA, ubY, ubRedB, static_cast<int32_t>(cpad));
            AscendC::PipeBarrier<PIPE_ALL>();
            sum_exp += ubRedA.GetValue(0);
            store_f32(gD, row_off + c0, ubY, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        ubRedA.SetValue(0, sum_exp);
        AscendC::PipeBarrier<PIPE_ALL>();
        asckit::vec::reciprocal_nr_f32(ubInvS, ubRedA, ubTmp, 64u);
        AscendC::PipeBarrier<PIPE_ALL>();
        const float inv_sum = ubInvS.GetValue(0);

        for (uint32_t c0 = 0; c0 < cols; c0 += kMaxFastCols) {
            const uint32_t cnt  = (cols - c0 < kMaxFastCols) ? (cols - c0) : kMaxFastCols;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            load_f32(ubY, gD, row_off + c0, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Muls(ubY, ubY, inv_sum, cpad);
            AscendC::PipeBarrier<PIPE_ALL>();
            store_f32(gD, row_off + c0, ubY, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}
