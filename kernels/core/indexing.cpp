#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"

namespace {

static constexpr uint32_t kRowChunk = 4096;
static constexpr uint32_t kQ8Block  = 32;

__aicore__ inline int64_t read_idx(uint64_t idx_addr, uint32_t i, bool is_i64) {
    if (is_i64) {
        return reinterpret_cast<__gm__ int64_t*>(static_cast<uintptr_t>(idx_addr))[i];
    }
    return static_cast<int64_t>(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(idx_addr))[i]);
}

template <typename T>
__aicore__ inline void copy_row_pipelined(const AscendC::GlobalTensor<T>& g_src,
                                          uint64_t src_off,
                                          const AscendC::GlobalTensor<T>& g_dst,
                                          uint64_t dst_off,
                                          AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2>& qCopy,
                                          uint32_t cols) {
    constexpr uint32_t kAlignElems = 32u / sizeof(T);
    for (uint32_t c0 = 0; c0 < cols; c0 += kRowChunk) {
        const uint32_t cnt = (cols - c0 < kRowChunk) ? (cols - c0) : kRowChunk;
        const bool aligned = ((cnt % kAlignElems) == 0) &&
                             (((src_off + c0) * sizeof(T)) % 32u == 0) &&
                             (((dst_off + c0) * sizeof(T)) % 32u == 0);
        auto ub = qCopy.template AllocTensor<T>();
        if (aligned) {
            AscendC::DataCopy(ub, g_src[src_off + c0], cnt);
            qCopy.EnQue(ub);
            ub = qCopy.template DeQue<T>();
            AscendC::DataCopy(g_dst[dst_off + c0], ub, cnt);
            qCopy.FreeTensor(ub);
        } else {
            AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<T> pad{true, 0, 0, static_cast<T>(0)};
            AscendC::DataCopyPad(ub, g_src[src_off + c0], p, pad);
            qCopy.EnQue(ub);
            ub = qCopy.template DeQue<T>();
            AscendC::DataCopyPad(g_dst[dst_off + c0], ub, p);
            qCopy.FreeTensor(ub);
        }
    }
}

template <typename T>
__aicore__ inline void get_rows_impl(const asckit_rows_params_t& p) {
    if (p.n_idx == 0 || p.cols == 0) return;
    const bool is_i64 = p.idx_is_i64 != 0;

    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> qCopy;
    pipe.InitBuffer(qCopy, 2, kRowChunk * sizeof(T));

    const uint32_t src_stride = (p.reserved != 0u) ? p.reserved : p.cols;
    AscendC::GlobalTensor<T> gS, gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.src)),
                       static_cast<uint64_t>(p.src_rows) * src_stride);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)),
                       static_cast<uint64_t>(p.n_idx) * p.cols);

    for (uint32_t i = 0; i < p.n_idx; ++i) {
        const int64_t row = read_idx(p.idx, i, is_i64);
        copy_row_pipelined(gS, static_cast<uint64_t>(row) * src_stride,
                           gD, static_cast<uint64_t>(i) * p.cols, qCopy, p.cols);
    }
}

template <typename T>
__aicore__ inline void set_rows_impl(const asckit_rows_params_t& p) {
    if (p.n_idx == 0 || p.cols == 0) return;
    const bool is_i64 = p.idx_is_i64 != 0;

    AscendC::GlobalTensor<T> gS, gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.src)),
                       static_cast<uint64_t>(p.n_idx) * p.cols);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)),
                       static_cast<uint64_t>(p.dst_rows) * p.cols);

    // Fast path for cols == 1 (used heavily by llama.cpp transposed V KV-cache updates):
    // 1) Detect regular 2D transpose idx[t * S + d] = pos0 + d * row_stride + t (T >= 2),
    //    tile [TB, SB] in UB, and emit contiguous TB*sizeof(T) bursts (30-50x faster!).
    // 2) Fallback: burst-load src & idx into UB and scatter directly to GM.
    if (p.cols == 1u) {
        __gm__ T* dst_gm = reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst));
        if (is_i64 && p.n_idx >= 128u) {
            const __gm__ int64_t* idx_gm = reinterpret_cast<const __gm__ int64_t*>(static_cast<uintptr_t>(p.idx));
            const int64_t pos0 = idx_gm[0];
            const int64_t row_stride = idx_gm[1] - pos0;
            uint32_t S = 0;
            if (row_stride > 0) {
                const uint32_t lim = (p.n_idx < 4096u) ? p.n_idx : 4096u;
                for (uint32_t k = 1u; k < lim; ++k) {
                    if (idx_gm[k] == pos0 + 1) {
                        S = k;
                        break;
                    }
                }
            }
            if (S >= 16u && (p.n_idx % S) == 0u) {
                const uint32_t T_len = p.n_idx / S;
                bool ok = (T_len >= 2u) && (pos0 >= 0) &&
                          (pos0 + static_cast<int64_t>(S - 1u) * row_stride + static_cast<int64_t>(T_len - 1u) < 0x7fffffffll);
                if (ok && (S % 16u) == 0u && S <= 2048u) {
                    // Fast double-buffered vectorized index verification:
                    // checks (idx[t, d] - idx[0, d]) == t for all t in [1, T_len) using a SINGLE
                    // ReduceSum + GetValue(0) at the end (no per-row PIPE_ALL/scalar stall!).
                    const uint32_t row_i32 = S * 2u;
                    AscendC::TPipe vpipe;
                    AscendC::TQue<AscendC::QuePosition::VECIN, 2> qIdx;
                    AscendC::TBuf<AscendC::TPosition::VECCALC> bRow0, bDiff, bAbs, bAcc, bOne, bCur, bRed, bWork;
                    vpipe.InitBuffer(qIdx,  2, row_i32 * sizeof(int32_t));
                    vpipe.InitBuffer(bRow0, row_i32 * sizeof(int32_t));
                    vpipe.InitBuffer(bDiff, row_i32 * sizeof(int32_t));
                    vpipe.InitBuffer(bAbs,  row_i32 * sizeof(float));
                    vpipe.InitBuffer(bAcc,  row_i32 * sizeof(float));
                    vpipe.InitBuffer(bOne,  row_i32 * sizeof(int32_t));
                    vpipe.InitBuffer(bCur,  row_i32 * sizeof(int32_t));
                    vpipe.InitBuffer(bRed,  64 * sizeof(float));
                    vpipe.InitBuffer(bWork, 1024 * sizeof(float));
                    auto ubRow0 = bRow0.Get<int32_t>();
                    auto ubDiff = bDiff.Get<int32_t>();
                    auto ubAbs  = bAbs.Get<float>();
                    auto ubAcc  = bAcc.Get<float>();
                    auto ubOne  = bOne.Get<int32_t>();
                    auto ubCur  = bCur.Get<int32_t>();
                    auto ubRed  = bRed.Get<float>();
                    auto ubWork = bWork.Get<float>();

                    AscendC::GlobalTensor<int32_t> gI32;
                    gI32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.idx)), p.n_idx * 2u);
                    AscendC::DataCopy(ubRow0, gI32[0], row_i32);
                    AscendC::PipeBarrier<PIPE_ALL>();

                    // Verify row 0 exactly as int64_t (only S elements in UB, fast!).
                    auto ubRow0_i64 = ubRow0.template ReinterpretCast<int64_t>();
                    for (uint32_t d = 0; d < S; ++d) {
                        const int64_t expected = pos0 + static_cast<int64_t>(d) * row_stride;
                        if (ubRow0_i64.GetValue(d) != expected) {
                            ok = false;
                            break;
                        }
                    }

                    if (ok) {
                        // Build constant [1, 0, 1, 0, ...] in ubOne (int32 pairs), initialize ubAcc=0, ubCur=0.
                        AscendC::Duplicate(ubAcc, 0.0f, row_i32);
                        AscendC::Duplicate(ubOne, static_cast<int32_t>(0), row_i32);
                        AscendC::Duplicate(ubCur, static_cast<int32_t>(0), row_i32);
                        AscendC::PipeBarrier<PIPE_V>();
                        // Set even lanes of ubOne to 1 using a scalar-safe strided copy? No,
                        // write row_i32/2 pairs via int64_t SetValue (only S<=4096, fast once!).
                        auto ubOne_i64 = ubOne.template ReinterpretCast<int64_t>();
                        for (uint32_t d = 0; d < S; ++d) {
                            ubOne_i64.SetValue(d, 1ll);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();

                        for (uint32_t t = 1u; t < T_len; ++t) {
                            auto lRow = qIdx.AllocTensor<int32_t>();
                            AscendC::DataCopy(lRow, gI32[static_cast<uint64_t>(t) * row_i32], row_i32);
                            qIdx.EnQue(lRow);

                            lRow = qIdx.DeQue<int32_t>();
                            AscendC::Add(ubCur, ubCur, ubOne, row_i32);
                            AscendC::Sub(ubDiff, lRow, ubRow0, row_i32);
                            qIdx.FreeTensor(lRow);
                            AscendC::PipeBarrier<PIPE_V>();

                            AscendC::Sub(ubDiff, ubDiff, ubCur, row_i32);
                            AscendC::PipeBarrier<PIPE_V>();
                            // Cast(i32->f32) maps 0 -> 0.0f and every non-zero int32 -> non-zero float.
                            AscendC::Cast(ubAbs, ubDiff, AscendC::RoundMode::CAST_RINT, row_i32);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Abs(ubAbs, ubAbs, row_i32);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(ubAcc, ubAcc, ubAbs, row_i32);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        AscendC::ReduceSum(ubRed, ubAcc, ubWork, row_i32);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        if (ubRed.GetValue(0) != 0.0f) {
                            ok = false;
                        }
                    }
                } else if (ok) {
                    // Fallback exact verification for unaligned S.
                    for (uint32_t t = 0; t < T_len && ok; ++t) {
                        const uint32_t base_i = t * S;
                        const int64_t  base_v = pos0 + static_cast<int64_t>(t);
                        for (uint32_t d = 0; d < S; ++d) {
                            if (idx_gm[base_i + d] != base_v + static_cast<int64_t>(d) * row_stride) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if (ok) {
                    constexpr uint32_t SB = 64u;
                    constexpr uint32_t TB = 128u;
                    AscendC::TPipe pipe;
                    AscendC::TBuf<AscendC::TPosition::VECCALC> bIn, bOut;
                    pipe.InitBuffer(bIn,  TB * SB * sizeof(T));
                    pipe.InitBuffer(bOut, SB * TB * sizeof(T));
                    auto ubIn  = bIn.Get<T>();
                    auto ubOut = bOut.Get<T>();
                    AscendC::GlobalTensor<T> gS;
                    gS.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.src)), p.n_idx);

                    for (uint32_t t0 = 0; t0 < T_len; t0 += TB) {
                        const uint32_t tb = (T_len - t0 < TB) ? (T_len - t0) : TB;
                        for (uint32_t d0 = 0; d0 < S; d0 += SB) {
                            const uint32_t sb = (S - d0 < SB) ? (S - d0) : SB;
                            if constexpr (sizeof(T) == 2u) {
                                if ((sb % 16u) == 0u && (tb % 16u) == 0u && (S % 16u) == 0u &&
                                    ((static_cast<uintptr_t>(p.src)) % 32u) == 0u) {
                                    // Fast 2D burst load into ubIn[TB, SB]
                                    AscendC::DataCopyParams cp_in{
                                        static_cast<uint16_t>(tb),
                                        static_cast<uint16_t>(sb / 16u),
                                        static_cast<uint16_t>((S - sb) / 16u),
                                        static_cast<uint16_t>((SB - sb) / 16u)
                                    };
                                    AscendC::DataCopy(ubIn, gS[static_cast<uint64_t>(t0) * S + d0], cp_in);
                                    AscendC::PipeBarrier<PIPE_ALL>();

                                    // Hardware 16x16 half transpose via TransDataTo5HD (Vnchwconv)!
                                    const uint32_t rep = sb / 16u;
                                    AscendC::TransDataTo5HDParams tp(
                                        false, false,
                                        static_cast<uint8_t>(rep),
                                        (rep == 1u) ? 0u : static_cast<uint16_t>(TB),
                                        (rep == 1u) ? 0u : static_cast<uint16_t>(1u));
                                    AscendC::LocalTensor<T> srcList[16];
                                    AscendC::LocalTensor<T> dstList[16];
                                    for (uint32_t ti = 0; ti < tb; ti += 16u) {
                                        for (uint32_t i = 0; i < 16u; ++i) {
                                            srcList[i] = ubIn[(ti + i) * SB];
                                            dstList[i] = ubOut[i * TB + ti];
                                        }
                                        AscendC::TransDataTo5HD<T>(dstList, srcList, tp);
                                    }
                                    AscendC::PipeBarrier<PIPE_ALL>();

                                    // Contiguous row-stride bursts out to V_cache.
                                    if ((row_stride % 16) == 0 && (pos0 + static_cast<int64_t>(t0)) % 16 == 0 &&
                                        ((static_cast<uintptr_t>(p.dst)) % 32u) == 0u &&
                                        static_cast<uint64_t>(row_stride - tb) / 16u <= 65535ull) {
                                        AscendC::DataCopyParams cp_out{
                                            static_cast<uint16_t>(sb),
                                            static_cast<uint16_t>(tb / 16u),
                                            static_cast<uint16_t>((TB - tb) / 16u),
                                            static_cast<uint16_t>((row_stride - tb) / 16)
                                        };
                                        const uint64_t dst_off = static_cast<uint64_t>(pos0) +
                                                                 static_cast<uint64_t>(d0) * static_cast<uint64_t>(row_stride) +
                                                                 t0;
                                        AscendC::DataCopy(gD[dst_off], ubOut, cp_out);
                                    } else {
                                        for (uint32_t d = 0; d < sb; ++d) {
                                            AscendC::DataCopyExtParams op{1, static_cast<uint32_t>(tb * sizeof(T)), 0, 0, 0};
                                            const uint64_t dst_off = static_cast<uint64_t>(pos0) +
                                                                     static_cast<uint64_t>(d0 + d) * static_cast<uint64_t>(row_stride) +
                                                                     t0;
                                            AscendC::DataCopyPad(gD[dst_off], ubOut[d * TB], op);
                                        }
                                    }
                                    AscendC::PipeBarrier<PIPE_ALL>();
                                    continue;
                                }
                            }
                            for (uint32_t t = 0; t < tb; ++t) {
                                AscendC::DataCopyExtParams sp{1, static_cast<uint32_t>(sb * sizeof(T)), 0, 0, 0};
                                AscendC::DataCopyPadExtParams<T> spad{true, 0, 0, static_cast<T>(0)};
                                AscendC::DataCopyPad(ubIn[t * SB], gS[static_cast<uint64_t>(t0 + t) * S + d0], sp, spad);
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                            for (uint32_t d = 0; d < sb; ++d) {
                                for (uint32_t t = 0; t < tb; ++t) {
                                    ubOut.SetValue(d * TB + t, ubIn.GetValue(t * SB + d));
                                }
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                            for (uint32_t d = 0; d < sb; ++d) {
                                AscendC::DataCopyExtParams op{1, static_cast<uint32_t>(tb * sizeof(T)), 0, 0, 0};
                                const uint64_t dst_off = static_cast<uint64_t>(pos0) +
                                                         static_cast<uint64_t>(d0 + d) * static_cast<uint64_t>(row_stride) +
                                                         t0;
                                AscendC::DataCopyPad(gD[dst_off], ubOut[d * TB], op);
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                    return;
                }
            }
        }

        constexpr uint32_t kBatch = 4096u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bSrc, bIdx;
        pipe.InitBuffer(bSrc, kBatch * sizeof(T));
        pipe.InitBuffer(bIdx, kBatch * (is_i64 ? sizeof(int64_t) : sizeof(int32_t)));
        auto ubSrc = bSrc.Get<T>();

        for (uint32_t i0 = 0; i0 < p.n_idx; i0 += kBatch) {
            const uint32_t cnt = (p.n_idx - i0 < kBatch) ? (p.n_idx - i0) : kBatch;
            AscendC::DataCopyExtParams sp{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<T> spad{true, 0, 0, static_cast<T>(0)};
            AscendC::DataCopyPad(ubSrc, gS[i0], sp, spad);

            if (is_i64) {
                auto ubI64 = bIdx.Get<int64_t>();
                auto ubI32 = ubI64.template ReinterpretCast<int32_t>();
                AscendC::GlobalTensor<int32_t> gI32;
                gI32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.idx)), p.n_idx * 2u);
                AscendC::DataCopyExtParams ip{1, static_cast<uint32_t>(cnt * sizeof(int64_t)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> ipad{true, 0, 0, 0};
                AscendC::DataCopyPad(ubI32, gI32[static_cast<uint64_t>(i0) * 2u], ip, ipad);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t k = 0; k < cnt; ++k) {
                    dst_gm[ubI64.GetValue(k)] = ubSrc.GetValue(k);
                }
            } else {
                auto ubI = bIdx.Get<int32_t>();
                AscendC::GlobalTensor<int32_t> gI;
                gI.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.idx)), p.n_idx);
                AscendC::DataCopyExtParams ip{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> ipad{true, 0, 0, 0};
                AscendC::DataCopyPad(ubI, gI[i0], ip, ipad);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t k = 0; k < cnt; ++k) {
                    dst_gm[ubI.GetValue(k)] = ubSrc.GetValue(k);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(gD);
        return;
    }

    const uint32_t dst_stride = (p.reserved != 0u) ? p.reserved : p.cols;
    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> qCopy;
    pipe.InitBuffer(qCopy, 2, kRowChunk * sizeof(T));

    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)),
                       static_cast<uint64_t>(p.dst_rows) * dst_stride);
    for (uint32_t i = 0; i < p.n_idx; ++i) {
        const int64_t dst_row = read_idx(p.idx, i, is_i64);
        copy_row_pipelined(gS, static_cast<uint64_t>(i) * p.cols,
                           gD, static_cast<uint64_t>(dst_row) * dst_stride, qCopy, p.cols);
    }
}

template <typename T>
__aicore__ inline void cont_4d_impl(const asckit_cont4d_params_t& p) {
    const uint32_t ne0 = p.ne0, ne1 = p.ne1, ne2 = p.ne2, ne3 = p.ne3;
    const uint64_t total = static_cast<uint64_t>(ne0) * ne1 * ne2 * ne3;
    if (total == 0) return;

    const uintptr_t src_base = static_cast<uintptr_t>(p.src);
    AscendC::GlobalTensor<T> gD;
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)), total);

    const bool inner_contig = (p.nb0 == sizeof(T));

    // Fast 2D-strided double-buffered DMA path (eliminates per-row PIPE_ALL on K_cache / Q permutes!).
    const uint32_t row_bytes = ne0 * static_cast<uint32_t>(sizeof(T));
    const bool fast_2d = inner_contig &&
                         (row_bytes > 0u) && (row_bytes <= 32768u) &&
                         ((row_bytes % 32u) == 0u) &&
                         ((p.nb1 % 32u) == 0u) && (p.nb1 >= row_bytes) &&
                         (((p.nb1 - row_bytes) / 32u) <= 65535u) &&
                         ((p.nb2 % 32u) == 0u) && ((p.nb3 % 32u) == 0u) &&
                         (((src_base) % 32u) == 0u) &&
                         (((static_cast<uintptr_t>(p.dst)) % 32u) == 0u);
    if (fast_2d) {
        const uint32_t tile_rows = 32768u / row_bytes;
        const uint16_t blk_len   = static_cast<uint16_t>(row_bytes / 32u);
        const uint16_t src_gap   = static_cast<uint16_t>((p.nb1 - row_bytes) / 32u);

        AscendC::TPipe pipe;
        AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> qCopy;
        pipe.InitBuffer(qCopy, 2, tile_rows * row_bytes);

        uint64_t dst_off = 0;
        for (uint32_t i3 = 0; i3 < ne3; ++i3) {
            for (uint32_t i2 = 0; i2 < ne2; ++i2) {
                const uint64_t base_off = static_cast<uint64_t>(i2) * p.nb2 +
                                          static_cast<uint64_t>(i3) * p.nb3;
                for (uint32_t i1 = 0; i1 < ne1; i1 += tile_rows) {
                    const uint32_t rn = (ne1 - i1 < tile_rows) ? (ne1 - i1) : tile_rows;
                    const uint64_t cur_off = base_off + static_cast<uint64_t>(i1) * p.nb1;
                    AscendC::GlobalTensor<T> gSrc;
                    gSrc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src_base + static_cast<uintptr_t>(cur_off)),
                                         static_cast<uint64_t>(rn) * (p.nb1 / sizeof(T)));
                    auto ub = qCopy.template AllocTensor<T>();
                    AscendC::DataCopyParams cp{static_cast<uint16_t>(rn), blk_len, src_gap, 0};
                    AscendC::DataCopy(ub, gSrc[0], cp);
                    qCopy.EnQue(ub);
                    ub = qCopy.template DeQue<T>();
                    AscendC::DataCopy(gD[dst_off], ub, rn * ne0);
                    qCopy.FreeTensor(ub);
                    dst_off += static_cast<uint64_t>(rn) * ne0;
                }
            }
        }
        return;
    }

    // Fast 2D-contiguous slice copy when inner [ne0, ne1] is already contiguous (e.g. beta_sigmoid [1,32,T,1] nb2=256)!
    // NOTE: DataCopyPad merges bursts when src_gap == 0, which would break the per-row 32B-padded Gather path below.
    if (inner_contig && p.nb1 == row_bytes && ne0 > 0u && ne1 > 0u) {
        const uint64_t slice_elems = static_cast<uint64_t>(ne0) * ne1;
        const uint32_t tile_elems  = (kRowChunk < slice_elems) ? kRowChunk : static_cast<uint32_t>(slice_elems);
        AscendC::TPipe spipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bS;
        spipe.InitBuffer(bS, ((tile_elems + 63u) & ~63u) * sizeof(T));
        auto ubS = bS.Get<T>();
        const AscendC::DataCopyPadExtParams<T> pad{false, 0u, 0u, static_cast<T>(0)};
        uint64_t dst_off = 0;
        for (uint32_t i3 = 0; i3 < ne3; ++i3) {
            for (uint32_t i2 = 0; i2 < ne2; ++i2) {
                const uint64_t base_off = static_cast<uint64_t>(i2) * p.nb2 +
                                          static_cast<uint64_t>(i3) * p.nb3;
                for (uint64_t e0 = 0; e0 < slice_elems; e0 += tile_elems) {
                    const uint32_t cnt = (slice_elems - e0 < tile_elems)
                                         ? static_cast<uint32_t>(slice_elems - e0) : tile_elems;
                    const uint32_t cbytes = cnt * static_cast<uint32_t>(sizeof(T));
                    AscendC::GlobalTensor<T> gSrc;
                    gSrc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src_base + static_cast<uintptr_t>(base_off + e0 * sizeof(T))), cnt);
                    AscendC::DataCopyPad(ubS, gSrc[0], AscendC::DataCopyExtParams{1u, cbytes, 0u, 0u, 0u}, pad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyPad(gD[dst_off + e0], ubS, AscendC::DataCopyExtParams{1u, cbytes, 0u, 0u, 0u});
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                dst_off += slice_elems;
            }
        }
        return;
    }

    // Fast 2D transpose path when nb1 == sizeof(T) (e.g. SSM_CONV [5..16, 10240] and PLE [8192, 2..16]).
    if (!inner_contig && p.nb1 == sizeof(T) && p.nb0 > sizeof(T) &&
        ((p.nb0 % sizeof(T)) == 0u) && ne0 > 0u && ne1 > 0u) {
        const uint64_t s0_elem = p.nb0 / sizeof(T);
        // Subcase A: tall transpose [ne0 <= 128, ne1 >= 8] with stride s0_elem along dim 0.
        if (ne0 <= 128u && ne1 >= 8u) {
            constexpr uint32_t kMaxBufElems = 16384u;
            uint32_t kR = kMaxBufElems / ne0;
            kR = (kR / 16u) * 16u;
            if (kR == 0u) kR = 16u;
            if (kR > 256u) kR = 256u;
            const uint32_t max_out = ((ne0 * kR) + 63u) & ~63u;
            AscendC::TPipe tpipe;
            AscendC::TBuf<AscendC::TPosition::VECCALC> bIn, bOut, bIdx;
            tpipe.InitBuffer(bIn,  ne0 * kR * sizeof(T));
            tpipe.InitBuffer(bOut, max_out * sizeof(T));
            tpipe.InitBuffer(bIdx, max_out * sizeof(uint32_t));
            auto ubIn   = bIn.Get<T>();
            auto ubOut  = bOut.Get<T>();
            auto ubIdx  = bIdx.Get<uint32_t>();
            auto ubIdxI = bIdx.Get<int32_t>();
            // Build hardware Gather index once: ubIdx[r * ne0 + c] = (c * kR + r) * sizeof(T).
            AscendC::Duplicate(ubIdx, 0u, max_out);
            AscendC::PipeBarrier<PIPE_ALL>();
            {
                uint32_t init_r = 1u;
                while (((init_r * ne0 * sizeof(uint32_t)) & 31u) != 0u && init_r < 8u && init_r < kR) init_r <<= 1u;
                __ubuf__ int32_t* pIx = (__ubuf__ int32_t*)ubIdx.GetPhyAddr();
                for (uint32_t r = 0u; r < init_r; ++r)
                    for (uint32_t c = 0u; c < ne0; ++c)
                        pIx[r * ne0 + c] = static_cast<int32_t>((c * kR + r) * sizeof(T));
                AscendC::PipeBarrier<PIPE_ALL>();
                const int32_t step = static_cast<int32_t>(init_r * sizeof(T));
                for (uint32_t r = init_r; r < kR; r += init_r) {
                    const uint32_t cnt = ((kR - r < init_r) ? (kR - r) : init_r) * ne0;
                    AscendC::Adds(ubIdxI[r * ne0], ubIdxI[(r - init_r) * ne0], step, (cnt + 7u) & ~7u);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            const AscendC::DataCopyPadExtParams<T> pad{false, 0u, 0u, static_cast<T>(0)};
            uint64_t dst_off = 0;
            for (uint32_t i3 = 0; i3 < ne3; ++i3) {
                for (uint32_t i2 = 0; i2 < ne2; ++i2) {
                    const uint64_t base_off = static_cast<uint64_t>(i2) * p.nb2 +
                                              static_cast<uint64_t>(i3) * p.nb3;
                    for (uint32_t r0 = 0; r0 < ne1; r0 += kR) {
                        const uint32_t rn = (ne1 - r0 < kR) ? (ne1 - r0) : kR;
                        const uint32_t rbytes = rn * static_cast<uint32_t>(sizeof(T));
                        for (uint32_t c = 0; c < ne0; ++c) {
                            const uintptr_t col_ptr = src_base + static_cast<uintptr_t>(base_off + (static_cast<uint64_t>(c) * s0_elem + r0) * sizeof(T));
                            AscendC::GlobalTensor<T> gCol;
                            gCol.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(col_ptr), rn);
                            AscendC::DataCopyPad(ubIn[c * kR], gCol[0], AscendC::DataCopyExtParams{1u, rbytes, 0u, 0u, 0u}, pad);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint32_t out_cnt = ((rn * ne0) + 63u) & ~63u;
                        AscendC::Gather(ubOut, ubIn, ubIdx, 0u, out_cnt);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint32_t obytes = rn * ne0 * static_cast<uint32_t>(sizeof(T));
                        AscendC::DataCopyPad(gD[dst_off + static_cast<uint64_t>(r0) * ne0], ubOut,
                                             AscendC::DataCopyExtParams{1u, obytes, 0u, 0u, 0u});
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    dst_off += static_cast<uint64_t>(ne0) * ne1;
                }
            }
            return;
        }
        // Subcase B: wide contiguous transpose [ne0 >= 8, ne1 <= 128, s0_elem == ne1] (e.g. PLE permute [8192, M]).
        if (ne1 <= 128u && ne0 >= 8u && s0_elem == ne1) {
            constexpr uint32_t kMaxBufElems = 16384u;
            uint32_t kC = kMaxBufElems / ne1;
            kC = (kC / 16u) * 16u;
            if (kC == 0u) kC = 16u;
            if (kC > 1024u) kC = 1024u;
            const uint32_t max_out = ((ne1 * kC) + 63u) & ~63u;
            AscendC::TPipe tpipe;
            AscendC::TBuf<AscendC::TPosition::VECCALC> bIn, bOut, bIdx;
            tpipe.InitBuffer(bIn,  ne1 * kC * sizeof(T));
            tpipe.InitBuffer(bOut, max_out * sizeof(T));
            tpipe.InitBuffer(bIdx, max_out * sizeof(uint32_t));
            auto ubIn   = bIn.Get<T>();
            auto ubOut  = bOut.Get<T>();
            auto ubIdx  = bIdx.Get<uint32_t>();
            auto ubIdxI = bIdx.Get<int32_t>();
            AscendC::Duplicate(ubIdx, 0u, max_out);
            AscendC::PipeBarrier<PIPE_ALL>();
            {
                __ubuf__ int32_t* pIx = (__ubuf__ int32_t*)ubIdx.GetPhyAddr();
                for (uint32_t c = 0u; c < kC; ++c)
                    pIx[c] = static_cast<int32_t>(c * ne1 * sizeof(T));
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t r = 1u; r < ne1; ++r) {
                    AscendC::Adds(ubIdxI[r * kC], ubIdxI[0], static_cast<int32_t>(r * sizeof(T)), kC);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            const AscendC::DataCopyPadExtParams<T> pad{false, 0u, 0u, static_cast<T>(0)};
            uint64_t dst_off = 0;
            for (uint32_t i3 = 0; i3 < ne3; ++i3) {
                for (uint32_t i2 = 0; i2 < ne2; ++i2) {
                    const uint64_t base_off = static_cast<uint64_t>(i2) * p.nb2 +
                                              static_cast<uint64_t>(i3) * p.nb3;
                    for (uint32_t c0 = 0; c0 < ne0; c0 += kC) {
                        const uint32_t cn = (ne0 - c0 < kC) ? (ne0 - c0) : kC;
                        const uint32_t ibytes = cn * ne1 * static_cast<uint32_t>(sizeof(T));
                        const uintptr_t ptr = src_base + static_cast<uintptr_t>(base_off + static_cast<uint64_t>(c0) * ne1 * sizeof(T));
                        AscendC::GlobalTensor<T> gBlk;
                        gBlk.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr), cn * ne1);
                        AscendC::DataCopyPad(ubIn, gBlk[0], AscendC::DataCopyExtParams{1u, ibytes, 0u, 0u, 0u}, pad);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        if (cn == kC) {
                            AscendC::Gather(ubOut, ubIn, ubIdx, 0u, ne1 * kC);
                        } else {
                            for (uint32_t r = 0; r < ne1; ++r) {
                                for (uint32_t c = 0; c < cn; ++c) ubOut.SetValue(r * kC + c, ubIn.GetValue(c * ne1 + r));
                            }
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint32_t obytes = cn * static_cast<uint32_t>(sizeof(T));
                        for (uint32_t r = 0; r < ne1; ++r) {
                            AscendC::DataCopyPad(gD[dst_off + static_cast<uint64_t>(r) * ne0 + c0],
                                                 ubOut[r * kC], AscendC::DataCopyExtParams{1u, obytes, 0u, 0u, 0u});
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    dst_off += static_cast<uint64_t>(ne0) * ne1;
                }
            }
            return;
        }
    }

    // Fast batched 2D Gather pack path for unaligned small rows (e.g. Qwen3.5 conv_state [3, 6144] nb1=16B!):
    // Zero scalar UB loops! Turns 6,144 per-row DMAs into ~6 burst DMAs + 6 hardware Gather instructions!
    if (inner_contig && ne0 > 0u && ne0 <= 128u && ne1 >= 64u && p.nb1 > row_bytes &&
        ((p.nb1 - row_bytes) <= 65535u) && (p.nb1 < (1u << 20))) {
        constexpr uint32_t kAlignE = 32u / sizeof(T);
        constexpr uint32_t kTR     = 512u;
        const uint32_t row_pad = (ne0 + kAlignE - 1u) & ~(kAlignE - 1u);
        const uint32_t src_gap = static_cast<uint32_t>(p.nb1 - row_bytes);
        const uint32_t max_out = ((kTR * ne0) + 63u) & ~63u;
        AscendC::TPipe ppipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bIn, bOut, bIdx;
        ppipe.InitBuffer(bIn,  kTR * row_pad * sizeof(T));
        ppipe.InitBuffer(bOut, max_out * sizeof(T));
        ppipe.InitBuffer(bIdx, max_out * sizeof(uint32_t));
        auto ubIn  = bIn.Get<T>();
        auto ubOut = bOut.Get<T>();
        auto ubIdx = bIdx.Get<uint32_t>();
        auto ubIdxI = bIdx.Get<int32_t>();
        // Build gather index once with 32B-aligned vector Adds chunks (never unaligned UB offset!):
        {
            AscendC::Duplicate(ubIdx, 0u, max_out);
            AscendC::PipeBarrier<PIPE_ALL>();
            const uint32_t n_b = (ne1 < kTR) ? ne1 : kTR;
            uint32_t g_rows = 1u;
            while (((g_rows * ne0 * sizeof(uint32_t)) & 31u) != 0u && g_rows < 8u) g_rows <<= 1u;
            const uint32_t init_r = (n_b < g_rows) ? n_b : g_rows;
            __ubuf__ int32_t* pIx = (__ubuf__ int32_t*)ubIdx.GetPhyAddr();
            for (uint32_t r = 0u; r < init_r; ++r) {
                for (uint32_t c = 0u; c < ne0; ++c) {
                    pIx[r * ne0 + c] = static_cast<int32_t>((r * row_pad + c) * sizeof(T));
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            if (n_b > init_r) {
                const uint32_t chunk = init_r * ne0;
                const int32_t step = static_cast<int32_t>(init_r * row_pad * sizeof(T));
                for (uint32_t r = init_r; r < n_b; r += init_r) {
                    const uint32_t cnt = ((n_b - r) < init_r ? (n_b - r) : init_r) * ne0;
                    AscendC::Adds(ubIdxI[r * ne0], ubIdxI[(r - init_r) * ne0], step, (cnt + 7u) & ~7u);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
        }
        const AscendC::DataCopyPadExtParams<T> pad{false, 0u, 0u, static_cast<T>(0)};
        uint64_t dst_off = 0;
        for (uint32_t i3 = 0; i3 < ne3; ++i3) {
            for (uint32_t i2 = 0; i2 < ne2; ++i2) {
                const uint64_t base_off = static_cast<uint64_t>(i2) * p.nb2 +
                                          static_cast<uint64_t>(i3) * p.nb3;
                for (uint32_t i1 = 0; i1 < ne1; i1 += kTR) {
                    const uint32_t rn = (ne1 - i1 < kTR) ? (ne1 - i1) : kTR;
                    AscendC::GlobalTensor<T> gSrc;
                    gSrc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src_base + static_cast<uintptr_t>(base_off + static_cast<uint64_t>(i1) * p.nb1)),
                                         static_cast<uint64_t>(rn) * (p.nb1 / sizeof(T)));
                    AscendC::DataCopyPad(ubIn, gSrc[0],
                                         AscendC::DataCopyExtParams{static_cast<uint16_t>(rn), row_bytes, src_gap, 0u, 0u}, pad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const uint32_t out_cnt = ((rn * ne0) + 63u) & ~63u;
                    AscendC::Gather(ubOut, ubIn, ubIdx, 0u, out_cnt);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const uint32_t out_bytes = rn * ne0 * static_cast<uint32_t>(sizeof(T));
                    AscendC::DataCopyPad(gD[dst_off], ubOut,
                                         AscendC::DataCopyExtParams{1u, out_bytes, 0u, 0u, 0u});
                    AscendC::PipeBarrier<PIPE_ALL>();
                    dst_off += static_cast<uint64_t>(rn) * ne0;
                }
            }
        }
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bBuf;
    pipe.InitBuffer(bBuf, kRowChunk * sizeof(T));
    auto ub = bBuf.Get<T>();

    uint64_t dst_off = 0;
    if (inner_contig) {
        constexpr uint32_t kAlignElems = 32u / sizeof(T);
        for (uint32_t i3 = 0; i3 < ne3; ++i3) {
            for (uint32_t i2 = 0; i2 < ne2; ++i2) {
                for (uint32_t i1 = 0; i1 < ne1; ++i1) {
                    const uint64_t row_byte_off = static_cast<uint64_t>(i1) * p.nb1 +
                                                  static_cast<uint64_t>(i2) * p.nb2 +
                                                  static_cast<uint64_t>(i3) * p.nb3;
                    AscendC::GlobalTensor<T> gRow;
                    gRow.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src_base + static_cast<uintptr_t>(row_byte_off)), ne0);
                    for (uint32_t c0 = 0; c0 < ne0; c0 += kRowChunk) {
                        const uint32_t cnt = (ne0 - c0 < kRowChunk) ? (ne0 - c0) : kRowChunk;
                        const bool aligned = ((cnt % kAlignElems) == 0) &&
                                             (((row_byte_off + c0 * sizeof(T)) % 32u) == 0) &&
                                             (((dst_off + c0) * sizeof(T)) % 32u == 0);
                        if (aligned) {
                            AscendC::DataCopy(ub, gRow[c0], cnt);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopy(gD[dst_off + c0], ub, cnt);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        } else {
                            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
                            AscendC::DataCopyPadExtParams<T> pad{true, 0, 0, static_cast<T>(0)};
                            AscendC::DataCopyPad(ub, gRow[c0], cp, pad);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopyPad(gD[dst_off + c0], ub, cp);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                    dst_off += ne0;
                }
            }
        }
    } else {
        uint32_t buffered = 0;
        for (uint32_t i3 = 0; i3 < ne3; ++i3) {
            for (uint32_t i2 = 0; i2 < ne2; ++i2) {
                for (uint32_t i1 = 0; i1 < ne1; ++i1) {
                    const uint64_t row_off = static_cast<uint64_t>(i1) * p.nb1 +
                                             static_cast<uint64_t>(i2) * p.nb2 +
                                             static_cast<uint64_t>(i3) * p.nb3;
                    for (uint32_t i0 = 0; i0 < ne0; ++i0) {
                        const uint64_t boff = row_off + static_cast<uint64_t>(i0) * p.nb0;
                        const T val = *reinterpret_cast<__gm__ T*>(src_base + static_cast<uintptr_t>(boff));
                        ub.SetValue(buffered++, val);
                        if (buffered == kRowChunk) {
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopy(gD[dst_off], ub, kRowChunk);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            dst_off += kRowChunk;
                            buffered = 0;
                        }
                    }
                }
            }
        }
        if (buffered > 0) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(buffered * sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPad(gD[dst_off], ub, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_get_rows_f32(asckit_rows_params_t p) {
    get_rows_impl<float>(p);
}

extern "C" __global__ __aicore__ void asckit_k_get_rows_f16(asckit_rows_params_t p) {
    get_rows_impl<half>(p);
}

// Gather rows from pre-packed NZ128-slab1024 FP16 matrix -> FP32 dst[n_idx, cols].
// Layout of src: [src_rows/128, cols/1024, 64, 128, 16].
extern "C" __global__ __aicore__ void asckit_k_get_rows_f16_nz128(asckit_rows_params_t p) {
    const uint32_t cols  = p.cols;
    const uint32_t n_idx = p.n_idx;
    if (cols == 0u || n_idx == 0u) return;

    const bool is_i64 = p.idx_is_i64 != 0u;
    const uint32_t k_slabs = cols / 1024u;
    constexpr uint32_t kSlabElems = 128u * 1024u;

    AscendC::GlobalTensor<half>  gS;
    AscendC::GlobalTensor<float> gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.src)),
                       static_cast<uint64_t>(p.src_rows) * cols);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)),
                       static_cast<uint64_t>(n_idx) * cols);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bH, bF;
    pipe.InitBuffer(bH, 1024u * sizeof(half));
    pipe.InitBuffer(bF, 1024u * sizeof(float));
    auto ubH = bH.Get<half>();
    auto ubF = bF.Get<float>();

    // One 2D DataCopy gathers all 64 32B blocks of a single row within a 1024-elem slab!
    AscendC::DataCopyParams cp{64, 1, 127, 0};

    for (uint32_t i = 0; i < n_idx; ++i) {
        const uint64_t row = static_cast<uint64_t>(read_idx(p.idx, i, is_i64));
        const uint64_t nt  = row / 128u;
        const uint64_t r   = row % 128u;
        for (uint32_t ks = 0; ks < k_slabs; ++ks) {
            const uint64_t src_off = (nt * k_slabs + ks) * kSlabElems + r * 16u;
            AscendC::DataCopy(ubH, gS[src_off], cp);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(ubF, ubH, AscendC::RoundMode::CAST_NONE, 1024u);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gD[static_cast<uint64_t>(i) * cols + ks * 1024u], ubF, 1024u);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

extern "C" __global__ __aicore__ void asckit_k_get_rows_q8_0_planar(asckit_rows_params_t p) {
    const uint32_t cols  = p.cols;
    const uint32_t n_idx = p.n_idx;
    if (cols == 0 || n_idx == 0) return;

    const uint32_t n_blocks_k = cols / kQ8Block;
    const bool is_i64 = p.idx_is_i64 != 0;

    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    AscendC::GlobalTensor<float>  gD;
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.src)),
                        static_cast<uint64_t>(p.src_rows) * cols);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.src_scales)),
                        static_cast<uint64_t>(p.src_rows) * n_blocks_k);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)),
                       static_cast<uint64_t>(n_idx) * cols);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bI8, bH, bF, bScH, bScF;
    pipe.InitBuffer(bI8,  kRowChunk * sizeof(int8_t));
    pipe.InitBuffer(bH,   kRowChunk * sizeof(half));
    pipe.InitBuffer(bF,   kRowChunk * sizeof(float));
    pipe.InitBuffer(bScH, 256 * sizeof(half));
    pipe.InitBuffer(bScF, 256 * sizeof(float));

    auto ubI8  = bI8.Get<int8_t>();
    auto ubH   = bH.Get<half>();
    auto ubF   = bF.Get<float>();
    auto ubScH = bScH.Get<half>();
    auto ubScF = bScF.Get<float>();

    for (uint32_t i = 0; i < n_idx; ++i) {
        const int64_t row = read_idx(p.idx, i, is_i64);
        for (uint32_t c0 = 0; c0 < cols; c0 += kRowChunk) {
            const uint32_t cnt    = (cols - c0 < kRowChunk) ? (cols - c0) : kRowChunk;
            const uint32_t nblk   = cnt / kQ8Block;
            const uint32_t cpad   = asckit::hw::align_up_u32(cnt, 64u);
            const uint32_t sc_pad = asckit::hw::align_up_u32(nblk, 64u);

            AscendC::DataCopyExtParams in_qs{1, cnt, 0, 0, 0};
            AscendC::DataCopyPadExtParams<int8_t> pad_qs{true, 0, 0, 0};
            AscendC::DataCopyPad(ubI8, gQs[static_cast<uint64_t>(row) * cols + c0], in_qs, pad_qs);

            AscendC::DataCopyExtParams in_sc{1, nblk * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<half> pad_sc{true, 0, 0, static_cast<half>(0)};
            AscendC::DataCopyPad(ubScH, gSc[static_cast<uint64_t>(row) * n_blocks_k + (c0 / kQ8Block)], in_sc, pad_sc);
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::Cast(ubH, ubI8, AscendC::RoundMode::CAST_NONE, cpad);
            AscendC::Cast(ubScF, ubScH, AscendC::RoundMode::CAST_NONE, sc_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubF, ubH, AscendC::RoundMode::CAST_NONE, cpad);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t b = 0; b < nblk; ++b) {
                const float s = ubScF.GetValue(b);
                AscendC::Muls(ubF[b * kQ8Block], ubF[b * kQ8Block], s, kQ8Block);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::DataCopyExtParams out_p{1, cnt * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(gD[static_cast<uint64_t>(i) * cols + c0], ubF, out_p);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

extern "C" __global__ __aicore__ void asckit_k_set_rows_f32(asckit_rows_params_t p) {
    set_rows_impl<float>(p);
}

extern "C" __global__ __aicore__ void asckit_k_set_rows_f16(asckit_rows_params_t p) {
    set_rows_impl<half>(p);
}

// Fast transposed 2D scatter for FP16 KV-cache updates (zero index verification overhead):
//   dst[pos0 + d * row_stride + t] = src[t * S + d]
extern "C" __global__ __aicore__ void asckit_k_set_rows_f16_transpose_2d(asckit_rows_params_t p) {
    const uint32_t T_len      = p.src_rows;
    const uint32_t S          = p.cols;
    const uint64_t pos0       = p.idx;
    const uint64_t row_stride = p.dst_rows;
    if (T_len == 0u || S == 0u) return;

    AscendC::GlobalTensor<half> gS, gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.src)),
                       static_cast<uint64_t>(T_len) * S);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.dst)),
                       pos0 + static_cast<uint64_t>(S) * row_stride);

    // Fast single-token decode path (T_len == 1): scatter 1 row with stride row_stride.
    if (T_len == 1u) {
        constexpr uint32_t kBatch = 4096u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bSrc;
        pipe.InitBuffer(bSrc, kBatch * sizeof(half));
        auto ubSrc = bSrc.Get<half>();
        __gm__ half* dst_gm = reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.dst));
        for (uint32_t d0 = 0; d0 < S; d0 += kBatch) {
            const uint32_t cnt = (S - d0 < kBatch) ? (S - d0) : kBatch;
            AscendC::DataCopyExtParams sp{1, static_cast<uint32_t>(cnt * sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<half> spad{true, 0, 0, static_cast<half>(0)};
            AscendC::DataCopyPad(ubSrc, gS[d0], sp, spad);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t d = 0; d < cnt; ++d) {
                dst_gm[pos0 + static_cast<uint64_t>(d0 + d) * row_stride] = ubSrc.GetValue(d);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCacheCleanAndInvalid<half, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(gD);
        return;
    }

    constexpr uint32_t SB = 64u;
    constexpr uint32_t TB = 128u;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bIn, bOut;
    pipe.InitBuffer(bIn,  TB * SB * sizeof(half));
    pipe.InitBuffer(bOut, SB * TB * sizeof(half));
    auto ubIn  = bIn.Get<half>();
    auto ubOut = bOut.Get<half>();

    for (uint32_t t0 = 0; t0 < T_len; t0 += TB) {
        const uint32_t tb = (T_len - t0 < TB) ? (T_len - t0) : TB;
        for (uint32_t d0 = 0; d0 < S; d0 += SB) {
            const uint32_t sb = (S - d0 < SB) ? (S - d0) : SB;
            if ((sb % 16u) == 0u && (tb % 16u) == 0u && (S % 16u) == 0u &&
                ((static_cast<uintptr_t>(p.src)) % 32u) == 0u) {
                AscendC::DataCopyParams cp_in{
                    static_cast<uint16_t>(tb),
                    static_cast<uint16_t>(sb / 16u),
                    static_cast<uint16_t>((S - sb) / 16u),
                    static_cast<uint16_t>((SB - sb) / 16u)
                };
                AscendC::DataCopy(ubIn, gS[static_cast<uint64_t>(t0) * S + d0], cp_in);
                AscendC::PipeBarrier<PIPE_ALL>();

                const uint32_t rep = sb / 16u;
                AscendC::TransDataTo5HDParams tp(
                    false, false,
                    static_cast<uint8_t>(rep),
                    (rep == 1u) ? 0u : static_cast<uint16_t>(TB),
                    (rep == 1u) ? 0u : static_cast<uint16_t>(1u));
                const uint64_t in_base  = static_cast<uint64_t>(ubIn.GetPhyAddr());
                const uint64_t out_base = static_cast<uint64_t>(ubOut.GetPhyAddr());
                uint64_t srcAddr[16];
                uint64_t dstAddr[16];
                for (uint32_t ti = 0; ti < tb; ti += 16u) {
                    for (uint32_t i = 0; i < 16u; ++i) {
                        srcAddr[i] = in_base  + static_cast<uint64_t>((ti + i) * SB) * sizeof(half);
                        dstAddr[i] = out_base + static_cast<uint64_t>(i * TB + ti) * sizeof(half);
                    }
                    AscendC::TransDataTo5HD<half>(dstAddr, srcAddr, tp);
                }
                AscendC::PipeBarrier<PIPE_ALL>();

                if ((row_stride % 16u) == 0u && ((pos0 + t0) % 16u) == 0u &&
                    ((static_cast<uintptr_t>(p.dst)) % 32u) == 0u &&
                    (row_stride - tb) / 16u <= 65535u) {
                    AscendC::DataCopyParams cp_out{
                        static_cast<uint16_t>(sb),
                        static_cast<uint16_t>(tb / 16u),
                        static_cast<uint16_t>((TB - tb) / 16u),
                        static_cast<uint16_t>((row_stride - tb) / 16u)
                    };
                    const uint64_t dst_off = pos0 + static_cast<uint64_t>(d0) * row_stride + t0;
                    AscendC::DataCopy(gD[dst_off], ubOut, cp_out);
                } else {
                    for (uint32_t d = 0; d < sb; ++d) {
                        AscendC::DataCopyExtParams op{1, static_cast<uint32_t>(tb * sizeof(half)), 0, 0, 0};
                        const uint64_t dst_off = pos0 + static_cast<uint64_t>(d0 + d) * row_stride + t0;
                        AscendC::DataCopyPad(gD[dst_off], ubOut[d * TB], op);
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                continue;
            }
            for (uint32_t t = 0; t < tb; ++t) {
                AscendC::DataCopyExtParams sp{1, static_cast<uint32_t>(sb * sizeof(half)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<half> spad{true, 0, 0, static_cast<half>(0)};
                AscendC::DataCopyPad(ubIn[t * SB], gS[static_cast<uint64_t>(t0 + t) * S + d0], sp, spad);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t d = 0; d < sb; ++d) {
                for (uint32_t t = 0; t < tb; ++t) {
                    ubOut.SetValue(d * TB + t, ubIn.GetValue(t * SB + d));
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t d = 0; d < sb; ++d) {
                AscendC::DataCopyExtParams op{1, static_cast<uint32_t>(tb * sizeof(half)), 0, 0, 0};
                const uint64_t dst_off = pos0 + static_cast<uint64_t>(d0 + d) * row_stride + t0;
                AscendC::DataCopyPad(gD[dst_off], ubOut[d * TB], op);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

extern "C" __global__ __aicore__ void asckit_k_cont_4d_f32(asckit_cont4d_params_t p) {
    cont_4d_impl<float>(p);
}

extern "C" __global__ __aicore__ void asckit_k_cont_4d_f16(asckit_cont4d_params_t p) {
    cont_4d_impl<half>(p);
}

template <typename T>
__aicore__ inline void concat_4d_impl(const asckit_concat4d_params_t& p) {
    const uint32_t dim = p.dim;
    uint32_t d_ne[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        d_ne[i] = (i == dim) ? (p.a_ne[i] + p.b_ne[i]) : p.a_ne[i];
    }
    const uint64_t total_a = static_cast<uint64_t>(p.a_ne[0]) * p.a_ne[1] * p.a_ne[2] * p.a_ne[3];
    const uint64_t total_b = static_cast<uint64_t>(p.b_ne[0]) * p.b_ne[1] * p.b_ne[2] * p.b_ne[3];
    const uint64_t total_d = total_a + total_b;
    if (total_d == 0u) return;

    AscendC::GlobalTensor<T> gA, gB, gD;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.a)), total_a);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.b)), total_b);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)), total_d);

    constexpr uint32_t kAlign = 32u / sizeof(T);
    const AscendC::DataCopyPadExtParams<T> pad{false, 0u, 0u, static_cast<T>(0)};

    // Fast batched Gather dim==0 path for small inner dims (e.g. Qwen3.5 conv_state [3,6144] + qkv [1,6144] -> [4,6144]!).
    // Zero scalar UB loops! ONE hardware Gather merges BOTH A and B per 512-row tile!
    const uint32_t na = p.a_ne[0];
    const uint32_t nb = p.b_ne[0];
    const uint32_t nd = d_ne[0];
    if (dim == 0u && na <= 32u && nb <= 32u) {
        constexpr uint32_t kTR = 512u;
        const uint32_t na_p   = (na + kAlign - 1u) & ~(kAlign - 1u);
        const uint32_t nb_p   = (nb + kAlign - 1u) & ~(kAlign - 1u);
        const uint32_t off_b  = kTR * na_p;
        const uint32_t max_d  = ((kTR * nd) + 63u) & ~63u;
        const uint64_t n_rows = static_cast<uint64_t>(d_ne[1]) * d_ne[2] * d_ne[3];
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bAB, bD, bIdx, bStep;
        pipe.InitBuffer(bAB,   (off_b + kTR * nb_p) * sizeof(T));
        pipe.InitBuffer(bD,    max_d * sizeof(T));
        pipe.InitBuffer(bIdx,  max_d * sizeof(uint32_t));
        pipe.InitBuffer(bStep, 512u * sizeof(int32_t));
        auto ubAB   = bAB.Get<T>();
        auto ubA    = ubAB[0];
        auto ubB    = ubAB[off_b];
        auto ubD    = bD.Get<T>();
        auto ubIdx  = bIdx.Get<uint32_t>();
        auto ubIdxI = bIdx.Get<int32_t>();
        auto ubStep = bStep.Get<int32_t>();
        // Build unified gather index once with 32B-aligned vector Add chunks!
        {
            const uint32_t n_b = (n_rows < kTR) ? static_cast<uint32_t>(n_rows) : kTR;
            uint32_t g_rows = 1u;
            while (((g_rows * nd * sizeof(uint32_t)) & 31u) != 0u && g_rows < 8u) g_rows <<= 1u;
            const uint32_t init_r = (n_b < g_rows) ? n_b : g_rows;
            const uint32_t chunk  = init_r * nd;
            __ubuf__ int32_t* pIx = (__ubuf__ int32_t*)ubIdx.GetPhyAddr();
            __ubuf__ int32_t* pSt = (__ubuf__ int32_t*)ubStep.GetPhyAddr();
            for (uint32_t r = 0u; r < init_r; ++r) {
                for (uint32_t c = 0u; c < na; ++c) {
                    pIx[r * nd + c] = static_cast<int32_t>((r * na_p + c) * sizeof(T));
                    pSt[r * nd + c] = static_cast<int32_t>(init_r * na_p * sizeof(T));
                }
                for (uint32_t c = 0u; c < nb; ++c) {
                    pIx[r * nd + na + c] = static_cast<int32_t>((off_b + r * nb_p + c) * sizeof(T));
                    pSt[r * nd + na + c] = static_cast<int32_t>(init_r * nb_p * sizeof(T));
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            if (n_b > init_r) {
                for (uint32_t r = init_r; r < n_b; r += init_r) {
                    const uint32_t rem = (n_b - r) * nd;
                    const uint32_t csz = (rem < chunk) ? rem : chunk;
                    AscendC::Add(ubIdxI[r * nd], ubIdxI[(r - init_r) * nd], ubStep, (csz + 7u) & ~7u);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
        }
        for (uint64_t r0 = 0u; r0 < n_rows; r0 += kTR) {
            const uint32_t rn = (n_rows - r0 < kTR) ? static_cast<uint32_t>(n_rows - r0) : kTR;
            AscendC::DataCopyPad(ubA, gA[r0 * na],
                                 AscendC::DataCopyExtParams{static_cast<uint16_t>(rn), static_cast<uint32_t>(na * sizeof(T)), 0u, 0u, 0u}, pad);
            AscendC::DataCopyPad(ubB, gB[r0 * nb],
                                 AscendC::DataCopyExtParams{static_cast<uint16_t>(rn), static_cast<uint32_t>(nb * sizeof(T)), 0u, 0u, 0u}, pad);
            AscendC::PipeBarrier<PIPE_ALL>();
            const uint32_t out_cnt = ((rn * nd) + 63u) & ~63u;
            AscendC::Gather(ubD, ubAB, ubIdx, 0u, out_cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(gD[r0 * nd], ubD,
                                 AscendC::DataCopyExtParams{1u, static_cast<uint32_t>(rn * nd * sizeof(T)), 0u, 0u, 0u});
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    // Fast DMA path for dim >= 1 (contiguous chunk copies via UB).
    if (dim >= 1u) {
        uint64_t inner_a = 1u, inner_b = 1u, outer = 1u;
        for (uint32_t i = 0u; i <= dim; ++i) { inner_a *= p.a_ne[i]; inner_b *= p.b_ne[i]; }
        for (uint32_t i = dim + 1u; i < 4u; ++i) outer *= d_ne[i];
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bBuf;
        pipe.InitBuffer(bBuf, kRowChunk * sizeof(T));
        auto ub = bBuf.Get<T>();
        auto copy_1d = [&](const AscendC::GlobalTensor<T>& src, uint64_t soff, uint64_t doff, uint64_t cnt) __aicore__ {
            for (uint64_t c0 = 0u; c0 < cnt; c0 += kRowChunk) {
                const uint32_t cn = (cnt - c0 < kRowChunk) ? static_cast<uint32_t>(cnt - c0) : kRowChunk;
                AscendC::DataCopyPad(ub, src[soff + c0],
                                     AscendC::DataCopyExtParams{1u, static_cast<uint32_t>(cn * sizeof(T)), 0u, 0u, 0u}, pad);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyPad(gD[doff + c0], ub,
                                     AscendC::DataCopyExtParams{1u, static_cast<uint32_t>(cn * sizeof(T)), 0u, 0u, 0u});
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        };
        for (uint64_t o = 0u; o < outer; ++o) {
            const uint64_t doff = o * (inner_a + inner_b);
            copy_1d(gA, o * inner_a, doff, inner_a);
            copy_1d(gB, o * inner_b, doff + inner_a, inner_b);
        }
        return;
    }

    // General dim == 0 DMA copy per row.
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bBuf;
    pipe.InitBuffer(bBuf, kRowChunk * sizeof(T));
    auto ub = bBuf.Get<T>();
    const uint64_t n_rows = static_cast<uint64_t>(d_ne[1]) * d_ne[2] * d_ne[3];
    for (uint64_t r = 0u; r < n_rows; ++r) {
        for (uint32_t c0 = 0u; c0 < na; c0 += kRowChunk) {
            const uint32_t cn = (na - c0 < kRowChunk) ? (na - c0) : kRowChunk;
            AscendC::DataCopyPad(ub, gA[r * na + c0],
                                 AscendC::DataCopyExtParams{1u, static_cast<uint32_t>(cn * sizeof(T)), 0u, 0u, 0u}, pad);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(gD[r * nd + c0], ub,
                                 AscendC::DataCopyExtParams{1u, static_cast<uint32_t>(cn * sizeof(T)), 0u, 0u, 0u});
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t c0 = 0u; c0 < nb; c0 += kRowChunk) {
            const uint32_t cn = (nb - c0 < kRowChunk) ? (nb - c0) : kRowChunk;
            AscendC::DataCopyPad(ub, gB[r * nb + c0],
                                 AscendC::DataCopyExtParams{1u, static_cast<uint32_t>(cn * sizeof(T)), 0u, 0u, 0u}, pad);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(gD[r * nd + na + c0], ub,
                                 AscendC::DataCopyExtParams{1u, static_cast<uint32_t>(cn * sizeof(T)), 0u, 0u, 0u});
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

template <typename T>
__aicore__ inline void repeat_4d_impl(const asckit_repeat4d_params_t& p) {
    const uint64_t total_s = static_cast<uint64_t>(p.s_ne[0]) * p.s_ne[1] * p.s_ne[2] * p.s_ne[3];
    const uint64_t total_d = static_cast<uint64_t>(p.d_ne[0]) * p.d_ne[1] * p.d_ne[2] * p.d_ne[3];
    if (total_s == 0u || total_d == 0u) return;

    AscendC::GlobalTensor<T> gS, gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.src)), total_s);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)), total_d);

    for (uint32_t i3 = 0u; i3 < p.d_ne[3]; ++i3) {
        const uint32_t s3 = i3 % p.s_ne[3];
        for (uint32_t i2 = 0u; i2 < p.d_ne[2]; ++i2) {
            const uint32_t s2 = i2 % p.s_ne[2];
            for (uint32_t i1 = 0u; i1 < p.d_ne[1]; ++i1) {
                const uint32_t s1 = i1 % p.s_ne[1];
                const uint64_t s_row = ((static_cast<uint64_t>(s3) * p.s_ne[2] + s2) * p.s_ne[1] + s1) * p.s_ne[0];
                const uint64_t d_row = ((static_cast<uint64_t>(i3) * p.d_ne[2] + i2) * p.d_ne[1] + i1) * p.d_ne[0];
                for (uint32_t i0 = 0u; i0 < p.d_ne[0]; ++i0) {
                    gD.SetValue(d_row + i0, gS.GetValue(s_row + (i0 % p.s_ne[0])));
                }
            }
        }
    }
}

template <typename T>
__aicore__ inline void pad_4d_impl(const asckit_pad4d_params_t& p) {
    const uint64_t total_s = static_cast<uint64_t>(p.s_ne[0]) * p.s_ne[1] * p.s_ne[2] * p.s_ne[3];
    const uint64_t total_d = static_cast<uint64_t>(p.d_ne[0]) * p.d_ne[1] * p.d_ne[2] * p.d_ne[3];
    if (total_d == 0u) return;

    AscendC::GlobalTensor<T> gS, gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.src)), total_s);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)), total_d);

    constexpr uint32_t kTile = 4096u;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bBuf, bZ;
    pipe.InitBuffer(bBuf, kTile * sizeof(T));
    pipe.InitBuffer(bZ,   kTile * sizeof(T));
    auto ubBuf = bBuf.Get<T>();
    auto ubZ   = bZ.Get<T>();
    AscendC::Duplicate(ubZ.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                       static_cast<int32_t>(kTile * sizeof(T) / 2u));
    AscendC::PipeBarrier<PIPE_ALL>();
    const AscendC::DataCopyPadExtParams<T> np{false, 0u, 0u, static_cast<T>(0)};

    for (uint32_t i3 = 0u; i3 < p.d_ne[3]; ++i3) {
        const bool in3 = (i3 >= p.lp[3] && i3 < p.lp[3] + p.s_ne[3]);
        for (uint32_t i2 = 0u; i2 < p.d_ne[2]; ++i2) {
            const bool in2 = in3 && (i2 >= p.lp[2] && i2 < p.lp[2] + p.s_ne[2]);
            for (uint32_t i1 = 0u; i1 < p.d_ne[1]; ++i1) {
                const bool in1 = in2 && (i1 >= p.lp[1] && i1 < p.lp[1] + p.s_ne[1]);
                const uint64_t d_row = ((static_cast<uint64_t>(i3) * p.d_ne[2] + i2) * p.d_ne[1] + i1) * p.d_ne[0];
                if (!in1) {
                    for (uint32_t c0 = 0u; c0 < p.d_ne[0]; c0 += kTile) {
                        const uint32_t cn = (p.d_ne[0] - c0 < kTile) ? (p.d_ne[0] - c0) : kTile;
                        AscendC::DataCopyPad(gD[d_row + c0], ubZ,
                                             AscendC::DataCopyExtParams{1u, cn * static_cast<uint32_t>(sizeof(T)), 0u, 0u, 0u});
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                } else {
                    const uint64_t s_row = (((static_cast<uint64_t>(i3 - p.lp[3]) * p.s_ne[2]) + (i2 - p.lp[2])) *
                                            p.s_ne[1] + (i1 - p.lp[1])) * p.s_ne[0];
                    for (uint32_t c0 = 0u; c0 < p.lp[0]; c0 += kTile) {
                        const uint32_t cn = (p.lp[0] - c0 < kTile) ? (p.lp[0] - c0) : kTile;
                        AscendC::DataCopyPad(gD[d_row + c0], ubZ,
                                             AscendC::DataCopyExtParams{1u, cn * static_cast<uint32_t>(sizeof(T)), 0u, 0u, 0u});
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t c0 = 0u; c0 < p.s_ne[0]; c0 += kTile) {
                        const uint32_t cn = (p.s_ne[0] - c0 < kTile) ? (p.s_ne[0] - c0) : kTile;
                        const AscendC::DataCopyExtParams ep{1u, cn * static_cast<uint32_t>(sizeof(T)), 0u, 0u, 0u};
                        AscendC::DataCopyPad(ubBuf, gS[s_row + c0], ep, np);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopyPad(gD[d_row + p.lp[0] + c0], ubBuf, ep);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    const uint32_t r_start = p.lp[0] + p.s_ne[0];
                    for (uint32_t c0 = r_start; c0 < p.d_ne[0]; c0 += kTile) {
                        const uint32_t cn = (p.d_ne[0] - c0 < kTile) ? (p.d_ne[0] - c0) : kTile;
                        AscendC::DataCopyPad(gD[d_row + c0], ubZ,
                                             AscendC::DataCopyExtParams{1u, cn * static_cast<uint32_t>(sizeof(T)), 0u, 0u, 0u});
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
            }
        }
    }
}

extern "C" __global__ __aicore__ void asckit_k_concat_4d_u16(asckit_concat4d_params_t p) { concat_4d_impl<uint16_t>(p); }
extern "C" __global__ __aicore__ void asckit_k_concat_4d_u32(asckit_concat4d_params_t p) { concat_4d_impl<uint32_t>(p); }
extern "C" __global__ __aicore__ void asckit_k_repeat_4d_u16(asckit_repeat4d_params_t p) { repeat_4d_impl<uint16_t>(p); }
extern "C" __global__ __aicore__ void asckit_k_repeat_4d_u32(asckit_repeat4d_params_t p) { repeat_4d_impl<uint32_t>(p); }
extern "C" __global__ __aicore__ void asckit_k_pad_4d_u16(asckit_pad4d_params_t p)       { pad_4d_impl<uint16_t>(p); }
extern "C" __global__ __aicore__ void asckit_k_pad_4d_u32(asckit_pad4d_params_t p)       { pad_4d_impl<uint32_t>(p); }
