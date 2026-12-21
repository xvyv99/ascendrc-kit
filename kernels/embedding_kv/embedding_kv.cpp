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

    AscendC::GlobalTensor<T> gS, gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.src)),
                       static_cast<uint64_t>(p.src_rows) * p.cols);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)),
                       static_cast<uint64_t>(p.n_idx) * p.cols);

    for (uint32_t i = 0; i < p.n_idx; ++i) {
        const int64_t row = read_idx(p.idx, i, is_i64);
        copy_row_pipelined(gS, static_cast<uint64_t>(row) * p.cols,
                           gD, static_cast<uint64_t>(i) * p.cols, qCopy, p.cols);
    }
}

template <typename T>
__aicore__ inline void set_rows_impl(const asckit_rows_params_t& p) {
    if (p.n_idx == 0 || p.cols == 0) return;
    const bool is_i64 = p.idx_is_i64 != 0;

    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> qCopy;
    pipe.InitBuffer(qCopy, 2, kRowChunk * sizeof(T));

    AscendC::GlobalTensor<T> gS, gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.src)),
                       static_cast<uint64_t>(p.n_idx) * p.cols);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)),
                       static_cast<uint64_t>(p.dst_rows) * p.cols);

    for (uint32_t i = 0; i < p.n_idx; ++i) {
        const int64_t dst_row = read_idx(p.idx, i, is_i64);
        copy_row_pipelined(gS, static_cast<uint64_t>(i) * p.cols,
                           gD, static_cast<uint64_t>(dst_row) * p.cols, qCopy, p.cols);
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

extern "C" __global__ __aicore__ void asckit_k_cont_4d_f32(asckit_cont4d_params_t p) {
    cont_4d_impl<float>(p);
}

extern "C" __global__ __aicore__ void asckit_k_cont_4d_f16(asckit_cont4d_params_t p) {
    cont_4d_impl<half>(p);
}
