#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"

namespace {

static constexpr uint32_t kEwiseTileElems = 8192;  // 2 * 3 * 32KB = 192KB <= 248KB UB
static constexpr uint32_t kBufNum         = 2;

static constexpr uint32_t kOpAdd = 0;
static constexpr uint32_t kOpSub = 1;
static constexpr uint32_t kOpMul = 2;
static constexpr uint32_t kOpDiv = 3;

template <typename T>
__aicore__ inline void load_slice(const AscendC::LocalTensor<T>& dst,
                                  const AscendC::GlobalTensor<T>& src,
                                  uint64_t offset, uint32_t count) {
    constexpr uint32_t kAlignElems = 32u / sizeof(T);
    if ((count % kAlignElems) == 0 && ((offset * sizeof(T)) % 32u) == 0) {
        AscendC::DataCopy(dst, src[offset], count);
    } else {
        AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> pad{true, 0, 0, static_cast<T>(0)};
        AscendC::DataCopyPad(dst, src[offset], p, pad);
    }
}

template <typename T>
__aicore__ inline void store_slice(const AscendC::GlobalTensor<T>& dst,
                                   uint64_t offset,
                                   const AscendC::LocalTensor<T>& src,
                                   uint32_t count) {
    constexpr uint32_t kAlignElems = 32u / sizeof(T);
    if ((count % kAlignElems) == 0 && ((offset * sizeof(T)) % 32u) == 0) {
        AscendC::DataCopy(dst[offset], src, count);
    } else {
        AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(dst[offset], src, p);
    }
}

template <typename T>
__aicore__ inline void apply_ewise_op(const AscendC::LocalTensor<T>& dst,
                                      const AscendC::LocalTensor<T>& a,
                                      const AscendC::LocalTensor<T>& b,
                                      uint32_t op, uint32_t count) {
    if (op == kOpAdd)      AscendC::Add(dst, a, b, count);
    else if (op == kOpSub) AscendC::Sub(dst, a, b, count);
    else if (op == kOpMul) AscendC::Mul(dst, a, b, count);
    else                   AscendC::Div(dst, a, b, count);
}

template <typename T>
__aicore__ inline void ewise_impl(const asckit_ewise_params_t& p) {
    const uint64_t rows = p.rows;
    const uint64_t cols = p.cols;
    const uint64_t total = rows * cols;
    if (total == 0) return;

    AscendC::GlobalTensor<T> gA, gB, gD;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.a)), total);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)), total);

    // Fast 1D double-buffered path (same shape or scalar broadcast).
    if (p.b_mode == 0 || p.b_mode == 2) {
        const uint64_t b_len = (p.b_mode == 0) ? total : 1u;
        gB.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.b)), b_len);

        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::VECIN, kBufNum>  qA, qB;
        AscendC::TQue<AscendC::QuePosition::VECOUT, kBufNum> qD;
        pipe.InitBuffer(qA, kBufNum, kEwiseTileElems * sizeof(T));
        pipe.InitBuffer(qB, (p.b_mode == 0) ? kBufNum : 1, (p.b_mode == 0) ? (kEwiseTileElems * sizeof(T)) : 64);
        pipe.InitBuffer(qD, kBufNum, kEwiseTileElems * sizeof(T));

        T b_scalar = static_cast<T>(0);
        if (p.b_mode == 2) {
            auto lB = qB.AllocTensor<T>();
            AscendC::DataCopyExtParams bp{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<T> pad{true, 0, 0, static_cast<T>(0)};
            AscendC::DataCopyPad(lB, gB[0], bp, pad);
            qB.EnQue(lB);
            lB = qB.template DeQue<T>();
            b_scalar = lB.GetValue(0);
            qB.FreeTensor(lB);
        }

        for (uint64_t off = 0; off < total; off += kEwiseTileElems) {
            const uint32_t cnt  = (total - off < kEwiseTileElems) ? static_cast<uint32_t>(total - off) : kEwiseTileElems;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);

            auto lA = qA.AllocTensor<T>();
            load_slice(lA, gA, off, cnt);
            qA.EnQue(lA);

            AscendC::LocalTensor<T> lB;
            if (p.b_mode == 0) {
                lB = qB.AllocTensor<T>();
                load_slice(lB, gB, off, cnt);
                qB.EnQue(lB);
            }

            lA = qA.template DeQue<T>();
            auto lD = qD.AllocTensor<T>();
            if (p.b_mode == 0) {
                lB = qB.template DeQue<T>();
                apply_ewise_op(lD, lA, lB, p.op, cpad);
                qB.FreeTensor(lB);
            } else {
                const float sf = static_cast<float>(b_scalar);
                if (p.op == kOpAdd)      AscendC::Adds(lD, lA, static_cast<T>(sf), cpad);
                else if (p.op == kOpSub) AscendC::Adds(lD, lA, static_cast<T>(-sf), cpad);
                else if (p.op == kOpMul) AscendC::Muls(lD, lA, static_cast<T>(sf), cpad);
                else {
                    if constexpr (sizeof(T) == 2u) {
                        // Avoid double-rounding half(1.0f / sf) on FP16 scalar division.
                        AscendC::Duplicate(lD, b_scalar, cpad);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Div(lD, lA, lD, cpad);
                    } else {
                        AscendC::Muls(lD, lA, static_cast<T>(1.0f / sf), cpad);
                    }
                }
            }
            qD.EnQue(lD);
            qA.FreeTensor(lA);

            lD = qD.template DeQue<T>();
            store_slice(gD, off, lD, cnt);
            qD.FreeTensor(lD);
        }
        return;
    }

    // Column broadcast path: b_mode == 3 (b has shape [rows, 1], one scalar per row).
    if (p.b_mode == 3) {
        gB.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.b)), rows);
        const uint32_t kRowBuf = 256u;
        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::VECIN, kBufNum>  qA;
        AscendC::TQue<AscendC::QuePosition::VECOUT, kBufNum> qD;
        AscendC::TBuf<AscendC::TPosition::VECCALC>           bCol;
        pipe.InitBuffer(qA,   kBufNum, kEwiseTileElems * sizeof(T));
        pipe.InitBuffer(qD,   kBufNum, kEwiseTileElems * sizeof(T));
        pipe.InitBuffer(bCol, kRowBuf * sizeof(T));
        auto ubB = bCol.Get<T>();

        for (uint64_t r0 = 0; r0 < rows; r0 += kRowBuf) {
            const uint32_t rcnt = (rows - r0 < kRowBuf) ? static_cast<uint32_t>(rows - r0) : kRowBuf;
            load_slice(ubB, gB, r0, rcnt);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t ri = 0; ri < rcnt; ++ri) {
                const uint64_t r = r0 + ri;
                const T b_val    = ubB.GetValue(ri);
                const float sf   = static_cast<float>(b_val);
                const uint64_t row_off = r * cols;
                for (uint64_t c0 = 0; c0 < cols; c0 += kEwiseTileElems) {
                    const uint32_t cnt  = (cols - c0 < kEwiseTileElems) ? static_cast<uint32_t>(cols - c0) : kEwiseTileElems;
                    const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
                    auto lA = qA.AllocTensor<T>();
                    load_slice(lA, gA, row_off + c0, cnt);
                    qA.EnQue(lA);
                    lA = qA.template DeQue<T>();
                    auto lD = qD.AllocTensor<T>();
                    if (p.op == kOpAdd)      AscendC::Adds(lD, lA, static_cast<T>(sf), cpad);
                    else if (p.op == kOpSub) AscendC::Adds(lD, lA, static_cast<T>(-sf), cpad);
                    else if (p.op == kOpMul) AscendC::Muls(lD, lA, static_cast<T>(sf), cpad);
                    else {
                        if constexpr (sizeof(T) == 2u) {
                            AscendC::Duplicate(lD, b_val, cpad);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Div(lD, lA, lD, cpad);
                        } else {
                            AscendC::Muls(lD, lA, static_cast<T>(1.0f / sf), cpad);
                        }
                    }
                    qD.EnQue(lD);
                    qA.FreeTensor(lA);
                    lD = qD.template DeQue<T>();
                    store_slice(gD, row_off + c0, lD, cnt);
                    qD.FreeTensor(lD);
                }
            }
        }
        return;
    }

    // Row broadcast path: b_mode == 1 (b has shape [1, cols]).
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.b)), cols);
    const uint32_t kRowChunk = (cols <= kEwiseTileElems) ? static_cast<uint32_t>(cols) : kEwiseTileElems;
    const uint32_t kChunkPad = asckit::hw::align_up_u32(kRowChunk, 64u);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufNum>  qA;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufNum> qD;
    AscendC::TBuf<AscendC::TPosition::VECCALC>           bRow;
    pipe.InitBuffer(qA, kBufNum, kChunkPad * sizeof(T));
    pipe.InitBuffer(qD, kBufNum, kChunkPad * sizeof(T));
    pipe.InitBuffer(bRow, kChunkPad * sizeof(T));
    auto ubB = bRow.Get<T>();

    if (cols <= kEwiseTileElems) {
        const uint32_t c_u32 = static_cast<uint32_t>(cols);
        const uint32_t cpad  = asckit::hw::align_up_u32(c_u32, 64u);
        load_slice(ubB, gB, 0, c_u32);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint64_t r = 0; r < rows; ++r) {
            auto lA = qA.AllocTensor<T>();
            load_slice(lA, gA, r * cols, c_u32);
            qA.EnQue(lA);

            lA = qA.template DeQue<T>();
            auto lD = qD.AllocTensor<T>();
            apply_ewise_op(lD, lA, ubB, p.op, cpad);
            qD.EnQue(lD);
            qA.FreeTensor(lA);

            lD = qD.template DeQue<T>();
            store_slice(gD, r * cols, lD, c_u32);
            qD.FreeTensor(lD);
        }
    } else {
        for (uint64_t c0 = 0; c0 < cols; c0 += kEwiseTileElems) {
            const uint32_t cnt  = (cols - c0 < kEwiseTileElems) ? static_cast<uint32_t>(cols - c0) : kEwiseTileElems;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            load_slice(ubB, gB, c0, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint64_t r = 0; r < rows; ++r) {
                auto lA = qA.AllocTensor<T>();
                load_slice(lA, gA, r * cols + c0, cnt);
                qA.EnQue(lA);

                lA = qA.template DeQue<T>();
                auto lD = qD.AllocTensor<T>();
                apply_ewise_op(lD, lA, ubB, p.op, cpad);
                qD.EnQue(lD);
                qA.FreeTensor(lA);

                lD = qD.template DeQue<T>();
                store_slice(gD, r * cols + c0, lD, cnt);
                qD.FreeTensor(lD);
            }
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_ewise_f32(asckit_ewise_params_t p) {
    ewise_impl<float>(p);
}

extern "C" __global__ __aicore__ void asckit_k_ewise_f16(asckit_ewise_params_t p) {
    ewise_impl<half>(p);
}

template <typename T>
__aicore__ inline void fill_impl(const asckit_ewise_params_t& p) {
    const uint64_t n = p.rows * p.cols;
    if (n == 0u) return;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufNum> qOut;
    pipe.InitBuffer(qOut, kBufNum, kEwiseTileElems * sizeof(T));

    AscendC::GlobalTensor<T> gD;
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)), n);

    const T val = static_cast<T>(p.scalar0);
    for (uint64_t off = 0u; off < n; off += kEwiseTileElems) {
        const uint32_t cnt  = (n - off < kEwiseTileElems) ? static_cast<uint32_t>(n - off) : kEwiseTileElems;
        const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
        auto lOut = qOut.AllocTensor<T>();
        AscendC::Duplicate(lOut, val, cpad);
        qOut.EnQue(lOut);
        lOut = qOut.template DeQue<T>();
        store_slice(gD, off, lOut, cnt);
        qOut.FreeTensor(lOut);
    }
}

extern "C" __global__ __aicore__ void asckit_k_fill_f32(asckit_ewise_params_t p) {
    fill_impl<float>(p);
}

extern "C" __global__ __aicore__ void asckit_k_fill_f16(asckit_ewise_params_t p) {
    fill_impl<half>(p);
}

extern "C" __global__ __aicore__ void asckit_k_scale_f32(asckit_ewise_params_t p) {
    const uint64_t n = p.rows * p.cols;
    if (n == 0) return;

    const float scale = p.scalar0;
    const float bias  = p.scalar1;

    // Fast single-burst path for n <= 24576 (covers M=1..3 at width 8192 in 1 DMA round-trip).
    if (n <= 24576u) {
        const uint32_t cnt  = static_cast<uint32_t>(n);
        const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bIn, bOut;
        pipe.InitBuffer(bIn,  cpad * sizeof(float));
        pipe.InitBuffer(bOut, cpad * sizeof(float));
        auto ubIn  = bIn.Get<float>();
        auto ubOut = bOut.Get<float>();
        AscendC::GlobalTensor<float> gS, gD;
        gS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.a)), n);
        gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)), n);
        load_slice(ubIn, gS, 0u, cnt);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Muls(ubOut, ubIn, scale, cpad);
        if (bias != 0.0f) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(ubOut, ubOut, bias, cpad);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        store_slice(gD, 0u, ubOut, cnt);
        AscendC::PipeBarrier<PIPE_MTE3>();
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufNum>  qIn;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufNum> qOut;
    pipe.InitBuffer(qIn,  kBufNum, kEwiseTileElems * sizeof(float));
    pipe.InitBuffer(qOut, kBufNum, kEwiseTileElems * sizeof(float));

    AscendC::GlobalTensor<float> gS, gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.a)), n);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)), n);

    for (uint64_t off = 0; off < n; off += kEwiseTileElems) {
        const uint32_t cnt  = (n - off < kEwiseTileElems) ? static_cast<uint32_t>(n - off) : kEwiseTileElems;
        const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);

        auto lIn = qIn.AllocTensor<float>();
        load_slice(lIn, gS, off, cnt);
        qIn.EnQue(lIn);

        lIn = qIn.template DeQue<float>();
        auto lOut = qOut.AllocTensor<float>();
        AscendC::Muls(lOut, lIn, scale, cpad);
        if (bias != 0.0f) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(lOut, lOut, bias, cpad);
        }
        qOut.EnQue(lOut);
        qIn.FreeTensor(lIn);

        lOut = qOut.template DeQue<float>();
        store_slice(gD, off, lOut, cnt);
        qOut.FreeTensor(lOut);
    }
}

extern "C" __global__ __aicore__ void asckit_k_clamp_f32(asckit_ewise_params_t p) {
    const uint64_t n = p.rows * p.cols;
    if (n == 0) return;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufNum>  qIn;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufNum> qOut;
    pipe.InitBuffer(qIn,  kBufNum, kEwiseTileElems * sizeof(float));
    pipe.InitBuffer(qOut, kBufNum, kEwiseTileElems * sizeof(float));

    AscendC::GlobalTensor<float> gS, gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.a)), n);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)), n);

    const float lo = p.scalar0;
    const float hi = p.scalar1;

    for (uint64_t off = 0; off < n; off += kEwiseTileElems) {
        const uint32_t cnt  = (n - off < kEwiseTileElems) ? static_cast<uint32_t>(n - off) : kEwiseTileElems;
        const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);

        auto lIn = qIn.AllocTensor<float>();
        load_slice(lIn, gS, off, cnt);
        qIn.EnQue(lIn);

        lIn = qIn.template DeQue<float>();
        auto lOut = qOut.AllocTensor<float>();
        AscendC::Maxs(lOut, lIn, lo, cpad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(lOut, lOut, hi, cpad);
        qOut.EnQue(lOut);
        qIn.FreeTensor(lIn);

        lOut = qOut.template DeQue<float>();
        store_slice(gD, off, lOut, cnt);
        qOut.FreeTensor(lOut);
    }
}
