#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"
#include "vec_math.h"

namespace {

static constexpr uint32_t kActTileElems = 4096;  // fits double-buffered F32 + temps inside 248KB UB
static constexpr uint32_t kBufNum       = 2;

static constexpr uint32_t kUnarySqr     = 0;
static constexpr uint32_t kUnarySqrt    = 1;
static constexpr uint32_t kUnarySilu    = 2;
static constexpr uint32_t kUnaryGelu    = 3;
static constexpr uint32_t kUnaryRelu    = 4;
static constexpr uint32_t kUnarySigmoid = 5;
static constexpr uint32_t kUnaryTanh    = 6;
static constexpr uint32_t kUnaryExp     = 7;
static constexpr uint32_t kUnaryLog     = 8;
static constexpr uint32_t kUnaryNeg      = 9;
static constexpr uint32_t kUnaryAbs      = 10;
static constexpr uint32_t kUnarySoftplus = 11;
static constexpr uint32_t kUnarySgn      = 12;

static constexpr uint32_t kGluSwiglu = 0;
static constexpr uint32_t kGluGeglu  = 1;
static constexpr uint32_t kGluReglu  = 2;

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

__aicore__ inline void compute_sigmoid_f32(const AscendC::LocalTensor<float>& dst,
                                           const AscendC::LocalTensor<float>& x,
                                           const AscendC::LocalTensor<float>& tmp,
                                           const AscendC::LocalTensor<float>& tmp2,
                                           uint32_t n) {
    AscendC::Muls(tmp, x, -1.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(tmp, tmp, 80.0f, n);  // guard exp(-x) against FP32 overflow for x < -88
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tmp, tmp, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp, tmp, 1.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    asckit::vec::reciprocal_nr_f32(dst, tmp, tmp2, n);
}

__aicore__ inline void compute_tanh_f32(const AscendC::LocalTensor<float>& dst,
                                        const AscendC::LocalTensor<float>& x,
                                        const AscendC::LocalTensor<float>& tmp,
                                        const AscendC::LocalTensor<float>& tmp2,
                                        uint32_t n) {
    // tanh(x) = 2 * sigmoid(2x) - 1
    AscendC::Muls(tmp, x, -2.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(tmp, tmp, 80.0f, n);  // guard exp(-2x) against FP32 overflow for x < -44
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tmp, tmp, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp, tmp, 1.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    asckit::vec::reciprocal_nr_f32(dst, tmp, tmp2, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(dst, dst, 2.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(dst, dst, -1.0f, n);
}

__aicore__ inline void compute_gelu_f32(const AscendC::LocalTensor<float>& dst,
                                        const AscendC::LocalTensor<float>& x,
                                        const AscendC::LocalTensor<float>& t1,
                                        const AscendC::LocalTensor<float>& t2,
                                        uint32_t n) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff       = 0.044715f;
    AscendC::Mul(t1, x, x, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t1, t1, x, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(t1, t1, kCoeff, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(t1, t1, x, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(t1, t1, kSqrt2OverPi, n);
    AscendC::PipeBarrier<PIPE_V>();
    compute_tanh_f32(dst, t1, t1, t2, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(dst, dst, 1.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(dst, dst, x, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(dst, dst, 0.5f, n);
}

__aicore__ inline void apply_unary_f32(const AscendC::LocalTensor<float>& dst,
                                       const AscendC::LocalTensor<float>& x,
                                       const AscendC::LocalTensor<float>& t1,
                                       const AscendC::LocalTensor<float>& t2,
                                       uint32_t op, uint32_t n) {
    switch (op) {
        case kUnarySqr:
            AscendC::Mul(dst, x, x, n);
            break;
        case kUnarySqrt:
            AscendC::Sqrt(dst, x, n);
            break;
        case kUnarySilu:
            compute_sigmoid_f32(dst, x, t1, t2, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(dst, dst, x, n);
            break;
        case kUnaryGelu:
            compute_gelu_f32(dst, x, t1, t2, n);
            break;
        case kUnaryRelu:
            AscendC::Maxs(dst, x, 0.0f, n);
            break;
        case kUnarySigmoid:
            compute_sigmoid_f32(dst, x, t1, t2, n);
            break;
        case kUnaryTanh:
            compute_tanh_f32(dst, x, t1, t2, n);
            break;
        case kUnaryExp:
            AscendC::Exp(dst, x, n);
            break;
        case kUnaryLog:
            AscendC::Ln(dst, x, n);
            break;
        case kUnaryNeg:
            AscendC::Muls(dst, x, -1.0f, n);
            break;
        case kUnarySoftplus:
            // Numerically safe softplus(x): for x > 20, softplus(x) == x to FP32 precision.
            AscendC::Mins(t1, x, 20.0f, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(t1, t1, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(t1, t1, 1.0f, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(t1, t1, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max(dst, t1, x, n);
            break;
        case kUnarySgn: {
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t i = 0u; i < n; ++i) {
                const float v = x.GetValue(i);
                dst.SetValue(i, (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            break;
        }
        default:  // kUnaryAbs
            AscendC::Abs(dst, x, n);
            break;
    }
}

template <typename T>
__aicore__ inline void unary_impl(const asckit_act_params_t& p) {
    const uint64_t n = p.n;
    if (n == 0) return;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufNum>  qIn;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufNum> qOut;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bT1, bT2, bXF, bYF;

    pipe.InitBuffer(qIn,  kBufNum, kActTileElems * sizeof(T));
    pipe.InitBuffer(qOut, kBufNum, kActTileElems * sizeof(T));
    pipe.InitBuffer(bT1, kActTileElems * sizeof(float));
    pipe.InitBuffer(bT2, kActTileElems * sizeof(float));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(bXF, kActTileElems * sizeof(float));
        pipe.InitBuffer(bYF, kActTileElems * sizeof(float));
    }

    auto ubT1 = bT1.Get<float>();
    auto ubT2 = bT2.Get<float>();

    AscendC::GlobalTensor<T> gS, gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.src0)), n);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)), n);

    for (uint64_t off = 0; off < n; off += kActTileElems) {
        const uint32_t cnt  = (n - off < kActTileElems) ? static_cast<uint32_t>(n - off) : kActTileElems;
        const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);

        auto lIn = qIn.AllocTensor<T>();
        load_slice(lIn, gS, off, cnt);
        qIn.EnQue(lIn);

        lIn = qIn.template DeQue<T>();
        auto lOut = qOut.AllocTensor<T>();
        if constexpr (sizeof(T) == sizeof(float)) {
            if (p.pre_scale != 0.0f && p.pre_scale != 1.0f) {
                AscendC::Muls(lIn, lIn, p.pre_scale, cpad);
                AscendC::PipeBarrier<PIPE_V>();
            }
            apply_unary_f32(lOut, lIn, ubT1, ubT2, p.op, cpad);
        } else {
            auto ubXF = bXF.Get<float>();
            auto ubYF = bYF.Get<float>();
            AscendC::Cast(ubXF, lIn, AscendC::RoundMode::CAST_NONE, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            apply_unary_f32(ubYF, ubXF, ubT1, ubT2, p.op, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(lOut, ubYF, AscendC::RoundMode::CAST_RINT, cpad);
        }
        qOut.EnQue(lOut);
        qIn.FreeTensor(lIn);

        lOut = qOut.template DeQue<T>();
        store_slice(gD, off, lOut, cnt);
        qOut.FreeTensor(lOut);
    }
}

template <typename T>
__aicore__ inline void glu_impl(const asckit_act_params_t& p) {
    const uint64_t n = p.n;
    if (n == 0) return;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufNum>  qG, qU;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufNum> qD;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bT1, bT2, bGF, bUF, bDF;

    // UB (FP32): 2*3*16K + 2*16K = 128KB <= 248KB; (FP16): 2*3*8K + 5*16K = 128KB.
    pipe.InitBuffer(qG,  kBufNum, kActTileElems * sizeof(T));
    pipe.InitBuffer(qU,  kBufNum, kActTileElems * sizeof(T));
    pipe.InitBuffer(qD,  kBufNum, kActTileElems * sizeof(T));
    pipe.InitBuffer(bT1, kActTileElems * sizeof(float));
    pipe.InitBuffer(bT2, kActTileElems * sizeof(float));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(bGF, kActTileElems * sizeof(float));
        pipe.InitBuffer(bUF, kActTileElems * sizeof(float));
        pipe.InitBuffer(bDF, kActTileElems * sizeof(float));
    }

    auto ubT1 = bT1.Get<float>();
    auto ubT2 = bT2.Get<float>();
    const uint32_t act_op = (p.op == kGluSwiglu) ? kUnarySilu
                          : (p.op == kGluGeglu)  ? kUnaryGelu
                                                 : kUnaryRelu;

    AscendC::GlobalTensor<T> gG, gU, gD;
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.src0)), n);
    gU.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.src1)), n);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)), n);

    for (uint64_t off = 0; off < n; off += kActTileElems) {
        const uint32_t cnt  = (n - off < kActTileElems) ? static_cast<uint32_t>(n - off) : kActTileElems;
        const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);

        auto lG = qG.AllocTensor<T>();
        auto lU = qU.AllocTensor<T>();
        load_slice(lG, gG, off, cnt);
        load_slice(lU, gU, off, cnt);
        qG.EnQue(lG);
        qU.EnQue(lU);

        lG = qG.template DeQue<T>();
        lU = qU.template DeQue<T>();
        auto lD = qD.AllocTensor<T>();
        if constexpr (sizeof(T) == sizeof(float)) {
            apply_unary_f32(lD, lG, ubT1, ubT2, act_op, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(lD, lD, lU, cpad);
        } else {
            auto ubGF = bGF.Get<float>();
            auto ubUF = bUF.Get<float>();
            auto ubDF = bDF.Get<float>();
            AscendC::Cast(ubGF, lG, AscendC::RoundMode::CAST_NONE, cpad);
            AscendC::Cast(ubUF, lU, AscendC::RoundMode::CAST_NONE, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            apply_unary_f32(ubDF, ubGF, ubT1, ubT2, act_op, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubDF, ubDF, ubUF, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(lD, ubDF, AscendC::RoundMode::CAST_RINT, cpad);
        }
        qD.EnQue(lD);
        qG.FreeTensor(lG);
        qU.FreeTensor(lU);

        lD = qD.template DeQue<T>();
        store_slice(gD, off, lD, cnt);
        qD.FreeTensor(lD);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_unary_f32(asckit_act_params_t p) {
    unary_impl<float>(p);
}

extern "C" __global__ __aicore__ void asckit_k_unary_f16(asckit_act_params_t p) {
    unary_impl<half>(p);
}

extern "C" __global__ __aicore__ void asckit_k_glu_f32(asckit_act_params_t p) {
    glu_impl<float>(p);
}

extern "C" __global__ __aicore__ void asckit_k_glu_f16(asckit_act_params_t p) {
    glu_impl<half>(p);
}

// Fused: dst[r, c] = unary(gate[r, gate_bcast ? 0 : c] + bias[c]) * mul_x[mul_bcast ? 0 : r, c] + res[r, c]
// Covers Qwen4 FFN shared_gate (SIGMOID + bcast MUL + ADD), GDN norm_gated (SIGMOID + MUL),
// and GDN decay gate (bias ADD + SOFTPLUS + bcast MUL) in ONE launch!
extern "C" __global__ __aicore__ void asckit_k_unary_mul_add_f32(asckit_act_fused_params_t p) {
    const uint32_t rows = p.rows;
    const uint32_t cols = p.cols;
    if (rows == 0u || cols == 0u) return;

    const bool has_bias   = (p.bias  != 0u);
    const bool has_mul    = (p.mul_x != 0u);
    const bool has_res    = (p.res   != 0u);
    const bool gate_bcast = (p.flags & 1u) != 0u;
    const bool mul_bcast  = (p.flags & 2u) != 0u;

    const uint64_t total = static_cast<uint64_t>(rows) * cols;
    AscendC::GlobalTensor<float> gG, gB, gM, gR, gD;
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.gate)),
                       gate_bcast ? rows : total);
    if (has_bias) gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.bias)), cols);
    if (has_mul)  gM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.mul_x)),
                                     mul_bcast ? cols : total);
    if (has_res)  gR.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.res)), total);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)), total);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bG, bX, bR, bO, bT1, bT2;
    // 6 * 16 KB = 96 KB << 248 KB
    pipe.InitBuffer(bG,  kActTileElems * sizeof(float));
    pipe.InitBuffer(bX,  kActTileElems * sizeof(float));
    pipe.InitBuffer(bR,  kActTileElems * sizeof(float));
    pipe.InitBuffer(bO,  kActTileElems * sizeof(float));
    pipe.InitBuffer(bT1, kActTileElems * sizeof(float));
    pipe.InitBuffer(bT2, kActTileElems * sizeof(float));
    auto ubG  = bG.Get<float>();
    auto ubX  = bX.Get<float>();
    auto ubR  = bR.Get<float>();
    auto ubO  = bO.Get<float>();
    auto ubT1 = bT1.Get<float>();
    auto ubT2 = bT2.Get<float>();

    // Fast path 1: flat elementwise (no broadcasts): unary(g + bias?) * m? + r?
    if (!gate_bcast && !has_bias && !mul_bcast) {
        for (uint64_t off = 0; off < total; off += kActTileElems) {
            const uint32_t cnt  = (total - off < kActTileElems) ? static_cast<uint32_t>(total - off) : kActTileElems;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            load_slice(ubG, gG, off, cnt);
            if (has_mul) load_slice(ubX, gM, off, cnt);
            if (has_res) load_slice(ubR, gR, off, cnt);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            apply_unary_f32(ubO, ubG, ubT1, ubT2, p.op, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            if (has_mul) {
                AscendC::Mul(ubO, ubO, ubX, cpad);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (has_res) {
                AscendC::Add(ubO, ubO, ubR, cpad);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            store_slice(gD, off, ubO, cnt);
            if (off + kActTileElems < total) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        return;
    }

    // Fast path 2: scalar-per-row gate broadcast (e.g. Qwen4 shared_expert_gate [1, nt] * shexp + moe_out)
    if (gate_bcast && !has_bias && !mul_bcast) {
        for (uint32_t r0 = 0u; r0 < rows; r0 += kActTileElems) {
            const uint32_t rn   = (rows - r0 < kActTileElems) ? (rows - r0) : kActTileElems;
            const uint32_t rpad = asckit::hw::align_up_u32(rn, 64u);
            load_slice(ubG, gG, r0, rn);
            AscendC::PipeBarrier<PIPE_ALL>();
            apply_unary_f32(ubT1, ubG, ubO, ubT2, p.op, rpad);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t ri = 0u; ri < rn; ++ri) {
                const float g_val = ubT1.GetValue(ri);
                const uint64_t row_off = static_cast<uint64_t>(r0 + ri) * cols;
                for (uint32_t c0 = 0u; c0 < cols; c0 += kActTileElems) {
                    const uint32_t cnt  = (cols - c0 < kActTileElems) ? (cols - c0) : kActTileElems;
                    const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
                    if (has_mul) load_slice(ubX, gM, row_off + c0, cnt);
                    if (has_res) load_slice(ubR, gR, row_off + c0, cnt);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (has_mul) {
                        AscendC::Muls(ubO, ubX, g_val, cpad);
                    } else {
                        AscendC::Duplicate(ubO, g_val, cpad);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    if (has_res) {
                        AscendC::Add(ubO, ubO, ubR, cpad);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    store_slice(gD, row_off + c0, ubO, cnt);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        }
        return;
    }

    // Fast path 3: bias and/or row-broadcast mul (e.g. GDN gate: softplus(alpha + ssm_dt) * ssm_a)
    for (uint32_t c0 = 0u; c0 < cols; c0 += kActTileElems) {
        const uint32_t cnt  = (cols - c0 < kActTileElems) ? (cols - c0) : kActTileElems;
        const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
        if (has_bias) load_slice(ubR, gB, c0, cnt);
        if (has_mul && mul_bcast) load_slice(ubX, gM, c0, cnt);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint64_t off = static_cast<uint64_t>(r) * cols + c0;
            if (!gate_bcast) {
                load_slice(ubG, gG, off, cnt);
            } else {
                const float gv = gG.GetValue(r);
                AscendC::Duplicate(ubG, gv, cpad);
            }
            if (has_mul && !mul_bcast) load_slice(ubX, gM, off, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (has_bias) {
                AscendC::Add(ubG, ubG, ubR, cpad);
                AscendC::PipeBarrier<PIPE_V>();
            }
            apply_unary_f32(ubO, ubG, ubT1, ubT2, p.op, cpad);
            AscendC::PipeBarrier<PIPE_V>();
            if (has_mul) {
                AscendC::Mul(ubO, ubO, ubX, cpad);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (has_res) {
                load_slice(ubG, gR, off, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Add(ubO, ubO, ubG, cpad);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            store_slice(gD, off, ubO, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}
