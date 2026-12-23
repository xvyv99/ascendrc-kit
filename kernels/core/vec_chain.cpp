#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"
#include "vec_math.h"

namespace {

static constexpr uint32_t kTileElems = 4096u;  // 16 KB F32

static constexpr uint32_t kVecAdd     = 0u;
static constexpr uint32_t kVecSub     = 1u;
static constexpr uint32_t kVecMul     = 2u;
static constexpr uint32_t kVecDiv     = 3u;
static constexpr uint32_t kVecScale   = 4u;
static constexpr uint32_t kVecClamp   = 5u;
static constexpr uint32_t kVecFill    = 6u;
static constexpr uint32_t kVecCopy    = 7u;
static constexpr uint32_t kVecUnary   = 8u;
static constexpr uint32_t kVecRmsNorm = 9u;
static constexpr uint32_t kVecGlu     = 10u;

static constexpr uint32_t kUnarySqr      = 0u;
static constexpr uint32_t kUnarySqrt     = 1u;
static constexpr uint32_t kUnarySilu     = 2u;
static constexpr uint32_t kUnaryGelu     = 3u;
static constexpr uint32_t kUnaryRelu     = 4u;
static constexpr uint32_t kUnarySigmoid  = 5u;
static constexpr uint32_t kUnaryTanh     = 6u;
static constexpr uint32_t kUnaryExp      = 7u;
static constexpr uint32_t kUnaryLog      = 8u;
static constexpr uint32_t kUnaryNeg      = 9u;
static constexpr uint32_t kUnaryAbs      = 10u;
static constexpr uint32_t kUnarySoftplus = 11u;
static constexpr uint32_t kUnarySgn      = 12u;

static constexpr uint32_t kGluSwiglu = 0u;
static constexpr uint32_t kGluGeglu  = 1u;
static constexpr uint32_t kGluReglu  = 2u;

__aicore__ inline void load_f32(const AscendC::LocalTensor<float>& dst,
                                const AscendC::GlobalTensor<float>& src,
                                uint64_t base_addr, uint64_t offset, uint32_t count) {
    if ((count % 8u) == 0u && (offset % 8u) == 0u && (base_addr & 31u) == 0u) {
        AscendC::DataCopy(dst, src[offset], count);
    } else {
        AscendC::DataCopyExtParams p{1u, static_cast<uint32_t>(count * 4u), 0u, 0u, 0u};
        AscendC::DataCopyPadExtParams<float> pad{true, 0u, 0u, 0.0f};
        AscendC::DataCopyPad(dst, src[offset], p, pad);
    }
}

__aicore__ inline void store_f32(const AscendC::GlobalTensor<float>& dst,
                                 uint64_t base_addr, uint64_t offset,
                                 const AscendC::LocalTensor<float>& src,
                                 uint32_t count) {
    if ((count % 8u) == 0u && (offset % 8u) == 0u && (base_addr & 31u) == 0u) {
        AscendC::DataCopy(dst[offset], src, count);
    } else {
        AscendC::DataCopyExtParams p{1u, static_cast<uint32_t>(count * 4u), 0u, 0u, 0u};
        AscendC::DataCopyPad(dst[offset], src, p);
    }
}

__aicore__ inline void vc_sigmoid(const AscendC::LocalTensor<float>& dst,
                                  const AscendC::LocalTensor<float>& x,
                                  const AscendC::LocalTensor<float>& t1,
                                  const AscendC::LocalTensor<float>& t2,
                                  uint32_t n) {
    AscendC::Muls(t1, x, -1.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(t1, t1, 80.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(t1, t1, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t1, t1, 1.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    asckit::vec::reciprocal_nr_f32(dst, t1, t2, n);
}

__aicore__ inline void vc_tanh(const AscendC::LocalTensor<float>& dst,
                               const AscendC::LocalTensor<float>& x,
                               const AscendC::LocalTensor<float>& t1,
                               const AscendC::LocalTensor<float>& t2,
                               uint32_t n) {
    AscendC::Muls(t1, x, -2.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(t1, t1, 80.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(t1, t1, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t1, t1, 1.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    asckit::vec::reciprocal_nr_f32(dst, t1, t2, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(dst, dst, 2.0f, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(dst, dst, -1.0f, n);
}

__aicore__ inline void vc_unary(const AscendC::LocalTensor<float>& dst,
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
            vc_sigmoid(dst, x, t1, t2, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(dst, dst, x, n);
            break;
        case kUnaryGelu: {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            AscendC::Mul(t1, x, x, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(t1, t1, x, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(t1, t1, 0.044715f, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(t1, t1, x, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(t1, t1, kSqrt2OverPi, n);
            AscendC::PipeBarrier<PIPE_V>();
            vc_tanh(dst, t1, t1, t2, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(dst, dst, 1.0f, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(dst, dst, x, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(dst, dst, 0.5f, n);
            break;
        }
        case kUnaryRelu:
            AscendC::Maxs(dst, x, 0.0f, n);
            break;
        case kUnarySigmoid:
            vc_sigmoid(dst, x, t1, t2, n);
            break;
        case kUnaryTanh:
            vc_tanh(dst, x, t1, t2, n);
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
        default:
            AscendC::Abs(dst, x, n);
            break;
    }
}

__aicore__ inline void vc_ewise(const AscendC::LocalTensor<float>& dst,
                                const AscendC::LocalTensor<float>& a,
                                const AscendC::LocalTensor<float>& b,
                                uint32_t op, uint32_t n) {
    if (op == kVecAdd)      AscendC::Add(dst, a, b, n);
    else if (op == kVecSub) AscendC::Sub(dst, a, b, n);
    else if (op == kVecMul) AscendC::Mul(dst, a, b, n);
    else                    AscendC::Div(dst, a, b, n);
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_vec_chain_f32(asckit_vec_chain_params_t p) {
    const uint32_t count = p.count;
    if (count == 0u || count > ASCKIT_VEC_CHAIN_MAX_OPS) return;

    // UB: Desc(1.8K) + A(16K) + B(16K) + D(16K) + T1(16K) + T2(16K) + RedA(1K) + RedB(1K) + Sc(0.5K) = 84.3 KB << 248 KB
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bDesc, bA, bB, bD, bT1, bT2, bRedA, bRedB, bSc;
    pipe.InitBuffer(bDesc, ASCKIT_VEC_CHAIN_MAX_OPS * sizeof(asckit_vec_desc_t));
    pipe.InitBuffer(bA,    kTileElems * sizeof(float));
    pipe.InitBuffer(bB,    kTileElems * sizeof(float));
    pipe.InitBuffer(bD,    kTileElems * sizeof(float));
    pipe.InitBuffer(bT1,   kTileElems * sizeof(float));
    pipe.InitBuffer(bT2,   kTileElems * sizeof(float));
    pipe.InitBuffer(bRedA, 256u * sizeof(float));
    pipe.InitBuffer(bRedB, 256u * sizeof(float));
    pipe.InitBuffer(bSc,   64u * sizeof(float));

    auto ubDesc = bDesc.Get<uint32_t>();
    auto ubA    = bA.Get<float>();
    auto ubB    = bB.Get<float>();
    auto ubD    = bD.Get<float>();
    auto ubT1   = bT1.Get<float>();
    auto ubT2   = bT2.Get<float>();
    auto ubRedA = bRedA.Get<float>();
    auto ubRedB = bRedB.Get<float>();
    auto ubSc   = bSc.Get<float>();

    AscendC::GlobalTensor<uint32_t> gDesc;
    const uint32_t desc_u32 = count * (sizeof(asckit_vec_desc_t) / 4u);
    gDesc.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(p.descs)), desc_u32);
    AscendC::DataCopyPad(ubDesc, gDesc, AscendC::DataCopyExtParams{1u, desc_u32 * 4u, 0u, 0u, 0u},
                         AscendC::DataCopyPadExtParams<uint32_t>{false, 0u, 0u, 0u});
    AscendC::PipeBarrier<PIPE_ALL>();

    __ubuf__ const asckit_vec_desc_t* pDescs =
        reinterpret_cast<__ubuf__ const asckit_vec_desc_t*>(ubDesc.GetPhyAddr());

    // Track last small output in ubD so back-to-back ops skip the redundant GM->UB read!
    uint64_t last_dst = 0u;
    uint64_t last_n   = 0u;

    for (uint32_t k = 0u; k < count; ++k) {
        const uint64_t src0  = pDescs[k].src0;
        const uint64_t src1  = pDescs[k].src1;
        const uint64_t dst   = pDescs[k].dst;
        const uint32_t op    = pDescs[k].op;
        const uint32_t subop = pDescs[k].subop;
        const uint32_t rows  = pDescs[k].rows;
        const uint32_t cols  = pDescs[k].cols;
        const float    alpha = pDescs[k].alpha;
        const float    beta  = pDescs[k].beta;
        const uint32_t flags = pDescs[k].flags;
        const uint64_t total = static_cast<uint64_t>(rows) * cols;
        if (total == 0u) continue;

        AscendC::GlobalTensor<float> gA, gB, gD;
        gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(dst)), total);

        if (op == kVecFill) {
            for (uint64_t off = 0u; off < total; off += kTileElems) {
                const uint32_t cnt  = (total - off < kTileElems) ? static_cast<uint32_t>(total - off) : kTileElems;
                const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
                AscendC::Duplicate(ubD, alpha, cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
                store_f32(gD, dst, off, ubD, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            last_dst = dst;
            last_n   = total;
            continue;
        }

        gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(src0)), total);

        if (op == kVecRmsNorm) {
            if (cols > kTileElems) {
                last_dst = 0u; last_n = 0u;
                continue;
            }
            const bool has_w = (flags & 1u) != 0u;
            const uint32_t cpad = asckit::hw::align_up_u32(cols, 64u);
            const float inv_cols = 1.0f / static_cast<float>(static_cast<int32_t>(cols));
            if (has_w) {
                gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(src1)), cols);
                load_f32(ubB, gB, src1, 0u, cols);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            const bool reuse_x = (rows == 1u && src0 == last_dst && total == last_n && total <= kTileElems);
            for (uint32_t r = 0u; r < rows; ++r) {
                const auto& curX = reuse_x ? ubD : ubA;
                if (!reuse_x) {
                    load_f32(ubA, gA, src0, static_cast<uint64_t>(r) * cols, cols);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                if (cpad > cols) {
                    AscendC::Duplicate(ubT1, 0.0f, cpad);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubT1, curX, curX, cols);
                } else {
                    AscendC::Mul(ubT1, curX, curX, cpad);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum(ubRedA, ubT1, ubRedB, static_cast<int32_t>(cpad));
                AscendC::PipeBarrier<PIPE_ALL>();
                const float mean_sq = ubRedA.GetValue(0) * inv_cols;
                ubSc.SetValue(0, mean_sq + alpha);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Rsqrt(ubSc, ubSc, 64u);
                AscendC::PipeBarrier<PIPE_ALL>();
                float rs = ubSc.GetValue(0);
                // 1 Newton-Raphson step in scalar (exact FP32!)
                rs = rs * (1.5f - 0.5f * (mean_sq + alpha) * rs * rs);
                AscendC::Muls(ubD, curX, rs, cpad);
                AscendC::PipeBarrier<PIPE_V>();
                if (has_w) {
                    AscendC::Mul(ubD, ubD, ubB, cpad);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                store_f32(gD, dst, static_cast<uint64_t>(r) * cols, ubD, cols);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            last_dst = (rows == 1u) ? dst : 0u;
            last_n   = (rows == 1u) ? total : 0u;
            continue;
        }

        if (op <= kVecDiv) {
            const uint32_t b_mode = subop;  // 0: same, 1: row bcast [1, cols], 2: scalar bcast
            if (b_mode == 1u && cols <= kTileElems) {
                gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(src1)), cols);
                load_f32(ubB, gB, src1, 0u, cols);
                AscendC::PipeBarrier<PIPE_ALL>();
                const bool reuse_a = (rows == 1u && src0 == last_dst && total == last_n && total <= kTileElems);
                const uint32_t cpad = asckit::hw::align_up_u32(cols, 64u);
                for (uint32_t r = 0u; r < rows; ++r) {
                    const auto& curA = reuse_a ? ubD : ubA;
                    if (!reuse_a) {
                        load_f32(ubA, gA, src0, static_cast<uint64_t>(r) * cols, cols);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    vc_ewise(ubD, curA, ubB, op, cpad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    store_f32(gD, dst, static_cast<uint64_t>(r) * cols, ubD, cols);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                last_dst = (rows == 1u) ? dst : 0u;
                last_n   = (rows == 1u) ? total : 0u;
                continue;
            }
            float b_scalar = 0.0f;
            if (b_mode == 2u) {
                gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(src1)), 1u);
                AscendC::DataCopyPad(ubSc, gB[0], AscendC::DataCopyExtParams{1u, 4u, 0u, 0u, 0u},
                                     AscendC::DataCopyPadExtParams<float>{false, 0u, 0u, 0.0f});
                AscendC::PipeBarrier<PIPE_ALL>();
                b_scalar = ubSc.GetValue(0);
            } else {
                gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(src1)), total);
            }
            const bool reuse_a = (total <= kTileElems && src0 == last_dst && total == last_n);
            const bool reuse_b = (b_mode == 0u && !reuse_a && total <= kTileElems && src1 == last_dst && total == last_n);
            for (uint64_t off = 0u; off < total; off += kTileElems) {
                const uint32_t cnt  = (total - off < kTileElems) ? static_cast<uint32_t>(total - off) : kTileElems;
                const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
                const auto& curA = reuse_a ? ubD : ubA;
                if (!reuse_a) load_f32(ubA, gA, src0, off, cnt);
                if (b_mode == 0u && !reuse_b) load_f32(ubB, gB, src1, off, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (b_mode == 2u) {
                    if (op == kVecAdd)      AscendC::Adds(ubD, curA, b_scalar, cpad);
                    else if (op == kVecSub) AscendC::Adds(ubD, curA, -b_scalar, cpad);
                    else if (op == kVecMul) AscendC::Muls(ubD, curA, b_scalar, cpad);
                    else {
                        AscendC::Duplicate(ubB, b_scalar, cpad);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Div(ubD, curA, ubB, cpad);
                    }
                } else {
                    const auto& curB = reuse_b ? ubD : ubB;
                    vc_ewise(ubD, curA, curB, op, cpad);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                store_f32(gD, dst, off, ubD, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            last_dst = (total <= kTileElems) ? dst : 0u;
            last_n   = (total <= kTileElems) ? total : 0u;
            continue;
        }

        if (op == kVecGlu) {
            gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(src1)), total);
            const uint32_t uop = (subop == kGluSwiglu) ? kUnarySilu
                               : (subop == kGluGeglu)  ? kUnaryGelu
                                                       : kUnaryRelu;
            for (uint64_t off = 0u; off < total; off += kTileElems) {
                const uint32_t cnt  = (total - off < kTileElems) ? static_cast<uint32_t>(total - off) : kTileElems;
                const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
                load_f32(ubA, gA, src0, off, cnt);
                load_f32(ubB, gB, src1, off, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
                vc_unary(ubD, ubA, ubT1, ubT2, uop, cpad);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubD, ubD, ubB, cpad);
                AscendC::PipeBarrier<PIPE_ALL>();
                store_f32(gD, dst, off, ubD, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            last_dst = (total <= kTileElems) ? dst : 0u;
            last_n   = (total <= kTileElems) ? total : 0u;
            continue;
        }

        // kVecScale / kVecClamp / kVecCopy / kVecUnary
        const bool reuse_a = (total <= kTileElems && src0 == last_dst && total == last_n);
        for (uint64_t off = 0u; off < total; off += kTileElems) {
            const uint32_t cnt  = (total - off < kTileElems) ? static_cast<uint32_t>(total - off) : kTileElems;
            const uint32_t cpad = asckit::hw::align_up_u32(cnt, 64u);
            const bool need_ub_copy = reuse_a && (op == kVecUnary) &&
                                      (subop == kUnarySilu || subop == kUnaryGelu || subop == kUnarySgn);
            const auto& curA = (reuse_a && !need_ub_copy) ? ubD : ubA;
            if (!reuse_a) {
                load_f32(ubA, gA, src0, off, cnt);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else if (need_ub_copy) {
                AscendC::Adds(ubA, ubD, 0.0f, cpad);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (op == kVecScale) {
                AscendC::Muls(ubD, curA, alpha, cpad);
                if (beta != 0.0f) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(ubD, ubD, beta, cpad);
                }
            } else if (op == kVecClamp) {
                AscendC::Maxs(ubD, curA, alpha, cpad);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(ubD, ubD, beta, cpad);
            } else if (op == kVecCopy) {
                if (!reuse_a) {
                    AscendC::Adds(ubD, curA, 0.0f, cpad);
                }
            } else {  // kVecUnary
                vc_unary(ubD, curA, ubT1, ubT2, subop, cpad);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            store_f32(gD, dst, off, ubD, cnt);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        last_dst = (total <= kTileElems) ? dst : 0u;
        last_n   = (total <= kTileElems) ? total : 0u;
    }
}
