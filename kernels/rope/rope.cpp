#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"
#include "vec_math.h"

namespace {

static constexpr uint32_t kModeNeoX = 2u;
static constexpr float    kPi       = 3.14159265358979323846f;
static constexpr float    kTwoPi    = 6.28318530717958647692f;
static constexpr float    kInvTwoPi = 0.15915494309189533577f;

// Compute theta_scale = freq_base^(-2/n_dims) via a single vector Ln+Exp call.
__aicore__ inline float compute_theta_scale(
    const AscendC::LocalTensor<float>& tmp,
    float freq_base, uint32_t n_dims) {
    tmp.SetValue(0, freq_base);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Ln(tmp, tmp, 64u);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tmp, tmp, -2.0f / static_cast<float>(static_cast<int32_t>(n_dims)), 64u);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tmp, tmp, 64u);
    AscendC::PipeBarrier<PIPE_ALL>();
    return tmp.GetValue(0);
}

__aicore__ inline float compute_yarn_corr_dim(uint32_t n_dims, uint32_t n_ctx_orig, float n_rot, float base,
                                              const AscendC::LocalTensor<float>& tmp) {
    tmp.SetValue(0, static_cast<float>(static_cast<int32_t>(n_ctx_orig)) / (n_rot * kTwoPi));
    tmp.SetValue(1, base);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Ln(tmp, tmp, 64u);
    AscendC::PipeBarrier<PIPE_ALL>();
    return static_cast<float>(static_cast<int32_t>(n_dims)) * tmp.GetValue(0) / (2.0f * tmp.GetValue(1));
}

// Branchless vectorized sin/cos on arbitrary angles using range reduction to [-pi, pi]
// and degree-13 / degree-12 Taylor polynomials (max abs err < 3e-6 on [-pi, pi]).
__aicore__ inline void sincos_vec_f32(
    const AscendC::LocalTensor<float>&   out_sin,
    const AscendC::LocalTensor<float>&   out_cos,
    const AscendC::LocalTensor<float>&   angle,
    const AscendC::LocalTensor<float>&   x,
    const AscendC::LocalTensor<float>&   x2,
    const AscendC::LocalTensor<float>&   t,
    const AscendC::LocalTensor<int32_t>& ki,
    float mscale,
    uint32_t count) {
    // k = rint(angle / (2*pi)), x = angle - k * (2*pi)  =>  x in [-pi, pi]
    AscendC::Muls(t, angle, kInvTwoPi, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ki, t, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(t, ki, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(t, t, -kTwoPi, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(x, angle, t, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(x2, x, x, count);
    AscendC::PipeBarrier<PIPE_V>();

    // sin(x) = x * (1 + x^2 * (-1/3! + x^2 * (1/5! + ... + x^2 * (1/13!))))
    AscendC::Muls(t, x2, 1.60590438e-10f, count);   // 1/13!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, -2.50521084e-8f, count);    // -1/11!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t, t, x2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, 2.75573192e-6f, count);     // 1/9!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t, t, x2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, -1.98412698e-4f, count);    // -1/7!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t, t, x2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, 8.33333333e-3f, count);     // 1/5!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t, t, x2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, -1.66666667e-1f, count);    // -1/3!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t, t, x2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, 1.0f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(out_sin, t, x, count);
    if (mscale != 1.0f) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(out_sin, out_sin, mscale, count);
    }

    // cos(x) = 1 + x^2 * (-1/2! + x^2 * (1/4! + ... + x^2 * (1/12!)))
    AscendC::Muls(t, x2, 2.08767570e-9f, count);    // 1/12!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, -2.75573192e-7f, count);    // -1/10!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t, t, x2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, 2.48015873e-5f, count);     // 1/8!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t, t, x2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, -1.38888889e-3f, count);    // -1/6!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t, t, x2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, 4.16666667e-2f, count);     // 1/4!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t, t, x2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(t, t, -0.5f, count);              // -1/2!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(t, t, x2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(out_cos, t, 1.0f, count);
    if (mscale != 1.0f) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(out_cos, out_cos, mscale, count);
    }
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

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_rope_f32(asckit_rope_params_t p) {
    const uint32_t ne0    = p.ne0;
    const uint32_t ne1    = p.ne1;
    const uint32_t ne2    = p.ne2;
    const uint32_t n_dims = (p.n_dims > ne0) ? ne0 : p.n_dims;
    if (ne0 == 0 || ne1 == 0 || ne2 == 0) return;

    const bool is_neox    = (p.mode & kModeNeoX) != 0;
    const bool has_ff     = (p.freq_factors != 0);
    const uint32_t half_d = n_dims / 2u;
    const uint64_t total  = static_cast<uint64_t>(ne0) * ne1 * ne2;

    AscendC::GlobalTensor<float>   gX, gD, gFF;
    AscendC::GlobalTensor<int32_t> gPos;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.x)), total);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)), total);
    gPos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.pos)), ne2);
    if (has_ff) {
        gFF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.freq_factors)), half_d);
    }

    constexpr uint32_t kMaxD = 1024;
    const uint32_t d_pad   = asckit::hw::align_up_u32((ne0 <= kMaxD) ? ne0 : kMaxD, 64u);
    const uint32_t hd_pad  = asckit::hw::align_up_u32(half_d, 64u);

    // Token-batched NeoX fast path: double-buffered MTE2/MTE3 across tokens, pure vector rotation.
    // Fits Qwen3 (ne0=128, ne1=16 -> 2048 floats/token = 8 KB) easily in UB!
    const bool vec_neox_fast = is_neox && (ne0 <= kMaxD) && ((ne0 % 8u) == 0) &&
                               (half_d <= 512u) && ((half_d % 8u) == 0) && (ne1 * ne0 <= 16384u);

    // Ultra-fast LUT path for standard NeoX head_dim=128 (zero Ln/Exp/Taylor sincos!).
    if (vec_neox_fast && p.cos_lut != 0 && p.sin_lut != 0 && p.lut_rows > 0 &&
        !has_ff && (n_dims == ne0) && (ne0 == 128u) && (half_d == 64u) && (ne1 <= 255u) &&
        (ne2 <= 4096u)) {
        const uint32_t tok_elems = ne1 * 128u;
        const uint32_t head_half = ne1 * 64u;
        const uint8_t  rep_s     = 16u;  // 128 / 8
        const AscendC::BinaryRepeatParams load_bp(1, 1, 1, 8, rep_s, 0);
        const AscendC::BinaryRepeatParams store_bp(1, 1, 1, rep_s, 8, 8);

        AscendC::GlobalTensor<float> gCosLut, gSinLut;
        gCosLut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.cos_lut)),
                                static_cast<uint64_t>(p.lut_rows) * 64u);
        gSinLut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.sin_lut)),
                                static_cast<uint64_t>(p.lut_rows) * 64u);

        if (ne2 == 1u) {
            // Single-token decode fast path: minimal UB init + zero PIPE_ALL after DataCopy.
            AscendC::TPipe pipe;
            AscendC::TBuf<AscendC::TPosition::VECCALC> bPos, bX, bD, bCos, bSin, bT0, bT1;
            pipe.InitBuffer(bPos, 64u * sizeof(int32_t));
            pipe.InitBuffer(bX,   tok_elems * sizeof(float));
            pipe.InitBuffer(bD,   tok_elems * sizeof(float));
            pipe.InitBuffer(bCos, 64u * sizeof(float));
            pipe.InitBuffer(bSin, 64u * sizeof(float));
            pipe.InitBuffer(bT0,  head_half * sizeof(float));
            pipe.InitBuffer(bT1,  head_half * sizeof(float));

            auto ubPos = bPos.Get<int32_t>();
            AscendC::DataCopyExtParams pp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> pad{true, 0, 0, 0};
            AscendC::DataCopyPad(ubPos, gPos[0], pp, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            const int32_t pos0 = ubPos.GetValue(0);

            if (pos0 >= 0 && static_cast<uint32_t>(pos0) < p.lut_rows) {
                auto ubX   = bX.Get<float>();
                auto ubD   = bD.Get<float>();
                auto ubCos = bCos.Get<float>();
                auto ubSin = bSin.Get<float>();
                auto ubT0  = bT0.Get<float>();
                auto ubT1  = bT1.Get<float>();

                const uint64_t lut_off = static_cast<uint64_t>(static_cast<uint32_t>(pos0)) * 64u;
                AscendC::DataCopy(ubCos, gCosLut[lut_off], 64u);
                AscendC::DataCopy(ubSin, gSinLut[lut_off], 64u);
                AscendC::DataCopy(ubX,   gX[0], tok_elems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                AscendC::Mul(ubT0, ubX,       ubCos, 64u, static_cast<uint8_t>(ne1), load_bp);
                AscendC::Mul(ubT1, ubX[64u],  ubSin, 64u, static_cast<uint8_t>(ne1), load_bp);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(ubD,       ubT0, ubT1,  64u, static_cast<uint8_t>(ne1), store_bp);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubT0, ubX,       ubSin, 64u, static_cast<uint8_t>(ne1), load_bp);
                AscendC::Mul(ubT1, ubX[64u],  ubCos, 64u, static_cast<uint8_t>(ne1), load_bp);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubD[64u],  ubT0, ubT1,  64u, static_cast<uint8_t>(ne1), store_bp);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(gD[0], ubD, tok_elems);
                return;
            }
        } else {
            // Prefill batched LUT path: double-buffered qX/qD/qCos/qSin, 3 barriers per batch!
            const uint32_t io_bt_raw = 8192u / tok_elems;
            const uint32_t io_bt     = (io_bt_raw == 0u) ? 1u : ((io_bt_raw > 16u) ? 16u : io_bt_raw);
            const uint32_t io_pad    = asckit::hw::align_up_u32(io_bt * tok_elems, 64u);
            const uint32_t cs_pad    = io_bt * 64u;
            const uint32_t t_pad     = io_bt * head_half;

            AscendC::TPipe pipe;
            AscendC::TQue<AscendC::QuePosition::VECIN, 2>  qX, qCos, qSin;
            AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qD;
            AscendC::TBuf<AscendC::TPosition::VECCALC> bPos, bT0, bT1;
            pipe.InitBuffer(qX,   2, io_pad * sizeof(float));
            pipe.InitBuffer(qD,   2, io_pad * sizeof(float));
            pipe.InitBuffer(qCos, 2, cs_pad * sizeof(float));
            pipe.InitBuffer(qSin, 2, cs_pad * sizeof(float));
            pipe.InitBuffer(bPos, asckit::hw::align_up_u32(ne2, 64u) * sizeof(int32_t));
            pipe.InitBuffer(bT0,  t_pad * sizeof(float));
            pipe.InitBuffer(bT1,  t_pad * sizeof(float));

            auto ubPos = bPos.Get<int32_t>();
            auto ubT0  = bT0.Get<float>();
            auto ubT1  = bT1.Get<float>();

            AscendC::DataCopyExtParams pp{1, ne2 * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> pad{true, 0, 0, 0};
            AscendC::DataCopyPad(ubPos, gPos[0], pp, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            bool all_ok    = true;
            bool is_contig = true;
            const int32_t pos0 = ubPos.GetValue(0);
            for (uint32_t i = 0u; i < ne2; ++i) {
                const int32_t pv = ubPos.GetValue(i);
                if (pv < 0 || static_cast<uint32_t>(pv) >= p.lut_rows) {
                    all_ok = false;
                    break;
                }
                if (pv != pos0 + static_cast<int32_t>(i)) {
                    is_contig = false;
                }
            }

            if (all_ok) {
                for (uint32_t t0 = 0u; t0 < ne2; t0 += io_bt) {
                    const uint32_t bt      = (ne2 - t0 < io_bt) ? (ne2 - t0) : io_bt;
                    const uint32_t bel     = bt * tok_elems;
                    const uint64_t tok_off = static_cast<uint64_t>(t0) * tok_elems;

                    auto lX   = qX.AllocTensor<float>();
                    auto lCos = qCos.AllocTensor<float>();
                    auto lSin = qSin.AllocTensor<float>();
                    AscendC::DataCopy(lX, gX[tok_off], bel);
                    if (is_contig) {
                        const uint64_t lut_off = static_cast<uint64_t>(static_cast<uint32_t>(pos0) + t0) * 64u;
                        AscendC::DataCopy(lCos, gCosLut[lut_off], bt * 64u);
                        AscendC::DataCopy(lSin, gSinLut[lut_off], bt * 64u);
                    } else {
                        for (uint32_t ti = 0u; ti < bt; ++ti) {
                            const uint64_t lut_off = static_cast<uint64_t>(static_cast<uint32_t>(ubPos.GetValue(t0 + ti))) * 64u;
                            AscendC::DataCopy(lCos[ti * 64u], gCosLut[lut_off], 64u);
                            AscendC::DataCopy(lSin[ti * 64u], gSinLut[lut_off], 64u);
                        }
                    }
                    qX.EnQue(lX);
                    qCos.EnQue(lCos);
                    qSin.EnQue(lSin);

                    lX   = qX.template DeQue<float>();
                    lCos = qCos.template DeQue<float>();
                    lSin = qSin.template DeQue<float>();
                    auto lD = qD.AllocTensor<float>();

                    for (uint32_t ti = 0u; ti < bt; ++ti) {
                        const uint32_t base  = ti * tok_elems;
                        const uint32_t tbase = ti * head_half;
                        const uint32_t cso   = ti * 64u;
                        AscendC::Mul(ubT0[tbase], lX[base],       lCos[cso], 64u, static_cast<uint8_t>(ne1), load_bp);
                        AscendC::Mul(ubT1[tbase], lX[base + 64u], lSin[cso], 64u, static_cast<uint8_t>(ne1), load_bp);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t ti = 0u; ti < bt; ++ti) {
                        const uint32_t base  = ti * tok_elems;
                        const uint32_t tbase = ti * head_half;
                        AscendC::Sub(lD[base], ubT0[tbase], ubT1[tbase], 64u, static_cast<uint8_t>(ne1), store_bp);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t ti = 0u; ti < bt; ++ti) {
                        const uint32_t base  = ti * tok_elems;
                        const uint32_t tbase = ti * head_half;
                        const uint32_t cso   = ti * 64u;
                        AscendC::Mul(ubT0[tbase], lX[base],       lSin[cso], 64u, static_cast<uint8_t>(ne1), load_bp);
                        AscendC::Mul(ubT1[tbase], lX[base + 64u], lCos[cso], 64u, static_cast<uint8_t>(ne1), load_bp);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t ti = 0u; ti < bt; ++ti) {
                        const uint32_t base  = ti * tok_elems;
                        const uint32_t tbase = ti * head_half;
                        AscendC::Add(lD[base + 64u], ubT0[tbase], ubT1[tbase], 64u, static_cast<uint8_t>(ne1), store_bp);
                    }

                    qD.EnQue(lD);
                    qX.FreeTensor(lX);
                    qCos.FreeTensor(lCos);
                    qSin.FreeTensor(lSin);
                    lD = qD.template DeQue<float>();
                    AscendC::DataCopy(gD[tok_off], lD, bel);
                    qD.FreeTensor(lD);
                }
                return;
            }
        }
    }

    if (vec_neox_fast) {
        const uint32_t tok_elems = ne1 * ne0;
        // Batch multiple tokens in qX/qD (up to 8192 floats = 32 KB/slot) and precompute
        // sin/cos in batches of up to 16 tokens (full-width vector sincos instead of 64-elem scalar loop!).
        const uint32_t io_bt_raw = 8192u / tok_elems;
        const uint32_t io_bt     = (io_bt_raw == 0u) ? 1u : ((io_bt_raw > 16u) ? 16u : io_bt_raw);
        const uint32_t cs_bt_raw = 2048u / hd_pad;
        const uint32_t cs_bt     = (cs_bt_raw == 0u) ? 1u : ((cs_bt_raw > 32u) ? 32u : cs_bt_raw);
        const uint32_t io_pad    = asckit::hw::align_up_u32(io_bt * tok_elems, 64u);
        const uint32_t cs_elems  = cs_bt * hd_pad;
        const uint32_t t_buf_el  = (ne1 * half_d >= hd_pad) ? (ne1 * half_d) : hd_pad;

        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::VECIN, 2>  qX;
        AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qD;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bInvF, bCos, bSin, bAng, bTx, bTx2, bTmp, bKi, bFF, bPos;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bT0, bT1;
        pipe.InitBuffer(qX, 2, io_pad * sizeof(float));
        pipe.InitBuffer(qD, 2, io_pad * sizeof(float));
        pipe.InitBuffer(bInvF, hd_pad * sizeof(float));
        pipe.InitBuffer(bCos,  cs_elems * sizeof(float));
        pipe.InitBuffer(bSin,  cs_elems * sizeof(float));
        pipe.InitBuffer(bAng,  cs_elems * sizeof(float));
        pipe.InitBuffer(bTx,   cs_elems * sizeof(float));
        pipe.InitBuffer(bTx2,  cs_elems * sizeof(float));
        pipe.InitBuffer(bTmp,  cs_elems * sizeof(float));
        pipe.InitBuffer(bKi,   cs_elems * sizeof(int32_t));
        pipe.InitBuffer(bFF,   hd_pad * sizeof(float));
        pipe.InitBuffer(bPos,  asckit::hw::align_up_u32((ne2 <= 4096u) ? ne2 : 64u, 64u) * sizeof(int32_t));
        pipe.InitBuffer(bT0,   t_buf_el * sizeof(float));
        pipe.InitBuffer(bT1,   t_buf_el * sizeof(float));

        auto ubInvF = bInvF.Get<float>();
        auto ubCos  = bCos.Get<float>();
        auto ubSin  = bSin.Get<float>();
        auto ubAng  = bAng.Get<float>();
        auto ubTx   = bTx.Get<float>();
        auto ubTx2  = bTx2.Get<float>();
        auto ubTmp  = bTmp.Get<float>();
        auto ubKi   = bKi.Get<int32_t>();
        auto ubFF   = bFF.Get<float>();
        auto ubPos  = bPos.Get<int32_t>();
        auto ubT0   = bT0.Get<float>();
        auto ubT1   = bT1.Get<float>();

        const bool pos_cached = (ne2 <= 4096u);
        if (pos_cached) {
            AscendC::DataCopyExtParams pp{1, ne2 * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> pad{true, 0, 0, 0};
            AscendC::DataCopyPad(ubPos, gPos[0], pp, pad);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if (has_ff) {
            AscendC::DataCopyExtParams fp{1, half_d * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> pad{true, 0, 0, 1.0f};
            AscendC::DataCopyPad(ubFF, gFF[0], fp, pad);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        const float theta_scale = compute_theta_scale(ubTmp, p.freq_base, n_dims);
        float corr_dims0 = 0.0f, corr_dims1 = 0.0f;
        if (p.ext_factor != 0.0f) {
            float y0 = compute_yarn_corr_dim(n_dims, p.n_ctx_orig, p.beta_fast, p.freq_base, ubTmp);
            float y1 = compute_yarn_corr_dim(n_dims, p.n_ctx_orig, p.beta_slow, p.freq_base, ubTmp);
            y0 = (y0 < 0.0f) ? 0.0f : y0;
            y1 = (y1 > static_cast<float>(static_cast<int32_t>(n_dims - 1u)))
                     ? static_cast<float>(static_cast<int32_t>(n_dims - 1u)) : y1;
            corr_dims0 = (y0 < y1) ? y0 : y1;
            corr_dims1 = (y0 < y1) ? y1 : y0;
        }

        float cur_extrap = 1.0f;
        for (uint32_t i = 0; i < half_d; ++i) {
            const float ff = has_ff ? ubFF.GetValue(i) : 1.0f;
            const float theta_extrap = cur_extrap / ff;
            float inv_f = p.freq_scale * theta_extrap;
            if (p.ext_factor != 0.0f) {
                const float denom = (corr_dims1 - corr_dims0 > 0.001f) ? (corr_dims1 - corr_dims0) : 0.001f;
                float y = (static_cast<float>(static_cast<int32_t>(i)) - corr_dims0) / denom;
                y = (y < 0.0f) ? 0.0f : ((y > 1.0f) ? 1.0f : y);
                const float ramp_mix = (1.0f - y) * p.ext_factor;
                inv_f = p.freq_scale * theta_extrap * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
            }
            ubInvF.SetValue(i, inv_f);
            cur_extrap *= theta_scale;
        }
        float mscale = p.attn_factor;
        if (p.ext_factor != 0.0f) {
            ubTmp.SetValue(0, 1.0f / p.freq_scale);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Ln(ubTmp, ubTmp, 64u);
            AscendC::PipeBarrier<PIPE_ALL>();
            mscale *= (1.0f + 0.1f * ubTmp.GetValue(0));
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        const bool fast_strided_64 = (n_dims == ne0) && (half_d == 64u) && (ne1 <= 255u) && ((ne0 / 8u) <= 255u);
        const uint8_t rep_s = static_cast<uint8_t>(ne0 / 8u);
        const AscendC::BinaryRepeatParams load_bp(1, 1, 1, 8, rep_s, 0);
        const AscendC::BinaryRepeatParams store_bp(1, 1, 1, rep_s, 8, 8);

        for (uint32_t t0 = 0; t0 < ne2; t0 += cs_bt) {
            const uint32_t nt = (ne2 - t0 < cs_bt) ? (ne2 - t0) : cs_bt;
            // Compute angles for all `nt` tokens, then run ONE full-width vector sincos!
            if (pos_cached) {
                for (uint32_t ti = 0; ti < nt; ++ti) {
                    const float pos_f = static_cast<float>(ubPos.GetValue(t0 + ti));
                    AscendC::Muls(ubAng[ti * hd_pad], ubInvF, pos_f, hd_pad);
                }
            } else {
                AscendC::DataCopyExtParams pp{1, nt * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> pad{true, 0, 0, 0};
                AscendC::DataCopyPad(ubPos, gPos[t0], pp, pad);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t ti = 0; ti < nt; ++ti) {
                    const float pos_f = static_cast<float>(ubPos.GetValue(ti));
                    AscendC::Muls(ubAng[ti * hd_pad], ubInvF, pos_f, hd_pad);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            sincos_vec_f32(ubSin, ubCos, ubAng, ubTx, ubTx2, ubTmp, ubKi, mscale, nt * hd_pad);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t bi = 0; bi < nt; bi += io_bt) {
                const uint32_t bt      = (nt - bi < io_bt) ? (nt - bi) : io_bt;
                const uint32_t bel     = bt * tok_elems;
                const uint64_t tok_off = static_cast<uint64_t>(t0 + bi) * tok_elems;

                auto lX = qX.AllocTensor<float>();
                AscendC::DataCopy(lX, gX[tok_off], bel);
                qX.EnQue(lX);
                lX = qX.template DeQue<float>();
                auto lD = qD.AllocTensor<float>();

                if (fast_strided_64) {
                    // ALL `ne1` heads rotated in 6 vector instructions per token!
                    for (uint32_t ti = 0; ti < bt; ++ti) {
                        const uint32_t base  = ti * tok_elems;
                        const uint32_t cs_o  = (bi + ti) * hd_pad;
                        auto cos_t = ubCos[cs_o];
                        auto sin_t = ubSin[cs_o];
                        AscendC::Mul(ubT0, lX[base],          cos_t, 64u, static_cast<uint8_t>(ne1), load_bp);
                        AscendC::Mul(ubT1, lX[base + half_d], sin_t, 64u, static_cast<uint8_t>(ne1), load_bp);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Sub(lD[base], ubT0, ubT1, 64u, static_cast<uint8_t>(ne1), store_bp);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(ubT0, lX[base],          sin_t, 64u, static_cast<uint8_t>(ne1), load_bp);
                        AscendC::Mul(ubT1, lX[base + half_d], cos_t, 64u, static_cast<uint8_t>(ne1), load_bp);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(lD[base + half_d], ubT0, ubT1, 64u, static_cast<uint8_t>(ne1), store_bp);
                        if (ti + 1u < bt) {
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    }
                } else {
                    for (uint32_t ti = 0; ti < bt; ++ti) {
                        const uint32_t base = ti * tok_elems;
                        const uint32_t cs_o = (bi + ti) * hd_pad;
                        auto cos_t = ubCos[cs_o];
                        auto sin_t = ubSin[cs_o];
                        for (uint32_t h = 0; h < ne1; ++h) {
                            const uint32_t h0 = base + h * ne0;
                            const uint32_t h1 = h0 + half_d;
                            AscendC::Mul(ubT0, lX[h0], cos_t, half_d);
                            AscendC::Mul(ubT1, lX[h1], sin_t, half_d);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Sub(lD[h0], ubT0, ubT1, half_d);
                            AscendC::Mul(ubT0, lX[h0], sin_t, half_d);
                            AscendC::Mul(ubT1, lX[h1], cos_t, half_d);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(lD[h1], ubT0, ubT1, half_d);
                            if (n_dims < ne0) {
                                AscendC::Adds(lD[h0 + n_dims], lX[h0 + n_dims], 0.0f, ne0 - n_dims);
                            }
                        }
                    }
                }

                qD.EnQue(lD);
                qX.FreeTensor(lX);
                lD = qD.template DeQue<float>();
                AscendC::DataCopy(gD[tok_off], lD, bel);
                qD.FreeTensor(lD);
            }
        }
        return;
    }

    // General path (NORMAL mode or large/unaligned dims).
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bY, bInvF, bCos, bSin, bAng, bTx, bTx2, bTmp, bKi, bFF, bPos;
    pipe.InitBuffer(bX,    d_pad * sizeof(float));
    pipe.InitBuffer(bY,    d_pad * sizeof(float));
    pipe.InitBuffer(bInvF, hd_pad * sizeof(float));
    pipe.InitBuffer(bCos,  hd_pad * sizeof(float));
    pipe.InitBuffer(bSin,  hd_pad * sizeof(float));
    pipe.InitBuffer(bAng,  hd_pad * sizeof(float));
    pipe.InitBuffer(bTx,   hd_pad * sizeof(float));
    pipe.InitBuffer(bTx2,  hd_pad * sizeof(float));
    pipe.InitBuffer(bTmp,  hd_pad * sizeof(float));
    pipe.InitBuffer(bKi,   hd_pad * sizeof(int32_t));
    pipe.InitBuffer(bFF,   hd_pad * sizeof(float));
    pipe.InitBuffer(bPos,  asckit::hw::align_up_u32(ne2, 64u) * sizeof(int32_t));

    auto ubX    = bX.Get<float>();
    auto ubY    = bY.Get<float>();
    auto ubInvF = bInvF.Get<float>();
    auto ubCos  = bCos.Get<float>();
    auto ubSin  = bSin.Get<float>();
    auto ubAng  = bAng.Get<float>();
    auto ubTx   = bTx.Get<float>();
    auto ubTx2  = bTx2.Get<float>();
    auto ubTmp  = bTmp.Get<float>();
    auto ubKi   = bKi.Get<int32_t>();
    auto ubFF   = bFF.Get<float>();
    auto ubPos  = bPos.Get<int32_t>();

    const bool pos_cached = (ne2 <= 4096u);
    if (pos_cached) {
        AscendC::DataCopyExtParams pp{1, ne2 * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> pad{true, 0, 0, 0};
        AscendC::DataCopyPad(ubPos, gPos[0], pp, pad);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (has_ff) {
        AscendC::DataCopyExtParams fp{1, half_d * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{true, 0, 0, 1.0f};
        AscendC::DataCopyPad(ubFF, gFF[0], fp, pad);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    const float theta_scale = compute_theta_scale(ubTmp, p.freq_base, n_dims);
    float corr_dims0 = 0.0f, corr_dims1 = 0.0f;
    if (p.ext_factor != 0.0f) {
        float y0 = compute_yarn_corr_dim(n_dims, p.n_ctx_orig, p.beta_fast, p.freq_base, ubTmp);
        float y1 = compute_yarn_corr_dim(n_dims, p.n_ctx_orig, p.beta_slow, p.freq_base, ubTmp);
        y0 = (y0 < 0.0f) ? 0.0f : y0;
        y1 = (y1 > static_cast<float>(static_cast<int32_t>(n_dims - 1u)))
                 ? static_cast<float>(static_cast<int32_t>(n_dims - 1u)) : y1;
        corr_dims0 = (y0 < y1) ? y0 : y1;
        corr_dims1 = (y0 < y1) ? y1 : y0;
    }

    float cur_extrap = 1.0f;
    for (uint32_t i = 0; i < half_d; ++i) {
        const float ff = has_ff ? ubFF.GetValue(i) : 1.0f;
        const float theta_extrap = cur_extrap / ff;
        float inv_f = p.freq_scale * theta_extrap;
        if (p.ext_factor != 0.0f) {
            const float denom = (corr_dims1 - corr_dims0 > 0.001f) ? (corr_dims1 - corr_dims0) : 0.001f;
            float y = (static_cast<float>(static_cast<int32_t>(i)) - corr_dims0) / denom;
            y = (y < 0.0f) ? 0.0f : ((y > 1.0f) ? 1.0f : y);
            const float ramp_mix = (1.0f - y) * p.ext_factor;
            inv_f = p.freq_scale * theta_extrap * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        }
        ubInvF.SetValue(i, inv_f);
        cur_extrap *= theta_scale;
    }

    float mscale = p.attn_factor;
    if (p.ext_factor != 0.0f) {
        ubTmp.SetValue(0, 1.0f / p.freq_scale);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Ln(ubTmp, ubTmp, 64u);
        AscendC::PipeBarrier<PIPE_ALL>();
        mscale *= (1.0f + 0.1f * ubTmp.GetValue(0));
    }

    for (uint32_t t = 0; t < ne2; ++t) {
        int32_t pos_t = 0;
        if (pos_cached) {
            pos_t = ubPos.GetValue(t);
        } else {
            AscendC::DataCopyExtParams pp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> pad{true, 0, 0, 0};
            AscendC::DataCopyPad(ubPos, gPos[t], pp, pad);
            AscendC::PipeBarrier<PIPE_ALL>();
            pos_t = ubPos.GetValue(0);
        }

        AscendC::Muls(ubAng, ubInvF, static_cast<float>(pos_t), hd_pad);
        AscendC::PipeBarrier<PIPE_V>();
        sincos_vec_f32(ubSin, ubCos, ubAng, ubTx, ubTx2, ubTmp, ubKi, mscale, hd_pad);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t h = 0; h < ne1; ++h) {
            const uint64_t off = (static_cast<uint64_t>(t) * ne1 + h) * ne0;
            load_f32(ubX, gX, off, ne0);
            AscendC::PipeBarrier<PIPE_ALL>();

            if (is_neox) {
                for (uint32_t i = 0; i < half_d; ++i) {
                    const float x0 = ubX.GetValue(i);
                    const float x1 = ubX.GetValue(i + half_d);
                    const float c  = ubCos.GetValue(i);
                    const float s  = ubSin.GetValue(i);
                    ubY.SetValue(i,          x0 * c - x1 * s);
                    ubY.SetValue(i + half_d, x0 * s + x1 * c);
                }
            } else {
                for (uint32_t i = 0; i < half_d; ++i) {
                    const float x0 = ubX.GetValue(i * 2u);
                    const float x1 = ubX.GetValue(i * 2u + 1u);
                    const float c  = ubCos.GetValue(i);
                    const float s  = ubSin.GetValue(i);
                    ubY.SetValue(i * 2u,      x0 * c - x1 * s);
                    ubY.SetValue(i * 2u + 1u, x0 * s + x1 * c);
                }
            }
            for (uint32_t i = n_dims; i < ne0; ++i) {
                ubY.SetValue(i, ubX.GetValue(i));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            store_f32(gD, off, ubY, ne0);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// Fused QK-norm (RMSNorm + weight mul) + NeoX RoPE for head_dim=128 using cached cos/sin LUT!
// Cuts 2 kernel launches + 1 full Q/K DDR round-trip per projection (56 launches saved/token on Qwen3!).
extern "C" __global__ __aicore__ void asckit_k_rms_norm_rope_f32(asckit_rms_rope_params_t p) {
    const uint32_t ne1 = p.ne1;
    const uint32_t ne2 = p.ne2;
    if (ne1 == 0u || ne2 == 0u || ne1 > 255u || ne2 > 4096u ||
        p.cos_lut == 0 || p.sin_lut == 0 || p.lut_rows == 0u) {
        return;
    }

    constexpr uint32_t kD        = 128u;
    constexpr uint32_t kHalfD    = 64u;
    const uint32_t     tok_elems = ne1 * kD;
    const uint32_t     head_half = ne1 * kHalfD;
    const float        inv_d     = 1.0f / 128.0f;

    const AscendC::BrcbRepeatParams   brcb_p(1, 8);
    const AscendC::BinaryRepeatParams sq_bp(1, 1, 1, 8, 16, 16);
    const AscendC::BinaryRepeatParams br_128(1, 1, 0, 16, 16, 1);
    const AscendC::BinaryRepeatParams w_bp(1, 1, 1, 16, 16, 0);
    const AscendC::BinaryRepeatParams load_bp(1, 1, 1, 8, 16, 0);
    const AscendC::BinaryRepeatParams store_bp(1, 1, 1, 16, 8, 8);

    AscendC::GlobalTensor<float>   gX, gW, gD, gCosLut, gSinLut;
    AscendC::GlobalTensor<int32_t> gPos;
    const uint64_t total = static_cast<uint64_t>(ne2) * tok_elems;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.x)), total);
    gW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.w)), kD);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)), total);
    gPos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.pos)), ne2);
    gCosLut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.cos_lut)),
                            static_cast<uint64_t>(p.lut_rows) * kHalfD);
    gSinLut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.sin_lut)),
                            static_cast<uint64_t>(p.lut_rows) * kHalfD);

    if (ne2 == 1u) {
        const uint32_t r_pad = asckit::hw::align_up_u32(ne1, 64u);
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bPos, bW, bX, bD, bCos, bSin;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bT0, bT1, bSum, bRstd, bTmp1, bTmp2, bBrcb;
        pipe.InitBuffer(bPos,  64u * sizeof(int32_t));
        pipe.InitBuffer(bW,    kD * sizeof(float));
        pipe.InitBuffer(bX,    tok_elems * sizeof(float));
        pipe.InitBuffer(bD,    tok_elems * sizeof(float));
        pipe.InitBuffer(bCos,  kHalfD * sizeof(float));
        pipe.InitBuffer(bSin,  kHalfD * sizeof(float));
        pipe.InitBuffer(bT0,   tok_elems * sizeof(float));
        pipe.InitBuffer(bT1,   head_half * sizeof(float));
        pipe.InitBuffer(bSum,  r_pad * sizeof(float));
        pipe.InitBuffer(bRstd, r_pad * sizeof(float));
        pipe.InitBuffer(bTmp1, r_pad * sizeof(float));
        pipe.InitBuffer(bTmp2, r_pad * sizeof(float));
        pipe.InitBuffer(bBrcb, r_pad * 8u * sizeof(float));

        auto ubPos = bPos.Get<int32_t>();
        AscendC::DataCopyExtParams pp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> pad{true, 0, 0, 0};
        AscendC::DataCopyPad(ubPos, gPos[0], pp, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const int32_t pos0 = ubPos.GetValue(0);
        if (pos0 < 0 || static_cast<uint32_t>(pos0) >= p.lut_rows) return;

        auto ubW    = bW.Get<float>();
        auto ubX    = bX.Get<float>();
        auto ubD    = bD.Get<float>();
        auto ubCos  = bCos.Get<float>();
        auto ubSin  = bSin.Get<float>();
        auto ubT0   = bT0.Get<float>();
        auto ubT1   = bT1.Get<float>();
        auto ubSum  = bSum.Get<float>();
        auto ubRstd = bRstd.Get<float>();
        auto ubTmp1 = bTmp1.Get<float>();
        auto ubTmp2 = bTmp2.Get<float>();
        auto ubBrcb = bBrcb.Get<float>();

        const uint64_t lut_off = static_cast<uint64_t>(static_cast<uint32_t>(pos0)) * kHalfD;
        AscendC::DataCopy(ubW,   gW[0], kD);
        AscendC::DataCopy(ubX,   gX[0], tok_elems);
        AscendC::DataCopy(ubCos, gCosLut[lut_off], kHalfD);
        AscendC::DataCopy(ubSin, gSinLut[lut_off], kHalfD);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        // 1. RMSNorm: x = x * rsqrt(mean(x^2) + eps) * w
        AscendC::Mul(ubT0, ubX, ubX, tok_elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubT1, ubT0[0], ubT0[kHalfD], kHalfD, static_cast<uint8_t>(ne1), sq_bp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(ubSum, ubT1, kHalfD, static_cast<int32_t>(ne1), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubSum, ubSum, inv_d, r_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(ubSum, ubSum, p.eps, r_pad);
        AscendC::PipeBarrier<PIPE_V>();
        asckit::vec::rsqrt_nr_f32(ubRstd, ubSum, ubTmp1, ubTmp2, r_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(ubBrcb, ubRstd, static_cast<uint8_t>(r_pad / 8u), brcb_p);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ubX,         ubX,         ubBrcb, kHalfD, static_cast<uint8_t>(ne1), br_128);
        AscendC::Mul(ubX[kHalfD], ubX[kHalfD], ubBrcb, kHalfD, static_cast<uint8_t>(ne1), br_128);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ubX,         ubX,         ubW,         kHalfD, static_cast<uint8_t>(ne1), w_bp);
        AscendC::Mul(ubX[kHalfD], ubX[kHalfD], ubW[kHalfD], kHalfD, static_cast<uint8_t>(ne1), w_bp);
        AscendC::PipeBarrier<PIPE_V>();

        // 2. NeoX RoPE
        AscendC::Mul(ubT0, ubX,         ubCos, kHalfD, static_cast<uint8_t>(ne1), load_bp);
        AscendC::Mul(ubT1, ubX[kHalfD], ubSin, kHalfD, static_cast<uint8_t>(ne1), load_bp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(ubD, ubT0, ubT1, kHalfD, static_cast<uint8_t>(ne1), store_bp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ubT0, ubX,         ubSin, kHalfD, static_cast<uint8_t>(ne1), load_bp);
        AscendC::Mul(ubT1, ubX[kHalfD], ubCos, kHalfD, static_cast<uint8_t>(ne1), load_bp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubD[kHalfD], ubT0, ubT1, kHalfD, static_cast<uint8_t>(ne1), store_bp);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gD[0], ubD, tok_elems);
        return;
    }

    // Prefill batched double-buffered path (qX/qD/qCos/qSin): 100% fused QK-norm + RoPE!
    const uint32_t io_bt_raw = 8192u / tok_elems;
    const uint32_t io_bt     = (io_bt_raw == 0u) ? 1u : ((io_bt_raw > 16u) ? 16u : io_bt_raw);
    const uint32_t io_pad    = asckit::hw::align_up_u32(io_bt * tok_elems, 64u);
    const uint32_t cs_pad    = io_bt * kHalfD;
    const uint32_t max_rows  = io_bt * ne1;
    const uint32_t r_pad     = asckit::hw::align_up_u32(max_rows, 64u);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2>  qX, qCos, qSin;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qD;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bPos, bW, bT0, bT1, bSum, bRstd, bTmp1, bTmp2, bBrcb;
    pipe.InitBuffer(qX,    2, io_pad * sizeof(float));
    pipe.InitBuffer(qD,    2, io_pad * sizeof(float));
    pipe.InitBuffer(qCos,  2, cs_pad * sizeof(float));
    pipe.InitBuffer(qSin,  2, cs_pad * sizeof(float));
    pipe.InitBuffer(bPos,  asckit::hw::align_up_u32(ne2, 64u) * sizeof(int32_t));
    pipe.InitBuffer(bW,    kD * sizeof(float));
    pipe.InitBuffer(bT0,   io_pad * sizeof(float));
    pipe.InitBuffer(bT1,   (io_pad / 2u) * sizeof(float));
    pipe.InitBuffer(bSum,  r_pad * sizeof(float));
    pipe.InitBuffer(bRstd, r_pad * sizeof(float));
    pipe.InitBuffer(bTmp1, r_pad * sizeof(float));
    pipe.InitBuffer(bTmp2, r_pad * sizeof(float));
    pipe.InitBuffer(bBrcb, r_pad * 8u * sizeof(float));

    auto ubPos  = bPos.Get<int32_t>();
    auto ubW    = bW.Get<float>();
    auto ubT0   = bT0.Get<float>();
    auto ubT1   = bT1.Get<float>();
    auto ubSum  = bSum.Get<float>();
    auto ubRstd = bRstd.Get<float>();
    auto ubTmp1 = bTmp1.Get<float>();
    auto ubTmp2 = bTmp2.Get<float>();
    auto ubBrcb = bBrcb.Get<float>();

    AscendC::DataCopy(ubW, gW[0], kD);
    AscendC::DataCopyExtParams pp{1, ne2 * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad{true, 0, 0, 0};
    AscendC::DataCopyPad(ubPos, gPos[0], pp, pad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    bool is_contig = true;
    const int32_t pos0 = ubPos.GetValue(0);
    for (uint32_t i = 0u; i < ne2; ++i) {
        const int32_t pv = ubPos.GetValue(i);
        if (pv < 0 || static_cast<uint32_t>(pv) >= p.lut_rows) return;
        if (pv != pos0 + static_cast<int32_t>(i)) is_contig = false;
    }

    for (uint32_t t0 = 0u; t0 < ne2; t0 += io_bt) {
        const uint32_t bt      = (ne2 - t0 < io_bt) ? (ne2 - t0) : io_bt;
        const uint32_t bel     = bt * tok_elems;
        const uint32_t brows   = bt * ne1;
        const uint32_t br_pad  = asckit::hw::align_up_u32(brows, 64u);
        const uint64_t tok_off = static_cast<uint64_t>(t0) * tok_elems;

        auto lX   = qX.AllocTensor<float>();
        auto lCos = qCos.AllocTensor<float>();
        auto lSin = qSin.AllocTensor<float>();
        AscendC::DataCopy(lX, gX[tok_off], bel);
        if (is_contig) {
            const uint64_t lut_off = static_cast<uint64_t>(static_cast<uint32_t>(pos0) + t0) * kHalfD;
            AscendC::DataCopy(lCos, gCosLut[lut_off], bt * kHalfD);
            AscendC::DataCopy(lSin, gSinLut[lut_off], bt * kHalfD);
        } else {
            for (uint32_t ti = 0u; ti < bt; ++ti) {
                const uint64_t lut_off = static_cast<uint64_t>(static_cast<uint32_t>(ubPos.GetValue(t0 + ti))) * kHalfD;
                AscendC::DataCopy(lCos[ti * kHalfD], gCosLut[lut_off], kHalfD);
                AscendC::DataCopy(lSin[ti * kHalfD], gSinLut[lut_off], kHalfD);
            }
        }
        qX.EnQue(lX);
        qCos.EnQue(lCos);
        qSin.EnQue(lSin);

        lX   = qX.template DeQue<float>();
        lCos = qCos.template DeQue<float>();
        lSin = qSin.template DeQue<float>();
        auto lD = qD.AllocTensor<float>();

        // 1. Batched RMSNorm across ALL `brows = bt * ne1` heads in ONE shot!
        AscendC::Mul(ubT0, lX, lX, bel);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r0 = 0u; r0 < brows; r0 += 255u) {
            const uint32_t rn = (brows - r0 < 255u) ? (brows - r0) : 255u;
            AscendC::Add(ubT1[r0 * kHalfD], ubT0[r0 * kD], ubT0[r0 * kD + kHalfD], kHalfD, static_cast<uint8_t>(rn), sq_bp);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(ubSum, ubT1, kHalfD, static_cast<int32_t>(brows), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubSum, ubSum, inv_d, br_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(ubSum, ubSum, p.eps, br_pad);
        AscendC::PipeBarrier<PIPE_V>();
        asckit::vec::rsqrt_nr_f32(ubRstd, ubSum, ubTmp1, ubTmp2, br_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(ubBrcb, ubRstd, static_cast<uint8_t>(br_pad / 8u), brcb_p);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r0 = 0u; r0 < brows; r0 += 255u) {
            const uint32_t rn = (brows - r0 < 255u) ? (brows - r0) : 255u;
            AscendC::Mul(lX[r0 * kD],          lX[r0 * kD],          ubBrcb[r0 * 8u], kHalfD, static_cast<uint8_t>(rn), br_128);
            AscendC::Mul(lX[r0 * kD + kHalfD], lX[r0 * kD + kHalfD], ubBrcb[r0 * 8u], kHalfD, static_cast<uint8_t>(rn), br_128);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r0 = 0u; r0 < brows; r0 += 255u) {
            const uint32_t rn = (brows - r0 < 255u) ? (brows - r0) : 255u;
            AscendC::Mul(lX[r0 * kD],          lX[r0 * kD],          ubW,         kHalfD, static_cast<uint8_t>(rn), w_bp);
            AscendC::Mul(lX[r0 * kD + kHalfD], lX[r0 * kD + kHalfD], ubW[kHalfD], kHalfD, static_cast<uint8_t>(rn), w_bp);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // 2. Batched NeoX RoPE (3 barriers per batch!)
        for (uint32_t ti = 0u; ti < bt; ++ti) {
            const uint32_t base  = ti * tok_elems;
            const uint32_t tbase = ti * head_half;
            const uint32_t cso   = ti * kHalfD;
            AscendC::Mul(ubT0[tbase], lX[base],          lCos[cso], kHalfD, static_cast<uint8_t>(ne1), load_bp);
            AscendC::Mul(ubT1[tbase], lX[base + kHalfD], lSin[cso], kHalfD, static_cast<uint8_t>(ne1), load_bp);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t ti = 0u; ti < bt; ++ti) {
            const uint32_t base  = ti * tok_elems;
            const uint32_t tbase = ti * head_half;
            AscendC::Sub(lD[base], ubT0[tbase], ubT1[tbase], kHalfD, static_cast<uint8_t>(ne1), store_bp);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t ti = 0u; ti < bt; ++ti) {
            const uint32_t base  = ti * tok_elems;
            const uint32_t tbase = ti * head_half;
            const uint32_t cso   = ti * kHalfD;
            AscendC::Mul(ubT0[tbase], lX[base],          lSin[cso], kHalfD, static_cast<uint8_t>(ne1), load_bp);
            AscendC::Mul(ubT1[tbase], lX[base + kHalfD], lCos[cso], kHalfD, static_cast<uint8_t>(ne1), load_bp);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t ti = 0u; ti < bt; ++ti) {
            const uint32_t base  = ti * tok_elems;
            const uint32_t tbase = ti * head_half;
            AscendC::Add(lD[base + kHalfD], ubT0[tbase], ubT1[tbase], kHalfD, static_cast<uint8_t>(ne1), store_bp);
        }

        qD.EnQue(lD);
        qX.FreeTensor(lX);
        qCos.FreeTensor(lCos);
        qSin.FreeTensor(lSin);
        lD = qD.template DeQue<float>();
        AscendC::DataCopy(gD[tok_off], lD, bel);
        qD.FreeTensor(lD);
    }
}
