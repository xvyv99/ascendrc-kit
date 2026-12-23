#include "kernel_operator.h"
#include "abi_params.h"

namespace {

// ---------------------------------------------------------------------------
// 1. DSV4 / Qwen4 Hyper-Connection pre-mix (GGML_OP_DSV4_HC_PRE, FP32)
//    x:   [n_embd, hc, n_tokens]
//    w:   gated [n_embd, hc, n_tokens] (sigmoid) or ungated [hc, n_tokens]
//    dst: [n_embd, n_tokens]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void asckit_k_dsv4_hc_pre_f32(asckit_dsv4_hc_pre_params_t p) {
    const uint32_t E  = p.n_embd;
    const uint32_t HC = p.hc;
    const uint32_t NT = p.n_tokens;
    if (E == 0u || HC == 0u || NT == 0u) return;

    constexpr uint32_t kC = 1024u;
    AscendC::GlobalTensor<float> gX, gW, gD;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.x)),
                       static_cast<uint64_t>(NT) * HC * E);
    gW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.w)),
                       p.gated ? (static_cast<uint64_t>(NT) * HC * E) : (static_cast<uint64_t>(NT) * HC));
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)),
                       static_cast<uint64_t>(NT) * E);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bW, bAcc, bTmp;
    pipe.InitBuffer(bX,   kC * sizeof(float));
    pipe.InitBuffer(bW,   kC * sizeof(float));
    pipe.InitBuffer(bAcc, kC * sizeof(float));
    pipe.InitBuffer(bTmp, kC * sizeof(float));
    auto ubX   = bX.Get<float>();
    auto ubW   = bW.Get<float>();
    auto ubAcc = bAcc.Get<float>();
    auto ubTmp = bTmp.Get<float>();
    const AscendC::DataCopyPadExtParams<float> np{false, 0u, 0u, 0.0f};

    for (uint32_t t = 0u; t < NT; ++t) {
        const uint64_t xt_base = static_cast<uint64_t>(t) * HC * E;
        const uint64_t dt_base = static_cast<uint64_t>(t) * E;
        for (uint32_t e0 = 0u; e0 < E; e0 += kC) {
            const uint32_t en   = (E - e0 < kC) ? (E - e0) : kC;
            const uint32_t en64 = (en + 63u) & ~63u;
            AscendC::Duplicate(ubAcc, 0.0f, en64);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t h = 0u; h < HC; ++h) {
                const uint64_t xo = xt_base + static_cast<uint64_t>(h) * E + e0;
                AscendC::DataCopyPad(ubX, gX[xo],
                                     AscendC::DataCopyExtParams{1u, en * 4u, 0u, 0u, 0u}, np);
                if (p.gated) {
                    AscendC::DataCopyPad(ubW, gW[xo],
                                         AscendC::DataCopyExtParams{1u, en * 4u, 0u, 0u, 0u}, np);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    // sigmoid(w) = 1 / (1 + exp(-w)) via Newton-Raphson reciprocal (exact FP32!)
                    AscendC::Muls(ubW, ubW, -1.0f, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(ubW, ubW, 80.0f, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(ubW, ubW, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(ubW, ubW, 1.0f, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Reciprocal(ubTmp, ubW, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubW, ubW, ubTmp, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(ubW, ubW, -1.0f, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(ubW, ubW, 2.0f, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubTmp, ubTmp, ubW, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubTmp, ubX, ubTmp, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubAcc, ubAcc, ubTmp, en64);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    const float wv = gW.GetValue(static_cast<uint64_t>(t) * HC + h);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Muls(ubTmp, ubX, wv, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubAcc, ubAcc, ubTmp, en64);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            if (p.scale != 1.0f) {
                AscendC::Muls(ubAcc, ubAcc, p.scale, en64);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(gD[dt_base + e0], ubAcc,
                                 AscendC::DataCopyExtParams{1u, en * 4u, 0u, 0u, 0u});
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// ---------------------------------------------------------------------------
// 2. DSV4 / Qwen4 Hyper-Connection post-mix (GGML_OP_DSV4_HC_POST, FP32)
//    x:        [n_embd, n_tokens]
//    residual: [n_embd, hc, n_tokens]
//    post:     [hc, n_tokens]
//    comb:     optional [hc, hc, n_tokens]
//    dst:      [n_embd, hc, n_tokens]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void asckit_k_dsv4_hc_post_f32(asckit_dsv4_hc_post_params_t p) {
    const uint32_t E  = p.n_embd;
    const uint32_t HC = p.hc;
    const uint32_t NT = p.n_tokens;
    if (E == 0u || HC == 0u || NT == 0u) return;

    constexpr uint32_t kC = 1024u;
    AscendC::GlobalTensor<float> gX, gR, gP, gCb, gD;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.x)),
                       static_cast<uint64_t>(NT) * E);
    gR.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.residual)),
                       static_cast<uint64_t>(NT) * HC * E);
    gP.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.post)),
                       static_cast<uint64_t>(NT) * HC);
    const bool has_comb   = (p.flags & 1u) != 0u;
    const bool sig2_post  = (p.flags & 2u) != 0u;
    const float post_sc   = (p.post_scale == 0.0f) ? 1.0f : p.post_scale;
    if (has_comb) {
        gCb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.comb)),
                            static_cast<uint64_t>(NT) * HC * HC);
    }
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)),
                       static_cast<uint64_t>(NT) * HC * E);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bR, bAcc, bTmp, bPost, bPTmp;
    pipe.InitBuffer(bX,    kC * sizeof(float));
    pipe.InitBuffer(bR,    kC * sizeof(float));
    pipe.InitBuffer(bAcc,  kC * sizeof(float));
    pipe.InitBuffer(bTmp,  kC * sizeof(float));
    pipe.InitBuffer(bPost, 64u * sizeof(float));
    pipe.InitBuffer(bPTmp, 64u * sizeof(float));
    auto ubX    = bX.Get<float>();
    auto ubR    = bR.Get<float>();
    auto ubAcc  = bAcc.Get<float>();
    auto ubTmp  = bTmp.Get<float>();
    auto ubPost = bPost.Get<float>();
    auto ubPTmp = bPTmp.Get<float>();
    const AscendC::DataCopyPadExtParams<float> np{false, 0u, 0u, 0.0f};

    for (uint32_t t = 0u; t < NT; ++t) {
        const uint64_t xt_base = static_cast<uint64_t>(t) * E;
        const uint64_t rt_base = static_cast<uint64_t>(t) * HC * E;
        const uint64_t pt_base = static_cast<uint64_t>(t) * HC;
        const uint64_t ct_base = static_cast<uint64_t>(t) * HC * HC;

        float pv_arr[16];
        if (sig2_post && HC <= 16u) {
            for (uint32_t h = 0u; h < HC; ++h) {
                ubPost.SetValue(h, -post_sc * gP.GetValue(pt_base + h));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mins(ubPost, ubPost, 80.0f, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(ubPost, ubPost, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(ubPost, ubPost, 1.0f, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(ubPTmp, ubPost, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubPost, ubPost, ubPTmp, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(ubPost, ubPost, -1.0f, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(ubPost, ubPost, 2.0f, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubPost, ubPTmp, ubPost, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(ubPost, ubPost, 2.0f, 64u);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t h = 0u; h < HC; ++h) pv_arr[h] = ubPost.GetValue(h);
        }

        for (uint32_t e0 = 0u; e0 < E; e0 += kC) {
            const uint32_t en   = (E - e0 < kC) ? (E - e0) : kC;
            const uint32_t en64 = (en + 63u) & ~63u;
            AscendC::DataCopyPad(ubX, gX[xt_base + e0],
                                 AscendC::DataCopyExtParams{1u, en * 4u, 0u, 0u, 0u}, np);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t idst = 0u; idst < HC; ++idst) {
                const float pv = (sig2_post && HC <= 16u) ? pv_arr[idst] : gP.GetValue(pt_base + idst);
                AscendC::Muls(ubAcc, ubX, pv, en64);
                AscendC::PipeBarrier<PIPE_V>();

                if (has_comb) {
                    for (uint32_t isrc = 0u; isrc < HC; ++isrc) {
                        const float cv = gCb.GetValue(ct_base + static_cast<uint64_t>(isrc) * HC + idst);
                        AscendC::DataCopyPad(ubR, gR[rt_base + static_cast<uint64_t>(isrc) * E + e0],
                                             AscendC::DataCopyExtParams{1u, en * 4u, 0u, 0u, 0u}, np);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Muls(ubTmp, ubR, cv, en64);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(ubAcc, ubAcc, ubTmp, en64);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                } else {
                    AscendC::DataCopyPad(ubR, gR[rt_base + static_cast<uint64_t>(idst) * E + e0],
                                         AscendC::DataCopyExtParams{1u, en * 4u, 0u, 0u, 0u}, np);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Add(ubAcc, ubAcc, ubR, en64);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyPad(gD[rt_base + static_cast<uint64_t>(idst) * E + e0], ubAcc,
                                     AscendC::DataCopyExtParams{1u, en * 4u, 0u, 0u, 0u});
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. TOP_K_MASK (GGML_OP_TOP_K_MASK, F16 / F32, contiguous)
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void top_k_mask_impl(const asckit_top_k_mask_params_t& p) {
    const uint32_t n_kv    = p.n_kv;
    const uint32_t ne1     = p.ne1;
    const uint32_t ne2     = p.ne2;
    const uint32_t ne3     = p.ne3;
    const uint32_t n_top   = p.n_top;
    const uint32_t n_blk   = (p.flags & 2u) ? p.n_blk : 1u;
    const uint32_t n_pick  = p.n_pick;
    const uint32_t n_extra = (p.flags & 4u) ? p.n_extra : 0u;
    const uint64_t n_rows  = static_cast<uint64_t>(ne1) * ne2 * ne3;
    if (n_kv == 0u || n_rows == 0u) return;

    const bool has_score  = (p.flags & 1u) != 0u;
    const bool has_blocks = (p.flags & 2u) != 0u;
    const bool has_extra  = (p.flags & 4u) != 0u;

    AscendC::GlobalTensor<T> gMask, gDst;
    AscendC::GlobalTensor<int32_t> gTopK, gBlocks, gExtra;
    AscendC::GlobalTensor<float> gScore;

    gMask.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.mask)));
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p.dst)));
    gTopK.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.top_k)));
    if (has_score)  gScore.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.score)));
    if (has_blocks) gBlocks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.blocks)));
    if (has_extra)  gExtra.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.extra)));

    constexpr uint32_t kNInfU32 = 0xFF800000u;
    const float f_ninf = *reinterpret_cast<const float*>(&kNInfU32);

    constexpr uint32_t kC = 4096u;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bFill, bRow;
    pipe.InitBuffer(bFill, kC * sizeof(T));
    pipe.InitBuffer(bRow,  kC * sizeof(T));
    auto ubFill = bFill.Get<T>();
    auto ubRow  = bRow.Get<T>();
    auto fill_ninf = [&](uint32_t cnt) __aicore__ {
        if constexpr (sizeof(T) == 2u) {
            AscendC::Duplicate(bFill.Get<uint16_t>(), static_cast<uint16_t>(0xFC00u), cnt);
        } else {
            AscendC::Duplicate(bFill.Get<uint32_t>(), static_cast<uint32_t>(0xFF800000u), cnt);
        }
    };
    fill_ninf(kC);
    AscendC::PipeBarrier<PIPE_ALL>();
    const AscendC::DataCopyPadExtParams<T> np{false, 0u, 0u, static_cast<T>(0)};

    for (uint64_t ir = 0u; ir < n_rows; ++ir) {
        const uint32_t i1 = static_cast<uint32_t>(ir % ne1);
        const uint32_t i2 = static_cast<uint32_t>((ir / ne1) % ne2);
        const uint32_t i3 = static_cast<uint32_t>(ir / (static_cast<uint64_t>(ne1) * ne2));

        const uint64_t m_row = (((static_cast<uint64_t>(i3 % p.m_ne3) * p.m_ne2) + (i2 % p.m_ne2)) *
                                p.m_ne1 + (i1 % p.m_ne1)) * n_kv;
        const uint64_t d_row = ir * n_kv;
        const uint64_t t_row = ir * n_top;
        const uint64_t s_row = ir * n_pick;
        const uint64_t e_row = ir * n_extra;

        if (n_kv <= kC) {
            // Single UB-resident row: zero MTE3 vs Scalar cache-line conflict!
            AscendC::DataCopyPad(ubRow, gMask[m_row],
                                 AscendC::DataCopyExtParams{1u, static_cast<uint32_t>(n_kv * sizeof(T)), 0u, 0u, 0u}, np);
            AscendC::PipeBarrier<PIPE_ALL>();
            __ubuf__ T* pF = (__ubuf__ T*)ubFill.GetPhyAddr();
            __ubuf__ T* pR = (__ubuf__ T*)ubRow.GetPhyAddr();
            auto keep_ub = [&](int32_t c) __aicore__ {
                if (c >= 0 && static_cast<uint32_t>(c) < n_kv) {
                    pF[static_cast<uint32_t>(c)] = pR[static_cast<uint32_t>(c)];
                }
            };
            for (uint32_t j = 0u; j < n_top; ++j) {
                const int32_t idx = gTopK.GetValue(t_row + j);
                if (idx < 0 || static_cast<uint32_t>(idx) >= n_pick) continue;
                if (has_score) {
                    const float sc = gScore.GetValue(s_row + static_cast<uint32_t>(idx));
                    if (!(sc > f_ninf)) continue;
                }
                if (!has_blocks) {
                    keep_ub(idx);
                } else {
                    const uint64_t b_base = static_cast<uint64_t>(idx) * n_blk;
                    for (uint32_t k = 0u; k < n_blk; ++k) keep_ub(gBlocks.GetValue(b_base + k));
                }
            }
            if (has_extra) {
                for (uint32_t j = 0u; j < n_extra; ++j) keep_ub(gExtra.GetValue(e_row + j));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(gDst[d_row], ubFill,
                                 AscendC::DataCopyExtParams{1u, static_cast<uint32_t>(n_kv * sizeof(T)), 0u, 0u, 0u});
            AscendC::PipeBarrier<PIPE_ALL>();
            // Restore ubFill for next row!
            fill_ninf((n_kv + 63u) & ~63u);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            for (uint32_t c0 = 0u; c0 < n_kv; c0 += kC) {
                const uint32_t cn = (n_kv - c0 < kC) ? (n_kv - c0) : kC;
                AscendC::DataCopyPad(gDst[d_row + c0], ubFill,
                                     AscendC::DataCopyExtParams{1u, static_cast<uint32_t>(cn * sizeof(T)), 0u, 0u, 0u});
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t j = 0u; j < n_top; ++j) {
                const int32_t idx = gTopK.GetValue(t_row + j);
                if (idx < 0 || static_cast<uint32_t>(idx) >= n_pick) continue;
                if (has_score) {
                    const float sc = gScore.GetValue(s_row + static_cast<uint32_t>(idx));
                    if (!(sc > f_ninf)) continue;
                }
                if (!has_blocks) {
                    if (static_cast<uint32_t>(idx) < n_kv) {
                        gDst.SetValue(d_row + static_cast<uint32_t>(idx), gMask.GetValue(m_row + static_cast<uint32_t>(idx)));
                    }
                } else {
                    const uint64_t b_base = static_cast<uint64_t>(idx) * n_blk;
                    for (uint32_t k = 0u; k < n_blk; ++k) {
                        const int32_t c = gBlocks.GetValue(b_base + k);
                        if (c >= 0 && static_cast<uint32_t>(c) < n_kv) {
                            gDst.SetValue(d_row + static_cast<uint32_t>(c), gMask.GetValue(m_row + static_cast<uint32_t>(c)));
                        }
                    }
                }
            }
            if (has_extra) {
                for (uint32_t j = 0u; j < n_extra; ++j) {
                    const int32_t c = gExtra.GetValue(e_row + j);
                    if (c >= 0 && static_cast<uint32_t>(c) < n_kv) {
                        gDst.SetValue(d_row + static_cast<uint32_t>(c), gMask.GetValue(m_row + static_cast<uint32_t>(c)));
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. LIGHTNING_INDEXER (GGML_OP_LIGHTNING_INDEXER, F32 Q/W/DST, F32/F16 K, F16 M)
//    dst[ik, t, s] = sum_h max(dot(q[:, h, t, s], k[:, ik, s]), 0) * w[h, t, s] + f16(m[ik, t, s%nem3])
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void asckit_k_lightning_indexer_f32(asckit_lightning_idx_params_t p) {
    const uint32_t E  = p.n_embd;
    const uint32_t H  = p.n_head;
    const uint32_t NT = p.n_tokens;
    const uint32_t NS = p.n_stream;
    const uint32_t NK = p.n_kv;
    if (E == 0u || H == 0u || NT == 0u || NS == 0u || NK == 0u) return;

    AscendC::GlobalTensor<float> gQ, gKF, gW, gD;
    AscendC::GlobalTensor<half>  gKH, gM;
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.q)));
    if (p.k_is_f16) gKH.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.k)));
    else            gKF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.k)));
    gW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.w)));
    gM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.m)));
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)));

    // Vectorized tiled fast path when E <= 256, E % 64 == 0, H <= 256 (Qwen4 head_dim = 64/128/256).
    // Loads K[kK, E] ONCE per tile (not NTx!), loads Q[H, E] ONCE per (t, h) (not NKx!),
    // bursts M/W/dst, and replaces scalar GM GetValue/SetValue loops with full vector ops.
    if (E <= 256u && (E & 63u) == 0u && H <= 256u) {
        constexpr uint32_t kK = 32u;
        const uint32_t n64 = E / 64u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bQ, bK, bKH, bP, bRed, bOut, bTmp, bAcc, bMH, bMF, bW;
        pipe.InitBuffer(bQ,   E * sizeof(float));             // <= 1 KB
        pipe.InitBuffer(bK,   kK * E * sizeof(float));        // <= 32 KB
        pipe.InitBuffer(bKH,  kK * E * sizeof(half));         // <= 16 KB
        pipe.InitBuffer(bP,   kK * E * sizeof(float));        // <= 32 KB
        pipe.InitBuffer(bRed, kK * 4u * sizeof(float));       // 0.5 KB
        pipe.InitBuffer(bOut, 64u * sizeof(float));           // 0.25 KB
        pipe.InitBuffer(bTmp, 64u * sizeof(float));           // 0.25 KB
        pipe.InitBuffer(bAcc, 64u * sizeof(float));           // 0.25 KB
        pipe.InitBuffer(bMH,  64u * sizeof(half));            // 0.125 KB
        pipe.InitBuffer(bMF,  64u * sizeof(float));           // 0.25 KB
        pipe.InitBuffer(bW,   256u * sizeof(float));          // 1 KB (total <= 84 KB << 248 KB)
        auto ubQ   = bQ.Get<float>();
        auto ubK   = bK.Get<float>();
        auto ubKH  = bKH.Get<half>();
        auto ubP   = bP.Get<float>();
        auto ubRed = bRed.Get<float>();
        auto ubOut = bOut.Get<float>();
        auto ubTmp = bTmp.Get<float>();
        auto ubAcc = bAcc.Get<float>();
        auto ubMH  = bMH.Get<half>();
        auto ubMF  = bMF.Get<float>();
        auto ubW   = bW.Get<float>();
        const AscendC::DataCopyPadExtParams<float> npF{false, 0u, 0u, 0.0f};
        const AscendC::DataCopyPadExtParams<half>  npH{false, 0u, 0u, static_cast<half>(0.0f)};

        for (uint32_t s = 0u; s < NS; ++s) {
            const uint64_t ks_base = static_cast<uint64_t>(s) * NK * E;
            for (uint32_t ik0 = 0u; ik0 < NK; ik0 += kK) {
                const uint32_t kn = (NK - ik0 < kK) ? (NK - ik0) : kK;
                const uint64_t ko = ks_base + static_cast<uint64_t>(ik0) * E;
                if (p.k_is_f16) {
                    AscendC::DataCopyPad(ubKH, gKH[ko],
                                         AscendC::DataCopyExtParams{1u, kn * E * 2u, 0u, 0u, 0u}, npH);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(ubK, ubKH, AscendC::RoundMode::CAST_NONE, (kn * E + 63u) & ~63u);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::DataCopyPad(ubK, gKF[ko],
                                         AscendC::DataCopyExtParams{1u, kn * E * 4u, 0u, 0u, 0u}, npF);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                for (uint32_t t = 0u; t < NT; ++t) {
                    const uint64_t wt_base = (static_cast<uint64_t>(s) * NT + t) * H;
                    const uint64_t mt_base = (static_cast<uint64_t>(s % p.nem3) * NT + t) * NK + ik0;
                    const uint64_t dt_base = (static_cast<uint64_t>(s) * NT + t) * NK + ik0;
                    const uint64_t qt_base = (static_cast<uint64_t>(s) * NT + t) * H * E;

                    AscendC::DataCopyPad(ubMH, gM[mt_base],
                                         AscendC::DataCopyExtParams{1u, kn * 2u, 0u, 0u, 0u}, npH);
                    AscendC::DataCopyPad(ubW,  gW[wt_base],
                                         AscendC::DataCopyExtParams{1u, H * 4u, 0u, 0u, 0u}, npF);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(ubAcc, ubMH, AscendC::RoundMode::CAST_NONE, 64u);
                    AscendC::PipeBarrier<PIPE_V>();

                    for (uint32_t h = 0u; h < H; ++h) {
                        const float wh = ubW.GetValue(h);
                        if (wh == 0.0f) continue;
                        AscendC::DataCopyPad(ubQ, gQ[qt_base + static_cast<uint64_t>(h) * E],
                                             AscendC::DataCopyExtParams{1u, E * 4u, 0u, 0u, 0u}, npF);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        for (uint32_t i = 0u; i < kn; ++i) {
                            AscendC::Mul(ubP[i * E], ubQ, ubK[i * E], E);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::WholeReduceSum(ubRed, ubP, 64, static_cast<int32_t>(kn * n64), 1, 1, 8);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (n64 == 1u) {
                            AscendC::Maxs(ubTmp, ubRed, 0.0f, 64u);
                        } else if (n64 == 2u) {
                            AscendC::PairReduceSum(ubOut, ubRed, 1, 64, 1, 1, 8);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Maxs(ubTmp, ubOut, 0.0f, 64u);
                        } else if (n64 == 4u) {
                            AscendC::PairReduceSum(ubOut, ubRed, 2, 64, 1, 1, 8);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::PairReduceSum(ubTmp, ubOut, 1, 64, 1, 1, 8);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Maxs(ubTmp, ubTmp, 0.0f, 64u);
                        } else {
                            AscendC::PipeBarrier<PIPE_ALL>();
                            for (uint32_t i = 0u; i < kn; ++i) {
                                const float s3 = ubRed.GetValue(i * 3u) + ubRed.GetValue(i * 3u + 1u) + ubRed.GetValue(i * 3u + 2u);
                                ubTmp.SetValue(i, (s3 > 0.0f) ? s3 : 0.0f);
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(ubTmp, ubTmp, wh, 64u);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(ubAcc, ubAcc, ubTmp, 64u);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyPad(gD[dt_base], ubAcc,
                                         AscendC::DataCopyExtParams{1u, kn * 4u, 0u, 0u, 0u});
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        }
        (void)ubMF;
        return;
    }

    // General fallback for arbitrary E.
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bMH, bMF;
    pipe.InitBuffer(bMH, 64u * sizeof(half));
    pipe.InitBuffer(bMF, 64u * sizeof(float));
    auto ubMH = bMH.Get<half>();
    auto ubMF = bMF.Get<float>();

    for (uint32_t s = 0u; s < NS; ++s) {
        for (uint32_t t = 0u; t < NT; ++t) {
            const uint64_t wt_base = (static_cast<uint64_t>(s) * NT + t) * H;
            const uint64_t mt_base = (static_cast<uint64_t>(s % p.nem3) * NT + t) * NK;
            const uint64_t dt_base = (static_cast<uint64_t>(s) * NT + t) * NK;
            const uint64_t qt_base = (static_cast<uint64_t>(s) * NT + t) * H * E;
            const uint64_t ks_base = static_cast<uint64_t>(s) * NK * E;
            for (uint32_t ik = 0u; ik < NK; ++ik) {
                const uint64_t ko = ks_base + static_cast<uint64_t>(ik) * E;
                float score = 0.0f;
                for (uint32_t h = 0u; h < H; ++h) {
                    const uint64_t qo = qt_base + static_cast<uint64_t>(h) * E;
                    float qk = 0.0f;
                    for (uint32_t e = 0u; e < E; ++e) {
                        float kv = 0.0f;
                        if (p.k_is_f16) {
                            ubMH.SetValue(0u, gKH.GetValue(ko + e));
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Cast(ubMF, ubMH, AscendC::RoundMode::CAST_NONE, 8u);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            kv = ubMF.GetValue(0u);
                        } else {
                            kv = gKF.GetValue(ko + e);
                        }
                        qk += gQ.GetValue(qo + e) * kv;
                    }
                    if (qk > 0.0f) score += qk * gW.GetValue(wt_base + h);
                }
                ubMH.SetValue(0u, gM.GetValue(mt_base + ik));
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(ubMF, ubMH, AscendC::RoundMode::CAST_NONE, 8u);
                AscendC::PipeBarrier<PIPE_ALL>();
                gD.SetValue(dt_base + ik, score + ubMF.GetValue(0u));
            }
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_top_k_mask_f16(asckit_top_k_mask_params_t p) {
    top_k_mask_impl<half>(p);
}

extern "C" __global__ __aicore__ void asckit_k_top_k_mask_f32(asckit_top_k_mask_params_t p) {
    top_k_mask_impl<float>(p);
}

// ---------------------------------------------------------------------------
// 5. Exact deterministic row-wise ARGSORT (F32 -> I32 indices, cols <= 1024)
//    op == 0: ascending, op == 1: descending. Ties broken by smaller index.
//    Targets Qwen4 ffn_moe_argsort [256] (eliminates 40 CPU splits/tok!).
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void asckit_k_argsort_f32(asckit_ewise_params_t p) {
    const uint64_t rows  = p.rows;
    const uint32_t cols  = static_cast<uint32_t>(p.cols);
    const bool desc      = (p.op != 0u);
    const uint32_t top_k = p.b_mode;  // 0 = full sort, >0 = exact top_k prefix (rest unspecified)
    if (rows == 0u || cols == 0u || cols > 1024u) return;

    AscendC::GlobalTensor<float>   gS;
    AscendC::GlobalTensor<int32_t> gD;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.a)), rows * cols);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(p.dst)), rows * cols);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bVal, bIdx, bTmp, bRes;
    pipe.InitBuffer(bVal, 1024u * sizeof(float));
    pipe.InitBuffer(bIdx, 1024u * sizeof(int32_t));
    pipe.InitBuffer(bTmp, 1024u * sizeof(float));
    pipe.InitBuffer(bRes, 64u * sizeof(float));
    auto ubVal = bVal.Get<float>();
    auto ubIdx = bIdx.Get<int32_t>();
    auto ubTmp = bTmp.Get<float>();
    auto ubRes = bRes.Get<float>();
    auto ubResI = ubRes.template ReinterpretCast<int32_t>();
    __ubuf__ float*   v = (__ubuf__ float*)ubVal.GetPhyAddr();
    __ubuf__ int32_t* d = (__ubuf__ int32_t*)ubIdx.GetPhyAddr();
    const AscendC::DataCopyPadExtParams<float> np{false, 0u, 0u, 0.0f};

    constexpr uint32_t kNInf = 0xFF800000u;
    constexpr uint32_t kPInf = 0x7F800000u;
    const float sentinel = desc ? *reinterpret_cast<const float*>(&kNInf)
                                : *reinterpret_cast<const float*>(&kPInf);

    if (top_k > 0u && top_k <= cols) {
        for (uint64_t r = 0u; r < rows; ++r) {
            AscendC::DataCopyPad(ubVal, gS[r * cols],
                                 AscendC::DataCopyExtParams{1u, cols * 4u, 0u, 0u, 0u}, np);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t k = 0u; k < top_k; ++k) {
                if (desc) AscendC::ReduceMax(ubRes, ubVal, ubTmp, static_cast<int32_t>(cols), true);
                else      AscendC::ReduceMin(ubRes, ubVal, ubTmp, static_cast<int32_t>(cols), true);
                AscendC::PipeBarrier<PIPE_ALL>();
                const int32_t idx = ubResI.GetValue(1);
                d[k] = idx;
                if (idx >= 0 && static_cast<uint32_t>(idx) < cols) {
                    v[static_cast<uint32_t>(idx)] = sentinel;
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyPad(gD[r * cols], ubIdx,
                                 AscendC::DataCopyExtParams{1u, top_k * 4u, 0u, 0u, 0u});
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    auto comes_before = [&](int32_t ia, int32_t ib) __aicore__ -> bool {
        const float fa = v[ia];
        const float fb = v[ib];
        if (fa != fb) return desc ? (fa > fb) : (fa < fb);
        return ia < ib;
    };
    auto sift_down = [&](uint32_t start, uint32_t end) __aicore__ {
        uint32_t root = start;
        while (true) {
            uint32_t child = root * 2u + 1u;
            if (child >= end) break;
            uint32_t worst = root;
            // Max-heap of "worst" element (i.e. comes_before(worst, child))
            if (comes_before(d[worst], d[child])) worst = child;
            if (child + 1u < end && comes_before(d[worst], d[child + 1u])) worst = child + 1u;
            if (worst == root) break;
            const int32_t tmp = d[root]; d[root] = d[worst]; d[worst] = tmp;
            root = worst;
        }
    };

    for (uint64_t r = 0u; r < rows; ++r) {
        AscendC::DataCopyPad(ubVal, gS[r * cols],
                             AscendC::DataCopyExtParams{1u, cols * 4u, 0u, 0u, 0u}, np);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0u; i < cols; ++i) d[i] = static_cast<int32_t>(i);
        if (cols > 1u) {
            for (int32_t i = static_cast<int32_t>(cols / 2u) - 1; i >= 0; --i) {
                sift_down(static_cast<uint32_t>(i), cols);
            }
            for (uint32_t end = cols - 1u; end > 0u; --end) {
                const int32_t tmp = d[0]; d[0] = d[end]; d[end] = tmp;
                sift_down(0u, end);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(gD[r * cols], ubIdx,
                             AscendC::DataCopyExtParams{1u, cols * 4u, 0u, 0u, 0u});
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ---------------------------------------------------------------------------
// 7. Fused MoE weighted sum: dst[t, e] = sum_{i=0..n_exp-1} w[t, i] * experts[t, i, e]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void asckit_k_moe_weighted_sum_f32(asckit_moe_wsum_params_t p) {
    const uint32_t E  = p.E;
    const uint32_t NE = p.n_exp;
    const uint32_t NT = p.nt;
    if (E == 0u || NE == 0u || NT == 0u) return;

    constexpr uint32_t kC = 2048u;
    AscendC::GlobalTensor<float> gX, gW, gD;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.experts)),
                       static_cast<uint64_t>(NT) * NE * E);
    gW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.weights)),
                       static_cast<uint64_t>(NT) * NE);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)),
                       static_cast<uint64_t>(NT) * E);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bAcc, bTmp;
    pipe.InitBuffer(bX,   2 * kC * sizeof(float));
    pipe.InitBuffer(bAcc, kC * sizeof(float));
    pipe.InitBuffer(bTmp, kC * sizeof(float));
    auto ubX0  = bX.Get<float>()[0];
    auto ubX1  = bX.Get<float>()[kC];
    auto ubAcc = bAcc.Get<float>();
    auto ubTmp = bTmp.Get<float>();
    const AscendC::DataCopyPadExtParams<float> np{false, 0u, 0u, 0.0f};

    for (uint32_t t = 0u; t < NT; ++t) {
        const uint64_t xt_base = static_cast<uint64_t>(t) * NE * E;
        const uint64_t wt_base = static_cast<uint64_t>(t) * NE;
        const uint64_t dt_base = static_cast<uint64_t>(t) * E;
        float w_arr[32];
        const bool cached_w = (NE <= 32u);
        if (cached_w) {
            for (uint32_t i = 0u; i < NE; ++i) w_arr[i] = gW.GetValue(wt_base + i);
        }

        for (uint32_t e0 = 0u; e0 < E; e0 += kC) {
            const uint32_t en   = (E - e0 < kC) ? (E - e0) : kC;
            const uint32_t en64 = (en + 63u) & ~63u;
            const bool aligned  = ((en & 7u) == 0u) && ((E & 7u) == 0u) && ((e0 & 7u) == 0u);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            if (aligned) AscendC::DataCopy(ubX0, gX[xt_base + e0], en);
            else AscendC::DataCopyPad(ubX0, gX[xt_base + e0], AscendC::DataCopyExtParams{1u, en * 4u, 0u, 0u, 0u}, np);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            for (uint32_t i = 0u; i < NE; ++i) {
                if (i + 1u < NE) {
                    const uint32_t nsl = (i + 1u) & 1u;
                    const event_t  nev = nsl ? EVENT_ID1 : EVENT_ID0;
                    const uint64_t nxo = xt_base + static_cast<uint64_t>(i + 1u) * E + e0;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                    if (aligned) AscendC::DataCopy(nsl ? ubX1 : ubX0, gX[nxo], en);
                    else AscendC::DataCopyPad(nsl ? ubX1 : ubX0, gX[nxo], AscendC::DataCopyExtParams{1u, en * 4u, 0u, 0u, 0u}, np);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
                }
                const uint32_t cur = i & 1u;
                const event_t  cev = cur ? EVENT_ID1 : EVENT_ID0;
                const float wi = cached_w ? w_arr[i] : gW.GetValue(wt_base + i);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cev);
                if (i == 0u) {
                    AscendC::Muls(ubAcc, cur ? ubX1 : ubX0, wi, en64);
                } else {
                    AscendC::Muls(ubTmp, cur ? ubX1 : ubX0, wi, en64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubAcc, ubAcc, ubTmp, en64);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cev);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            if (aligned) AscendC::DataCopy(gD[dt_base + e0], ubAcc, en);
            else AscendC::DataCopyPad(gD[dt_base + e0], ubAcc, AscendC::DataCopyExtParams{1u, en * 4u, 0u, 0u, 0u});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Batched N=1 dot-product across M tokens (replaces thousands of GEMV launches
//    on Qwen4 PLE depthwise conv: [K, 1, batch] x [K, M, batch] -> [1, M, batch]).
//    Reuses asckit_moe_wsum_params_t:
//      experts  = src1 [K, M, batch] f32
//      weights  = src0 [K, 1, batch] f16 (reserved=1) or f32 (reserved=0)
//      dst      = dst  [1, M, batch] f32
//      E = K, n_exp = M, nt = batch, reserved = is_f16
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void asckit_k_batched_dot_m_f32(asckit_moe_wsum_params_t p) {
    const uint32_t K = p.E, M = p.n_exp, B = p.nt;
    const bool is_f16 = (p.reserved != 0u);
    if (K == 0u || K > 64u || M == 0u || (K == 4u ? (M > 4096u) : (M > 64u)) || B == 0u) return;

    constexpr uint32_t kBC = 256u;
    AscendC::GlobalTensor<float> gX, gD, gWf;
    AscendC::GlobalTensor<half>  gWh;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.experts)), static_cast<uint64_t>(B) * M * K);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)),     static_cast<uint64_t>(B) * M);
    if (is_f16) gWh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.weights)), static_cast<uint64_t>(B) * K);
    else        gWf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.weights)), static_cast<uint64_t>(B) * K);

    // Fast vectorized path for K == 4 (Qwen4 PLE depthwise conv): zero GetValue/SetValue!
    if (K == 4u) {
        constexpr uint32_t kBC = 256u;
        constexpr uint32_t kMC = 16u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bWh, bWf, bWIdx, bW0, bW1, bW2, bW3;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bX, bXIdx, bX0, bX1, bX2, bX3, bTmp;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bMat, bOut, bTIdx;
        pipe.InitBuffer(bWh,   kBC * 4u * sizeof(half));      // 2 KB
        pipe.InitBuffer(bWf,   kBC * 4u * sizeof(float));     // 4 KB
        pipe.InitBuffer(bWIdx, kBC * sizeof(uint32_t));       // 1 KB
        pipe.InitBuffer(bW0,   kBC * sizeof(float));          // 1 KB
        pipe.InitBuffer(bW1,   kBC * sizeof(float));          // 1 KB
        pipe.InitBuffer(bW2,   kBC * sizeof(float));          // 1 KB
        pipe.InitBuffer(bW3,   kBC * sizeof(float));          // 1 KB
        pipe.InitBuffer(bX,    kBC * 8u * sizeof(float));     // 8 KB
        pipe.InitBuffer(bXIdx, kBC * sizeof(uint32_t));       // 1 KB
        pipe.InitBuffer(bX0,   kBC * sizeof(float));          // 1 KB
        pipe.InitBuffer(bX1,   kBC * sizeof(float));          // 1 KB
        pipe.InitBuffer(bX2,   kBC * sizeof(float));          // 1 KB
        pipe.InitBuffer(bX3,   kBC * sizeof(float));          // 1 KB
        pipe.InitBuffer(bTmp,  kBC * sizeof(float));          // 1 KB
        pipe.InitBuffer(bMat,  kMC * kBC * sizeof(float));    // 16 KB
        pipe.InitBuffer(bOut,  kBC * kMC * sizeof(float));    // 16 KB
        pipe.InitBuffer(bTIdx, kBC * kMC * sizeof(uint32_t)); // 16 KB (total 73 KB << 248 KB)
        auto ubWh   = bWh.Get<half>();
        auto ubWf   = bWf.Get<float>();
        auto ubWIdx = bWIdx.Get<uint32_t>();
        auto ubW0   = bW0.Get<float>();
        auto ubW1   = bW1.Get<float>();
        auto ubW2   = bW2.Get<float>();
        auto ubW3   = bW3.Get<float>();
        auto ubX    = bX.Get<float>();
        auto ubXIdx = bXIdx.Get<uint32_t>();
        auto ubX0   = bX0.Get<float>();
        auto ubX1   = bX1.Get<float>();
        auto ubX2   = bX2.Get<float>();
        auto ubX3   = bX3.Get<float>();
        auto ubTmp  = bTmp.Get<float>();
        auto ubMat  = bMat.Get<float>();
        auto ubOut  = bOut.Get<float>();
        auto ubTIdx = bTIdx.Get<uint32_t>();
        const AscendC::DataCopyPadExtParams<half>  nph{false, 0u, 0u, static_cast<half>(0)};
        const AscendC::DataCopyPadExtParams<float> npf{false, 0u, 0u, 0.0f};
        {
            __ubuf__ int32_t* pWI = (__ubuf__ int32_t*)ubWIdx.GetPhyAddr();
            __ubuf__ int32_t* pXI = (__ubuf__ int32_t*)ubXIdx.GetPhyAddr();
            for (uint32_t i = 0u; i < kBC; ++i) {
                pWI[i] = static_cast<int32_t>(i * 16u);
                pXI[i] = static_cast<int32_t>(i * 32u);
            }
            AscendC::Duplicate(ubTIdx, 0u, kBC * kMC);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        uint32_t cached_mc = 0u;
        const uint32_t row_gap = (M - 1u) * 16u;
        for (uint32_t b0 = 0u; b0 < B; b0 += kBC) {
            const uint32_t bn     = (B - b0 < kBC) ? (B - b0) : kBC;
            const uint32_t bn_p64 = (bn + 63u) & ~63u;
            const uint32_t w_cnt  = bn * 4u;
            const uint32_t w_p64  = (w_cnt + 63u) & ~63u;
            if (is_f16) {
                AscendC::DataCopyPad(ubWh, gWh[static_cast<uint64_t>(b0) * 4u],
                                     AscendC::DataCopyExtParams{1u, w_cnt * 2u, 0u, 0u, 0u}, nph);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(ubWf, ubWh, AscendC::RoundMode::CAST_NONE, w_p64);
            } else {
                AscendC::DataCopyPad(ubWf, gWf[static_cast<uint64_t>(b0) * 4u],
                                     AscendC::DataCopyExtParams{1u, w_cnt * 4u, 0u, 0u, 0u}, npf);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Gather(ubW0, ubWf, ubWIdx, 0u,  bn_p64);
            AscendC::Gather(ubW1, ubWf, ubWIdx, 4u,  bn_p64);
            AscendC::Gather(ubW2, ubWf, ubWIdx, 8u,  bn_p64);
            AscendC::Gather(ubW3, ubWf, ubWIdx, 12u, bn_p64);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t m0 = 0u; m0 < M; m0 += kMC) {
                const uint32_t mc = (M - m0 < kMC) ? (M - m0) : kMC;
                for (uint32_t mi = 0u; mi < mc; ++mi) {
                    const uint32_t m = m0 + mi;
                    AscendC::DataCopyPad(ubX, gX[(static_cast<uint64_t>(b0) * M + m) * 4u],
                                         AscendC::DataCopyExtParams{static_cast<uint16_t>(bn), 16u, row_gap, 0u, 0u}, npf);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Gather(ubX0, ubX, ubXIdx, 0u,  bn_p64);
                    AscendC::Gather(ubX1, ubX, ubXIdx, 4u,  bn_p64);
                    AscendC::Gather(ubX2, ubX, ubXIdx, 8u,  bn_p64);
                    AscendC::Gather(ubX3, ubX, ubXIdx, 12u, bn_p64);
                    AscendC::PipeBarrier<PIPE_V>();
                    auto dst_m = ubMat[mi * kBC];
                    AscendC::Mul(dst_m, ubX0, ubW0, bn_p64);
                    AscendC::Mul(ubTmp, ubX1, ubW1, bn_p64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(dst_m, dst_m, ubTmp, bn_p64);
                    AscendC::Mul(ubTmp, ubX2, ubW2, bn_p64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(dst_m, dst_m, ubTmp, bn_p64);
                    AscendC::Mul(ubTmp, ubX3, ubW3, bn_p64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(dst_m, dst_m, ubTmp, bn_p64);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                if (mc == 1u) {
                    AscendC::DataCopyPad(gD[static_cast<uint64_t>(b0) * M + m0], ubMat,
                                         AscendC::DataCopyExtParams{static_cast<uint16_t>(bn), 4u, 0u, (M - 1u) * 4u, 0u});
                } else {
                    if (cached_mc != mc) {
                        cached_mc = mc;
                        __ubuf__ int32_t* pTI = (__ubuf__ int32_t*)ubTIdx.GetPhyAddr();
                        for (uint32_t i = 0u; i < kBC; ++i) {
                            for (uint32_t mi = 0u; mi < mc; ++mi) {
                                pTI[i * mc + mi] = static_cast<int32_t>((mi * kBC + i) * 4u);
                            }
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    const uint32_t out_cnt = ((bn * mc) + 63u) & ~63u;
                    AscendC::Gather(ubOut, ubMat, ubTIdx, 0u, out_cnt);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (mc == M) {
                        AscendC::DataCopyPad(gD[static_cast<uint64_t>(b0) * M], ubOut,
                                             AscendC::DataCopyExtParams{1u, bn * M * 4u, 0u, 0u, 0u});
                    } else {
                        AscendC::DataCopyPad(gD[static_cast<uint64_t>(b0) * M + m0], ubOut,
                                             AscendC::DataCopyExtParams{static_cast<uint16_t>(bn), mc * 4u, 0u, (M - mc) * 4u, 0u});
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bWh, bWf, bX, bOut;
    pipe.InitBuffer(bWh,  kBC * 64u * sizeof(half));    // 32 KB
    pipe.InitBuffer(bWf,  kBC * 64u * sizeof(float));   // 64 KB
    pipe.InitBuffer(bX,   kBC * 64u * sizeof(float));   // 64 KB
    pipe.InitBuffer(bOut, kBC * 64u * sizeof(float));   // 64 KB
    auto ubWh  = bWh.Get<half>();
    auto ubWf  = bWf.Get<float>();
    auto ubX   = bX.Get<float>();
    auto ubOut = bOut.Get<float>();
    const AscendC::DataCopyPadExtParams<half>  nph{false, 0u, 0u, static_cast<half>(0)};
    const AscendC::DataCopyPadExtParams<float> npf{false, 0u, 0u, 0.0f};
    const uint32_t k_pad = ((K * 4u + 31u) & ~31u) / 4u;

    for (uint32_t b0 = 0u; b0 < B; b0 += kBC) {
        const uint32_t bn    = (B - b0 < kBC) ? (B - b0) : kBC;
        const uint32_t w_cnt = bn * K;
        const uint32_t w_p64 = (w_cnt + 63u) & ~63u;
        if (is_f16) {
            AscendC::DataCopyPad(ubWh, gWh[static_cast<uint64_t>(b0) * K],
                                 AscendC::DataCopyExtParams{1u, w_cnt * 2u, 0u, 0u, 0u}, nph);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(ubWf, ubWh, AscendC::RoundMode::CAST_NONE, w_p64);
        } else {
            AscendC::DataCopyPad(ubWf, gWf[static_cast<uint64_t>(b0) * K],
                                 AscendC::DataCopyExtParams{1u, w_cnt * 4u, 0u, 0u, 0u}, npf);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        const uint32_t row_gap = (M - 1u) * K * 4u;
        for (uint32_t m = 0u; m < M; ++m) {
            AscendC::DataCopyPad(ubX, gX[(static_cast<uint64_t>(b0) * M + m) * K],
                                 AscendC::DataCopyExtParams{static_cast<uint16_t>(bn), K * 4u, row_gap, 0u, 0u}, npf);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (k_pad == K) {
                AscendC::Mul(ubX, ubX, ubWf, w_p64);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t i = 0u; i < bn; ++i) {
                    float acc = 0.0f;
                    const uint32_t base = i * K;
                    for (uint32_t k = 0u; k < K; ++k) acc += ubX.GetValue(base + k);
                    ubOut.SetValue(i * M + m, acc);
                }
            } else {
                for (uint32_t i = 0u; i < bn; ++i) {
                    float acc = 0.0f;
                    const uint32_t xb = i * k_pad;
                    const uint32_t wb = i * K;
                    for (uint32_t k = 0u; k < K; ++k) acc += ubX.GetValue(xb + k) * ubWf.GetValue(wb + k);
                    ubOut.SetValue(i * M + m, acc);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopyPad(gD[static_cast<uint64_t>(b0) * M], ubOut,
                             AscendC::DataCopyExtParams{1u, bn * M * 4u, 0u, 0u, 0u});
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}
