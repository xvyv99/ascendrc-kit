#include "kernel_operator.h"
#include "abi_params.h"
#include "vec_math.h"

namespace {

// Zero-mem_bar UB-resident Gated DeltaNet / KDA update helpers for S_v == 128!
// M is stored transposed: M[j * 128 + i] = S[i][j].

// Fused scalar decay + k-multiply + 128->64 fold (zero mem_bar, halves tmp buffer 64KB->32KB
// and eliminates PairReduceSum!):
//   for j in 0..127:
//     M[j, i] *= decay
//     tmp64[j, 0..63] = M[j, 0..63]*k[0..63] + M[j, 64..127]*k[64..127]
__aicore__ inline void gdn_decay_scalar_and_kmul_128(
    const AscendC::LocalTensor<float>& M,
    const AscendC::LocalTensor<float>& tmp64,
    const AscendC::LocalTensor<float>& k128,
    const AscendC::LocalTensor<float>& decay_arr,
    uint32_t decay_idx) {
    __ubuf__ float* pM = (__ubuf__ float*)M.GetPhyAddr();
    __ubuf__ float* pT = (__ubuf__ float*)tmp64.GetPhyAddr();
    __ubuf__ float* pK = (__ubuf__ float*)k128.GetPhyAddr();
    __ubuf__ float* pD = (__ubuf__ float*)decay_arr.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 dec, k0, k1, m0, m1, t0, t1;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(dec, pD, decay_idx, BRC_B32);
        vlds(k0, pK,       0, NORM);
        vlds(k1, pK + 64u, 0, NORM);
        for (uint16_t j = 0; j < 128u; ++j) {
            const uint32_t o = static_cast<uint32_t>(j) * 128u;
            vlds(m0, pM + o,       0, NORM);
            vlds(m1, pM + o + 64u, 0, NORM);
            vmul(m0, m0, dec, preg, MODE_ZEROING);
            vmul(m1, m1, dec, preg, MODE_ZEROING);
            vsts(m0, pM + o,       0, NORM_B32, preg);
            vsts(m1, pM + o + 64u, 0, NORM_B32, preg);
            vmul(t0, m0, k0, preg, MODE_ZEROING);
            vmul(t1, m1, k1, preg, MODE_ZEROING);
            vadd(t0, t0, t1, preg, MODE_ZEROING);
            vsts(t0, pT + static_cast<uint32_t>(j) * 64u, 0, NORM_B32, preg);
        }
    }
}

// Fused KDA vector decay + k-multiply + 128->64 fold (zero mem_bar):
__aicore__ inline void gdn_decay_vec_and_kmul_128(
    const AscendC::LocalTensor<float>& M,
    const AscendC::LocalTensor<float>& tmp64,
    const AscendC::LocalTensor<float>& k128,
    const AscendC::LocalTensor<float>& decay128) {
    __ubuf__ float* pM = (__ubuf__ float*)M.GetPhyAddr();
    __ubuf__ float* pT = (__ubuf__ float*)tmp64.GetPhyAddr();
    __ubuf__ float* pK = (__ubuf__ float*)k128.GetPhyAddr();
    __ubuf__ float* pD = (__ubuf__ float*)decay128.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 d0, d1, k0, k1, m0, m1, t0, t1;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(d0, pD,       0, NORM);
        vlds(d1, pD + 64u, 0, NORM);
        vlds(k0, pK,       0, NORM);
        vlds(k1, pK + 64u, 0, NORM);
        for (uint16_t j = 0; j < 128u; ++j) {
            const uint32_t o = static_cast<uint32_t>(j) * 128u;
            vlds(m0, pM + o,       0, NORM);
            vlds(m1, pM + o + 64u, 0, NORM);
            vmul(m0, m0, d0, preg, MODE_ZEROING);
            vmul(m1, m1, d1, preg, MODE_ZEROING);
            vsts(m0, pM + o,       0, NORM_B32, preg);
            vsts(m1, pM + o + 64u, 0, NORM_B32, preg);
            vmul(t0, m0, k0, preg, MODE_ZEROING);
            vmul(t1, m1, k1, preg, MODE_ZEROING);
            vadd(t0, t0, t1, preg, MODE_ZEROING);
            vsts(t0, pT + static_cast<uint32_t>(j) * 64u, 0, NORM_B32, preg);
        }
    }
}

// Fused delta = (v - row_sum) * beta in __VEC_SCOPE__ (zero GetValue!)
__aicore__ inline void gdn_compute_delta_128(
    const AscendC::LocalTensor<float>& d128,
    const AscendC::LocalTensor<float>& v128,
    const AscendC::LocalTensor<float>& beta_arr,
    uint32_t beta_idx) {
    __ubuf__ float* pD = (__ubuf__ float*)d128.GetPhyAddr();
    __ubuf__ float* pV = (__ubuf__ float*)v128.GetPhyAddr();
    __ubuf__ float* pB = (__ubuf__ float*)beta_arr.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 b, v0, v1, d0, d1;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(b,  pB,       beta_idx, BRC_B32);
        vlds(v0, pV,       0, NORM);
        vlds(v1, pV + 64u, 0, NORM);
        vlds(d0, pD,       0, NORM);
        vlds(d1, pD + 64u, 0, NORM);
        vsub(d0, v0, d0, preg, MODE_ZEROING);
        vsub(d1, v1, d1, preg, MODE_ZEROING);
        vmul(d0, d0, b,  preg, MODE_ZEROING);
        vmul(d1, d1, b,  preg, MODE_ZEROING);
        vsts(d0, pD,       0, NORM_B32, preg);
        vsts(d1, pD + 64u, 0, NORM_B32, preg);
    }
}

// Fused rank-1 update + output dot product + 128->64 fold (zero mem_bar, halves tmp 64KB->32KB!):
__aicore__ inline void gdn_update_and_qmul_128(
    const AscendC::LocalTensor<float>& M,
    const AscendC::LocalTensor<float>& tmp64,
    const AscendC::LocalTensor<float>& k128,
    const AscendC::LocalTensor<float>& q128,
    const AscendC::LocalTensor<float>& delta128) {
    __ubuf__ float* pM = (__ubuf__ float*)M.GetPhyAddr();
    __ubuf__ float* pT = (__ubuf__ float*)tmp64.GetPhyAddr();
    __ubuf__ float* pK = (__ubuf__ float*)k128.GetPhyAddr();
    __ubuf__ float* pQ = (__ubuf__ float*)q128.GetPhyAddr();
    __ubuf__ float* pD = (__ubuf__ float*)delta128.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 k0, k1, q0, q1, dj, m0, m1, u0, u1, t0, t1;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(k0, pK,       0, NORM);
        vlds(k1, pK + 64u, 0, NORM);
        vlds(q0, pQ,       0, NORM);
        vlds(q1, pQ + 64u, 0, NORM);
        for (uint16_t j = 0; j < 128u; ++j) {
            const uint32_t o = static_cast<uint32_t>(j) * 128u;
            vlds(dj, pD, j, BRC_B32);
            vlds(m0, pM + o,       0, NORM);
            vlds(m1, pM + o + 64u, 0, NORM);
            vmul(u0, k0, dj, preg, MODE_ZEROING);
            vmul(u1, k1, dj, preg, MODE_ZEROING);
            vadd(m0, m0, u0, preg, MODE_ZEROING);
            vadd(m1, m1, u1, preg, MODE_ZEROING);
            vsts(m0, pM + o,       0, NORM_B32, preg);
            vsts(m1, pM + o + 64u, 0, NORM_B32, preg);
            vmul(t0, m0, q0, preg, MODE_ZEROING);
            vmul(t1, m1, q1, preg, MODE_ZEROING);
            vadd(t0, t0, t1, preg, MODE_ZEROING);
            vsts(t0, pT + static_cast<uint32_t>(j) * 64u, 0, NORM_B32, preg);
        }
    }
}

// Rank-1 update only (no q dot product; used during pending-token replay).
__aicore__ inline void gdn_update_only_128(
    const AscendC::LocalTensor<float>& M,
    const AscendC::LocalTensor<float>& k128,
    const AscendC::LocalTensor<float>& delta128) {
    __ubuf__ float* pM = (__ubuf__ float*)M.GetPhyAddr();
    __ubuf__ float* pK = (__ubuf__ float*)k128.GetPhyAddr();
    __ubuf__ float* pD = (__ubuf__ float*)delta128.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 k0, k1, dj, m0, m1, u0, u1;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(k0, pK,       0, NORM);
        vlds(k1, pK + 64u, 0, NORM);
        for (uint16_t j = 0; j < 128u; ++j) {
            const uint32_t o = static_cast<uint32_t>(j) * 128u;
            vlds(dj, pD, j, BRC_B32);
            vlds(m0, pM + o,       0, NORM);
            vlds(m1, pM + o + 64u, 0, NORM);
            vmul(u0, k0, dj, preg, MODE_ZEROING);
            vmul(u1, k1, dj, preg, MODE_ZEROING);
            vadd(m0, m0, u0, preg, MODE_ZEROING);
            vadd(m1, m1, u1, preg, MODE_ZEROING);
            vsts(m0, pM + o,       0, NORM_B32, preg);
            vsts(m1, pM + o + 64u, 0, NORM_B32, preg);
        }
    }
}

// Fast double-buffered UB-resident S_v == 128 replay implementation (supports n_r >= 0 and keep = 0/1).
__aicore__ inline void gdn_replay_d128_impl(const asckit_gdn_replay_params_t& rp) {
    const auto& p = rp.base;
    constexpr uint32_t S   = 128u;
    constexpr uint32_t S2  = S * S;
    constexpr uint32_t kT  = 16u;

    const uint32_t H_q      = p.H_q;
    const uint32_t H_k      = p.H_k;
    const uint32_t H_v      = p.H_v;
    const uint32_t n_tokens = p.n_tokens;
    const uint32_t n_seqs   = p.n_seqs;
    const uint32_t K_snap   = p.K_snap;
    const uint32_t kda      = p.g_is_vec;
    const uint32_t n_pend   = rp.n_pend;
    const uint32_t keep     = rp.keep;
    const uint64_t state_per_snap = static_cast<uint64_t>(n_seqs) * H_v * S2;
    const uint32_t total_heads = n_seqs * H_v;

    AscendC::GlobalTensor<float> gQ, gK, gV, gG, gB, gSIn, gOutA, gOutS, gPK, gPV, gPGB;
    AscendC::GlobalTensor<int32_t> gRepN;
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.q)));
    gK.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.k)));
    gV.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.v)));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.g)));
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.beta)));
    gSIn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.state)));
    gOutA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_attn)));
    gOutS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_state)));
    gPK.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(rp.pend_k)));
    gPV.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(rp.pend_v)));
    gPGB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(rp.pend_gb)));
    gRepN.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(rp.n_rep)));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bM, bTmp, bQT, bKT, bVT, bGT, bBT, bD, bOutT;
    pipe.InitBuffer(bM,    2u * S2 * sizeof(float));
    pipe.InitBuffer(bTmp,  S * 64u * sizeof(float));
    pipe.InitBuffer(bQT,   kT * S * sizeof(float));
    pipe.InitBuffer(bKT,   kT * S * sizeof(float));
    pipe.InitBuffer(bVT,   kT * S * sizeof(float));
    pipe.InitBuffer(bGT,   kT * S * sizeof(float));
    pipe.InitBuffer(bBT,   kT * sizeof(float));
    pipe.InitBuffer(bD,    S * sizeof(float));
    pipe.InitBuffer(bOutT, kT * S * sizeof(float));

    auto ubMAll = bM.Get<float>();
    auto ubM_0  = ubMAll[0];
    auto ubM_1  = ubMAll[S2];
    auto ubTmp  = bTmp.Get<float>();
    auto ubQT   = bQT.Get<float>();
    auto ubKT   = bKT.Get<float>();
    auto ubVT   = bVT.Get<float>();
    auto ubGT   = bGT.Get<float>();
    auto ubBT   = bBT.Get<float>();
    auto ubD    = bD.Get<float>();
    auto ubOutT = bOutT.Get<float>();
    const AscendC::DataCopyPadExtParams<float> np{false, 0u, 0u, 0.0f};

    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    // Prologue: prefetch head 0 state into ubM_0.
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::DataCopy(ubM_0, gSIn[0], S2);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }

    int32_t cached_iv3 = -1;
    uint32_t cached_nr = 0u;
    bool state_wb_pending = false;

    for (uint32_t h_idx = 0u; h_idx < total_heads; ++h_idx) {
        const uint32_t iv3 = h_idx / H_v;
        const uint32_t iv1 = h_idx % H_v;
        const uint32_t iq3 = iv3 / p.rq3;
        const uint32_t ik3 = iv3 / p.rk3;
        const uint32_t iq1 = iv1 % H_q;
        const uint32_t ik1 = iv1 % H_k;

        if (static_cast<int32_t>(iv3) != cached_iv3) {
            const int32_t nr_raw = gRepN.GetValue(iv3);
            cached_nr = (nr_raw > 0) ? (static_cast<uint32_t>(nr_raw) <= n_pend ? static_cast<uint32_t>(nr_raw) : n_pend) : 0u;
            cached_iv3 = static_cast<int32_t>(iv3);
        }
        const uint32_t n_r = cached_nr;

        const uint32_t cur = h_idx & 1u;
        const event_t  cev = cur ? EVENT_ID1 : EVENT_ID0;
        auto ubM = cur ? ubM_1 : ubM_0;

        if (h_idx + 1u < total_heads) {
            const uint32_t nh   = h_idx + 1u;
            const uint32_t niv3 = nh / H_v;
            const uint32_t niv1 = nh % H_v;
            const uint32_t nxt  = nh & 1u;
            const event_t  nev  = nxt ? EVENT_ID1 : EVENT_ID0;
            const uint64_t ns_in_off = static_cast<uint64_t>(niv3) * p.state_seq_stride +
                                       static_cast<uint64_t>(niv1) * S2;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(nev);
            AscendC::DataCopy(nxt ? ubM_1 : ubM_0, gSIn[ns_in_off], S2);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cev);

        // 1) Replay pending tokens (if any) without computing q outputs.
        if (n_r > 0u) {
            for (uint32_t r0 = 0u; r0 < n_r; r0 += kT) {
                const uint32_t rb = (n_r - r0 < kT) ? (n_r - r0) : kT;
                const uint64_t pk_base  = static_cast<uint64_t>(iv3) * rp.pk_nb3 +
                                          static_cast<uint64_t>(ik1) * rp.pk_nb1 +
                                          static_cast<uint64_t>(r0)  * rp.pk_nb2;
                const uint64_t pv_base  = static_cast<uint64_t>(iv3) * rp.pv_nb3 +
                                          static_cast<uint64_t>(iv1) * rp.pv_nb1 +
                                          static_cast<uint64_t>(r0)  * rp.pv_nb2;
                const uint64_t pg_base  = static_cast<uint64_t>(iv3) * rp.pgb_nb3 +
                                          static_cast<uint64_t>(iv1) * rp.pgb_nb1 +
                                          static_cast<uint64_t>(r0)  * rp.pgb_nb2;
                const uint64_t pb_base  = static_cast<uint64_t>(iv3) * rp.pgb_nb3 +
                                          static_cast<uint64_t>(iv1) * rp.pgb_nb1 +
                                          static_cast<uint64_t>(n_pend + r0) * rp.pgb_nb2;

                if (rp.pk_nb2 == S) {
                    AscendC::DataCopy(ubKT, gPK[pk_base], rb * S);
                } else {
                    AscendC::DataCopyPad(ubKT, gPK[pk_base],
                                         AscendC::DataCopyExtParams{static_cast<uint16_t>(rb), S * 4u,
                                                                    static_cast<uint32_t>((rp.pk_nb2 - S) * 4u), 0u, 0u}, np);
                }
                if (rp.pv_nb2 == S) {
                    AscendC::DataCopy(ubVT, gPV[pv_base], rb * S);
                } else {
                    AscendC::DataCopyPad(ubVT, gPV[pv_base],
                                         AscendC::DataCopyExtParams{static_cast<uint16_t>(rb), S * 4u,
                                                                    static_cast<uint32_t>((rp.pv_nb2 - S) * 4u), 0u, 0u}, np);
                }
                if (kda != 0u) {
                    if (rp.pgb_nb2 == S) {
                        AscendC::DataCopy(ubGT, gPGB[pg_base], rb * S);
                    } else {
                        AscendC::DataCopyPad(ubGT, gPGB[pg_base],
                                             AscendC::DataCopyExtParams{static_cast<uint16_t>(rb), S * 4u,
                                                                        static_cast<uint32_t>((rp.pgb_nb2 - S) * 4u), 0u, 0u}, np);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

                if (kda == 0u) {
                    for (uint32_t i = 0u; i < rb; ++i) {
                        ubGT.SetValue(i, gPGB.GetValue(pg_base + static_cast<uint64_t>(i) * rp.pgb_nb2));
                    }
                }
                for (uint32_t i = 0u; i < rb; ++i) {
                    ubBT.SetValue(i, gPGB.GetValue(pb_base + static_cast<uint64_t>(i) * rp.pgb_nb2));
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

                if (kda != 0u) {
                    AscendC::Exp(ubGT, ubGT, rb * S);
                } else {
                    AscendC::Exp(ubGT, ubGT, (rb + 7u) & ~7u);
                }
                AscendC::PipeBarrier<PIPE_V>();

                for (uint32_t ri = 0u; ri < rb; ++ri) {
                    const uint32_t ro = ri * S;
                    auto ubK = ubKT[ro];
                    auto ubV = ubVT[ro];
                    if (kda != 0u) {
                        gdn_decay_vec_and_kmul_128(ubM, ubTmp, ubK, ubGT[ro]);
                    } else {
                        gdn_decay_scalar_and_kmul_128(ubM, ubTmp, ubK, ubGT, ri);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(ubD, ubTmp, 64, 128, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    gdn_compute_delta_128(ubD, ubV, ubBT, ri);
                    AscendC::PipeBarrier<PIPE_V>();
                    gdn_update_only_128(ubM, ubK, ubD);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            }
        }

        // If keep != 0, kick off post-replay state write asynchronously on EVENT_ID3
        // so it overlaps with GM->UB loads of gQ/gK/gV/gG + gB/gG scalar reads + Exp!
        state_wb_pending = false;
        if (keep != 0u && (n_r > 0u || p.state != p.out_state)) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            const uint64_t so = (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
            AscendC::DataCopy(gOutS[so], ubM, S2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            state_wb_pending = true;
        }

        // 2) Process the new tokens.
        for (uint32_t t0 = 0u; t0 < n_tokens; t0 += kT) {
            const uint32_t tb = (n_tokens - t0 < kT) ? (n_tokens - t0) : kT;
            const uint64_t q_base = static_cast<uint64_t>(iq3) * p.q_nb3 +
                                    static_cast<uint64_t>(t0)  * p.q_nb2 +
                                    static_cast<uint64_t>(iq1) * p.q_nb1;
            const uint64_t k_base = static_cast<uint64_t>(ik3) * p.k_nb3 +
                                    static_cast<uint64_t>(t0)  * p.k_nb2 +
                                    static_cast<uint64_t>(ik1) * p.k_nb1;
            const uint64_t v_base = static_cast<uint64_t>(iv3) * p.v_nb3 +
                                    static_cast<uint64_t>(t0)  * p.v_nb2 +
                                    static_cast<uint64_t>(iv1) * p.v_nb1;
            const uint64_t g_base = static_cast<uint64_t>(iv3) * p.g_nb3 +
                                    static_cast<uint64_t>(t0)  * p.g_nb2 +
                                    static_cast<uint64_t>(iv1) * p.g_nb1;
            const uint64_t b_base = static_cast<uint64_t>(iv3) * p.b_nb3 +
                                    static_cast<uint64_t>(t0)  * p.b_nb2 +
                                    static_cast<uint64_t>(iv1) * p.b_nb1;

            if (p.q_nb2 == S) {
                AscendC::DataCopy(ubQT, gQ[q_base], tb * S);
            } else {
                AscendC::DataCopyPad(ubQT, gQ[q_base],
                                     AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u,
                                                                static_cast<uint32_t>((p.q_nb2 - S) * 4u), 0u, 0u}, np);
            }
            if (p.k_nb2 == S) {
                AscendC::DataCopy(ubKT, gK[k_base], tb * S);
            } else {
                AscendC::DataCopyPad(ubKT, gK[k_base],
                                     AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u,
                                                                static_cast<uint32_t>((p.k_nb2 - S) * 4u), 0u, 0u}, np);
            }
            if (p.v_nb2 == S) {
                AscendC::DataCopy(ubVT, gV[v_base], tb * S);
            } else {
                AscendC::DataCopyPad(ubVT, gV[v_base],
                                     AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u,
                                                                static_cast<uint32_t>((p.v_nb2 - S) * 4u), 0u, 0u}, np);
            }
            if (kda != 0u) {
                if (p.g_nb2 == S) {
                    AscendC::DataCopy(ubGT, gG[g_base], tb * S);
                } else {
                    AscendC::DataCopyPad(ubGT, gG[g_base],
                                         AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u,
                                                                    static_cast<uint32_t>((p.g_nb2 - S) * 4u), 0u, 0u}, np);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

            if (kda == 0u) {
                for (uint32_t i = 0u; i < tb; ++i) {
                    ubGT.SetValue(i, gG.GetValue(g_base + static_cast<uint64_t>(i) * p.g_nb2));
                }
            }
            for (uint32_t i = 0u; i < tb; ++i) {
                ubBT.SetValue(i, gB.GetValue(b_base + static_cast<uint64_t>(i) * p.b_nb2));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

            if (kda != 0u) {
                AscendC::Exp(ubGT, ubGT, tb * S);
            } else {
                AscendC::Exp(ubGT, ubGT, (tb + 7u) & ~7u);
            }
            AscendC::PipeBarrier<PIPE_V>();

            if (state_wb_pending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                state_wb_pending = false;
            }

            for (uint32_t ti = 0u; ti < tb; ++ti) {
                const uint32_t t  = t0 + ti;
                const uint32_t to = ti * S;
                auto ubQ   = ubQT[to];
                auto ubK   = ubKT[to];
                auto ubV   = ubVT[to];
                auto ubOut = ubOutT[to];

                if (kda != 0u) {
                    gdn_decay_vec_and_kmul_128(ubM, ubTmp, ubK, ubGT[to]);
                } else {
                    gdn_decay_scalar_and_kmul_128(ubM, ubTmp, ubK, ubGT, ti);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(ubD, ubTmp, 64, 128, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                gdn_compute_delta_128(ubD, ubV, ubBT, ti);
                AscendC::PipeBarrier<PIPE_V>();
                gdn_update_and_qmul_128(ubM, ubTmp, ubK, ubQ, ubD);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(ubOut, ubTmp, 64, 128, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                if (keep == 0u && K_snap > 1u) {
                    const uint32_t target_slot = n_tokens - 1u - t;
                    if (target_slot < K_snap) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        const uint64_t so = static_cast<uint64_t>(target_slot) * state_per_snap +
                                            (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
                        AscendC::DataCopy(gOutS[so], ubM, S2);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    }
                }
            }

            AscendC::Muls(ubOutT, ubOutT, p.scale, tb * S);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            const uint64_t o_base = (static_cast<uint64_t>(iv3) * n_tokens * H_v +
                                     static_cast<uint64_t>(t0) * H_v + iv1) * S;
            if (H_v == 1u || tb == 1u) {
                AscendC::DataCopy(gOutA[o_base], ubOutT, tb * S);
            } else {
                const uint32_t dst_gap = (H_v - 1u) * S * 4u;
                AscendC::DataCopyPad(gOutA[o_base], ubOutT,
                                     AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u, 0u, dst_gap, 0u});
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        }

        if (state_wb_pending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            state_wb_pending = false;
        }
        if (keep == 0u && K_snap == 1u) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(cev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(cev);
            const uint64_t so = (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
            AscendC::DataCopy(gOutS[so], ubM, S2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(cev);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(cev);
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

// General fallback for replay with arbitrary S_v <= 128 or unaligned strides.
__aicore__ inline void gdn_replay_generic_impl(const asckit_gdn_replay_params_t& rp) {
    const auto& p = rp.base;
    const uint32_t S        = p.S_v;
    const uint32_t S2       = S * S;
    const uint32_t H_q      = p.H_q;
    const uint32_t H_k      = p.H_k;
    const uint32_t H_v      = p.H_v;
    const uint32_t n_tokens = p.n_tokens;
    const uint32_t n_seqs   = p.n_seqs;
    const uint32_t K_snap   = p.K_snap;
    const uint32_t kda      = p.g_is_vec;
    const uint32_t n_pend   = rp.n_pend;
    const uint32_t keep     = rp.keep;
    const uint64_t state_per_snap = static_cast<uint64_t>(n_seqs) * H_v * S2;

    AscendC::GlobalTensor<float> gQ, gK, gV, gG, gB, gSIn, gOutA, gOutS, gPK, gPV, gPGB;
    AscendC::GlobalTensor<int32_t> gRepN;
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.q)));
    gK.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.k)));
    gV.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.v)));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.g)));
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.beta)));
    gSIn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.state)));
    gOutA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_attn)));
    gOutS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_state)));
    gPK.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(rp.pend_k)));
    gPV.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(rp.pend_v)));
    gPGB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(rp.pend_gb)));
    gRepN.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(rp.n_rep)));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bM, bD, bG;
    pipe.InitBuffer(bM, 128u * 128u * sizeof(float));
    pipe.InitBuffer(bD, 128u * sizeof(float));
    pipe.InitBuffer(bG, 128u * sizeof(float));
    auto ubM = bM.Get<float>();
    auto ubD = bD.Get<float>();
    auto ubG = bG.Get<float>();

    for (uint32_t iv3 = 0u; iv3 < n_seqs; ++iv3) {
        const uint32_t iq3 = iv3 / p.rq3;
        const uint32_t ik3 = iv3 / p.rk3;
        const int32_t  nr_raw = gRepN.GetValue(iv3);
        const uint32_t n_r    = (nr_raw > 0) ? (static_cast<uint32_t>(nr_raw) <= n_pend ? static_cast<uint32_t>(nr_raw) : n_pend) : 0u;
        for (uint32_t iv1 = 0u; iv1 < H_v; ++iv1) {
            const uint32_t iq1 = iv1 % H_q;
            const uint32_t ik1 = iv1 % H_k;

            const uint64_t s_in_off = static_cast<uint64_t>(iv3) * p.state_seq_stride +
                                      static_cast<uint64_t>(iv1) * S2;
            for (uint32_t idx = 0u; idx < S2; ++idx) {
                ubM.SetValue(idx, gSIn.GetValue(s_in_off + idx));
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t r = 0u; r < n_r; ++r) {
                const uint64_t pk_off = static_cast<uint64_t>(iv3) * rp.pk_nb3 +
                                        static_cast<uint64_t>(ik1) * rp.pk_nb1 +
                                        static_cast<uint64_t>(r)   * rp.pk_nb2;
                const uint64_t pv_off = static_cast<uint64_t>(iv3) * rp.pv_nb3 +
                                        static_cast<uint64_t>(iv1) * rp.pv_nb1 +
                                        static_cast<uint64_t>(r)   * rp.pv_nb2;
                const uint64_t pg_off = static_cast<uint64_t>(iv3) * rp.pgb_nb3 +
                                        static_cast<uint64_t>(iv1) * rp.pgb_nb1 +
                                        static_cast<uint64_t>(r)   * rp.pgb_nb2;
                const uint64_t pb_off = static_cast<uint64_t>(iv3) * rp.pgb_nb3 +
                                        static_cast<uint64_t>(iv1) * rp.pgb_nb1 +
                                        static_cast<uint64_t>(n_pend + r) * rp.pgb_nb2;
                const float beta_val = gPGB.GetValue(pb_off);
                if (kda != 0u) {
                    const uint32_t s_pad = (S + 7u) & ~7u;
                    for (uint32_t i = 0u; i < S; ++i) ubG.SetValue(i, gPGB.GetValue(pg_off + i));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Exp(ubG, ubG, s_pad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t j = 0u; j < S; ++j) {
                        for (uint32_t i = 0u; i < S; ++i) {
                            ubM.SetValue(j * S + i, ubM.GetValue(j * S + i) * ubG.GetValue(i));
                        }
                    }
                } else {
                    ubG.SetValue(0u, gPGB.GetValue(pg_off));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Exp(ubG, ubG, 8u);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const float decay = ubG.GetValue(0u);
                    for (uint32_t idx = 0u; idx < S2; ++idx) {
                        ubM.SetValue(idx, ubM.GetValue(idx) * decay);
                    }
                }
                for (uint32_t j = 0u; j < S; ++j) {
                    float sum = 0.0f;
                    for (uint32_t i = 0u; i < S; ++i) {
                        sum += ubM.GetValue(j * S + i) * gPK.GetValue(pk_off + i);
                    }
                    ubD.SetValue(j, (gPV.GetValue(pv_off + j) - sum) * beta_val);
                }
                for (uint32_t j = 0u; j < S; ++j) {
                    const float dj = ubD.GetValue(j);
                    for (uint32_t i = 0u; i < S; ++i) {
                        ubM.SetValue(j * S + i, ubM.GetValue(j * S + i) + dj * gPK.GetValue(pk_off + i));
                    }
                }
            }
            if (keep != 0u) {
                const uint64_t so = (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
                for (uint32_t idx = 0u; idx < S2; ++idx) {
                    gOutS.SetValue(so + idx, ubM.GetValue(idx));
                }
            }

            for (uint32_t t = 0u; t < n_tokens; ++t) {
                const uint64_t q_off = static_cast<uint64_t>(iq3) * p.q_nb3 +
                                       static_cast<uint64_t>(t)   * p.q_nb2 +
                                       static_cast<uint64_t>(iq1) * p.q_nb1;
                const uint64_t k_off = static_cast<uint64_t>(ik3) * p.k_nb3 +
                                       static_cast<uint64_t>(t)   * p.k_nb2 +
                                       static_cast<uint64_t>(ik1) * p.k_nb1;
                const uint64_t v_off = static_cast<uint64_t>(iv3) * p.v_nb3 +
                                       static_cast<uint64_t>(t)   * p.v_nb2 +
                                       static_cast<uint64_t>(iv1) * p.v_nb1;
                const uint64_t g_off = static_cast<uint64_t>(iv3) * p.g_nb3 +
                                       static_cast<uint64_t>(t)   * p.g_nb2 +
                                       static_cast<uint64_t>(iv1) * p.g_nb1;
                const uint64_t b_off = static_cast<uint64_t>(iv3) * p.b_nb3 +
                                       static_cast<uint64_t>(t)   * p.b_nb2 +
                                       static_cast<uint64_t>(iv1) * p.b_nb1;
                const float beta_val = gB.GetValue(b_off);
                if (kda != 0u) {
                    const uint32_t s_pad = (S + 7u) & ~7u;
                    for (uint32_t i = 0u; i < S; ++i) ubG.SetValue(i, gG.GetValue(g_off + i));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Exp(ubG, ubG, s_pad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t j = 0u; j < S; ++j) {
                        for (uint32_t i = 0u; i < S; ++i) {
                            ubM.SetValue(j * S + i, ubM.GetValue(j * S + i) * ubG.GetValue(i));
                        }
                    }
                } else {
                    ubG.SetValue(0u, gG.GetValue(g_off));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Exp(ubG, ubG, 8u);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const float decay = ubG.GetValue(0u);
                    for (uint32_t idx = 0u; idx < S2; ++idx) {
                        ubM.SetValue(idx, ubM.GetValue(idx) * decay);
                    }
                }
                for (uint32_t j = 0u; j < S; ++j) {
                    float sum = 0.0f;
                    for (uint32_t i = 0u; i < S; ++i) {
                        sum += ubM.GetValue(j * S + i) * gK.GetValue(k_off + i);
                    }
                    ubD.SetValue(j, (gV.GetValue(v_off + j) - sum) * beta_val);
                }
                const uint64_t o_off = (static_cast<uint64_t>(iv3) * n_tokens * H_v +
                                        static_cast<uint64_t>(t) * H_v + iv1) * S;
                for (uint32_t j = 0u; j < S; ++j) {
                    const float dj = ubD.GetValue(j);
                    float out = 0.0f;
                    for (uint32_t i = 0u; i < S; ++i) {
                        const float mji = ubM.GetValue(j * S + i) + dj * gK.GetValue(k_off + i);
                        ubM.SetValue(j * S + i, mji);
                        out += mji * gQ.GetValue(q_off + i);
                    }
                    gOutA.SetValue(o_off + j, out * p.scale);
                }
                if (keep == 0u && K_snap > 1u) {
                    const uint32_t target_slot = n_tokens - 1u - t;
                    if (target_slot < K_snap) {
                        const uint64_t so = static_cast<uint64_t>(target_slot) * state_per_snap +
                                            (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
                        for (uint32_t idx = 0u; idx < S2; ++idx) {
                            gOutS.SetValue(so + idx, ubM.GetValue(idx));
                        }
                    }
                }
            }

        if (keep == 0u && K_snap == 1u) {
                const uint64_t so = (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
                for (uint32_t idx = 0u; idx < S2; ++idx) {
                    gOutS.SetValue(so + idx, ubM.GetValue(idx));
                }
            }
        }
    }
}

// Fast double-buffered UB-resident S_v == 128 path (requires NO_AUTO_SYNC):
//   - Two 64 KB state buffers (ubM_0, ubM_1) run a strict 3-stage ring:
//       MTE2 (prefetch head h+1) || V (update head h) || MTE3 (writeback head h-1)!
//   - Fused 128->64 fold inside __VEC_SCOPE__ halves bTmp (64 KB -> 32 KB) and eliminates
//     PairReduceSum, freeing UB for double-buffering (128+32+32+8+1 = 201 KB <= 248 KB).
__aicore__ inline void gdn_d128_impl(const asckit_gdn_params_t& p) {
    constexpr uint32_t S   = 128u;
    constexpr uint32_t S2  = S * S;  // 16384 floats = 64 KB
    constexpr uint32_t kT  = 16u;    // 16 tokens batched per DMA burst

    const uint32_t H_q      = p.H_q;
    const uint32_t H_k      = p.H_k;
    const uint32_t H_v      = p.H_v;
    const uint32_t n_tokens = p.n_tokens;
    const uint32_t n_seqs   = p.n_seqs;
    const uint32_t K_snap   = p.K_snap;
    const uint32_t kda      = p.g_is_vec;
    const uint64_t state_per_snap = static_cast<uint64_t>(n_seqs) * H_v * S2;
    const uint32_t total_heads = n_seqs * H_v;

    AscendC::GlobalTensor<float> gQ, gK, gV, gG, gB, gSIn, gOutA, gOutS;
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.q)));
    gK.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.k)));
    gV.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.v)));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.g)));
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.beta)));
    gSIn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.state)));
    gOutA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_attn)));
    gOutS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_state)));

    // Fast single-token decode path (Qwen4-35B-A3B: H_q=16, H_k=16, H_v=32, T=1, kda=0, K_snap=1):
    // Preloads ALL q/k/v/g/beta ONCE, runs a single Exp(32), computes all 32 heads with zero
    // per-head auxiliary DMA/sync stalls, and writes ALL out_attn in ONE burst!
    if (n_tokens == 1u && n_seqs == 1u && kda == 0u && K_snap == 1u &&
        H_q <= 16u && H_k <= 16u && H_v <= 32u &&
        p.q_nb1 == S && p.k_nb1 == S && p.v_nb1 == S && p.g_nb1 == 1u && p.b_nb1 == 1u) {
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bM, bTmp, bQ, bK, bV, bG, bB, bD, bOut;
        // UB: 128 + 32 + 8 + 8 + 16 + 0.25 + 0.25 + 0.5 + 16 = ~209 KB <= 248 KB.
        pipe.InitBuffer(bM,   2u * S2 * sizeof(float));
        pipe.InitBuffer(bTmp, S * 64u * sizeof(float));
        pipe.InitBuffer(bQ,   H_q * S * sizeof(float));
        pipe.InitBuffer(bK,   H_k * S * sizeof(float));
        pipe.InitBuffer(bV,   H_v * S * sizeof(float));
        pipe.InitBuffer(bG,   32u * sizeof(float));
        pipe.InitBuffer(bB,   32u * sizeof(float));
        pipe.InitBuffer(bD,   S * sizeof(float));
        pipe.InitBuffer(bOut, H_v * S * sizeof(float));

        auto ubMAll = bM.Get<float>();
        auto ubM_0  = ubMAll[0];
        auto ubM_1  = ubMAll[S2];
        auto ubTmp  = bTmp.Get<float>();
        auto ubQ    = bQ.Get<float>();
        auto ubK    = bK.Get<float>();
        auto ubV    = bV.Get<float>();
        auto ubG    = bG.Get<float>();
        auto ubB    = bB.Get<float>();
        auto ubD    = bD.Get<float>();
        auto ubOut  = bOut.Get<float>();

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

        // Start head-0 state prefetch AND all q/k/v loads together!
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::DataCopy(ubM_0, gSIn[0], S2);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::DataCopy(ubQ, gQ[0], H_q * S);
        AscendC::DataCopy(ubK, gK[0], H_k * S);
        AscendC::DataCopy(ubV, gV[0], H_v * S);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        for (uint32_t i = 0u; i < H_v; ++i) {
            ubG.SetValue(i, gG.GetValue(i));
            ubB.SetValue(i, gB.GetValue(i));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

        AscendC::Exp(ubG, ubG, (H_v + 7u) & ~7u);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t h = 0u; h < H_v; ++h) {
            const uint32_t cur = h & 1u;
            const event_t  cev = cur ? EVENT_ID1 : EVENT_ID0;
            auto ubM = cur ? ubM_1 : ubM_0;

            if (h + 1u < H_v) {
                const uint32_t nxt = (h + 1u) & 1u;
                const event_t  nev = nxt ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(nev);
                AscendC::DataCopy(nxt ? ubM_1 : ubM_0, gSIn[static_cast<uint64_t>(h + 1u) * S2], S2);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cev);

            auto qh = ubQ[(h % H_q) * S];
            auto kh = ubK[(h % H_k) * S];
            auto vh = ubV[h * S];
            auto oh = ubOut[h * S];

            gdn_decay_scalar_and_kmul_128(ubM, ubTmp, kh, ubG, h);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(ubD, ubTmp, 64, 128, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            gdn_compute_delta_128(ubD, vh, ubB, h);
            AscendC::PipeBarrier<PIPE_V>();

            gdn_update_and_qmul_128(ubM, ubTmp, kh, qh, ubD);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(oh, ubTmp, 64, 128, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();

            // Async state writeback overlaps immediately with next head!
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(cev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(cev);
            AscendC::DataCopy(gOutS[static_cast<uint64_t>(h) * S2], ubM, S2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(cev);
        }

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubOut, ubOut, p.scale, H_v * S);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::DataCopy(gOutA[0], ubOut, H_v * S);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bM, bTmp, bQT, bKT, bVT, bGT, bBT, bD, bOutT;
    // UB: 128 + 32 + 4*8 + 0.06 + 0.5 + 8 = ~200.6 KB <= 248 KB.
    pipe.InitBuffer(bM,    2u * S2 * sizeof(float));
    pipe.InitBuffer(bTmp,  S * 64u * sizeof(float));
    pipe.InitBuffer(bQT,   kT * S * sizeof(float));
    pipe.InitBuffer(bKT,   kT * S * sizeof(float));
    pipe.InitBuffer(bVT,   kT * S * sizeof(float));
    pipe.InitBuffer(bGT,   kT * S * sizeof(float));
    pipe.InitBuffer(bBT,   kT * sizeof(float));
    pipe.InitBuffer(bD,    S * sizeof(float));
    pipe.InitBuffer(bOutT, kT * S * sizeof(float));

    auto ubMAll = bM.Get<float>();
    auto ubM_0  = ubMAll[0];
    auto ubM_1  = ubMAll[S2];
    auto ubTmp  = bTmp.Get<float>();
    auto ubQT   = bQT.Get<float>();
    auto ubKT   = bKT.Get<float>();
    auto ubVT   = bVT.Get<float>();
    auto ubGT   = bGT.Get<float>();
    auto ubBT   = bBT.Get<float>();
    auto ubD    = bD.Get<float>();
    auto ubOutT = bOutT.Get<float>();
    const AscendC::DataCopyPadExtParams<float> np{false, 0u, 0u, 0.0f};

    // 3-stage ring flags exclusively for ubM_0 (EVENT_ID0) and ubM_1 (EVENT_ID1).
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    // Prologue: prefetch head 0 state into ubM_0.
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::DataCopy(ubM_0, gSIn[0], S2);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }

    for (uint32_t h_idx = 0u; h_idx < total_heads; ++h_idx) {
        const uint32_t iv3 = h_idx / H_v;
        const uint32_t iv1 = h_idx % H_v;
        const uint32_t iq3 = iv3 / p.rq3;
        const uint32_t ik3 = iv3 / p.rk3;
        const uint32_t iq1 = iv1 % H_q;
        const uint32_t ik1 = iv1 % H_k;

        const uint32_t cur = h_idx & 1u;
        const event_t  cev = cur ? EVENT_ID1 : EVENT_ID0;
        auto ubM = cur ? ubM_1 : ubM_0;

        // Overlap: prefetch head h_idx+1 state into the OTHER buffer right now!
        if (h_idx + 1u < total_heads) {
            const uint32_t nh  = h_idx + 1u;
            const uint32_t niv3 = nh / H_v;
            const uint32_t niv1 = nh % H_v;
            const uint32_t nxt = nh & 1u;
            const event_t  nev = nxt ? EVENT_ID1 : EVENT_ID0;
            const uint64_t ns_in_off = static_cast<uint64_t>(niv3) * p.state_seq_stride +
                                       static_cast<uint64_t>(niv1) * S2;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(nev);
            AscendC::DataCopy(nxt ? ubM_1 : ubM_0, gSIn[ns_in_off], S2);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
        }

        // Wait for current head's state DMA BEFORE entering vector loop!
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cev);

        for (uint32_t t0 = 0u; t0 < n_tokens; t0 += kT) {
            const uint32_t tb = (n_tokens - t0 < kT) ? (n_tokens - t0) : kT;
            const uint64_t q_base = static_cast<uint64_t>(iq3) * p.q_nb3 +
                                    static_cast<uint64_t>(t0)  * p.q_nb2 +
                                    static_cast<uint64_t>(iq1) * p.q_nb1;
            const uint64_t k_base = static_cast<uint64_t>(ik3) * p.k_nb3 +
                                    static_cast<uint64_t>(t0)  * p.k_nb2 +
                                    static_cast<uint64_t>(ik1) * p.k_nb1;
            const uint64_t v_base = static_cast<uint64_t>(iv3) * p.v_nb3 +
                                    static_cast<uint64_t>(t0)  * p.v_nb2 +
                                    static_cast<uint64_t>(iv1) * p.v_nb1;
            const uint64_t g_base = static_cast<uint64_t>(iv3) * p.g_nb3 +
                                    static_cast<uint64_t>(t0)  * p.g_nb2 +
                                    static_cast<uint64_t>(iv1) * p.g_nb1;
            const uint64_t b_base = static_cast<uint64_t>(iv3) * p.b_nb3 +
                                    static_cast<uint64_t>(t0)  * p.b_nb2 +
                                    static_cast<uint64_t>(iv1) * p.b_nb1;

            if (p.q_nb2 == S) {
                AscendC::DataCopy(ubQT, gQ[q_base], tb * S);
            } else {
                AscendC::DataCopyPad(ubQT, gQ[q_base],
                                     AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u,
                                                                static_cast<uint32_t>((p.q_nb2 - S) * 4u), 0u, 0u}, np);
            }
            if (p.k_nb2 == S) {
                AscendC::DataCopy(ubKT, gK[k_base], tb * S);
            } else {
                AscendC::DataCopyPad(ubKT, gK[k_base],
                                     AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u,
                                                                static_cast<uint32_t>((p.k_nb2 - S) * 4u), 0u, 0u}, np);
            }
            if (p.v_nb2 == S) {
                AscendC::DataCopy(ubVT, gV[v_base], tb * S);
            } else {
                AscendC::DataCopyPad(ubVT, gV[v_base],
                                     AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u,
                                                                static_cast<uint32_t>((p.v_nb2 - S) * 4u), 0u, 0u}, np);
            }
            if (kda != 0u) {
                if (p.g_nb2 == S) {
                    AscendC::DataCopy(ubGT, gG[g_base], tb * S);
                } else {
                    AscendC::DataCopyPad(ubGT, gG[g_base],
                                         AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u,
                                                                    static_cast<uint32_t>((p.g_nb2 - S) * 4u), 0u, 0u}, np);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

            if (kda == 0u) {
                for (uint32_t i = 0u; i < tb; ++i) {
                    ubGT.SetValue(i, gG.GetValue(g_base + static_cast<uint64_t>(i) * p.g_nb2));
                }
            }
            for (uint32_t i = 0u; i < tb; ++i) {
                ubBT.SetValue(i, gB.GetValue(b_base + static_cast<uint64_t>(i) * p.b_nb2));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

            if (kda != 0u) {
                AscendC::Exp(ubGT, ubGT, tb * S);
            } else {
                const uint32_t tb_p8 = (tb + 7u) & ~7u;
                AscendC::Exp(ubGT, ubGT, tb_p8);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t ti = 0u; ti < tb; ++ti) {
                const uint32_t t  = t0 + ti;
                const uint32_t to = ti * S;
                auto ubQ   = ubQT[to];
                auto ubK   = ubKT[to];
                auto ubV   = ubVT[to];
                auto ubOut = ubOutT[to];

                if (kda != 0u) {
                    gdn_decay_vec_and_kmul_128(ubM, ubTmp, ubK, ubGT[to]);
                } else {
                    gdn_decay_scalar_and_kmul_128(ubM, ubTmp, ubK, ubGT, ti);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(ubD, ubTmp, 64, 128, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                gdn_compute_delta_128(ubD, ubV, ubBT, ti);
                AscendC::PipeBarrier<PIPE_V>();

                gdn_update_and_qmul_128(ubM, ubTmp, ubK, ubQ, ubD);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(ubOut, ubTmp, 64, 128, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                if (K_snap > 1u) {
                    const uint32_t target_slot = n_tokens - 1u - t;
                    if (target_slot < K_snap) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        const uint64_t so = static_cast<uint64_t>(target_slot) * state_per_snap +
                                            (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
                        AscendC::DataCopy(gOutS[so], ubM, S2);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    }
                }
            }

            AscendC::Muls(ubOutT, ubOutT, p.scale, tb * S);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            const uint64_t o_base = (static_cast<uint64_t>(iv3) * n_tokens * H_v +
                                     static_cast<uint64_t>(t0) * H_v + iv1) * S;
            if (H_v == 1u || tb == 1u) {
                AscendC::DataCopy(gOutA[o_base], ubOutT, tb * S);
            } else {
                const uint32_t dst_gap = (H_v - 1u) * S * 4u;
                AscendC::DataCopyPad(gOutA[o_base], ubOutT,
                                     AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u, 0u, dst_gap, 0u});
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            // Ensure subsequent t0 chunks or heads do not overwrite ubQT/KT/VT/GT/BT while V still reads them.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        }

        if (K_snap == 1u) {
            // Asynchronous state writeback overlaps with next head's vector compute!
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(cev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(cev);
            const uint64_t so = (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
            AscendC::DataCopy(gOutS[so], ubM, S2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(cev);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(cev);
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

// General fallback for arbitrary S_v <= 128 (still keeps state resident in UB!).
__aicore__ inline void gdn_generic_impl(const asckit_gdn_params_t& p) {
    const uint32_t S        = p.S_v;
    const uint32_t S2       = S * S;
    const uint32_t H_q      = p.H_q;
    const uint32_t H_k      = p.H_k;
    const uint32_t H_v      = p.H_v;
    const uint32_t n_tokens = p.n_tokens;
    const uint32_t n_seqs   = p.n_seqs;
    const uint32_t K_snap   = p.K_snap;
    const uint32_t kda      = p.g_is_vec;
    const uint64_t state_per_snap = static_cast<uint64_t>(n_seqs) * H_v * S2;

    AscendC::GlobalTensor<float> gQ, gK, gV, gG, gB, gSIn, gOutA, gOutS;
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.q)));
    gK.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.k)));
    gV.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.v)));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.g)));
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.beta)));
    gSIn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.state)));
    gOutA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_attn)));
    gOutS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.out_state)));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bM, bD, bG;
    pipe.InitBuffer(bM, 128u * 128u * sizeof(float));
    pipe.InitBuffer(bD, 128u * sizeof(float));
    pipe.InitBuffer(bG, 128u * sizeof(float));
    auto ubM = bM.Get<float>();
    auto ubD = bD.Get<float>();
    auto ubG = bG.Get<float>();

    for (uint32_t iv3 = 0u; iv3 < n_seqs; ++iv3) {
        const uint32_t iq3 = iv3 / p.rq3;
        const uint32_t ik3 = iv3 / p.rk3;
        for (uint32_t iv1 = 0u; iv1 < H_v; ++iv1) {
            const uint32_t iq1 = iv1 % H_q;
            const uint32_t ik1 = iv1 % H_k;

            const uint64_t s_in_off = static_cast<uint64_t>(iv3) * p.state_seq_stride +
                                      static_cast<uint64_t>(iv1) * S2;
            for (uint32_t idx = 0u; idx < S2; ++idx) {
                ubM.SetValue(idx, gSIn.GetValue(s_in_off + idx));
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t t = 0u; t < n_tokens; ++t) {
                const uint64_t q_off = static_cast<uint64_t>(iq3) * p.q_nb3 +
                                       static_cast<uint64_t>(t)   * p.q_nb2 +
                                       static_cast<uint64_t>(iq1) * p.q_nb1;
                const uint64_t k_off = static_cast<uint64_t>(ik3) * p.k_nb3 +
                                       static_cast<uint64_t>(t)   * p.k_nb2 +
                                       static_cast<uint64_t>(ik1) * p.k_nb1;
                const uint64_t v_off = static_cast<uint64_t>(iv3) * p.v_nb3 +
                                       static_cast<uint64_t>(t)   * p.v_nb2 +
                                       static_cast<uint64_t>(iv1) * p.v_nb1;
                const uint64_t g_off = static_cast<uint64_t>(iv3) * p.g_nb3 +
                                       static_cast<uint64_t>(t)   * p.g_nb2 +
                                       static_cast<uint64_t>(iv1) * p.g_nb1;
                const uint64_t b_off = static_cast<uint64_t>(iv3) * p.b_nb3 +
                                       static_cast<uint64_t>(t)   * p.b_nb2 +
                                       static_cast<uint64_t>(iv1) * p.b_nb1;
                const float beta_val = gB.GetValue(b_off);

                if (kda != 0u) {
                    const uint32_t s_pad = (S + 7u) & ~7u;
                    for (uint32_t i = 0u; i < S; ++i) ubG.SetValue(i, gG.GetValue(g_off + i));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Exp(ubG, ubG, s_pad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t j = 0u; j < S; ++j) {
                        for (uint32_t i = 0u; i < S; ++i) {
                            ubM.SetValue(j * S + i, ubM.GetValue(j * S + i) * ubG.GetValue(i));
                        }
                    }
                } else {
                    ubG.SetValue(0u, gG.GetValue(g_off));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Exp(ubG, ubG, 8u);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const float decay = ubG.GetValue(0u);
                    for (uint32_t idx = 0u; idx < S2; ++idx) {
                        ubM.SetValue(idx, ubM.GetValue(idx) * decay);
                    }
                }

                for (uint32_t j = 0u; j < S; ++j) {
                    float sum = 0.0f;
                    for (uint32_t i = 0u; i < S; ++i) {
                        sum += ubM.GetValue(j * S + i) * gK.GetValue(k_off + i);
                    }
                    ubD.SetValue(j, (gV.GetValue(v_off + j) - sum) * beta_val);
                }
                const uint64_t o_off = (static_cast<uint64_t>(iv3) * n_tokens * H_v +
                                        static_cast<uint64_t>(t) * H_v + iv1) * S;
                for (uint32_t j = 0u; j < S; ++j) {
                    const float dj = ubD.GetValue(j);
                    float out = 0.0f;
                    for (uint32_t i = 0u; i < S; ++i) {
                        const float mji = ubM.GetValue(j * S + i) + dj * gK.GetValue(k_off + i);
                        ubM.SetValue(j * S + i, mji);
                        out += mji * gQ.GetValue(q_off + i);
                    }
                    gOutA.SetValue(o_off + j, out * p.scale);
                }

                if (K_snap > 1u) {
                    const uint32_t target_slot = n_tokens - 1u - t;
                    if (target_slot < K_snap) {
                        const uint64_t so = static_cast<uint64_t>(target_slot) * state_per_snap +
                                            (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
                        for (uint32_t idx = 0u; idx < S2; ++idx) {
                            gOutS.SetValue(so + idx, ubM.GetValue(idx));
                        }
                    }
                }
            }

            if (K_snap == 1u) {
                const uint64_t so = (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
                for (uint32_t idx = 0u; idx < S2; ++idx) {
                    gOutS.SetValue(so + idx, ubM.GetValue(idx));
                }
            }
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_gated_delta_net_f32(asckit_gdn_params_t p) {
    if (p.S_v == 0u || p.S_v > 128u || p.H_v == 0u || p.n_tokens == 0u || p.n_seqs == 0u || p.K_snap == 0u) {
        return;
    }
    if (p.S_v == 128u &&
        (p.q_nb1 % 8u) == 0u && (p.q_nb2 % 8u) == 0u && (p.q_nb3 % 8u) == 0u &&
        (p.k_nb1 % 8u) == 0u && (p.k_nb2 % 8u) == 0u && (p.k_nb3 % 8u) == 0u &&
        (p.v_nb1 % 8u) == 0u && (p.v_nb2 % 8u) == 0u && (p.v_nb3 % 8u) == 0u &&
        (!p.g_is_vec || ((p.g_nb1 % 8u) == 0u && (p.g_nb2 % 8u) == 0u && (p.g_nb3 % 8u) == 0u)) &&
        (p.state_seq_stride % 8u) == 0u) {
        gdn_d128_impl(p);
    } else {
        gdn_generic_impl(p);
    }
}

extern "C" __global__ __aicore__ void asckit_k_gated_delta_net_replay_f32(asckit_gdn_replay_params_t rp) {
    const auto& p = rp.base;
    if (p.S_v == 0u || p.S_v > 128u || p.H_v == 0u || p.n_tokens == 0u || p.n_seqs == 0u || p.K_snap == 0u) {
        return;
    }
    if (rp.keep != 0u && p.K_snap != 1u) {
        return;
    }
    if (p.S_v == 128u &&
        (p.q_nb1 % 8u) == 0u && (p.q_nb2 % 8u) == 0u && (p.q_nb3 % 8u) == 0u &&
        (p.k_nb1 % 8u) == 0u && (p.k_nb2 % 8u) == 0u && (p.k_nb3 % 8u) == 0u &&
        (p.v_nb1 % 8u) == 0u && (p.v_nb2 % 8u) == 0u && (p.v_nb3 % 8u) == 0u &&
        (rp.pk_nb1 % 8u) == 0u && (rp.pk_nb2 % 8u) == 0u && (rp.pk_nb3 % 8u) == 0u &&
        (rp.pv_nb1 % 8u) == 0u && (rp.pv_nb2 % 8u) == 0u && (rp.pv_nb3 % 8u) == 0u &&
        (!p.g_is_vec || ((p.g_nb1 % 8u) == 0u && (p.g_nb2 % 8u) == 0u && (p.g_nb3 % 8u) == 0u &&
                         (rp.pgb_nb1 % 8u) == 0u && (rp.pgb_nb2 % 8u) == 0u && (rp.pgb_nb3 % 8u) == 0u)) &&
        (p.state_seq_stride % 8u) == 0u) {
        gdn_replay_d128_impl(rp);
    } else {
        gdn_replay_generic_impl(rp);
    }
}
