#include "kernel_operator.h"
#include "abi_params.h"
#include "vec_math.h"

namespace {

// Zero-mem_bar UB-resident Gated DeltaNet / KDA update helpers for S_v == 128!
// M is stored transposed: M[j * 128 + i] = S[i][j].

// Fused scalar decay + k-multiply (zero mem_bar, eliminates 64KB UB read + PipeBarrier!):
//   for j in 0..127:
//     M[j, i] *= decay
//     tmp[j, i] = M[j, i] * k[i]
__aicore__ inline void gdn_decay_scalar_and_kmul_128(
    const AscendC::LocalTensor<float>& M,
    const AscendC::LocalTensor<float>& tmp,
    const AscendC::LocalTensor<float>& k128,
    const AscendC::LocalTensor<float>& decay_arr,
    uint32_t decay_idx) {
    __ubuf__ float* pM = (__ubuf__ float*)M.GetPhyAddr();
    __ubuf__ float* pT = (__ubuf__ float*)tmp.GetPhyAddr();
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
            vsts(t0, pT + o,       0, NORM_B32, preg);
            vsts(t1, pT + o + 64u, 0, NORM_B32, preg);
        }
    }
}

// Fused KDA vector decay + k-multiply (zero mem_bar):
//   for j in 0..127:
//     M[j, i] *= decay[i]
//     tmp[j, i] = M[j, i] * k[i]
__aicore__ inline void gdn_decay_vec_and_kmul_128(
    const AscendC::LocalTensor<float>& M,
    const AscendC::LocalTensor<float>& tmp,
    const AscendC::LocalTensor<float>& k128,
    const AscendC::LocalTensor<float>& decay128) {
    __ubuf__ float* pM = (__ubuf__ float*)M.GetPhyAddr();
    __ubuf__ float* pT = (__ubuf__ float*)tmp.GetPhyAddr();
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
            vsts(t0, pT + o,       0, NORM_B32, preg);
            vsts(t1, pT + o + 64u, 0, NORM_B32, preg);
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

// Fused rank-1 update + output dot product:
//   for j in 0..127:
//     M[j, i] += delta[j] * k[i]
//     tmp[j, i] = M[j, i] * q[i]
// Zero mem_bar, zero intermediate PipeBarrier!
__aicore__ inline void gdn_update_and_qmul_128(
    const AscendC::LocalTensor<float>& M,
    const AscendC::LocalTensor<float>& tmp,
    const AscendC::LocalTensor<float>& k128,
    const AscendC::LocalTensor<float>& q128,
    const AscendC::LocalTensor<float>& delta128) {
    __ubuf__ float* pM = (__ubuf__ float*)M.GetPhyAddr();
    __ubuf__ float* pT = (__ubuf__ float*)tmp.GetPhyAddr();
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
            vsts(t0, pT + o,       0, NORM_B32, preg);
            vsts(t1, pT + o + 64u, 0, NORM_B32, preg);
        }
    }
}

// Fold 256 partial sums (2 per row of 128) -> 128 row sums via ONE PairReduceSum instruction!
__aicore__ inline void fold_256_to_128(
    const AscendC::LocalTensor<float>& dst128,
    const AscendC::LocalTensor<float>& src256) {
    AscendC::PairReduceSum(dst128, src256, 4, 64, 1, 1, 8);
}

// Fast UB-resident S_v == 128 path: 64 KB state stays 100% in UB across all n_tokens!
// Batches kT=16 tokens per DMA burst, pre-exp's all scalar g[0..tb-1] in ONE vector Exp,
// fuses decay+kmul and update+qmul, and eliminates ALL per-token PIPE_ALL & GetValue stalls!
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> bM, bTmp, bQT, bKT, bVT, bGT, bBT, bD, bRed, bOutT;
    // UB: 64 + 64 + 4*8 + 8 + 0.06 + 0.5 + 1 = ~170 KB << 248 KB.
    pipe.InitBuffer(bM,    S2 * sizeof(float));
    pipe.InitBuffer(bTmp,  S2 * sizeof(float));
    pipe.InitBuffer(bQT,   kT * S * sizeof(float));
    pipe.InitBuffer(bKT,   kT * S * sizeof(float));
    pipe.InitBuffer(bVT,   kT * S * sizeof(float));
    pipe.InitBuffer(bGT,   kT * S * sizeof(float));
    pipe.InitBuffer(bBT,   kT * sizeof(float));
    pipe.InitBuffer(bD,    S * sizeof(float));
    pipe.InitBuffer(bRed,  256u * sizeof(float));
    pipe.InitBuffer(bOutT, kT * S * sizeof(float));

    auto ubM    = bM.Get<float>();
    auto ubTmp  = bTmp.Get<float>();
    auto ubQT   = bQT.Get<float>();
    auto ubKT   = bKT.Get<float>();
    auto ubVT   = bVT.Get<float>();
    auto ubGT   = bGT.Get<float>();
    auto ubBT   = bBT.Get<float>();
    auto ubD    = bD.Get<float>();
    auto ubRed  = bRed.Get<float>();
    auto ubOutT = bOutT.Get<float>();
    const AscendC::DataCopyPadExtParams<float> np{false, 0u, 0u, 0.0f};

    for (uint32_t iv3 = 0u; iv3 < n_seqs; ++iv3) {
        const uint32_t iq3 = iv3 / p.rq3;
        const uint32_t ik3 = iv3 / p.rk3;
        for (uint32_t iv1 = 0u; iv1 < H_v; ++iv1) {
            const uint32_t iq1 = iv1 % H_q;
            const uint32_t ik1 = iv1 % H_k;

            const uint64_t s_in_off = static_cast<uint64_t>(iv3) * p.state_seq_stride +
                                      static_cast<uint64_t>(iv1) * S2;
            AscendC::DataCopy(ubM, gSIn[s_in_off], S2);
            AscendC::PipeBarrier<PIPE_ALL>();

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
                } else {
                    for (uint32_t i = 0u; i < tb; ++i) {
                        ubGT.SetValue(i, gG.GetValue(g_base + static_cast<uint64_t>(i) * p.g_nb2));
                    }
                }
                for (uint32_t i = 0u; i < tb; ++i) {
                    ubBT.SetValue(i, gB.GetValue(b_base + static_cast<uint64_t>(i) * p.b_nb2));
                }
                AscendC::PipeBarrier<PIPE_ALL>();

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

                    AscendC::WholeReduceSum(ubRed[0],   ubTmp[0],       64, 128, 1, 1, 8);
                    AscendC::WholeReduceSum(ubRed[128], ubTmp[128*64],  64, 128, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    fold_256_to_128(ubD, ubRed);
                    AscendC::PipeBarrier<PIPE_V>();
                    gdn_compute_delta_128(ubD, ubV, ubBT, ti);
                    AscendC::PipeBarrier<PIPE_V>();

                    gdn_update_and_qmul_128(ubM, ubTmp, ubK, ubQ, ubD);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(ubRed[0],   ubTmp[0],       64, 128, 1, 1, 8);
                    AscendC::WholeReduceSum(ubRed[128], ubTmp[128*64],  64, 128, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    fold_256_to_128(ubOut, ubRed);
                    AscendC::PipeBarrier<PIPE_V>();

                    if (K_snap > 1u) {
                        const uint32_t target_slot = n_tokens - 1u - t;
                        if (target_slot < K_snap) {
                            AscendC::PipeBarrier<PIPE_ALL>();
                            const uint64_t so = static_cast<uint64_t>(target_slot) * state_per_snap +
                                                (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
                            AscendC::DataCopy(gOutS[so], ubM, S2);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                }

                AscendC::Muls(ubOutT, ubOutT, p.scale, tb * S);
                AscendC::PipeBarrier<PIPE_ALL>();
                const uint64_t o_base = (static_cast<uint64_t>(iv3) * n_tokens * H_v +
                                         static_cast<uint64_t>(t0) * H_v + iv1) * S;
                if (H_v == 1u || tb == 1u) {
                    AscendC::DataCopy(gOutA[o_base], ubOutT, tb * S);
                } else {
                    const uint32_t dst_gap = (H_v - 1u) * S * 4u;
                    AscendC::DataCopyPad(gOutA[o_base], ubOutT,
                                         AscendC::DataCopyExtParams{static_cast<uint16_t>(tb), S * 4u, 0u, dst_gap, 0u});
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            if (K_snap == 1u) {
                const uint64_t so = (static_cast<uint64_t>(iv3) * H_v + iv1) * S2;
                AscendC::DataCopy(gOutS[so], ubM, S2);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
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
