#include "kernel_operator.h"
#include "abi_params.h"

namespace {

// Causal 1D depthwise convolution (GGML_OP_SSM_CONV, FP32):
//   sx:  [ncs, d_inner, n_s]   where ncs = d_conv - 1 + n_t
//   c:   [d_conv, d_inner]
//   dst: [d_inner, n_t, n_s]
//   dst[r, t, s] = sum_{k=0}^{d_conv-1} sx[t + k, r, s] * c[k, r]
__aicore__ inline void ssm_conv_f32_impl(const asckit_ssm_conv_params_t& p) {
    const uint32_t d_conv  = p.d_conv;
    const uint32_t d_inner = p.d_inner;
    const uint32_t n_t     = p.n_t;
    const uint32_t n_s     = p.n_s;
    if (d_conv == 0u || d_inner == 0u || n_t == 0u || n_s == 0u) return;

    const uint32_t ncs = d_conv - 1u + n_t;

    AscendC::GlobalTensor<float> gSx, gC, gDst;
    gSx.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.sx)),
                        static_cast<uint64_t>(n_s) * d_inner * ncs);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.c)),
                       static_cast<uint64_t>(d_inner) * d_conv);
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)),
                         static_cast<uint64_t>(n_s) * n_t * d_inner);

    // -----------------------------------------------------------------------
    // Fast path 1: d_conv == 4, n_t == 1 (decode!) — 100% vectorized!
    // Uses PairReduceSum twice to fold [r, 4] -> [r, 2] -> [r] in 2 ops!
    // -----------------------------------------------------------------------
    if (d_conv == 4u && n_t == 1u) {
        constexpr uint32_t kR = 512u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bC, bSx, bP, bT2, bOut;
        pipe.InitBuffer(bC,   kR * 4u * sizeof(float));  // 8 KB
        pipe.InitBuffer(bSx,  kR * 4u * sizeof(float));  // 8 KB
        pipe.InitBuffer(bP,   kR * 4u * sizeof(float));  // 8 KB
        pipe.InitBuffer(bT2,  kR * 2u * sizeof(float));  // 4 KB
        pipe.InitBuffer(bOut, kR * sizeof(float));       // 2 KB
        auto ubC   = bC.Get<float>();
        auto ubSx  = bSx.Get<float>();
        auto ubP   = bP.Get<float>();
        auto ubT2  = bT2.Get<float>();
        auto ubOut = bOut.Get<float>();
        const AscendC::DataCopyPadExtParams<float> np{false, 0u, 0u, 0.0f};

        for (uint32_t r0 = 0u; r0 < d_inner; r0 += kR) {
            const uint32_t rn = (d_inner - r0 < kR) ? (d_inner - r0) : kR;
            const uint32_t rn4 = rn * 4u;
            const uint32_t rn4_p64 = (rn4 + 63u) & ~63u;
            AscendC::DataCopyPad(ubC, gC[static_cast<uint64_t>(r0) * 4u],
                                 AscendC::DataCopyExtParams{1u, rn4 * 4u, 0u, 0u, 0u}, np);
            for (uint32_t s = 0u; s < n_s; ++s) {
                const uint64_t sx_off = (static_cast<uint64_t>(s) * d_inner + r0) * 4u;
                AscendC::DataCopyPad(ubSx, gSx[sx_off],
                                     AscendC::DataCopyExtParams{1u, rn4 * 4u, 0u, 0u, 0u}, np);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Mul(ubP, ubSx, ubC, rn4_p64);
                AscendC::PipeBarrier<PIPE_V>();
                // PairReduceSum folds adjacent pairs inside each 64-float repeat (max 255 repeats).
                const int32_t rep1 = static_cast<int32_t>(rn4_p64 / 64u);
                AscendC::PairReduceSum(ubT2,  ubP,  rep1, 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                const int32_t rep2 = static_cast<int32_t>(((rn * 2u) + 63u) / 64u);
                AscendC::PairReduceSum(ubOut, ubT2, rep2, 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyPad(gDst[static_cast<uint64_t>(s) * d_inner + r0], ubOut,
                                     AscendC::DataCopyExtParams{1u, rn * 4u, 0u, 0u, 0u});
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Fast path 1b: d_conv == 4, 2 <= n_t <= 16 (MTP verify & short prefill!) — 100% vectorized!
    // Loads sx ONCE as a contiguous DMA burst (eliminating 4x tiny strided DataCopyPad bursts!),
    // chunks n_t in kT=8 tiles using Gather(sx) offset + Gather(c) + Brcb + full Mul/Add + Gather(transpose).
    // -----------------------------------------------------------------------
    if (d_conv == 4u && n_t >= 2u && n_t <= 16u) {
        constexpr uint32_t kR = 256u;
        constexpr uint32_t kT = 8u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bC, bCt, bCB0, bCB1, bCB2, bCB3, bCIdx;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bSx, bSIdx, bS0, bS1, bS2, bS3, bMat, bTmp, bOut, bIdx;
        pipe.InitBuffer(bC,    kR * 4u * sizeof(float));     // 4 KB
        pipe.InitBuffer(bCt,   kR * 4u * sizeof(float));     // 4 KB
        pipe.InitBuffer(bCB0,  kR * kT * sizeof(float));     // 8 KB
        pipe.InitBuffer(bCB1,  kR * kT * sizeof(float));     // 8 KB
        pipe.InitBuffer(bCB2,  kR * kT * sizeof(float));     // 8 KB
        pipe.InitBuffer(bCB3,  kR * kT * sizeof(float));     // 8 KB
        pipe.InitBuffer(bCIdx, kR * 4u * sizeof(uint32_t));  // 4 KB
        pipe.InitBuffer(bSx,   kR * 20u * sizeof(float));    // 20 KB (ncs = 3 + n_t <= 19)
        pipe.InitBuffer(bSIdx, kR * kT * sizeof(uint32_t));  // 8 KB
        pipe.InitBuffer(bS0,   kR * kT * sizeof(float));     // 8 KB
        pipe.InitBuffer(bS1,   kR * kT * sizeof(float));     // 8 KB
        pipe.InitBuffer(bS2,   kR * kT * sizeof(float));     // 8 KB
        pipe.InitBuffer(bS3,   kR * kT * sizeof(float));     // 8 KB
        pipe.InitBuffer(bMat,  kR * kT * sizeof(float));     // 8 KB
        pipe.InitBuffer(bTmp,  kR * kT * sizeof(float));     // 8 KB
        pipe.InitBuffer(bOut,  kT * kR * sizeof(float));     // 8 KB
        pipe.InitBuffer(bIdx,  kT * kR * sizeof(uint32_t));  // 8 KB (total 136 KB << 248 KB)
        auto ubC    = bC.Get<float>();
        auto ubCt   = bCt.Get<float>();
        auto ubCB0  = bCB0.Get<float>();
        auto ubCB1  = bCB1.Get<float>();
        auto ubCB2  = bCB2.Get<float>();
        auto ubCB3  = bCB3.Get<float>();
        auto ubCIdx = bCIdx.Get<uint32_t>();
        auto ubSx   = bSx.Get<float>();
        auto ubSIdx = bSIdx.Get<uint32_t>();
        auto ubS0   = bS0.Get<float>();
        auto ubS1   = bS1.Get<float>();
        auto ubS2   = bS2.Get<float>();
        auto ubS3   = bS3.Get<float>();
        auto ubMat  = bMat.Get<float>();
        auto ubTmp  = bTmp.Get<float>();
        auto ubOut  = bOut.Get<float>();
        auto ubIdx  = bIdx.Get<uint32_t>();
        const AscendC::DataCopyPadExtParams<float> np{false, 0u, 0u, 0.0f};
        const uint32_t tn_p8 = 8u;
        const AscendC::BrcbRepeatParams bp(1, 8);
        {
            const uint32_t max_t_build = (n_t < kT) ? n_t : kT;
            __ubuf__ int32_t* pCI = (__ubuf__ int32_t*)ubCIdx.GetPhyAddr();
            for (uint32_t i = 0u; i < kR; ++i) pCI[i] = static_cast<int32_t>(i * 16u);
            __ubuf__ int32_t* pSI = (__ubuf__ int32_t*)ubSIdx.GetPhyAddr();
            for (uint32_t i = 0u; i < kR; ++i) {
                for (uint32_t t = 0u; t < kT; ++t) {
                    const uint32_t tt = (t < max_t_build) ? t : 0u;
                    pSI[i * kT + t] = static_cast<int32_t>((i * ncs + tt) * 4u);
                }
            }
            __ubuf__ int32_t* pI = (__ubuf__ int32_t*)ubIdx.GetPhyAddr();
            for (uint32_t i = 0u; i < kR; ++i) pI[i] = static_cast<int32_t>(i * tn_p8 * 4u);
            AscendC::PipeBarrier<PIPE_ALL>();
            auto ubCIdxI = bCIdx.Get<int32_t>();
            for (uint32_t k = 1u; k < 4u; ++k) AscendC::Adds(ubCIdxI[k * kR], ubCIdxI[0], static_cast<int32_t>(k * 4u), kR);
            auto ubIdxI32 = bIdx.Get<int32_t>();
            for (uint32_t t = 1u; t < max_t_build; ++t) AscendC::Adds(ubIdxI32[t * kR], ubIdxI32[0], static_cast<int32_t>(t * 4u), kR);
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t s = 0u; s < n_s; ++s) {
            for (uint32_t r0 = 0u; r0 < d_inner; r0 += kR) {
                const uint32_t rn = (d_inner - r0 < kR) ? (d_inner - r0) : kR;
                const uint32_t rn8 = rn * 8u;
                const uint64_t base = (static_cast<uint64_t>(s) * d_inner + r0) * ncs;
                AscendC::DataCopyPad(ubC,  gC[static_cast<uint64_t>(r0) * 4u],
                                     AscendC::DataCopyExtParams{1u, rn * 16u, 0u, 0u, 0u}, np);
                // Single contiguous DMA burst for ALL (rn * ncs) floats!
                AscendC::DataCopyPad(ubSx, gSx[base],
                                     AscendC::DataCopyExtParams{1u, rn * ncs * 4u, 0u, 0u, 0u}, np);
                AscendC::PipeBarrier<PIPE_ALL>();

                AscendC::Gather(ubCt, ubC,  ubCIdx, 0u,  kR * 4u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(ubCB0, ubCt[0],        static_cast<uint8_t>(kR / 8u), bp);
                AscendC::Brcb(ubCB1, ubCt[kR],       static_cast<uint8_t>(kR / 8u), bp);
                AscendC::Brcb(ubCB2, ubCt[kR * 2u],  static_cast<uint8_t>(kR / 8u), bp);
                AscendC::Brcb(ubCB3, ubCt[kR * 3u],  static_cast<uint8_t>(kR / 8u), bp);
                AscendC::PipeBarrier<PIPE_V>();

                for (uint32_t t0 = 0u; t0 < n_t; t0 += kT) {
                    const uint32_t tn = (n_t - t0 < kT) ? (n_t - t0) : kT;
                    const uint32_t bo = t0 * 4u;
                    AscendC::Gather(ubS0, ubSx, ubSIdx, bo + 0u,  rn8);
                    AscendC::Gather(ubS1, ubSx, ubSIdx, bo + 4u,  rn8);
                    AscendC::Gather(ubS2, ubSx, ubSIdx, bo + 8u,  rn8);
                    AscendC::Gather(ubS3, ubSx, ubSIdx, bo + 12u, rn8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubMat, ubS0, ubCB0, rn8);
                    AscendC::Mul(ubTmp, ubS1, ubCB1, rn8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubMat, ubMat, ubTmp, rn8);
                    AscendC::Mul(ubTmp, ubS2, ubCB2, rn8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubMat, ubMat, ubTmp, rn8);
                    AscendC::Mul(ubTmp, ubS3, ubCB3, rn8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubMat, ubMat, ubTmp, rn8);
                    AscendC::PipeBarrier<PIPE_V>();

                    if (rn == kR) {
                        AscendC::Gather(ubOut, ubMat, ubIdx, 0u, tn * kR);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint64_t d_base = (static_cast<uint64_t>(s) * n_t + t0) * d_inner + r0;
                        if (d_inner == kR) {
                            AscendC::DataCopy(gDst[d_base], ubOut, tn * kR);
                        } else {
                            const uint32_t gap = (d_inner - kR) * 4u;
                            AscendC::DataCopyPad(gDst[d_base], ubOut,
                                                 AscendC::DataCopyExtParams{static_cast<uint16_t>(tn), kR * 4u, 0u, gap, 0u});
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::PipeBarrier<PIPE_ALL>();
                        for (uint32_t t = 0u; t < tn; ++t) {
                            for (uint32_t i = 0u; i < rn; ++i) ubOut.SetValue(i, ubMat.GetValue(i * tn_p8 + t));
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopyPad(gDst[(static_cast<uint64_t>(s) * n_t + t0 + t) * d_inner + r0], ubOut,
                                                 AscendC::DataCopyExtParams{1u, rn * 4u, 0u, 0u, 0u});
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                }
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Fast path 2: d_conv == 4, ANY n_t >= 2 (prefill pp128, pp512, pp2048!)
    // Batches R_TILE=32 channels into 4 DataCopyPad bursts, fuses 4-tap conv
    // in __VEC_SCOPE__ (zero ubCB, zero GetValue, zero intermediate PipeBarrier),
    // and transposes [32, tn] -> [tn, 32] via hardware Gather<float>!
    // -----------------------------------------------------------------------
    if (d_conv == 4u) {
        constexpr uint32_t kR = 32u;
        constexpr uint32_t kT = 128u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bC, bS0, bS1, bS2, bS3, bMat, bOut, bIdx;
        // UB: 0.5 + 4*16 + 16 + 16 + 16 = ~112.5 KB << 248 KB
        pipe.InitBuffer(bC,   kR * 4u * sizeof(float));
        pipe.InitBuffer(bS0,  kR * kT * sizeof(float));
        pipe.InitBuffer(bS1,  kR * kT * sizeof(float));
        pipe.InitBuffer(bS2,  kR * kT * sizeof(float));
        pipe.InitBuffer(bS3,  kR * kT * sizeof(float));
        pipe.InitBuffer(bMat, kR * kT * sizeof(float));
        pipe.InitBuffer(bOut, kT * kR * sizeof(float));
        pipe.InitBuffer(bIdx, kT * kR * sizeof(uint32_t));
        auto ubC   = bC.Get<float>();
        auto ubS0  = bS0.Get<float>();
        auto ubS1  = bS1.Get<float>();
        auto ubS2  = bS2.Get<float>();
        auto ubS3  = bS3.Get<float>();
        auto ubMat = bMat.Get<float>();
        auto ubOut = bOut.Get<float>();
        auto ubIdx = bIdx.Get<uint32_t>();
        const AscendC::DataCopyPadExtParams<float> np{false, 0u, 0u, 0.0f};
        uint32_t cached_tn_p8 = 0u;
        uint32_t cached_tn    = 0u;

        for (uint32_t s = 0u; s < n_s; ++s) {
            for (uint32_t r0 = 0u; r0 < d_inner; r0 += kR) {
                const uint32_t rn = (d_inner - r0 < kR) ? (d_inner - r0) : kR;
                AscendC::DataCopyPad(ubC, gC[static_cast<uint64_t>(r0) * 4u],
                                     AscendC::DataCopyExtParams{1u, rn * 16u, 0u, 0u, 0u}, np);
                AscendC::PipeBarrier<PIPE_ALL>();

                for (uint32_t t0 = 0u; t0 < n_t; t0 += kT) {
                    const uint32_t tn      = (n_t - t0 < kT) ? (n_t - t0) : kT;
                    const uint32_t tn_p8   = (tn + 7u) & ~7u;
                    const uint32_t b_bytes = tn * 4u;
                    const uint32_t src_gap = (ncs - tn) * 4u;
                    const AscendC::DataCopyExtParams ep{static_cast<uint16_t>(rn), b_bytes, src_gap, 0u, 0u};
                    const uint64_t base = (static_cast<uint64_t>(s) * d_inner + r0) * ncs + t0;

                    AscendC::DataCopyPad(ubS0, gSx[base + 0u], ep, np);
                    AscendC::DataCopyPad(ubS1, gSx[base + 1u], ep, np);
                    AscendC::DataCopyPad(ubS2, gSx[base + 2u], ep, np);
                    AscendC::DataCopyPad(ubS3, gSx[base + 3u], ep, np);
                    AscendC::PipeBarrier<PIPE_ALL>();

                    // Fused 4-tap conv in __VEC_SCOPE__: zero ubCB, zero GetValue, zero mem_bar!
                    const uint16_t rn16     = static_cast<uint16_t>(rn);
                    const uint16_t n_chunks = static_cast<uint16_t>((tn_p8 + 63u) / 64u);
                    __ubuf__ float* pS0 = (__ubuf__ float*)ubS0.GetPhyAddr();
                    __ubuf__ float* pS1 = (__ubuf__ float*)ubS1.GetPhyAddr();
                    __ubuf__ float* pS2 = (__ubuf__ float*)ubS2.GetPhyAddr();
                    __ubuf__ float* pS3 = (__ubuf__ float*)ubS3.GetPhyAddr();
                    __ubuf__ float* pC  = (__ubuf__ float*)ubC.GetPhyAddr();
                    __ubuf__ float* pM  = (__ubuf__ float*)ubMat.GetPhyAddr();
                    __VEC_SCOPE__ {
                        vector_f32 c0, c1, c2, c3, s0, s1, s2, s3, acc, tmp;
                        vector_bool preg = pset_b32(PAT_ALL);
                        for (uint16_t i = 0; i < rn16; ++i) {
                            const uint32_t ci = static_cast<uint32_t>(i) * 4u;
                            const uint32_t ro = static_cast<uint32_t>(i) * tn_p8;
                            vlds(c0, pC, ci + 0u, BRC_B32);
                            vlds(c1, pC, ci + 1u, BRC_B32);
                            vlds(c2, pC, ci + 2u, BRC_B32);
                            vlds(c3, pC, ci + 3u, BRC_B32);
                            for (uint16_t ch = 0; ch < n_chunks; ++ch) {
                                const uint32_t o = ro + static_cast<uint32_t>(ch) * 64u;
                                vlds(s0, pS0 + o, 0, NORM);
                                vlds(s1, pS1 + o, 0, NORM);
                                vlds(s2, pS2 + o, 0, NORM);
                                vlds(s3, pS3 + o, 0, NORM);
                                vmul(acc, s0, c0, preg, MODE_ZEROING);
                                vmul(tmp, s1, c1, preg, MODE_ZEROING);
                                vadd(acc, acc, tmp, preg, MODE_ZEROING);
                                vmul(tmp, s2, c2, preg, MODE_ZEROING);
                                vadd(acc, acc, tmp, preg, MODE_ZEROING);
                                vmul(tmp, s3, c3, preg, MODE_ZEROING);
                                vadd(acc, acc, tmp, preg, MODE_ZEROING);
                                vsts(acc, pM + o, 0, NORM_B32, preg);
                            }
                        }
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    if (rn == kR) {
                        // Build transpose gather index once per (tn, tn_p8) shape.
                        if (cached_tn != tn || cached_tn_p8 != tn_p8) {
                            cached_tn    = tn;
                            cached_tn_p8 = tn_p8;
                            // Zero tail padding so Gather never dereferences uninitialized UB offsets!
                            AscendC::Duplicate(ubIdx, 0u, ((tn * kR) + 63u) & ~63u);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            __ubuf__ int32_t* pI = (__ubuf__ int32_t*)ubIdx.GetPhyAddr();
                            for (uint32_t i = 0u; i < kR; ++i) {
                                pI[i] = static_cast<int32_t>(i * tn_p8 * 4u);
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                            auto ubIdxI32 = bIdx.Get<int32_t>();
                            for (uint32_t t = 1u; t < tn; ++t) {
                                AscendC::Adds(ubIdxI32[t * kR], ubIdxI32[0], static_cast<int32_t>(t * 4u), kR);
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        const uint32_t out_cnt = ((tn * kR) + 63u) & ~63u;
                        AscendC::Gather(ubOut, ubMat, ubIdx, 0u, out_cnt);
                        AscendC::PipeBarrier<PIPE_ALL>();

                        const uint64_t d_base = (static_cast<uint64_t>(s) * n_t + t0) * d_inner + r0;
                        if (d_inner == kR) {
                            AscendC::DataCopy(gDst[d_base], ubOut, tn * kR);
                        } else {
                            const uint32_t row_gap_bytes = (d_inner - kR) * 4u;
                            if ((row_gap_bytes & 31u) == 0u && ((d_base * 4u) & 31u) == 0u) {
                                AscendC::DataCopy(gDst[d_base], ubOut,
                                                  AscendC::DataCopyParams{static_cast<uint16_t>(tn),
                                                                          static_cast<uint16_t>((kR * 4u) / 32u),
                                                                          0u,
                                                                          static_cast<uint16_t>(row_gap_bytes / 32u)});
                            } else {
                                AscendC::DataCopyPad(gDst[d_base], ubOut,
                                                     AscendC::DataCopyExtParams{static_cast<uint16_t>(tn),
                                                                                kR * 4u, 0u, row_gap_bytes, 0u});
                            }
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::PipeBarrier<PIPE_ALL>();
                        for (uint32_t t = 0u; t < tn; ++t) {
                            for (uint32_t i = 0u; i < rn; ++i) {
                                ubOut.SetValue(i, ubMat.GetValue(i * tn_p8 + t));
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                            const uint64_t d_off = (static_cast<uint64_t>(s) * n_t + t0 + t) * d_inner + r0;
                            AscendC::DataCopyPad(gDst[d_off], ubOut,
                                                 AscendC::DataCopyExtParams{1u, rn * 4u, 0u, 0u, 0u});
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                }
            }
        }
        return;
    }

    // General path: any d_conv, any n_t, any d_inner.
    for (uint32_t s = 0u; s < n_s; ++s) {
        for (uint32_t t = 0u; t < n_t; ++t) {
            const uint64_t dst_base = (static_cast<uint64_t>(s) * n_t + t) * d_inner;
            for (uint32_t r = 0u; r < d_inner; ++r) {
                const uint64_t sx_base = (static_cast<uint64_t>(s) * d_inner + r) * ncs + t;
                const uint64_t c_base  = static_cast<uint64_t>(r) * d_conv;
                float sum = 0.0f;
                for (uint32_t k = 0u; k < d_conv; ++k) {
                    sum += gSx.GetValue(sx_base + k) * gC.GetValue(c_base + k);
                }
                gDst.SetValue(dst_base + r, sum);
            }
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_ssm_conv_f32(asckit_ssm_conv_params_t p) {
    ssm_conv_f32_impl(p);
}
