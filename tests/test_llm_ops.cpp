#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "asckit/asckit.h"
#include "harness/buffer.hpp"
#include "harness/compare.hpp"
#include "harness/data_gen.hpp"
#include "harness/test_env.hpp"

using asckit::test::AsckitFixture;

namespace {

std::vector<float> to_f32(const std::vector<aclFloat16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = aclFloat16ToFloat(v[i]);
    return out;
}

class LlmOpsTest : public AsckitFixture {};

TEST_F(LlmOpsTest, RopeF32NormalNeoxFreqFactorsAndYarn) {
    constexpr float kTwoPi = 6.28318530717958647692f;
    struct RopeCase {
        int64_t ne0, ne1, ne2;
        int32_t n_dims, mode, n_ctx_orig;
        float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
        bool use_ff;
    };
    const std::vector<RopeCase> cases = {
        { 128, 16, 4, 128, ASCKIT_ROPE_NORMAL, 4096, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, false },
        { 128, 16, 4, 128, ASCKIT_ROPE_NEOX,   4096, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, false },
        { 128,  4, 3,  64, ASCKIT_ROPE_NORMAL, 4096, 10000.0f,   1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true  },
        { 128,  4, 3, 128, ASCKIT_ROPE_NEOX,   2048, 10000.0f,   0.5f, 1.0f, 1.0f, 32.0f, 1.0f, false },
    };

    for (const auto& tc : cases) {
        const size_t n = static_cast<size_t>(tc.ne0 * tc.ne1 * tc.ne2);
        auto hX = asckit::test::gen_uniform_f32(n, -2.0f, 2.0f, 1101);
        std::vector<int32_t> hPos(static_cast<size_t>(tc.ne2));
        for (int64_t t = 0; t < tc.ne2; ++t) hPos[t] = static_cast<int32_t>(t * 17 + 3);
        auto hFF = asckit::test::gen_uniform_f32(static_cast<size_t>(tc.n_dims / 2), 0.5f, 2.0f, 1102);

        // CPU ref matching ggml / kernel formula.
        const int half_d = tc.n_dims / 2;
        float c0 = 0.0f, c1 = 0.0f;
        if (tc.ext_factor != 0.0f) {
            auto corr_dim = [&](float n_rot) {
                return static_cast<float>(tc.n_dims) *
                       std::log(static_cast<float>(tc.n_ctx_orig) / (n_rot * kTwoPi)) /
                       (2.0f * std::log(tc.freq_base));
            };
            float y0 = std::max(0.0f, corr_dim(tc.beta_fast));
            float y1 = std::min(static_cast<float>(tc.n_dims - 1), corr_dim(tc.beta_slow));
            c0 = std::min(y0, y1);
            c1 = std::max(y0, y1);
        }
        const float theta_scale = std::pow(tc.freq_base, -2.0f / static_cast<float>(tc.n_dims));
        std::vector<float> inv_f(static_cast<size_t>(half_d));
        float cur = 1.0f;
        for (int i = 0; i < half_d; ++i) {
            const float ff = tc.use_ff ? hFF[i] : 1.0f;
            const float te = cur / ff;
            float f = tc.freq_scale * te;
            if (tc.ext_factor != 0.0f) {
                const float denom = std::max(0.001f, c1 - c0);
                float y = std::clamp((float(i) - c0) / denom, 0.0f, 1.0f);
                const float mix = (1.0f - y) * tc.ext_factor;
                f = tc.freq_scale * te * (1.0f - mix) + te * mix;
            }
            inv_f[i] = f;
            cur *= theta_scale;
        }
        float mscale = tc.attn_factor;
        if (tc.ext_factor != 0.0f) {
            mscale *= (1.0f + 0.1f * std::log(1.0f / tc.freq_scale));
        }

        std::vector<float> ref(n);
        for (int64_t t = 0; t < tc.ne2; ++t) {
            for (int64_t h = 0; h < tc.ne1; ++h) {
                const size_t off = static_cast<size_t>((t * tc.ne1 + h) * tc.ne0);
                for (int i = 0; i < half_d; ++i) {
                    const float ang = static_cast<float>(hPos[t]) * inv_f[i];
                    const float c = std::cos(ang) * mscale;
                    const float s = std::sin(ang) * mscale;
                    if (tc.mode == ASCKIT_ROPE_NEOX) {
                        const float x0 = hX[off + i], x1 = hX[off + i + half_d];
                        ref[off + i]          = x0 * c - x1 * s;
                        ref[off + i + half_d] = x0 * s + x1 * c;
                    } else {
                        const float x0 = hX[off + 2 * i], x1 = hX[off + 2 * i + 1];
                        ref[off + 2 * i]     = x0 * c - x1 * s;
                        ref[off + 2 * i + 1] = x0 * s + x1 * c;
                    }
                }
                for (int64_t i = tc.n_dims; i < tc.ne0; ++i) ref[off + i] = hX[off + i];
            }
        }

        asckit::test::GuardedBuffer<float> dX(n), dD(n), dFF(static_cast<size_t>(half_d));
        asckit::test::GuardedBuffer<int32_t> dPos(static_cast<size_t>(tc.ne2));
        dX.upload(hX);
        dPos.upload(hPos);
        if (tc.use_ff) dFF.upload(hFF);

        ASSERT_EQ(asckit_llm_rope_f32(ctx(), dX.data(), dPos.data(), tc.use_ff ? dFF.data() : nullptr,
                                  dD.data(), tc.ne0, tc.ne1, tc.ne2, tc.n_dims, tc.mode,
                                  tc.n_ctx_orig, tc.freq_base, tc.freq_scale, tc.ext_factor,
                                  tc.attn_factor, tc.beta_fast, tc.beta_slow),
                  ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
        sync();
        dD.check_guards();
        auto got = dD.download();
        asckit::test::expect_allclose(ref.data(), got.data(), n, 2e-4, 2e-4, "rope_f32");
    }
}

// -- Softmax -----------------------------------------------------------------

TEST_F(LlmOpsTest, SetRowsTransposedVCacheF16) {
    // Matches Qwen3-0.6B pp128 transposed V-cache update: S=1024, T=128, kv_size=512.
    const int64_t S = 1024, T = 128, kv_size = 512;
    const int64_t n_idx = S * T;
    const int64_t dst_rows = S * kv_size;
    std::vector<int64_t> hIdx(static_cast<size_t>(n_idx));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t d = 0; d < S; ++d) {
            hIdx[t * S + d] = d * kv_size + t;
        }
    }
    auto hSrc = asckit::test::gen_uniform_f16(static_cast<size_t>(n_idx), -1.0f, 1.0f, 1601);
    std::vector<aclFloat16> hDstInit(static_cast<size_t>(dst_rows), aclFloatToFloat16(0.0f));

    asckit::test::GuardedBuffer<aclFloat16> dSrc(static_cast<size_t>(n_idx)), dDst(static_cast<size_t>(dst_rows));
    asckit::test::GuardedBuffer<int64_t> dIdx(static_cast<size_t>(n_idx));
    dSrc.upload(hSrc);
    dDst.upload(hDstInit);
    dIdx.upload(hIdx);

    ASSERT_EQ(asckit_core_set_rows(ctx(), ACL_FLOAT16, dSrc.data(), dIdx.data(), ACL_INT64,
                              n_idx, dDst.data(), dst_rows, 1), ASCKIT_OK);
    sync();
    dDst.check_guards();
    auto got = dDst.download();
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t d = 0; d < S; ++d) {
            ASSERT_EQ(aclFloat16ToFloat(got[d * kv_size + t]), aclFloat16ToFloat(hSrc[t * S + d]))
                << "mismatch at t=" << t << " d=" << d;
        }
    }

    // Also test dedicated zero-verify 2D transpose fast path!
    std::vector<aclFloat16> hZero(static_cast<size_t>(dst_rows), aclFloatToFloat16(0.0f));
    dDst.upload(hZero);
    ASSERT_EQ(asckit_llm_kv_scatter_t2d_f16(ctx(), dSrc.data(), dDst.data(), T, S, 0, kv_size), ASCKIT_OK);
    sync();
    dDst.check_guards();
    got = dDst.download();
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t d = 0; d < S; ++d) {
            ASSERT_EQ(aclFloat16ToFloat(got[d * kv_size + t]), aclFloat16ToFloat(hSrc[t * S + d]))
                << "fast2d mismatch at t=" << t << " d=" << d;
        }
    }

    // Time 10 iterations of fast 2D transpose.
    for (int it = 0; it < 10; ++it) {
        ASSERT_EQ(asckit_llm_kv_scatter_t2d_f16(ctx(), dSrc.data(), dDst.data(), T, S, 0, kv_size), ASCKIT_OK);
    }
    sync();
}

TEST_F(LlmOpsTest, FlashAttnF16Kv) {
    struct FCase { int64_t N_q, N_kv, H_q, H_kv; bool mask; bool causal; const char* name; };
    for (const auto& tc : { FCase{128, 128, 16, 8, true,  true,  "fa_prefill_128_causal"},
                            FCase{17,  45,  16, 8, true,  false, "fa_prefill_17x45_odd"},
                            FCase{1,   128, 16, 8, true,  false, "fa_decode_1x128_mask"},
                            FCase{1,   17,  16, 8, false, false, "fa_decode_1x17_nomask"} }) {
        constexpr int64_t D = 128;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int64_t r2 = tc.H_q / tc.H_kv;

        const size_t sQ = static_cast<size_t>(tc.H_q * tc.N_q * D);
        const size_t sK = static_cast<size_t>(tc.H_kv * tc.N_kv * D);
        const size_t sM = static_cast<size_t>(tc.N_q * tc.N_kv);
        const size_t sO = static_cast<size_t>(tc.N_q * tc.H_q * D);

        auto hQ   = asckit::test::gen_uniform_f32(sQ, -0.5f, 0.5f, 1401);
        auto hK_h = asckit::test::gen_uniform_f16(sK, -0.5f, 0.5f, 1402);
        auto hV_h = asckit::test::gen_uniform_f16(sK, -0.5f, 0.5f, 1403);
        auto hK   = to_f32(hK_h);
        auto hV   = to_f32(hV_h);

        std::vector<aclFloat16> hM_h(sM, aclFloatToFloat16(0.0f));
        std::vector<float> hM(sM, 0.0f);
        if (tc.mask) {
            for (int64_t q = 0; q < tc.N_q; ++q) {
                for (int64_t k = 0; k < tc.N_kv; ++k) {
                    const float mv = (tc.causal && k > q) ? -65504.0f : 0.0f;
                    hM[static_cast<size_t>(q * tc.N_kv + k)]   = mv;
                    hM_h[static_cast<size_t>(q * tc.N_kv + k)] = aclFloatToFloat16(mv);
                }
            }
        }

        // Exact FP64 CPU reference; output layout [D, H_q, N_q].
        std::vector<float> ref(sO, 0.0f);
        for (int64_t h = 0; h < tc.H_q; ++h) {
            const int64_t kv = h / r2;
            for (int64_t q = 0; q < tc.N_q; ++q) {
                std::vector<double> scores(static_cast<size_t>(tc.N_kv));
                double mx = -1e30;
                for (int64_t k = 0; k < tc.N_kv; ++k) {
                    double acc = 0.0;
                    for (int64_t d = 0; d < D; ++d) {
                        acc += double(hQ[(h * tc.N_q + q) * D + d]) * double(hK[(kv * tc.N_kv + k) * D + d]);
                    }
                    double s = acc * double(scale) + (tc.mask ? double(hM[q * tc.N_kv + k]) : 0.0);
                    scores[static_cast<size_t>(k)] = s;
                    if (s > mx) mx = s;
                }
                double sum = 0.0;
                for (int64_t k = 0; k < tc.N_kv; ++k) {
                    scores[static_cast<size_t>(k)] = std::exp(scores[static_cast<size_t>(k)] - mx);
                    sum += scores[static_cast<size_t>(k)];
                }
                for (int64_t d = 0; d < D; ++d) {
                    double out = 0.0;
                    for (int64_t k = 0; k < tc.N_kv; ++k) {
                        out += (scores[static_cast<size_t>(k)] / sum) * double(hV[(kv * tc.N_kv + k) * D + d]);
                    }
                    ref[(q * tc.H_q + h) * D + d] = static_cast<float>(out);
                }
            }
        }

        asckit::test::GuardedBuffer<float> dQ(sQ), dO(sO);
        asckit::test::GuardedBuffer<aclFloat16> dK(sK), dV(sK), dM(sM);
        dQ.upload(hQ); dK.upload(hK_h); dV.upload(hV_h); dM.upload(hM_h);

        ASSERT_EQ(asckit_llm_flash_attn_f16kv(
                      ctx(), D, tc.N_q, tc.N_kv, tc.H_q, tc.H_kv,
                      dQ.data(), D, tc.N_q * D,
                      dK.data(), D, tc.N_kv * D,
                      dV.data(), D, tc.N_kv * D,
                      tc.mask ? dM.data() : nullptr, tc.N_kv,
                      scale, tc.causal ? 1 : 0,
                      dO.data(), D, tc.H_q * D),
                  ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
        sync();
        dO.check_guards();
        asckit::test::expect_allclose(ref.data(), dO.download().data(), sO, 3e-3, 3e-3, tc.name);
    }
}

TEST_F(LlmOpsTest, RmsNormRopeF32) {
    struct Case { int64_t ne1; int64_t ne2; int32_t pos_base; bool noncontig; const char* name; };
    const Case cases[] = {
        { 16,   1,  0, false, "q_dec_p0"   },
        { 16,   1, 37, false, "q_dec_p37"  },
        {  8,   1, 99, false, "k_dec_p99"  },
        { 16,  16,  0, false, "q_pref16"   },
        {  8, 128, 12, false, "k_pref128"  },
        { 16,   5,  7, true,  "q_noncontig"},
    };
    constexpr int64_t D = 128;
    constexpr int64_t half_d = D / 2;
    constexpr float eps = 1e-6f;
    constexpr float freq_base = 1000000.0f;

    std::vector<double> inv_f(half_d);
    const double theta_scale = std::pow(static_cast<double>(freq_base), -2.0 / static_cast<double>(D));
    double cur = 1.0;
    for (int64_t i = 0; i < half_d; ++i) { inv_f[i] = cur; cur *= theta_scale; }

    for (const auto& tc : cases) {
        const size_t total = static_cast<size_t>(D * tc.ne1 * tc.ne2);
        auto hX = asckit::test::gen_uniform_f32(total, -2.0f, 2.0f, 901 + static_cast<int>(tc.ne2));
        auto hW = asckit::test::gen_uniform_f32(static_cast<size_t>(D), 0.5f, 1.5f, 955);
        std::vector<int32_t> hPos(static_cast<size_t>(tc.ne2));
        for (int64_t t = 0; t < tc.ne2; ++t) {
            hPos[static_cast<size_t>(t)] = tc.noncontig
                ? (tc.pos_base + static_cast<int32_t>((t * 17 + 3) % 200))
                : (tc.pos_base + static_cast<int32_t>(t));
        }

        // Exact FP64 reference: RMSNorm(x) * w -> NeoX RoPE
        std::vector<float> ref(total, 0.0f);
        for (int64_t t = 0; t < tc.ne2; ++t) {
            const double pos = static_cast<double>(hPos[static_cast<size_t>(t)]);
            for (int64_t h = 0; h < tc.ne1; ++h) {
                const size_t off = static_cast<size_t>((t * tc.ne1 + h) * D);
                double sq = 0.0;
                for (int64_t i = 0; i < D; ++i) {
                    const double v = hX[off + i];
                    sq += v * v;
                }
                const double rstd = 1.0 / std::sqrt(sq / static_cast<double>(D) + static_cast<double>(eps));
                std::vector<double> norm(D);
                for (int64_t i = 0; i < D; ++i) {
                    norm[i] = static_cast<double>(hX[off + i]) * rstd * static_cast<double>(hW[i]);
                }
                for (int64_t i = 0; i < half_d; ++i) {
                    const double ang = pos * inv_f[i];
                    const double c = std::cos(ang);
                    const double s = std::sin(ang);
                    const double x0 = norm[i];
                    const double x1 = norm[i + half_d];
                    ref[off + i]          = static_cast<float>(x0 * c - x1 * s);
                    ref[off + i + half_d] = static_cast<float>(x0 * s + x1 * c);
                }
            }
        }

        asckit::test::GuardedBuffer<float> dX(total), dW(D), dD(total);
        asckit::test::GuardedBuffer<int32_t> dPos(static_cast<size_t>(tc.ne2));
        dX.upload(hX); dW.upload(hW); dPos.upload(hPos);

        ASSERT_EQ(asckit_llm_rms_norm_rope_f32(ctx(), dX.data(), dW.data(), dPos.data(), dD.data(),
                                           D, tc.ne1, tc.ne2, eps, freq_base),
                  ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
        sync();
        dD.check_guards();
        asckit::test::expect_allclose(ref.data(), dD.download().data(), total, 1e-4, 1e-4, tc.name);
    }
}

TEST_F(LlmOpsTest, SsmConvF32DecodePrefillAndGeneric) {
    struct Case { int64_t d_conv, d_inner, n_t, n_s; const char* name; };
    for (const auto& tc : { Case{4, 256, 1,  1, "d4_dec"},
                            Case{4, 133, 1,  2, "d4_dec_odd"},
                            Case{4, 128, 16, 2, "d4_pref16"},
                            Case{4, 64,  80, 1, "d4_pref80"},
                            Case{3, 47,  7,  2, "d3_generic"} }) {
        const int64_t ncs = tc.d_conv - 1 + tc.n_t;
        const size_t sSx  = static_cast<size_t>(tc.n_s * tc.d_inner * ncs);
        const size_t sC   = static_cast<size_t>(tc.d_inner * tc.d_conv);
        const size_t sDst = static_cast<size_t>(tc.n_s * tc.n_t * tc.d_inner);

        auto hSx = asckit::test::gen_uniform_f32(sSx, -2.0f, 2.0f, 1501);
        auto hC  = asckit::test::gen_uniform_f32(sC,  -1.0f, 1.0f, 1502);

        std::vector<float> ref(sDst, 0.0f);
        for (int64_t s = 0; s < tc.n_s; ++s) {
            for (int64_t t = 0; t < tc.n_t; ++t) {
                for (int64_t r = 0; r < tc.d_inner; ++r) {
                    float acc = 0.0f;
                    for (int64_t k = 0; k < tc.d_conv; ++k) {
                        acc += hSx[((s * tc.d_inner + r) * ncs) + t + k] * hC[r * tc.d_conv + k];
                    }
                    ref[(s * tc.n_t + t) * tc.d_inner + r] = acc;
                }
            }
        }

        asckit::test::GuardedBuffer<float> dSx(sSx), dC(sC), dDst(sDst);
        dSx.upload(hSx);
        dC.upload(hC);
        ASSERT_EQ(asckit_llm_ssm_conv_f32(ctx(), tc.d_conv, tc.d_inner, tc.n_t, tc.n_s,
                                          dSx.data(), dC.data(), dDst.data()),
                  ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
        sync();
        dDst.check_guards();
        asckit::test::expect_allclose(ref.data(), dDst.download().data(), sDst, 1e-5, 1e-5, tc.name);
    }
}

TEST_F(LlmOpsTest, GatedDeltaNetF32ScalarKdaAndGeneric) {
    struct Case {
        int64_t S_v, H_q, H_k, H_v, n_tokens, n_seqs, K_snap;
        bool kda;
        const char* name;
    };
    for (const auto& tc : { Case{128, 2, 2, 4, 1,  1, 1, false, "d128_dec_scalar"},
                            Case{128, 2, 2, 4, 12, 2, 3, false, "d128_pref12_snap3"},
                            Case{128, 4, 2, 4, 6,  1, 1, true,  "d128_kda_vec"},
                            Case{32,  2, 2, 4, 5,  2, 2, false, "d32_generic_scalar"},
                            Case{32,  2, 2, 4, 4,  1, 1, true,  "d32_generic_kda"} }) {
        const int64_t S = tc.S_v;
        const int64_t S2 = S * S;
        const size_t sQ = static_cast<size_t>(tc.n_seqs * tc.n_tokens * tc.H_q * S);
        const size_t sK = static_cast<size_t>(tc.n_seqs * tc.n_tokens * tc.H_k * S);
        const size_t sV = static_cast<size_t>(tc.n_seqs * tc.n_tokens * tc.H_v * S);
        const int64_t g_dim = tc.kda ? S : 1;
        const size_t sG = static_cast<size_t>(tc.n_seqs * tc.n_tokens * tc.H_v * g_dim);
        const size_t sB = static_cast<size_t>(tc.n_seqs * tc.n_tokens * tc.H_v);
        const size_t sS = static_cast<size_t>(tc.n_seqs * tc.H_v * S2);
        const size_t sOutS = sS * static_cast<size_t>(tc.K_snap);

        auto hQ = asckit::test::gen_uniform_f32(sQ, -0.3f, 0.3f, 1601);
        auto hK = asckit::test::gen_uniform_f32(sK, -0.3f, 0.3f, 1602);
        auto hV = asckit::test::gen_uniform_f32(sV, -0.5f, 0.5f, 1603);
        auto hG = asckit::test::gen_uniform_f32(sG, -1.5f, -0.05f, 1604);
        auto hB = asckit::test::gen_uniform_f32(sB,  0.05f, 0.9f, 1605);
        auto hS = asckit::test::gen_uniform_f32(sS, -0.2f, 0.2f, 1606);

        const float scale = 1.0f / std::sqrt(static_cast<float>(S));
        const int64_t q_nb1 = S, q_nb2 = tc.H_q * S, q_nb3 = tc.n_tokens * q_nb2;
        const int64_t k_nb1 = S, k_nb2 = tc.H_k * S, k_nb3 = tc.n_tokens * k_nb2;
        const int64_t v_nb1 = S, v_nb2 = tc.H_v * S, v_nb3 = tc.n_tokens * v_nb2;
        const int64_t g_nb1 = g_dim, g_nb2 = tc.H_v * g_dim, g_nb3 = tc.n_tokens * g_nb2;
        const int64_t b_nb1 = 1, b_nb2 = tc.H_v, b_nb3 = tc.n_tokens * b_nb2;
        const int64_t state_seq_stride = tc.H_v * S2;

        // Exact FP64 CPU reference matching ggml_compute_forward_gated_delta_net_one_chunk.
        std::vector<float> refA(sV, 0.0f);
        std::vector<float> refS(sOutS, 0.0f);
        for (int64_t iv3 = 0; iv3 < tc.n_seqs; ++iv3) {
            for (int64_t iv1 = 0; iv1 < tc.H_v; ++iv1) {
                const int64_t iq1 = iv1 % tc.H_q;
                const int64_t ik1 = iv1 % tc.H_k;
                std::vector<double> M(static_cast<size_t>(S2));
                const size_t s_in_off = static_cast<size_t>(iv3 * state_seq_stride + iv1 * S2);
                for (int64_t idx = 0; idx < S2; ++idx) M[idx] = hS[s_in_off + idx];

                for (int64_t t = 0; t < tc.n_tokens; ++t) {
                    const size_t qo = static_cast<size_t>(iv3 * q_nb3 + t * q_nb2 + iq1 * q_nb1);
                    const size_t ko = static_cast<size_t>(iv3 * k_nb3 + t * k_nb2 + ik1 * k_nb1);
                    const size_t vo = static_cast<size_t>(iv3 * v_nb3 + t * v_nb2 + iv1 * v_nb1);
                    const size_t go = static_cast<size_t>(iv3 * g_nb3 + t * g_nb2 + iv1 * g_nb1);
                    const size_t bo = static_cast<size_t>(iv3 * b_nb3 + t * b_nb2 + iv1 * b_nb1);
                    const double beta = hB[bo];

                    if (tc.kda) {
                        for (int64_t i = 0; i < S; ++i) {
                            const double d = std::exp(static_cast<double>(hG[go + i]));
                            for (int64_t j = 0; j < S; ++j) M[j * S + i] *= d;
                        }
                    } else {
                        const double d = std::exp(static_cast<double>(hG[go]));
                        for (int64_t idx = 0; idx < S2; ++idx) M[idx] *= d;
                    }
                    std::vector<double> delta(static_cast<size_t>(S));
                    for (int64_t j = 0; j < S; ++j) {
                        double sum = 0.0;
                        for (int64_t i = 0; i < S; ++i) sum += M[j * S + i] * hK[ko + i];
                        delta[j] = (double(hV[vo + j]) - sum) * beta;
                    }
                    for (int64_t j = 0; j < S; ++j) {
                        for (int64_t i = 0; i < S; ++i) M[j * S + i] += hK[ko + i] * delta[j];
                    }
                    const size_t oo = static_cast<size_t>((iv3 * tc.n_tokens * tc.H_v + t * tc.H_v + iv1) * S);
                    for (int64_t j = 0; j < S; ++j) {
                        double out = 0.0;
                        for (int64_t i = 0; i < S; ++i) out += M[j * S + i] * hQ[qo + i];
                        refA[oo + j] = static_cast<float>(out * scale);
                    }
                    const int64_t slot = tc.n_tokens - 1 - t;
                    if (slot >= 0 && slot < tc.K_snap) {
                        const size_t so = static_cast<size_t>(slot) * sS + static_cast<size_t>((iv3 * tc.H_v + iv1) * S2);
                        for (int64_t idx = 0; idx < S2; ++idx) refS[so + idx] = static_cast<float>(M[idx]);
                    }
                }
            }
        }

        asckit::test::GuardedBuffer<float> dQ(sQ), dK(sK), dV(sV), dG(sG), dB(sB), dS(sS), dOutA(sV), dOutS(sOutS);
        dQ.upload(hQ); dK.upload(hK); dV.upload(hV); dG.upload(hG); dB.upload(hB); dS.upload(hS);
        if (tc.K_snap > tc.n_tokens) {
            std::vector<float> zeros(sOutS, 0.0f);
            dOutS.upload(zeros);
        }

        ASSERT_EQ(asckit_llm_gated_delta_net_f32(
                      ctx(), S, tc.H_q, tc.H_k, tc.H_v, tc.n_tokens, tc.n_seqs, 1, 1,
                      tc.kda ? 1 : 0, tc.K_snap, scale,
                      dQ.data(), q_nb1, q_nb2, q_nb3,
                      dK.data(), k_nb1, k_nb2, k_nb3,
                      dV.data(), v_nb1, v_nb2, v_nb3,
                      dG.data(), g_nb1, g_nb2, g_nb3,
                      dB.data(), b_nb1, b_nb2, b_nb3,
                      dS.data(), state_seq_stride,
                      dOutA.data(), dOutS.data()),
                  ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
        sync();
        dOutA.check_guards();
        dOutS.check_guards();
        asckit::test::expect_allclose(refA.data(), dOutA.download().data(), sV, 5e-4, 5e-4, tc.name);
        asckit::test::expect_allclose(refS.data(), dOutS.download().data(), sOutS, 5e-4, 5e-4, tc.name);
    }
}

TEST_F(LlmOpsTest, Qwen4HcPrePostTopKMaskAndLightningIndexer) {
    // 1. DSV4_HC_PRE (ungated + gated)
    {
        constexpr int64_t E = 128, HC = 4, NT = 3;
        auto hX = asckit::test::gen_uniform_f32(E * HC * NT, -1.0f, 1.0f, 101);
        for (int gated = 0; gated <= 1; ++gated) {
            const float scale = 0.75f;
            auto hW = asckit::test::gen_uniform_f32(gated ? (E * HC * NT) : (HC * NT), -1.0f, 1.0f, 102 + gated);
            std::vector<float> ref(E * NT, 0.0f);
            for (int64_t t = 0; t < NT; ++t) {
                for (int64_t i = 0; i < E; ++i) {
                    double s = 0.0;
                    for (int64_t h = 0; h < HC; ++h) {
                        const double xv = hX[(t * HC + h) * E + i];
                        const double wv = gated
                            ? (1.0 / (1.0 + std::exp(-double(hW[(t * HC + h) * E + i]))))
                            : double(hW[t * HC + h]);
                        s += xv * wv;
                    }
                    ref[t * E + i] = static_cast<float>(s * scale);
                }
            }
            asckit::test::GuardedBuffer<float> dX(hX.size()), dW(hW.size()), dD(ref.size());
            dX.upload(hX); dW.upload(hW);
            ASSERT_EQ(asckit_llm_dsv4_hc_pre_f32(ctx(), E, HC, NT, scale, gated,
                                                 dX.data(), dW.data(), dD.data()), ASCKIT_OK);
            sync();
            dD.check_guards();
            asckit::test::expect_allclose(ref.data(), dD.download().data(), ref.size(), 1e-4, 1e-4,
                                          gated ? "hc_pre_gated" : "hc_pre_ungated");
        }
    }

    // 2. DSV4_HC_POST (identity + comb)
    {
        constexpr int64_t E = 128, HC = 4, NT = 3;
        auto hX = asckit::test::gen_uniform_f32(E * NT, -1.0f, 1.0f, 201);
        auto hR = asckit::test::gen_uniform_f32(E * HC * NT, -1.0f, 1.0f, 202);
        auto hP = asckit::test::gen_uniform_f32(HC * NT, -1.0f, 1.0f, 203);
        auto hC = asckit::test::gen_uniform_f32(HC * HC * NT, -1.0f, 1.0f, 204);
        for (int use_comb = 0; use_comb <= 1; ++use_comb) {
            std::vector<float> ref(E * HC * NT, 0.0f);
            for (int64_t t = 0; t < NT; ++t) {
                for (int64_t idst = 0; idst < HC; ++idst) {
                    for (int64_t i = 0; i < E; ++i) {
                        double s = double(hX[t * E + i]) * double(hP[t * HC + idst]);
                        if (use_comb) {
                            for (int64_t isrc = 0; isrc < HC; ++isrc) {
                                s += double(hR[(t * HC + isrc) * E + i]) * double(hC[(t * HC + isrc) * HC + idst]);
                            }
                        } else {
                            s += double(hR[(t * HC + idst) * E + i]);
                        }
                        ref[(t * HC + idst) * E + i] = static_cast<float>(s);
                    }
                }
            }
            asckit::test::GuardedBuffer<float> dX(hX.size()), dR(hR.size()), dP(hP.size()), dC(hC.size()), dD(ref.size());
            dX.upload(hX); dR.upload(hR); dP.upload(hP); dC.upload(hC);
            ASSERT_EQ(asckit_llm_dsv4_hc_post_f32(ctx(), E, HC, NT,
                                                  dX.data(), dR.data(), dP.data(),
                                                  use_comb ? dC.data() : nullptr, dD.data()), ASCKIT_OK);
            sync();
            dD.check_guards();
            asckit::test::expect_allclose(ref.data(), dD.download().data(), ref.size(), 1e-4, 1e-4,
                                          use_comb ? "hc_post_comb" : "hc_post_id");
        }
    }

    // 3. TOP_K_MASK (F16 with score + blocks + extra)
    {
        constexpr int64_t n_kv = 16, ne1 = 2, n_top = 2, n_blk = 2, n_pick = 4, n_extra = 2;
        std::vector<aclFloat16> hM(n_kv * ne1);
        for (size_t i = 0; i < hM.size(); ++i) hM[i] = aclFloatToFloat16(static_cast<float>(i + 1) * 0.25f);
        const std::vector<int32_t> hTopK  = { 0, 2, 1, 3 };
        const std::vector<float>   hScore = { 1.0f, -INFINITY, 2.0f, 3.0f,  1.0f, 2.0f, -INFINITY, -INFINITY };
        const std::vector<int32_t> hBlk   = { 0, 1,  2, 3,  4, 5,  6, 7 };
        const std::vector<int32_t> hExtra = { 14, 15,  13, 15 };
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> ref(n_kv * ne1, ninf);
        for (int64_t r = 0; r < ne1; ++r) {
            for (int64_t j = 0; j < n_top; ++j) {
                const int32_t p = hTopK[r * n_top + j];
                if (p >= 0 && p < n_pick && hScore[r * n_pick + p] > ninf) {
                    for (int64_t k = 0; k < n_blk; ++k) {
                        const int32_t c = hBlk[p * n_blk + k];
                        ref[r * n_kv + c] = aclFloat16ToFloat(hM[r * n_kv + c]);
                    }
                }
            }
            for (int64_t j = 0; j < n_extra; ++j) {
                const int32_t c = hExtra[r * n_extra + j];
                ref[r * n_kv + c] = aclFloat16ToFloat(hM[r * n_kv + c]);
            }
        }
        asckit::test::GuardedBuffer<aclFloat16> dM(hM.size()), dD(hM.size());
        asckit::test::GuardedBuffer<int32_t> dTopK(hTopK.size()), dBlk(hBlk.size()), dExtra(hExtra.size());
        asckit::test::GuardedBuffer<float> dScore(hScore.size());
        dM.upload(hM); dTopK.upload(hTopK); dScore.upload(hScore); dBlk.upload(hBlk); dExtra.upload(hExtra);
        ASSERT_EQ(asckit_llm_top_k_mask(ctx(), ACL_FLOAT16, n_kv, ne1, 1, 1, ne1, 1, 1,
                                        n_top, n_blk, n_pick, n_extra,
                                        dM.data(), dTopK.data(), dScore.data(), dBlk.data(), dExtra.data(),
                                        dD.data()), ASCKIT_OK);
        sync();
        dD.check_guards();
        auto got = dD.download();
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::isinf(ref[i])) {
                EXPECT_EQ(static_cast<uint16_t>(got[i]), static_cast<uint16_t>(0xFC00u)) << "idx=" << i;
            } else {
                EXPECT_FLOAT_EQ(aclFloat16ToFloat(got[i]), ref[i]) << "idx=" << i;
            }
        }
    }

    // 4. LIGHTNING_INDEXER (E=64 vectorized path, K=F16)
    {
        constexpr int64_t E = 64, H = 4, NT = 2, NS = 2, NK = 5;
        auto hQ  = asckit::test::gen_uniform_f32(E * H * NT * NS, -1.0f, 1.0f, 301);
        auto hKF = asckit::test::gen_uniform_f32(E * NK * NS, -1.0f, 1.0f, 302);
        auto hW  = asckit::test::gen_uniform_f32(H * NT * NS, -0.5f, 1.5f, 303);
        auto hMF = asckit::test::gen_uniform_f32(NK * NT * NS, -2.0f, 0.0f, 304);
        std::vector<aclFloat16> hKH(hKF.size()), hMH(hMF.size());
        for (size_t i = 0; i < hKF.size(); ++i) hKH[i] = aclFloatToFloat16(hKF[i]);
        for (size_t i = 0; i < hMF.size(); ++i) hMH[i] = aclFloatToFloat16(hMF[i]);
        std::vector<float> ref(NK * NT * NS, 0.0f);
        for (int64_t s = 0; s < NS; ++s) {
            for (int64_t t = 0; t < NT; ++t) {
                for (int64_t ik = 0; ik < NK; ++ik) {
                    double score = 0.0;
                    for (int64_t h = 0; h < H; ++h) {
                        double qk = 0.0;
                        for (int64_t e = 0; e < E; ++e) {
                            qk += double(hQ[((s * NT + t) * H + h) * E + e]) *
                                  double(aclFloat16ToFloat(hKH[(s * NK + ik) * E + e]));
                        }
                        if (qk > 0.0) score += qk * double(hW[(s * NT + t) * H + h]);
                    }
                    ref[(s * NT + t) * NK + ik] = static_cast<float>(score + aclFloat16ToFloat(hMH[(s * NT + t) * NK + ik]));
                }
            }
        }
        asckit::test::GuardedBuffer<float> dQ(hQ.size()), dW(hW.size()), dD(ref.size());
        asckit::test::GuardedBuffer<aclFloat16> dKH(hKH.size()), dMH(hMH.size());
        dQ.upload(hQ); dKH.upload(hKH); dW.upload(hW); dMH.upload(hMH);
        ASSERT_EQ(asckit_llm_lightning_indexer_f32(ctx(), E, H, NT, NS, NK, NS, ACL_FLOAT16,
                                                   dQ.data(), dKH.data(), dW.data(), dMH.data(),
                                                   dD.data()), ASCKIT_OK);
        sync();
        dD.check_guards();
        asckit::test::expect_allclose(ref.data(), dD.download().data(), ref.size(), 1e-3, 1e-3, "lightning_idx");
    }
}

}  // namespace
