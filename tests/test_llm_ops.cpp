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

}  // namespace
