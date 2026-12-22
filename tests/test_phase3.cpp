#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

float ref_unary(asckit_unary_op_t op, float x) {
    switch (op) {
        case ASCKIT_UNARY_SQR:     return x * x;
        case ASCKIT_UNARY_SQRT:    return std::sqrt(x);
        case ASCKIT_UNARY_SILU:    return x / (1.0f + std::exp(-x));
        case ASCKIT_UNARY_GELU: {
            const float k = 0.7978845608028654f * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + std::tanh(k));
        }
        case ASCKIT_UNARY_RELU:    return x > 0.0f ? x : 0.0f;
        case ASCKIT_UNARY_SIGMOID: return 1.0f / (1.0f + std::exp(-x));
        case ASCKIT_UNARY_TANH:    return std::tanh(x);
        case ASCKIT_UNARY_EXP:     return std::exp(x);
        case ASCKIT_UNARY_LOG:     return std::log(x);
        case ASCKIT_UNARY_NEG:     return -x;
        case ASCKIT_UNARY_ABS:     return std::fabs(x);
    }
    return 0.0f;
}

float ref_ewise(asckit_ewise_op_t op, float a, float b) {
    switch (op) {
        case ASCKIT_EWISE_ADD: return a + b;
        case ASCKIT_EWISE_SUB: return a - b;
        case ASCKIT_EWISE_MUL: return a * b;
        case ASCKIT_EWISE_DIV: return a / b;
    }
    return 0.0f;
}

class Phase3Test : public AsckitFixture {};

// -- Elementwise binary, scale, clamp ----------------------------------------

TEST_F(Phase3Test, EwiseBinaryF32ModesAndShapes) {
    struct Case { int64_t rows, cols, brows, bcols; };
    const std::vector<Case> cases = {
        { 1, 1, 1, 1 },
        { 3, 63, 3, 63 },
        { 4, 63, 1, 63 },
        { 4, 63, 1, 1 },
        { 8, 1024, 8, 1024 },
        { 8, 1024, 1, 1024 },
        { 5, 3072, 1, 1 },
        { 3, 4129, 3, 4129 },
    };
    const asckit_ewise_op_t ops[] = {
        ASCKIT_EWISE_ADD, ASCKIT_EWISE_SUB, ASCKIT_EWISE_MUL, ASCKIT_EWISE_DIV
    };
    for (const auto& c : cases) {
        const size_t nA = static_cast<size_t>(c.rows * c.cols);
        const size_t nB = static_cast<size_t>(c.brows * c.bcols);
        auto hA = asckit::test::gen_uniform_f32(nA, -4.0f, 4.0f, 101);
        auto hB = asckit::test::gen_uniform_f32(nB, 0.5f, 4.0f, 202);  // positive for safe div
        asckit::test::GuardedBuffer<float> dA(nA), dB(nB), dD(nA);
        dA.upload(hA);
        dB.upload(hB);

        for (auto op : ops) {
            std::vector<float> ref(nA);
            for (int64_t r = 0; r < c.rows; ++r) {
                for (int64_t col = 0; col < c.cols; ++col) {
                    const float bv = (c.brows == 1 && c.bcols == 1)
                        ? hB[0]
                        : hB[(c.brows == 1 ? 0 : r) * c.bcols + col];
                    ref[r * c.cols + col] = ref_ewise(op, hA[r * c.cols + col], bv);
                }
            }
            ASSERT_EQ(asckit_core_ewise(ctx(), op, ACL_FLOAT,
                                          dA.data(), dB.data(), dD.data(),
                                          c.rows, c.cols, c.brows, c.bcols),
                      ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
            sync();
            dD.check_guards();
            auto got = dD.download();
            asckit::test::expect_allclose(ref.data(), got.data(), nA, 1e-5, 1e-5, "ewise_f32");
        }
    }
}

TEST_F(Phase3Test, EwiseBinaryF16ModesAndShapes) {
    struct Case { int64_t rows, cols, brows, bcols; };
    const std::vector<Case> cases = {
        { 3, 63, 3, 63 },
        { 4, 63, 1, 63 },
        { 4, 63, 1, 1 },
        { 8, 1024, 8, 1024 },
        { 4, 3072, 1, 3072 },
    };
    const asckit_ewise_op_t ops[] = {
        ASCKIT_EWISE_ADD, ASCKIT_EWISE_SUB, ASCKIT_EWISE_MUL, ASCKIT_EWISE_DIV
    };
    for (const auto& c : cases) {
        const size_t nA = static_cast<size_t>(c.rows * c.cols);
        const size_t nB = static_cast<size_t>(c.brows * c.bcols);
        auto hA_h = asckit::test::gen_uniform_f16(nA, -3.0f, 3.0f, 301);
        auto hB_h = asckit::test::gen_uniform_f16(nB, 0.5f, 3.0f, 402);
        auto hA = to_f32(hA_h);
        auto hB = to_f32(hB_h);
        asckit::test::GuardedBuffer<aclFloat16> dA(nA), dB(nB), dD(nA);
        dA.upload(hA_h);
        dB.upload(hB_h);

        for (auto op : ops) {
            std::vector<float> ref(nA);
            for (int64_t r = 0; r < c.rows; ++r) {
                for (int64_t col = 0; col < c.cols; ++col) {
                    const float bv = (c.brows == 1 && c.bcols == 1)
                        ? hB[0]
                        : hB[(c.brows == 1 ? 0 : r) * c.bcols + col];
                    ref[r * c.cols + col] = ref_ewise(op, hA[r * c.cols + col], bv);
                }
            }
            ASSERT_EQ(asckit_core_ewise(ctx(), op, ACL_FLOAT16,
                                          dA.data(), dB.data(), dD.data(),
                                          c.rows, c.cols, c.brows, c.bcols),
                      ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
            sync();
            dD.check_guards();
            auto got = to_f32(dD.download());
            asckit::test::expect_allclose(ref.data(), got.data(), nA, 2e-2, 1e-2, "ewise_f16");
        }
    }
}

TEST_F(Phase3Test, ScaleAndClampF32) {
    for (int64_t n : { 1LL, 63LL, 64LL, 128LL, 4097LL, 10000LL }) {
        auto hX = asckit::test::gen_uniform_f32(static_cast<size_t>(n), -10.0f, 10.0f, 505);
        asckit::test::GuardedBuffer<float> dX(static_cast<size_t>(n)), dD(static_cast<size_t>(n));
        dX.upload(hX);

        const float scale = 0.25f, bias = -1.5f;
        std::vector<float> ref_s(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) ref_s[i] = hX[i] * scale + bias;
        ASSERT_EQ(asckit_core_scale_f32(ctx(), dX.data(), dD.data(), n, scale, bias), ASCKIT_OK)
            << asckit_ctx_get_last_error(ctx());
        sync();
        dD.check_guards();
        auto got_s = dD.download();
        asckit::test::expect_allclose(ref_s.data(), got_s.data(), static_cast<size_t>(n), 1e-5, 1e-5, "scale_f32");

        const float lo = -2.5f, hi = 3.25f;
        std::vector<float> ref_c(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) ref_c[i] = std::max(lo, std::min(hi, hX[i]));
        ASSERT_EQ(asckit_core_clamp_f32(ctx(), dX.data(), dD.data(), n, lo, hi), ASCKIT_OK)
            << asckit_ctx_get_last_error(ctx());
        sync();
        dD.check_guards();
        auto got_c = dD.download();
        asckit::test::expect_allclose(ref_c.data(), got_c.data(), static_cast<size_t>(n), 1e-6, 1e-6, "clamp_f32");
    }
}

// -- Unary & GLU -------------------------------------------------------------

TEST_F(Phase3Test, UnaryMathF32AndF16) {
    const asckit_unary_op_t ops[] = {
        ASCKIT_UNARY_SQR, ASCKIT_UNARY_SQRT, ASCKIT_UNARY_SILU, ASCKIT_UNARY_GELU,
        ASCKIT_UNARY_RELU, ASCKIT_UNARY_SIGMOID, ASCKIT_UNARY_TANH, ASCKIT_UNARY_EXP,
        ASCKIT_UNARY_LOG, ASCKIT_UNARY_NEG, ASCKIT_UNARY_ABS,
    };
    const int64_t n = 4159;  // > 4096 tile + odd tail
    for (auto op : ops) {
        const float lo = (op == ASCKIT_UNARY_SQRT || op == ASCKIT_UNARY_LOG) ? 0.05f : -3.0f;
        const float hi = (op == ASCKIT_UNARY_EXP) ? 3.0f : 4.0f;

        // F32
        auto hX = asckit::test::gen_uniform_f32(static_cast<size_t>(n), lo, hi, 600 + static_cast<int>(op));
        std::vector<float> ref(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) ref[i] = ref_unary(op, hX[i]);
        asckit::test::GuardedBuffer<float> dX(static_cast<size_t>(n)), dD(static_cast<size_t>(n));
        dX.upload(hX);
        ASSERT_EQ(asckit_core_unary(ctx(), op, ACL_FLOAT, dX.data(), dD.data(), n), ASCKIT_OK)
            << asckit_ctx_get_last_error(ctx());
        sync();
        dD.check_guards();
        auto got = dD.download();
        asckit::test::expect_allclose(ref.data(), got.data(), static_cast<size_t>(n), 2e-4, 2e-4, "unary_f32");

        // F16
        auto hXh = asckit::test::gen_uniform_f16(static_cast<size_t>(n), lo, hi, 700 + static_cast<int>(op));
        auto hXf = to_f32(hXh);
        std::vector<float> ref_h(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) ref_h[i] = ref_unary(op, hXf[i]);
        asckit::test::GuardedBuffer<aclFloat16> dXh(static_cast<size_t>(n)), dDh(static_cast<size_t>(n));
        dXh.upload(hXh);
        ASSERT_EQ(asckit_core_unary(ctx(), op, ACL_FLOAT16, dXh.data(), dDh.data(), n), ASCKIT_OK)
            << asckit_ctx_get_last_error(ctx());
        sync();
        dDh.check_guards();
        auto got_h = to_f32(dDh.download());
        asckit::test::expect_allclose(ref_h.data(), got_h.data(), static_cast<size_t>(n), 2e-2, 1e-2, "unary_f16");
    }
}

TEST_F(Phase3Test, GluF32AndF16) {
    const asckit_glu_op_t ops[] = { ASCKIT_GLU_SWIGLU, ASCKIT_GLU_GEGLU, ASCKIT_GLU_REGLU };
    for (int64_t n : { 63LL, 3072LL, 4159LL }) {
        for (auto op : ops) {
            const asckit_unary_op_t act = (op == ASCKIT_GLU_SWIGLU) ? ASCKIT_UNARY_SILU
                                        : (op == ASCKIT_GLU_GEGLU)  ? ASCKIT_UNARY_GELU
                                                                    : ASCKIT_UNARY_RELU;
            auto hG = asckit::test::gen_uniform_f32(static_cast<size_t>(n), -3.0f, 3.0f, 801);
            auto hU = asckit::test::gen_uniform_f32(static_cast<size_t>(n), -2.0f, 2.0f, 802);
            std::vector<float> ref(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) ref[i] = ref_unary(act, hG[i]) * hU[i];

            asckit::test::GuardedBuffer<float> dG(static_cast<size_t>(n)), dU(static_cast<size_t>(n)), dD(static_cast<size_t>(n));
            dG.upload(hG);
            dU.upload(hU);
            ASSERT_EQ(asckit_core_glu(ctx(), op, ACL_FLOAT, dG.data(), dU.data(), dD.data(), n), ASCKIT_OK)
                << asckit_ctx_get_last_error(ctx());
            sync();
            dD.check_guards();
            auto got = dD.download();
            asckit::test::expect_allclose(ref.data(), got.data(), static_cast<size_t>(n), 2e-4, 2e-4, "glu_f32");

            auto hGh = asckit::test::gen_uniform_f16(static_cast<size_t>(n), -3.0f, 3.0f, 811);
            auto hUh = asckit::test::gen_uniform_f16(static_cast<size_t>(n), -2.0f, 2.0f, 812);
            auto hGf = to_f32(hGh), hUf = to_f32(hUh);
            std::vector<float> ref_h(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) ref_h[i] = ref_unary(act, hGf[i]) * hUf[i];

            asckit::test::GuardedBuffer<aclFloat16> dGh(static_cast<size_t>(n)), dUh(static_cast<size_t>(n)), dDh(static_cast<size_t>(n));
            dGh.upload(hGh);
            dUh.upload(hUh);
            ASSERT_EQ(asckit_core_glu(ctx(), op, ACL_FLOAT16, dGh.data(), dUh.data(), dDh.data(), n), ASCKIT_OK)
                << asckit_ctx_get_last_error(ctx());
            sync();
            dDh.check_guards();
            auto got_h = to_f32(dDh.download());
            asckit::test::expect_allclose(ref_h.data(), got_h.data(), static_cast<size_t>(n), 2e-2, 1e-2, "glu_f16");
        }
    }
}

TEST_F(Phase3Test, ActivationsExtremeRangeNoNaN) {
    // Regression test for real Qwen3-0.6B activations (e.g. ffn_gate-27 = -150.2)
    // where exp(-x) overflows FP32 and reciprocal_nr_f32(+inf) used to produce NaN.
    constexpr int64_t n = 128;
    std::vector<float> hG(n), hU(n, 2.5f);
    for (int64_t i = 0; i < n; ++i) {
        hG[i] = -250.0f + static_cast<float>(i) * (500.0f / static_cast<float>(n - 1));
    }
    asckit::test::GuardedBuffer<float> dG(n), dU(n), dD(n);
    dG.upload(hG);
    dU.upload(hU);

    for (auto uop : { ASCKIT_UNARY_SIGMOID, ASCKIT_UNARY_TANH, ASCKIT_UNARY_SILU, ASCKIT_UNARY_GELU }) {
        ASSERT_EQ(asckit_core_unary(ctx(), uop, ACL_FLOAT, dG.data(), dD.data(), n), ASCKIT_OK);
        sync();
        auto got = dD.download();
        for (int64_t i = 0; i < n; ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "unary op=" << uop << " i=" << i << " x=" << hG[i];
            const float r = ref_unary(uop, hG[i]);
            EXPECT_NEAR(got[i], r, 5e-4f + 1e-4f * std::abs(r));
        }
    }
    for (auto gop : { ASCKIT_GLU_SWIGLU, ASCKIT_GLU_GEGLU }) {
        const auto act = (gop == ASCKIT_GLU_SWIGLU) ? ASCKIT_UNARY_SILU : ASCKIT_UNARY_GELU;
        ASSERT_EQ(asckit_core_glu(ctx(), gop, ACL_FLOAT, dG.data(), dU.data(), dD.data(), n), ASCKIT_OK);
        sync();
        auto got = dD.download();
        for (int64_t i = 0; i < n; ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "glu op=" << gop << " i=" << i << " x=" << hG[i];
            const float r = ref_unary(act, hG[i]) * hU[i];
            EXPECT_NEAR(got[i], r, 1e-3f + 1e-4f * std::abs(r));
        }
    }
}

// -- Normalization -----------------------------------------------------------

TEST_F(Phase3Test, RmsNormAndAddRmsNormF32) {
    const float eps = 1e-6f;
    for (int64_t cols : { 1LL, 63LL, 64LL, 128LL, 1024LL, 3072LL, 4096LL, 8192LL }) {
        const int64_t rows = (cols >= 4096) ? 3 : 7;
        const size_t n = static_cast<size_t>(rows * cols);
        auto hX = asckit::test::gen_uniform_f32(n, -3.0f, 3.0f, 901);
        auto hR = asckit::test::gen_uniform_f32(n, -3.0f, 3.0f, 902);
        auto hW = asckit::test::gen_uniform_f32(static_cast<size_t>(cols), 0.2f, 2.0f, 903);

        asckit::test::GuardedBuffer<float> dX(n), dR(n), dW(static_cast<size_t>(cols)), dO(n), dSum(n);
        dX.upload(hX);
        dR.upload(hR);
        dW.upload(hW);

        for (bool use_w : { false, true }) {
            std::vector<float> ref(n);
            for (int64_t r = 0; r < rows; ++r) {
                double ss = 0.0;
                for (int64_t c = 0; c < cols; ++c) ss += double(hX[r * cols + c]) * double(hX[r * cols + c]);
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / double(cols)) + eps);
                for (int64_t c = 0; c < cols; ++c) {
                    ref[r * cols + c] = hX[r * cols + c] * inv * (use_w ? hW[c] : 1.0f);
                }
            }
            ASSERT_EQ(asckit_core_rms_norm_f32(ctx(), rows, cols, dX.data(), use_w ? dW.data() : nullptr, dO.data(), eps),
                      ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
            sync();
            dO.check_guards();
            auto got = dO.download();
            asckit::test::expect_allclose(ref.data(), got.data(), n, 2e-4, 2e-4, "rms_norm_f32");
        }

        for (bool write_sum : { false, true }) {
            std::vector<float> ref_sum(n), ref_norm(n);
            for (int64_t r = 0; r < rows; ++r) {
                double ss = 0.0;
                for (int64_t c = 0; c < cols; ++c) {
                    const float s = hX[r * cols + c] + hR[r * cols + c];
                    ref_sum[r * cols + c] = s;
                    ss += double(s) * double(s);
                }
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / double(cols)) + eps);
                for (int64_t c = 0; c < cols; ++c) {
                    ref_norm[r * cols + c] = ref_sum[r * cols + c] * inv * hW[c];
                }
            }
            ASSERT_EQ(asckit_llm_add_rms_norm_f32(ctx(), rows, cols, dX.data(), dR.data(), dW.data(),
                                              dO.data(), write_sum ? dSum.data() : nullptr, eps),
                      ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
            sync();
            dO.check_guards();
            auto got_n = dO.download();
            asckit::test::expect_allclose(ref_norm.data(), got_n.data(), n, 2e-4, 2e-4, "add_rms_norm");
            if (write_sum) {
                dSum.check_guards();
                auto got_s = dSum.download();
                asckit::test::expect_allclose(ref_sum.data(), got_s.data(), n, 1e-5, 1e-5, "add_rms_sum");
            }
        }
    }
}

TEST_F(Phase3Test, LayerNormF32) {
    const float eps = 1e-5f;
    for (int64_t cols : { 63LL, 128LL, 1024LL, 4096LL, 8192LL }) {
        const int64_t rows = (cols >= 4096) ? 3 : 5;
        const size_t n = static_cast<size_t>(rows * cols);
        auto hX = asckit::test::gen_uniform_f32(n, -4.0f, 4.0f, 951);
        auto hW = asckit::test::gen_uniform_f32(static_cast<size_t>(cols), 0.2f, 2.0f, 952);
        auto hB = asckit::test::gen_uniform_f32(static_cast<size_t>(cols), -1.0f, 1.0f, 953);

        asckit::test::GuardedBuffer<float> dX(n), dW(static_cast<size_t>(cols)), dB(static_cast<size_t>(cols)), dO(n);
        dX.upload(hX);
        dW.upload(hW);
        dB.upload(hB);

        for (int mask = 0; mask < 4; ++mask) {
            const bool uw = (mask & 1) != 0;
            const bool ub = (mask & 2) != 0;
            std::vector<float> ref(n);
            for (int64_t r = 0; r < rows; ++r) {
                double sum = 0.0;
                for (int64_t c = 0; c < cols; ++c) sum += hX[r * cols + c];
                const double mean = sum / double(cols);
                double var = 0.0;
                for (int64_t c = 0; c < cols; ++c) {
                    const double d = double(hX[r * cols + c]) - mean;
                    var += d * d;
                }
                const float inv = 1.0f / std::sqrt(static_cast<float>(var / double(cols)) + eps);
                for (int64_t c = 0; c < cols; ++c) {
                    float v = (hX[r * cols + c] - static_cast<float>(mean)) * inv;
                    if (uw) v *= hW[c];
                    if (ub) v += hB[c];
                    ref[r * cols + c] = v;
                }
            }
            ASSERT_EQ(asckit_core_layer_norm_f32(ctx(), rows, cols, dX.data(),
                                            uw ? dW.data() : nullptr,
                                            ub ? dB.data() : nullptr,
                                            dO.data(), eps),
                      ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
            sync();
            dO.check_guards();
            auto got = dO.download();
            asckit::test::expect_allclose(ref.data(), got.data(), n, 3e-4, 3e-4, "layer_norm_f32");
        }
    }
}

// -- RoPE --------------------------------------------------------------------

TEST_F(Phase3Test, RopeF32NormalNeoxFreqFactorsAndYarn) {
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

TEST_F(Phase3Test, SoftmaxF32MaskModesAndSizes) {
    for (int64_t cols : { 1LL, 63LL, 64LL, 128LL, 256LL, 512LL, 1024LL, 4096LL, 8192LL }) {
        const int64_t rows = (cols >= 4096) ? 3 : ((cols == 256) ? 80 : 8);
        const int64_t mask_rows = (cols == 256) ? 5 : ((rows >= 4) ? 2 : 1);
        const size_t n = static_cast<size_t>(rows * cols);
        const size_t nm = static_cast<size_t>(mask_rows * cols);
        const float scale = 0.0883883476f;  // 1/sqrt(128)

        auto hX = asckit::test::gen_uniform_f32(n, -4.0f, 4.0f, 1201);
        auto hM = asckit::test::gen_uniform_f32(nm, -2.0f, 0.5f, 1202);
        std::vector<aclFloat16> hMh(nm);
        for (size_t i = 0; i < nm; ++i) hMh[i] = aclFloatToFloat16(hM[i]);
        auto hMf = to_f32(hMh);

        asckit::test::GuardedBuffer<float> dX(n), dM(nm), dD(n);
        asckit::test::GuardedBuffer<aclFloat16> dMh(nm);
        dX.upload(hX);
        dM.upload(hM);
        dMh.upload(hMh);

        auto run_and_check = [&](const void* mask_ptr, aclDataType mtype, const float* ref_mask, const char* label) {
            std::vector<float> ref(n);
            for (int64_t r = 0; r < rows; ++r) {
                float mx = -1e38f;
                for (int64_t c = 0; c < cols; ++c) {
                    const float v = hX[r * cols + c] * scale + (ref_mask ? ref_mask[(r % mask_rows) * cols + c] : 0.0f);
                    if (v > mx) mx = v;
                }
                double sum = 0.0;
                for (int64_t c = 0; c < cols; ++c) {
                    const float v = hX[r * cols + c] * scale + (ref_mask ? ref_mask[(r % mask_rows) * cols + c] : 0.0f);
                    const float e = std::exp(v - mx);
                    ref[r * cols + c] = e;
                    sum += e;
                }
                for (int64_t c = 0; c < cols; ++c) ref[r * cols + c] = static_cast<float>(ref[r * cols + c] / sum);
            }
            ASSERT_EQ(asckit_core_softmax_f32(ctx(), rows, cols, dX.data(), mask_ptr, mtype, mask_rows, dD.data(), scale),
                      ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
            sync();
            dD.check_guards();
            auto got = dD.download();
            asckit::test::expect_allclose(ref.data(), got.data(), n, 2e-5, 2e-4, label);
        };

        run_and_check(nullptr, ACL_FLOAT, nullptr, "softmax_nomask");
        run_and_check(dM.data(), ACL_FLOAT, hM.data(), "softmax_mask_f32");
        run_and_check(dMh.data(), ACL_FLOAT16, hMf.data(), "softmax_mask_f16");
    }
}

// -- Embedding / KV Cache / Contiguous 4D ------------------------------------

TEST_F(Phase3Test, GetRowsAndSetRows) {
    for (int64_t cols : { 1LL, 17LL, 64LL, 128LL, 1024LL }) {
        const int64_t src_rows = (cols == 1) ? 256 : 32;
        const int64_t n_idx = (cols == 1) ? 65 : 7;
        std::vector<int32_t> idx32;
        if (cols == 1) {
            idx32.resize(static_cast<size_t>(n_idx));
            for (int64_t i = 0; i < n_idx; ++i) idx32[i] = static_cast<int32_t>((i * 37 + 13) % src_rows);
        } else {
            idx32 = { 0, 5, 31, 2, 17, 5, 11 };
        }
        std::vector<int64_t> idx64(idx32.begin(), idx32.end());

        auto hSrcF = asckit::test::gen_uniform_f32(static_cast<size_t>(src_rows * cols), -5.0f, 5.0f, 1301);
        auto hSrcH = asckit::test::gen_uniform_f16(static_cast<size_t>(src_rows * cols), -5.0f, 5.0f, 1302);
        auto hUpF  = asckit::test::gen_uniform_f32(static_cast<size_t>(n_idx * cols), -3.0f, 3.0f, 1303);
        auto hUpH  = asckit::test::gen_uniform_f16(static_cast<size_t>(n_idx * cols), -3.0f, 3.0f, 1304);

        asckit::test::GuardedBuffer<float> dSrcF(hSrcF.size()), dDstF(static_cast<size_t>(n_idx * cols)),
                                           dUpF(hUpF.size()), dKvF(hSrcF.size());
        asckit::test::GuardedBuffer<aclFloat16> dSrcH(hSrcH.size()), dDstH(static_cast<size_t>(n_idx * cols)),
                                                dUpH(hUpH.size()), dKvH(hSrcH.size());
        asckit::test::GuardedBuffer<int32_t> dIdx32(idx32.size());
        asckit::test::GuardedBuffer<int64_t> dIdx64(idx64.size());
        dSrcF.upload(hSrcF); dSrcH.upload(hSrcH);
        dUpF.upload(hUpF);   dUpH.upload(hUpH);
        dIdx32.upload(idx32); dIdx64.upload(idx64);

        std::vector<float> refF(static_cast<size_t>(n_idx * cols));
        std::vector<float> refH(static_cast<size_t>(n_idx * cols));
        for (int64_t i = 0; i < n_idx; ++i) {
            for (int64_t c = 0; c < cols; ++c) {
                refF[i * cols + c] = hSrcF[idx32[i] * cols + c];
                refH[i * cols + c] = aclFloat16ToFloat(hSrcH[idx32[i] * cols + c]);
            }
        }

        for (bool i64 : { false, true }) {
            const void* pidx = i64 ? static_cast<const void*>(dIdx64.data()) : static_cast<const void*>(dIdx32.data());
            const aclDataType idt = i64 ? ACL_INT64 : ACL_INT32;

            ASSERT_EQ(asckit_core_get_rows(ctx(), ACL_FLOAT, dSrcF.data(), src_rows, cols, pidx, idt, n_idx, dDstF.data()),
                      ASCKIT_OK);
            ASSERT_EQ(asckit_core_get_rows(ctx(), ACL_FLOAT16, dSrcH.data(), src_rows, cols, pidx, idt, n_idx, dDstH.data()),
                      ASCKIT_OK);
            sync();
            dDstF.check_guards();
            dDstH.check_guards();
            asckit::test::expect_allclose(refF.data(), dDstF.download().data(), refF.size(), 0.0, 0.0, "get_rows_f32");
            asckit::test::expect_allclose(refH.data(), to_f32(dDstH.download()).data(), refH.size(), 0.0, 0.0, "get_rows_f16");

            // set_rows (check updated AND untouched rows)
            dKvF.upload(hSrcF);
            dKvH.upload(hSrcH);
            ASSERT_EQ(asckit_core_set_rows(ctx(), ACL_FLOAT, dUpF.data(), pidx, idt, n_idx, dKvF.data(), src_rows, cols),
                      ASCKIT_OK);
            ASSERT_EQ(asckit_core_set_rows(ctx(), ACL_FLOAT16, dUpH.data(), pidx, idt, n_idx, dKvH.data(), src_rows, cols),
                      ASCKIT_OK);
            sync();
            dKvF.check_guards();
            dKvH.check_guards();
            auto refKvF = hSrcF;
            auto refKvH = to_f32(hSrcH);
            for (int64_t i = 0; i < n_idx; ++i) {
                for (int64_t c = 0; c < cols; ++c) {
                    refKvF[idx32[i] * cols + c] = hUpF[i * cols + c];
                    refKvH[idx32[i] * cols + c] = aclFloat16ToFloat(hUpH[i * cols + c]);
                }
            }
            asckit::test::expect_allclose(refKvF.data(), dKvF.download().data(), refKvF.size(), 0.0, 0.0, "set_rows_f32");
            asckit::test::expect_allclose(refKvH.data(), to_f32(dKvH.download()).data(), refKvH.size(), 0.0, 0.0, "set_rows_f16");
        }
    }
}

#ifdef ASCKIT_WITH_GGML_ADAPTER
TEST_F(Phase3Test, GetRowsQ8_0Planar) {
    const int64_t src_rows = 16, cols = 1024, n_idx = 5;
    const int64_t nblocks = cols / 32;
    auto hQs = asckit::test::gen_uniform_i8(static_cast<size_t>(src_rows * cols), -127, 127, 1401);
    auto hSc = asckit::test::gen_uniform_f16(static_cast<size_t>(src_rows * nblocks), 0.005f, 0.05f, 1402);
    const std::vector<int32_t> idx32 = { 15, 0, 7, 3, 12 };
    std::vector<int64_t> idx64(idx32.begin(), idx32.end());

    asckit::test::GuardedBuffer<int8_t> dQs(hQs.size());
    asckit::test::GuardedBuffer<aclFloat16> dSc(hSc.size());
    asckit::test::GuardedBuffer<int32_t> dI32(idx32.size());
    asckit::test::GuardedBuffer<int64_t> dI64(idx64.size());
    asckit::test::GuardedBuffer<float> dDst(static_cast<size_t>(n_idx * cols));
    dQs.upload(hQs); dSc.upload(hSc); dI32.upload(idx32); dI64.upload(idx64);

    std::vector<float> ref(static_cast<size_t>(n_idx * cols));
    for (int64_t i = 0; i < n_idx; ++i) {
        const int64_t r = idx32[i];
        for (int64_t c = 0; c < cols; ++c) {
            ref[i * cols + c] = static_cast<float>(hQs[r * cols + c]) * aclFloat16ToFloat(hSc[r * nblocks + c / 32]);
        }
    }

    ASSERT_EQ(asckit_ggml_get_rows_q8_planar(ctx(), dQs.data(), dSc.data(), src_rows, cols,
                                             dI32.data(), ACL_INT32, n_idx, dDst.data()), ASCKIT_OK);
    sync(); dDst.check_guards();
    asckit::test::expect_allclose(ref.data(), dDst.download().data(), ref.size(), 1e-4, 1e-4, "get_rows_q8_i32");

    ASSERT_EQ(asckit_ggml_get_rows_q8_planar(ctx(), dQs.data(), dSc.data(), src_rows, cols,
                                             dI64.data(), ACL_INT64, n_idx, dDst.data()), ASCKIT_OK);
    sync(); dDst.check_guards();
    asckit::test::expect_allclose(ref.data(), dDst.download().data(), ref.size(), 1e-4, 1e-4, "get_rows_q8_i64");
}
#endif  // ASCKIT_WITH_GGML_ADAPTER

TEST_F(Phase3Test, Cont4dPermutedF32AndF16) {
    // Source underlying storage shape [16, 8, 5, 2] -> permuted view [8, 16, 2, 5]
    const int64_t s0 = 16, s1 = 8, s2 = 5, s3 = 2;
    const size_t total = static_cast<size_t>(s0 * s1 * s2 * s3);

    auto hF = asckit::test::gen_uniform_f32(total, -5.0f, 5.0f, 1501);
    auto hH = asckit::test::gen_uniform_f16(total, -5.0f, 5.0f, 1502);

    asckit::test::GuardedBuffer<float> dSrcF(total), dDstF(total);
    asckit::test::GuardedBuffer<aclFloat16> dSrcH(total), dDstH(total);
    dSrcF.upload(hF); dSrcH.upload(hH);

    // Base contiguous strides in bytes for [s0, s1, s2, s3]
    asckit_tensor_t tF{};
    tF.data = dSrcF.data(); tF.dtype = ACL_FLOAT; tF.format = ACL_FORMAT_ND; tF.ndim = 4;
    tF.ne[0] = s1; tF.ne[1] = s0; tF.ne[2] = s3; tF.ne[3] = s2;
    tF.nb[0] = s0 * 4;
    tF.nb[1] = 4;
    tF.nb[2] = s0 * s1 * s2 * 4;
    tF.nb[3] = s0 * s1 * 4;

    asckit_tensor_t tH = tF;
    tH.data = dSrcH.data(); tH.dtype = ACL_FLOAT16;
    for (int d = 0; d < 4; ++d) tH.nb[d] /= 2;

    std::vector<float> refF(total), refH(total);
    size_t out_i = 0;
    for (int64_t i3 = 0; i3 < tF.ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < tF.ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < tF.ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < tF.ne[0]; ++i0) {
                    const int64_t byte_off = i0 * tF.nb[0] + i1 * tF.nb[1] + i2 * tF.nb[2] + i3 * tF.nb[3];
                    const size_t idx = static_cast<size_t>(byte_off / 4);
                    refF[out_i] = hF[idx];
                    refH[out_i] = aclFloat16ToFloat(hH[idx]);
                    ++out_i;
                }
            }
        }
    }

    ASSERT_EQ(asckit_core_cont_4d(ctx(), &tF, dDstF.data(), ACL_FLOAT), ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
    ASSERT_EQ(asckit_core_cont_4d(ctx(), &tH, dDstH.data(), ACL_FLOAT16), ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
    sync();
    dDstF.check_guards();
    dDstH.check_guards();
    asckit::test::expect_allclose(refF.data(), dDstF.download().data(), total, 0.0, 0.0, "cont4d_f32");
    asckit::test::expect_allclose(refH.data(), to_f32(dDstH.download()).data(), total, 0.0, 0.0, "cont4d_f16");
}

TEST_F(Phase3Test, SetRowsTransposedVCacheF16) {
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

TEST_F(Phase3Test, FlashAttnF16Kv) {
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

TEST_F(Phase3Test, RmsNormRopeF32) {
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
