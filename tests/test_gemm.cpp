#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "asckit/asckit.h"
#include "harness/buffer.hpp"
#include "harness/compare.hpp"
#include "harness/data_gen.hpp"
#include "harness/ref_ops.hpp"
#include "harness/test_env.hpp"

using asckit::test::AsckitFixture;

namespace {

struct GemmCase {
    int64_t M, N, K;
    bool    transA, transB;
    float   alpha, beta;
    const char* name;
};

const std::vector<GemmCase> kGemmCases = {
    { 64,  64,  64, false, false, 1.0f, 0.0f, "64_NN" },
    { 64,  64,  64, true,  false, 1.0f, 0.0f, "64_TN" },
    { 64,  64,  64, false, true,  1.0f, 0.0f, "64_NT" },
    { 64,  64,  64, true,  true,  1.0f, 0.0f, "64_TT" },
    { 128, 128, 64, false, false, 1.0f, 0.0f, "Fast128_NN" },
    { 128, 128, 64, false, true,  1.0f, 0.0f, "Fast128_NT" },
    { 256, 256, 128, false, true, 1.0f, 0.0f, "Fast256x128_NT" },
    { 512, 128, 1024, false, true, 1.0f, 0.0f, "Fast512x128x1024_NOuter" },
    { 1,   1,   64, false, false, 1.0f, 0.0f, "Tiny_1x1x64" },
    { 1,   1,   1,  false, false, 1.0f, 0.0f, "Tiny_1x1x1" },
    { 1,   129, 31, false, true,  1.0f, 0.0f, "Decode_1x129x31" },
    { 17,  23,  47, false, false, 1.0f, 0.0f, "Odd_17x23x47_NN" },
    { 47,  53,  67, false, true,  1.0f, 0.0f, "Odd_47x53x67_NT" },
    { 33,  71,  19, true,  false, 1.0f, 0.0f, "Odd_33x71x19_TN" },
    { 64,  64,  64, false, true,  1.5f, 0.25f, "AlphaBeta_64" },
    { 37,  45,  73, false, false, -0.5f, 2.0f, "AlphaBeta_Odd" },
};

class GemmF16Test : public AsckitFixture,
                    public ::testing::WithParamInterface<GemmCase> {};

}  // namespace

TEST_P(GemmF16Test, F16ToF32) {
    const auto& tc = GetParam();
    const size_t sA = static_cast<size_t>(tc.M * tc.K);
    const size_t sB = static_cast<size_t>(tc.K * tc.N);
    const size_t sC = static_cast<size_t>(tc.M * tc.N);

    auto hA_h = asckit::test::gen_uniform_f16(sA, -1.0f, 1.0f, 11);
    auto hB_h = asckit::test::gen_uniform_f16(sB, -1.0f, 1.0f, 22);
    auto hC_init = asckit::test::gen_uniform_f32(sC, -1.0f, 1.0f, 33);

    std::vector<float> hA(sA), hB(sB);
    for (size_t i = 0; i < sA; ++i) hA[i] = aclFloat16ToFloat(hA_h[i]);
    for (size_t i = 0; i < sB; ++i) hB[i] = aclFloat16ToFloat(hB_h[i]);
    auto ref = asckit::test::ref_gemm(hA, hB, hC_init, tc.M, tc.N, tc.K,
                                      tc.transA, tc.transB, tc.alpha, tc.beta);

    asckit::test::GuardedBuffer<aclFloat16> dA(sA), dB(sB);
    asckit::test::GuardedBuffer<float> dC(sC);
    dA.upload(hA_h);
    dB.upload(hB_h);
    dC.upload(hC_init);

    ASSERT_EQ(asckit_core_gemm_f16(ctx(), tc.M, tc.N, tc.K,
                              dA.data(), tc.transA ? ASCKIT_TRANS : ASCKIT_NO_TRANS,
                              dB.data(), tc.transB ? ASCKIT_TRANS : ASCKIT_NO_TRANS,
                              dC.data(), ACL_FLOAT, tc.alpha, tc.beta),
              ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
    sync();
    dC.check_guards();

    auto ho = dC.download();
    asckit::test::expect_allclose(ref.data(), ho.data(), sC, 2e-2, 5e-3, tc.name);
}

TEST_P(GemmF16Test, F16ToF16) {
    const auto& tc = GetParam();
    const size_t sA = static_cast<size_t>(tc.M * tc.K);
    const size_t sB = static_cast<size_t>(tc.K * tc.N);
    const size_t sC = static_cast<size_t>(tc.M * tc.N);

    auto hA_h = asckit::test::gen_uniform_f16(sA, -1.0f, 1.0f, 41);
    auto hB_h = asckit::test::gen_uniform_f16(sB, -1.0f, 1.0f, 52);
    auto hC_init_h = asckit::test::gen_uniform_f16(sC, -1.0f, 1.0f, 63);

    std::vector<float> hA(sA), hB(sB), hC_init(sC);
    for (size_t i = 0; i < sA; ++i) hA[i] = aclFloat16ToFloat(hA_h[i]);
    for (size_t i = 0; i < sB; ++i) hB[i] = aclFloat16ToFloat(hB_h[i]);
    for (size_t i = 0; i < sC; ++i) hC_init[i] = aclFloat16ToFloat(hC_init_h[i]);
    auto ref = asckit::test::ref_gemm(hA, hB, hC_init, tc.M, tc.N, tc.K,
                                      tc.transA, tc.transB, tc.alpha, tc.beta);

    asckit::test::GuardedBuffer<aclFloat16> dA(sA), dB(sB), dC(sC);
    dA.upload(hA_h);
    dB.upload(hB_h);
    dC.upload(hC_init_h);

    ASSERT_EQ(asckit_core_gemm_f16(ctx(), tc.M, tc.N, tc.K,
                              dA.data(), tc.transA ? ASCKIT_TRANS : ASCKIT_NO_TRANS,
                              dB.data(), tc.transB ? ASCKIT_TRANS : ASCKIT_NO_TRANS,
                              dC.data(), ACL_FLOAT16, tc.alpha, tc.beta),
              ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
    sync();
    dC.check_guards();

    auto ho_h = dC.download();
    std::vector<float> ho(sC);
    for (size_t i = 0; i < sC; ++i) ho[i] = aclFloat16ToFloat(ho_h[i]);
    asckit::test::expect_allclose(ref.data(), ho.data(), sC, 5e-2, 1e-2, tc.name);
}

INSTANTIATE_TEST_SUITE_P(Shapes, GemmF16Test, ::testing::ValuesIn(kGemmCases),
                         [](const ::testing::TestParamInfo<GemmCase>& info) {
                             return info.param.name;
                         });

TEST_F(AsckitFixture, GemmF16Batch) {
    constexpr int64_t batch = 3, M = 32, N = 48, K = 64;
    const size_t sA = static_cast<size_t>(batch * M * K);
    const size_t sB = static_cast<size_t>(batch * K * N);
    const size_t sC = static_cast<size_t>(batch * M * N);

    auto hA_h = asckit::test::gen_uniform_f16(sA, -1.0f, 1.0f, 77);
    auto hB_h = asckit::test::gen_uniform_f16(sB, -1.0f, 1.0f, 88);
    asckit::test::GuardedBuffer<aclFloat16> dA(sA), dB(sB);
    asckit::test::GuardedBuffer<float> dC(sC);
    dA.upload(hA_h);
    dB.upload(hB_h);

    ASSERT_EQ(asckit_core_gemm_f16_batch(ctx(), batch, M, N, K,
                                    dA.data(), ASCKIT_NO_TRANS,
                                    dB.data(), ASCKIT_TRANS,
                                    dC.data(), ACL_FLOAT, 1.0f, 0.0f),
              ASCKIT_OK);
    sync();
    dC.check_guards();

    auto ho = dC.download();
    for (int64_t b = 0; b < batch; ++b) {
        std::vector<float> a(M * K), bmat(K * N);
        for (int64_t i = 0; i < M * K; ++i) a[i] = aclFloat16ToFloat(hA_h[b * M * K + i]);
        for (int64_t i = 0; i < K * N; ++i) bmat[i] = aclFloat16ToFloat(hB_h[b * K * N + i]);
        auto ref = asckit::test::ref_gemm(a, bmat, {}, M, N, K, false, true);
        asckit::test::expect_allclose(ref.data(), ho.data() + b * M * N, M * N, 2e-2, 5e-3, "batch");
    }
}

TEST_F(AsckitFixture, GemmF16F32MixedFusedPrologue) {
    for (const auto& tc : { GemmCase{64, 64, 64, false, true, 1.0f, 0.0f, "64_NT"},
                            GemmCase{64, 64, 64, false, false, 1.0f, 0.0f, "64_NN"},
                            GemmCase{17, 53, 97, false, true, 1.5f, 0.5f, "Odd_NT"} }) {
        const size_t sA = static_cast<size_t>(tc.M * tc.K);
        const size_t sB = static_cast<size_t>(tc.K * tc.N);
        const size_t sC = static_cast<size_t>(tc.M * tc.N);

        auto hA   = asckit::test::gen_uniform_f32(sA, -1.0f, 1.0f, 121);
        auto hB_h = asckit::test::gen_uniform_f16(sB, -1.0f, 1.0f, 131);
        auto hCi  = asckit::test::gen_uniform_f32(sC, -1.0f, 1.0f, 141);

        std::vector<float> hA_q(sA), hB(sB);
        for (size_t i = 0; i < sA; ++i) hA_q[i] = aclFloat16ToFloat(aclFloatToFloat16(hA[i]));
        for (size_t i = 0; i < sB; ++i) hB[i]   = aclFloat16ToFloat(hB_h[i]);
        auto ref = asckit::test::ref_gemm(hA_q, hB, hCi, tc.M, tc.N, tc.K,
                                          false, tc.transB, tc.alpha, tc.beta);

        asckit::test::GuardedBuffer<float> dA(sA), dC(sC);
        asckit::test::GuardedBuffer<aclFloat16> dB(sB);
        dA.upload(hA);
        dB.upload(hB_h);
        dC.upload(hCi);

        ASSERT_EQ(asckit_core_gemm_f16_mixed(ctx(), tc.M, tc.N, tc.K,
                                            dA.data(), dB.data(),
                                            tc.transB ? ASCKIT_TRANS : ASCKIT_NO_TRANS,
                                            dC.data(), tc.alpha, tc.beta),
                  ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
        sync();
        dC.check_guards();
        auto ho = dC.download();
        asckit::test::expect_allclose(ref.data(), ho.data(), sC, 3e-2, 5e-3, tc.name);
    }
}

TEST_F(AsckitFixture, GemmBf16ToF32AndBf16) {
    constexpr int64_t M = 47, N = 53, K = 67;
    const size_t sA = M * K, sB = K * N, sC = M * N;
    auto hA_b = asckit::test::gen_uniform_bf16(sA, -1.0f, 1.0f, 151);
    auto hB_b = asckit::test::gen_uniform_bf16(sB, -1.0f, 1.0f, 161);
    std::vector<float> hA(sA), hB(sB);
    for (size_t i = 0; i < sA; ++i) hA[i] = asckit::test::bf16_to_float(hA_b[i]);
    for (size_t i = 0; i < sB; ++i) hB[i] = asckit::test::bf16_to_float(hB_b[i]);
    auto ref = asckit::test::ref_gemm(hA, hB, {}, M, N, K, false, true);

    asckit::test::GuardedBuffer<uint16_t> dA(sA), dB(sB), dCb(sC);
    asckit::test::GuardedBuffer<float> dCf(sC);
    dA.upload(hA_b);
    dB.upload(hB_b);

    ASSERT_EQ(asckit_core_gemm_bf16(ctx(), M, N, K, dA.data(), ASCKIT_NO_TRANS,
                               dB.data(), ASCKIT_TRANS, dCf.data(), ACL_FLOAT, 1.0f, 0.0f),
              ASCKIT_OK);
    ASSERT_EQ(asckit_core_gemm_bf16(ctx(), M, N, K, dA.data(), ASCKIT_NO_TRANS,
                               dB.data(), ASCKIT_TRANS, dCb.data(), ACL_BF16, 1.0f, 0.0f),
              ASCKIT_OK);
    sync();
    dCf.check_guards();
    dCb.check_guards();

    auto ho_f = dCf.download();
    asckit::test::expect_allclose(ref.data(), ho_f.data(), sC, 5e-2, 2e-2, "bf16->f32");

    auto ho_b = dCb.download();
    std::vector<float> ho_bf(sC);
    for (size_t i = 0; i < sC; ++i) ho_bf[i] = asckit::test::bf16_to_float(ho_b[i]);
    asckit::test::expect_allclose(ref.data(), ho_bf.data(), sC, 1e-1, 3e-2, "bf16->bf16");
}

TEST_F(AsckitFixture, GemmI8AllModesAndTransposes) {
    for (const auto& tc : { GemmCase{64, 64, 64, false, true,  1.0f, 0.0f, "i8_64_NT"},
                            GemmCase{64, 64, 64, false, false, 1.0f, 0.0f, "i8_64_NN"},
                            GemmCase{64, 64, 64, true,  false, 1.0f, 0.0f, "i8_64_TN"},
                            GemmCase{64, 64, 64, true,  true,  1.0f, 0.0f, "i8_64_TT"},
                            GemmCase{17, 23, 47, false, true,  1.0f, 0.0f, "i8_odd_NT"},
                            GemmCase{1,  1,  64, false, true,  1.0f, 0.0f, "i8_1x1x64"},
                            GemmCase{128, 128, 256, false, true, 1.0f, 0.0f, "i8_fast128_NT"} }) {
        const size_t sA = static_cast<size_t>(tc.M * tc.K);
        const size_t sB = static_cast<size_t>(tc.K * tc.N);
        const size_t sC = static_cast<size_t>(tc.M * tc.N);
        auto hA = asckit::test::gen_uniform_i8(sA, -16, 16, 171);
        auto hB = asckit::test::gen_uniform_i8(sB, -16, 16, 181);
        auto ref_i = asckit::test::ref_gemm_i8(hA, hB, tc.M, tc.N, tc.K, tc.transA, tc.transB);

        asckit::test::GuardedBuffer<int8_t>     dA(sA), dB(sB);
        asckit::test::GuardedBuffer<int32_t>    dCi(sC);
        asckit::test::GuardedBuffer<float>      dCf(sC);
        asckit::test::GuardedBuffer<aclFloat16> dCh(sC);
        dA.upload(hA);
        dB.upload(hB);

        const int32_t tA = tc.transA ? ASCKIT_TRANS : ASCKIT_NO_TRANS;
        const int32_t tB = tc.transB ? ASCKIT_TRANS : ASCKIT_NO_TRANS;
        ASSERT_EQ(asckit_core_gemm_i8(ctx(), tc.M, tc.N, tc.K, dA.data(), tA, dB.data(), tB,
                                 dCi.data(), ACL_INT32, 1.0f), ASCKIT_OK);
        ASSERT_EQ(asckit_core_gemm_i8(ctx(), tc.M, tc.N, tc.K, dA.data(), tA, dB.data(), tB,
                                 dCf.data(), ACL_FLOAT, 1.0f), ASCKIT_OK);
        ASSERT_EQ(asckit_core_gemm_i8(ctx(), tc.M, tc.N, tc.K, dA.data(), tA, dB.data(), tB,
                                 dCh.data(), ACL_FLOAT16, 0.25f), ASCKIT_OK);
        sync();
        dCi.check_guards();
        dCf.check_guards();
        dCh.check_guards();

        auto ho_i = dCi.download();
        ASSERT_EQ(ho_i, ref_i) << tc.name;

        auto ho_f = dCf.download();
        std::vector<float> ref_f(sC), ref_h(sC), ho_h_f(sC);
        auto ho_h = dCh.download();
        for (size_t i = 0; i < sC; ++i) {
            ref_f[i]  = static_cast<float>(ref_i[i]);
            ref_h[i]  = static_cast<float>(ref_i[i]) * 0.25f;
            ho_h_f[i] = aclFloat16ToFloat(ho_h[i]);
        }
        asckit::test::expect_allclose(ref_f.data(), ho_f.data(), sC, 0.0, 0.0, tc.name);
        asckit::test::expect_allclose(ref_h.data(), ho_h_f.data(), sC, 2.0, 2e-3, tc.name);
    }
}

TEST_F(AsckitFixture, GemvF16Decode) {
    for (const auto& tc : { GemmCase{1, 128, 1024, false, true, 1.0f, 0.0f, "gemv_1x128x1024"},
                            GemmCase{1, 1024, 2048, false, true, 1.0f, 0.0f, "gemv_1x1024x2048"},
                            GemmCase{1, 1024, 3072, false, true, 1.0f, 0.0f, "gemv_1x1024x3072"},
                            GemmCase{1, 151936, 1024, false, true, 1.0f, 0.0f, "gemv_lmhead_151936"},
                            GemmCase{3, 77,  131,  false, true, 1.0f, 0.0f, "gemv_3x77x131"},
                            GemmCase{1, 17,  4192, false, true, 1.0f, 0.0f, "gemv_chunked_K4192"} }) {
        const size_t sA = static_cast<size_t>(tc.M * tc.K);
        const size_t sB = static_cast<size_t>(tc.N * tc.K);
        const size_t sC = static_cast<size_t>(tc.M * tc.N);
        auto hA   = asckit::test::gen_uniform_f32(sA, -1.0f, 1.0f, 201);
        auto hB_h = asckit::test::gen_uniform_f16(sB, -1.0f, 1.0f, 211);
        std::vector<float> hB(sB);
        for (size_t i = 0; i < sB; ++i) hB[i] = aclFloat16ToFloat(hB_h[i]);
        auto ref = asckit::test::ref_gemm(hA, hB, {}, tc.M, tc.N, tc.K, false, true);

        asckit::test::GuardedBuffer<float>      dA(sA), dC(sC);
        asckit::test::GuardedBuffer<aclFloat16> dB(sB);
        dA.upload(hA);
        dB.upload(hB_h);

        ASSERT_EQ(asckit_core_gemv_f16(ctx(), tc.M, tc.N, tc.K, dA.data(), dB.data(), dC.data()),
                  ASCKIT_OK);
        sync();
        dC.check_guards();
        auto ho = dC.download();
        // Cube fast path casts A_f32 -> A_f16 for Mmad (cosine ~0.99999998).
        asckit::test::expect_allclose(ref.data(), ho.data(), sC, 2e-2, 1e-2, tc.name);
    }
}

#ifdef ASCKIT_WITH_GGML_ADAPTER
TEST_F(AsckitFixture, PackAndGemmQ8_0PlanarDecodeAndPrefill) {
    // Tests both M<=4 decode GEMV and M>4 prefill fused dequant+Cube GEMM,
    // plus ggml block_q8_0 (34B AOS) -> planar SOA packer.
    for (const auto& tc : { GemmCase{1,  128, 128,  false, true, 1.0f, 0.0f, "q8_dec_1x128x128"},
                            GemmCase{1,  128, 1024, false, true, 1.0f, 0.0f, "q8_dec_1x128x1024"},
                            GemmCase{1,  1024, 2048, false, true, 1.0f, 0.0f, "q8_dec_1x1024x2048"},
                            GemmCase{1,  1024, 3072, false, true, 1.0f, 0.0f, "q8_dec_1x1024x3072"},
                            GemmCase{1,  3072, 1024, false, true, 1.0f, 0.0f, "q8_dec_1x3072x1024"},
                            GemmCase{5,  1024, 2048, false, true, 1.0f, 0.0f, "q8_pre_5x1024x2048"},
                            GemmCase{5,  1024, 3072, false, true, 1.0f, 0.0f, "q8_pre_5x1024x3072"},
                            GemmCase{3,  53,  96,   false, true, 1.0f, 0.0f, "q8_dec_odd"},
                            GemmCase{1,  17,  4160, false, true, 1.0f, 0.0f, "q8_dec_chunked"},
                            GemmCase{16, 64,  64,   false, true, 1.0f, 0.0f, "q8_pre_16x64x64"},
                            GemmCase{37, 71,  96,   false, true, 1.0f, 0.0f, "q8_pre_odd"},
                            GemmCase{128, 128, 128, false, true, 1.0f, 0.0f, "q8_pre_fast128"},
                            GemmCase{256, 128, 1024, false, true, 1.0f, 0.0f, "q8_pre_fast256x1024"} }) {
        const size_t n_blocks_k = static_cast<size_t>(tc.K / 32);
        const size_t sA = static_cast<size_t>(tc.M * tc.K);
        const size_t sB = static_cast<size_t>(tc.N * tc.K);
        const size_t sS = static_cast<size_t>(tc.N) * n_blocks_k;
        const size_t sC = static_cast<size_t>(tc.M * tc.N);

        auto hA   = asckit::test::gen_uniform_f32(sA, -1.0f, 1.0f, 301);
        auto hQs  = asckit::test::gen_uniform_i8(sB, -127, 127, 311);
        auto hScH = asckit::test::gen_uniform_f16(sS, 0.005f, 0.05f, 321);

        // Pack into ggml block_q8_0 AOS format, then roundtrip through asckit_ggml_pack_q8_planar.
        std::vector<uint8_t> aos(sS * 34);
        for (size_t i = 0; i < sS; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, &hScH[i], sizeof(uint16_t));
            std::memcpy(aos.data() + i * 34, &bits, sizeof(uint16_t));
            std::memcpy(aos.data() + i * 34 + 2, hQs.data() + i * 32, 32);
        }
        std::vector<int8_t> qs_out(sB);
        std::vector<aclFloat16> sc_out(sS);
        ASSERT_EQ(asckit_ggml_pack_q8_planar(tc.N, tc.K, aos.data(), qs_out.data(), sc_out.data()),
                  ASCKIT_OK);
        ASSERT_EQ(qs_out, hQs);

        std::vector<float> hB_deq(sB);
        for (int64_t n = 0; n < tc.N; ++n) {
            for (size_t b = 0; b < n_blocks_k; ++b) {
                const float s = aclFloat16ToFloat(sc_out[static_cast<size_t>(n) * n_blocks_k + b]);
                for (int i = 0; i < 32; ++i) {
                    const size_t idx = static_cast<size_t>(n * tc.K) + b * 32 + i;
                    hB_deq[idx] = static_cast<float>(qs_out[idx]) * s;
                }
            }
        }
        auto ref = asckit::test::ref_gemm(hA, hB_deq, {}, tc.M, tc.N, tc.K, false, true);

        asckit::test::GuardedBuffer<float>      dA(sA), dC(sC);
        asckit::test::GuardedBuffer<int8_t>     dQs(sB);
        asckit::test::GuardedBuffer<aclFloat16> dSc(sS);
        dA.upload(hA);
        dQs.upload(qs_out);
        dSc.upload(sc_out);

        ASSERT_EQ(asckit_quant_gemm_q8_planar(ctx(), tc.M, tc.N, tc.K,
                                              dA.data(), dQs.data(), dSc.data(), dC.data()),
                  ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
        sync();
        dC.check_guards();

        auto ho = dC.download();
        const double atol = (tc.M <= 4) ? 2e-1 : 8e-2;
        const double rtol = (tc.M <= 4) ? 2e-2 : 1e-2;
        asckit::test::expect_allclose(ref.data(), ho.data(), sC, atol, rtol, tc.name);
    }
}
#endif  // ASCKIT_WITH_GGML_ADAPTER

TEST_F(AsckitFixture, DequantQ8_0PlanarToF16) {
    // Full multi-tile + tail (256 blocks = 8192 elems per tile).
    for (int64_t n_elems : { 32LL, 256LL, 8192LL, 8192LL + 32LL * 13LL, 3072LL * 128LL }) {
        const size_t n_blks = static_cast<size_t>(n_elems / 32);
        auto hQs = asckit::test::gen_uniform_i8(static_cast<size_t>(n_elems), -127, 127, 501);
        auto hSc = asckit::test::gen_uniform_f16(n_blks, -0.05f, 0.05f, 511);

        asckit::test::GuardedBuffer<int8_t>     dQs(static_cast<size_t>(n_elems));
        asckit::test::GuardedBuffer<aclFloat16> dSc(n_blks);
        asckit::test::GuardedBuffer<aclFloat16> dOut(static_cast<size_t>(n_elems));
        dQs.upload(hQs);
        dSc.upload(hSc);

        ASSERT_EQ(asckit_quant_dequant_q8_planar(ctx(), n_elems, dQs.data(), dSc.data(), dOut.data()),
                  ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
        sync();
        dOut.check_guards();

        auto got = dOut.download();
        std::vector<float> ref(static_cast<size_t>(n_elems)), ho(static_cast<size_t>(n_elems));
        for (int64_t i = 0; i < n_elems; ++i) {
            ref[i] = static_cast<float>(hQs[i]) * aclFloat16ToFloat(hSc[i / 32]);
            ho[i]  = aclFloat16ToFloat(got[i]);
        }
        asckit::test::expect_allclose(ref.data(), ho.data(), static_cast<size_t>(n_elems), 1e-2, 2e-3, "dequant_q8_f16");
    }
}

TEST_F(AsckitFixture, PackF16NzLayout) {
    constexpr int64_t R = 19, C = 35;
    auto hnd = asckit::test::gen_uniform_f16(R * C, -5.0f, 5.0f, 401);
    const size_t nz_bytes = asckit_core_f16_nz_bytes(R, C);
    ASSERT_EQ(nz_bytes, 3u * 2u * 256u * 2u);
    std::vector<aclFloat16> hnz(nz_bytes / 2);
    ASSERT_EQ(asckit_core_pack_f16_nz(R, C, hnd.data(), hnz.data()), ASCKIT_OK);

    const uint16_t* s = reinterpret_cast<const uint16_t*>(hnd.data());
    const uint16_t* d = reinterpret_cast<const uint16_t*>(hnz.data());
    const size_t m1 = (R + 15) / 16;
    for (size_t r = 0; r < R; ++r) {
        for (size_t c = 0; c < C; ++c) {
            const size_t idx = (((c / 16) * m1 + (r / 16)) * 16 + (r % 16)) * 16 + (c % 16);
            ASSERT_EQ(d[idx], s[r * C + c]);
        }
    }
}

TEST_F(AsckitFixture, F16Nz128Slab1024RoundtripGemvGemmGetRows) {
    for (const auto& tc : { GemmCase{1, 128, 1024, false, true, 1.0f, 0.0f, "nz128_1x128x1024"},
                            GemmCase{1, 128, 2048, false, true, 1.0f, 0.0f, "nz128_1x128x2048"},
                            GemmCase{128, 256, 1024, false, true, 1.0f, 0.0f, "nz128_128x256x1024"},
                            GemmCase{128, 128, 3072, false, true, 1.0f, 0.0f, "nz128_128x128x3072"} }) {
        const size_t sA = static_cast<size_t>(tc.M * tc.K);
        const size_t sB = static_cast<size_t>(tc.N * tc.K);
        const size_t sC = static_cast<size_t>(tc.M * tc.N);

        auto hB_nd = asckit::test::gen_uniform_f16(sB, -1.0f, 1.0f, 601);
        std::vector<aclFloat16> hB_nz(sB), hB_back(sB);
        ASSERT_EQ(asckit_core_pack_f16_nz128(tc.N, tc.K, hB_nd.data(), hB_nz.data()), ASCKIT_OK);
        ASSERT_EQ(asckit_core_unpack_f16_nz128(tc.N, tc.K, hB_nz.data(), hB_back.data()), ASCKIT_OK);
        ASSERT_EQ(hB_back, hB_nd);

        std::vector<float> hB(sB);
        for (size_t i = 0; i < sB; ++i) hB[i] = aclFloat16ToFloat(hB_nd[i]);

        asckit::test::GuardedBuffer<aclFloat16> dB(sB);
        dB.upload(hB_nz);

        if (tc.M <= 16) {
            auto hA = asckit::test::gen_uniform_f32(sA, -1.0f, 1.0f, 611);
            auto ref = asckit::test::ref_gemm(hA, hB, {}, tc.M, tc.N, tc.K, false, true);
            asckit::test::GuardedBuffer<float> dA(sA), dC(sC);
            dA.upload(hA);
            ASSERT_EQ(asckit_core_gemv_f16_nz128(ctx(), tc.M, tc.N, tc.K, dA.data(), dB.data(), dC.data()), ASCKIT_OK);
            sync();
            dC.check_guards();
            asckit::test::expect_allclose(ref.data(), dC.download().data(), sC, 2e-2, 1e-2, tc.name);
        } else {
            auto hA_h = asckit::test::gen_uniform_f16(sA, -1.0f, 1.0f, 621);
            std::vector<float> hA(sA);
            for (size_t i = 0; i < sA; ++i) hA[i] = aclFloat16ToFloat(hA_h[i]);
            auto ref = asckit::test::ref_gemm(hA, hB, {}, tc.M, tc.N, tc.K, false, true);
            asckit::test::GuardedBuffer<aclFloat16> dA(sA);
            asckit::test::GuardedBuffer<float> dC(sC);
            dA.upload(hA_h);
            ASSERT_EQ(asckit_core_gemm_f16_nz128(ctx(), tc.M, tc.N, tc.K, dA.data(), dB.data(), dC.data()), ASCKIT_OK);
            sync();
            dC.check_guards();
            asckit::test::expect_allclose(ref.data(), dC.download().data(), sC, 2e-2, 1e-2, tc.name);
        }

        if (tc.M == 1) {
            const std::vector<int32_t> idx = { 127, 0, 63 };
            asckit::test::GuardedBuffer<int32_t> dIdx(idx.size());
            asckit::test::GuardedBuffer<float> dOut(idx.size() * tc.K);
            dIdx.upload(idx);
            ASSERT_EQ(asckit_core_get_rows_f16_nz128(ctx(), dB.data(), tc.N, tc.K,
                                                dIdx.data(), ACL_INT32, idx.size(), dOut.data()), ASCKIT_OK);
            sync();
            dOut.check_guards();
            auto got = dOut.download();
            for (size_t i = 0; i < idx.size(); ++i) {
                for (int64_t c = 0; c < tc.K; ++c) {
                    ASSERT_EQ(got[i * tc.K + c], hB[idx[i] * tc.K + c]);
                }
            }
        }
    }
}

TEST_F(AsckitFixture, GemvF16BheadGqa) {
    struct BCase { int64_t nh, nkv, N, K; const char* name; };
    for (const auto& tc : { BCase{16, 8, 512, 128, "gqa_kq_128"},
                            BCase{16, 8, 128, 512, "gqa_pv_512"},
                            BCase{16, 8, 17,  256, "gqa_odd_N_256"} }) {
        const size_t sA = static_cast<size_t>(tc.nh * tc.K);
        const size_t sB = static_cast<size_t>(tc.nkv * tc.N * tc.K);
        const size_t sC = static_cast<size_t>(tc.nh * tc.N);
        auto hA   = asckit::test::gen_uniform_f32(sA, -1.0f, 1.0f, 801);
        auto hB_h = asckit::test::gen_uniform_f16(sB, -1.0f, 1.0f, 811);
        std::vector<float> hB(sB);
        for (size_t i = 0; i < sB; ++i) hB[i] = aclFloat16ToFloat(hB_h[i]);

        std::vector<float> ref(sC);
        const int64_t r2 = tc.nh / tc.nkv;
        for (int64_t h = 0; h < tc.nh; ++h) {
            const int64_t kv = h / r2;
            for (int64_t n = 0; n < tc.N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < tc.K; ++k) {
                    acc += double(hA[h * tc.K + k]) * double(hB[(kv * tc.N + n) * tc.K + k]);
                }
                ref[h * tc.N + n] = static_cast<float>(acc);
            }
        }

        asckit::test::GuardedBuffer<float> dA(sA), dC(sC);
        asckit::test::GuardedBuffer<aclFloat16> dB(sB);
        dA.upload(hA); dB.upload(hB_h);
        ASSERT_EQ(asckit_llm_gemv_gqa_f16(ctx(), tc.nh, tc.nkv, tc.N, tc.K,
                                            dA.data(), tc.K,
                                            dB.data(), tc.N * tc.K,
                                            dC.data(), tc.N), ASCKIT_OK);
        sync();
        dC.check_guards();
        asckit::test::expect_allclose(ref.data(), dC.download().data(), sC, 2e-3, 1e-3, tc.name);
    }
}

#ifdef ASCKIT_WITH_GGML_ADAPTER
TEST_F(AsckitFixture, Q8I8NzSlab1024RoundtripGemv) {
    struct QCase { int64_t M, N, K; const char* name; };
    for (const auto& tc : { QCase{1, 1024, 1024, "q8_i8nz_1x1024x1024"},
                            QCase{4, 3072, 1024, "q8_i8nz_4x3072x1024"},
                            QCase{1, 1024, 3072, "q8_i8nz_1x1024x3072"} }) {
        const size_t sA = static_cast<size_t>(tc.M * tc.K);
        const size_t sB = static_cast<size_t>(tc.N * tc.K);
        const size_t sS = sB / 32;
        const size_t sC = static_cast<size_t>(tc.M * tc.N);
        const size_t n_blocks_k = static_cast<size_t>(tc.K / 32);

        auto hA   = asckit::test::gen_uniform_f32(sA, -1.0f, 1.0f, 901);
        auto hQs  = asckit::test::gen_uniform_i8(sB, -100, 100, 911);
        auto hScH = asckit::test::gen_uniform_f16(sS, 0.002f, 0.02f, 921);

        std::vector<uint8_t> aos(sS * 34);
        for (int64_t n = 0; n < tc.N; ++n) {
            for (size_t b = 0; b < n_blocks_k; ++b) {
                uint8_t* blk = aos.data() + (static_cast<size_t>(n) * n_blocks_k + b) * 34;
                std::memcpy(blk, &hScH[static_cast<size_t>(n) * n_blocks_k + b], 2);
                std::memcpy(blk + 2, hQs.data() + static_cast<size_t>(n * tc.K) + b * 32, 32);
            }
        }

        std::vector<int8_t>     qs_nz(sB);
        std::vector<aclFloat16> sc_nz(sS);
        ASSERT_EQ(asckit_ggml_pack_q8_i8nz(tc.N, tc.K, aos.data(), qs_nz.data(), sc_nz.data()), ASCKIT_OK);
        std::vector<uint8_t> aos_back(sS * 34);
        ASSERT_EQ(asckit_ggml_unpack_q8_i8nz(tc.N, tc.K, qs_nz.data(), sc_nz.data(), aos_back.data()), ASCKIT_OK);
        ASSERT_EQ(aos_back, aos);

        std::vector<float> hB_deq(sB);
        for (int64_t n = 0; n < tc.N; ++n) {
            for (size_t b = 0; b < n_blocks_k; ++b) {
                const float s = aclFloat16ToFloat(hScH[static_cast<size_t>(n) * n_blocks_k + b]);
                for (int i = 0; i < 32; ++i) {
                    const size_t idx = static_cast<size_t>(n * tc.K) + b * 32 + i;
                    hB_deq[idx] = static_cast<float>(hQs[idx]) * s;
                }
            }
        }
        auto ref = asckit::test::ref_gemm(hA, hB_deq, {}, tc.M, tc.N, tc.K, false, true);

        asckit::test::GuardedBuffer<float>      dA(sA), dC(sC);
        asckit::test::GuardedBuffer<int8_t>     dQs(sB);
        asckit::test::GuardedBuffer<aclFloat16> dSc(sS);
        dA.upload(hA); dQs.upload(qs_nz); dSc.upload(sc_nz);

        ASSERT_EQ(asckit_quant_gemv_q8_i8nz(ctx(), tc.M, tc.N, tc.K, dA.data(), dQs.data(), dSc.data(), dC.data()), ASCKIT_OK);
        sync();
        dC.check_guards();
        // Activation is quantized to Q8_0 (int8 block-32) so tolerate ~1% relative error.
        auto got = dC.download();
        double dot = 0.0, nref = 0.0, ngot = 0.0;
        for (size_t i = 0; i < sC; ++i) {
            dot  += double(ref[i]) * double(got[i]);
            nref += double(ref[i]) * double(ref[i]);
            ngot += double(got[i]) * double(got[i]);
        }
        const double cos = dot / (std::sqrt(nref) * std::sqrt(ngot) + 1e-12);
        EXPECT_GT(cos, 0.9999) << tc.name << " cosine=" << cos;
        asckit::test::expect_allclose(ref.data(), got.data(), sC, 0.25, 2e-2, tc.name);

        // Cross-check dequant_q8_0_i8nz_to_f16 -> gemv_f16_f32_nz128.
        asckit::test::GuardedBuffer<aclFloat16> dF16Nz(sB);
        ASSERT_EQ(asckit_quant_dequant_q8_i8nz(ctx(), static_cast<int64_t>(sB), dQs.data(), dSc.data(), dF16Nz.data()), ASCKIT_OK);
        ASSERT_EQ(asckit_core_gemv_f16_nz128(ctx(), tc.M, tc.N, tc.K, dA.data(), dF16Nz.data(), dC.data()), ASCKIT_OK);
        sync();
        dF16Nz.check_guards();
        asckit::test::expect_allclose(ref.data(), dC.download().data(), sC, 8e-2, 1e-2, "q8_i8nz_deq_f16nz");
    }
}

TEST_F(AsckitFixture, Q4I4NzSlab1024RoundtripGemv) {
    struct QCase { int64_t N, K; const char* name; };
    for (const auto& tc : { QCase{1024, 1024, "q4_i4nz_1x1024x1024"},
                            QCase{3072, 1024, "q4_i4nz_1x3072x1024"},
                            QCase{1024, 3072, "q4_i4nz_1x1024x3072"},
                            QCase{2048, 6144, "q4_i4nz_1x2048x6144"} }) {
        const size_t sA = static_cast<size_t>(tc.K);
        const size_t sB = static_cast<size_t>(tc.N * tc.K);
        const size_t sS = sB / 32;
        const size_t sC = static_cast<size_t>(tc.N);
        const size_t n_blocks_k = static_cast<size_t>(tc.K / 32);

        auto hA   = asckit::test::gen_uniform_f32(sA, -1.0f, 1.0f, 701);
        auto hQ4  = asckit::test::gen_uniform_i8(sB, 0, 15, 711);  // unsigned nibble 0..15, w = q - 8
        auto hScH = asckit::test::gen_uniform_f16(sS, 0.01f, 0.08f, 721);

        std::vector<uint8_t> aos(sS * 18);
        for (int64_t n = 0; n < tc.N; ++n) {
            for (size_t b = 0; b < n_blocks_k; ++b) {
                uint8_t* blk = aos.data() + (static_cast<size_t>(n) * n_blocks_k + b) * 18;
                std::memcpy(blk, &hScH[static_cast<size_t>(n) * n_blocks_k + b], 2);
                const size_t base = static_cast<size_t>(n * tc.K) + b * 32;
                for (size_t j = 0; j < 16; ++j) {
                    const uint8_t lo = static_cast<uint8_t>(hQ4[base + j] & 0x0F);
                    const uint8_t hi = static_cast<uint8_t>(hQ4[base + j + 16] & 0x0F);
                    blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }

        std::vector<uint8_t>    qs_nz(sB / 2);
        std::vector<aclFloat16> sc_nz(sS);
        ASSERT_EQ(asckit_ggml_pack_q4_i4nz(tc.N, tc.K, aos.data(), qs_nz.data(), sc_nz.data()), ASCKIT_OK);
        std::vector<uint8_t> aos_back(sS * 18);
        ASSERT_EQ(asckit_ggml_unpack_q4_i4nz(tc.N, tc.K, qs_nz.data(), sc_nz.data(), aos_back.data()), ASCKIT_OK);
        ASSERT_EQ(aos_back, aos);

        std::vector<float> hB_deq(sB);
        for (int64_t n = 0; n < tc.N; ++n) {
            for (size_t b = 0; b < n_blocks_k; ++b) {
                const float s = aclFloat16ToFloat(hScH[static_cast<size_t>(n) * n_blocks_k + b]);
                for (int i = 0; i < 32; ++i) {
                    const size_t idx = static_cast<size_t>(n * tc.K) + b * 32 + i;
                    hB_deq[idx] = static_cast<float>(static_cast<int>(hQ4[idx]) - 8) * s;
                }
            }
        }
        auto ref = asckit::test::ref_gemm(hA, hB_deq, {}, 1, tc.N, tc.K, false, true);

        asckit::test::GuardedBuffer<float>      dA(sA), dC(sC);
        asckit::test::GuardedBuffer<uint8_t>    dQs(sB / 2);
        asckit::test::GuardedBuffer<aclFloat16> dSc(sS);
        dA.upload(hA); dQs.upload(qs_nz); dSc.upload(sc_nz);

        ASSERT_EQ(asckit_quant_gemv_q4_i4nz(ctx(), 1, tc.N, tc.K, dA.data(), dQs.data(), dSc.data(), dC.data()), ASCKIT_OK);
        sync();
        dC.check_guards();
        auto got = dC.download();
        double dot = 0.0, nref = 0.0, ngot = 0.0;
        for (size_t i = 0; i < sC; ++i) {
            dot  += double(ref[i]) * double(got[i]);
            nref += double(ref[i]) * double(ref[i]);
            ngot += double(got[i]) * double(got[i]);
        }
        const double cos = dot / (std::sqrt(nref) * std::sqrt(ngot) + 1e-12);
        EXPECT_GT(cos, 0.9999) << tc.name << " cosine=" << cos;
        asckit::test::expect_allclose(ref.data(), got.data(), sC, 0.25, 2e-2, tc.name);

        // Cross-check dequant_q4_0_i4nz_to_f16 -> gemv_f16_f32_nz128.
        asckit::test::GuardedBuffer<aclFloat16> dF16Nz(sB);
        ASSERT_EQ(asckit_quant_dequant_q4_i4nz(ctx(), static_cast<int64_t>(sB), dQs.data(), dSc.data(), dF16Nz.data()), ASCKIT_OK);
        ASSERT_EQ(asckit_core_gemv_f16_nz128(ctx(), 1, tc.N, tc.K, dA.data(), dF16Nz.data(), dC.data()), ASCKIT_OK);
        sync();
        dF16Nz.check_guards();
        asckit::test::expect_allclose(ref.data(), dC.download().data(), sC, 8e-2, 1e-2, "q4_i4nz_deq_f16nz");
    }
}

TEST_F(AsckitFixture, FusedQ4AndQ8PrefillGemmAndMultiGemv) {
    // 1. Test fused Q4_0 i4nz -> FP16 Cube GEMM (single-slab and multi-slab atomicAdd M=256, K=2048).
    struct Shape { int64_t M, N, K; const char* name; };
    const Shape shapes[] = {
        { 128, 1024, 1024, "q4_f16_128x1024x1024" },
        { 256, 1024, 2048, "q4_f16_256x1024x2048" },
        { 256,  512, 1024, "q4_f16_256x512x1024"  },
    };
    for (const auto& tc : shapes) {
        const size_t sA = static_cast<size_t>(tc.M * tc.K);
        const size_t sB = static_cast<size_t>(tc.N * tc.K);
        const size_t sS = sB / 32;
        const size_t sC = static_cast<size_t>(tc.M * tc.N);
        const size_t n_blocks_k = static_cast<size_t>(tc.K / 32);

        auto hAh  = asckit::test::gen_uniform_f16(sA, -0.5f, 0.5f, 801);
        auto hQ4  = asckit::test::gen_uniform_i8(sB, 0, 15, 811);
        auto hScH = asckit::test::gen_uniform_f16(sS, 0.01f, 0.05f, 821);

        std::vector<float> hA(sA), hB_deq(sB);
        for (size_t i = 0; i < sA; ++i) hA[i] = aclFloat16ToFloat(hAh[i]);
        std::vector<uint8_t> aos(sS * 18);
        for (int64_t n = 0; n < tc.N; ++n) {
            for (size_t b = 0; b < n_blocks_k; ++b) {
                uint8_t* blk = aos.data() + (static_cast<size_t>(n) * n_blocks_k + b) * 18;
                std::memcpy(blk, &hScH[static_cast<size_t>(n) * n_blocks_k + b], 2);
                const float s = aclFloat16ToFloat(hScH[static_cast<size_t>(n) * n_blocks_k + b]);
                const size_t base = static_cast<size_t>(n * tc.K) + b * 32;
                for (size_t j = 0; j < 16; ++j) {
                    const uint8_t lo = static_cast<uint8_t>(hQ4[base + j] & 0x0F);
                    const uint8_t hi = static_cast<uint8_t>(hQ4[base + j + 16] & 0x0F);
                    blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
                for (int i = 0; i < 32; ++i) {
                    hB_deq[base + i] = static_cast<float>(static_cast<int>(hQ4[base + i]) - 8) * s;
                }
            }
        }
        std::vector<uint8_t> qs_nz(sB / 2);
        std::vector<aclFloat16> sc_nz(sS);
        ASSERT_EQ(asckit_ggml_pack_q4_i4nz(tc.N, tc.K, aos.data(), qs_nz.data(), sc_nz.data()), ASCKIT_OK);

        auto ref = asckit::test::ref_gemm(hA, hB_deq, {}, tc.M, tc.N, tc.K, false, true);
        asckit::test::GuardedBuffer<aclFloat16> dA(sA), dSc(sS);
        asckit::test::GuardedBuffer<uint8_t> dQs(sB / 2);
        asckit::test::GuardedBuffer<float> dC(sC);
        dA.upload(hAh); dQs.upload(qs_nz); dSc.upload(sc_nz);
        ASSERT_EQ(asckit_quant_gemm_q4_i4nz_f16(ctx(), tc.M, tc.N, tc.K, dA.data(), dQs.data(), dSc.data(), dC.data()), ASCKIT_OK);
        sync();
        dC.check_guards();
        asckit::test::expect_allclose(ref.data(), dC.download().data(), sC, 8e-2, 1e-2, tc.name);
    }

    // 2. Test fused Q8_0 i8nz -> FP16 Cube GEMM (single-slab and multi-slab atomicAdd M=256, K=2048).
    {
        const int64_t M = 256, N = 512, K = 2048;
        const size_t sA = static_cast<size_t>(M * K), sB = static_cast<size_t>(N * K), sS = sB / 32, sC = static_cast<size_t>(M * N);
        const size_t n_blocks_k = static_cast<size_t>(K / 32);
        auto hAh  = asckit::test::gen_uniform_f16(sA, -0.5f, 0.5f, 831);
        auto hQ8  = asckit::test::gen_uniform_i8(sB, -100, 100, 841);
        auto hScH = asckit::test::gen_uniform_f16(sS, 0.002f, 0.01f, 851);
        std::vector<float> hA(sA), hB_deq(sB);
        for (size_t i = 0; i < sA; ++i) hA[i] = aclFloat16ToFloat(hAh[i]);
        std::vector<uint8_t> aos(sS * 34);
        for (int64_t n = 0; n < N; ++n) {
            for (size_t b = 0; b < n_blocks_k; ++b) {
                uint8_t* blk = aos.data() + (static_cast<size_t>(n) * n_blocks_k + b) * 34;
                std::memcpy(blk, &hScH[static_cast<size_t>(n) * n_blocks_k + b], 2);
                const float s = aclFloat16ToFloat(hScH[static_cast<size_t>(n) * n_blocks_k + b]);
                const size_t base = static_cast<size_t>(n * K) + b * 32;
                std::memcpy(blk + 2, &hQ8[base], 32);
                for (int i = 0; i < 32; ++i) hB_deq[base + i] = static_cast<float>(hQ8[base + i]) * s;
            }
        }
        std::vector<int8_t> qs_nz(sB);
        std::vector<aclFloat16> sc_nz(sS);
        ASSERT_EQ(asckit_ggml_pack_q8_i8nz(N, K, aos.data(), qs_nz.data(), sc_nz.data()), ASCKIT_OK);
        auto ref = asckit::test::ref_gemm(hA, hB_deq, {}, M, N, K, false, true);
        asckit::test::GuardedBuffer<aclFloat16> dA(sA), dSc(sS);
        asckit::test::GuardedBuffer<int8_t> dQs(sB);
        asckit::test::GuardedBuffer<float> dC(sC);
        dA.upload(hAh); dQs.upload(qs_nz); dSc.upload(sc_nz);
        ASSERT_EQ(asckit_quant_gemm_q8_i8nz_f16(ctx(), M, N, K, dA.data(), dQs.data(), dSc.data(), dC.data()), ASCKIT_OK);
        sync();
        dC.check_guards();
        asckit::test::expect_allclose(ref.data(), dC.download().data(), sC, 8e-2, 1e-2, "q8_f16_256x512x2048");
    }

    // 3. Test multi-output Q4_0 GEMV (QKV n=3 sharing A[0..1023]).
    {
        const int64_t K = 1024;
        const int64_t Ns[3] = { 2048, 1024, 1024 };
        const size_t n_blocks_k = static_cast<size_t>(K / 32);
        auto hA = asckit::test::gen_uniform_f32(static_cast<size_t>(K), -1.0f, 1.0f, 861);
        asckit::test::GuardedBuffer<float> dA(static_cast<size_t>(K));
        dA.upload(hA);

        asckit::test::GuardedBuffer<uint8_t> dQs0(Ns[0] * K / 2), dQs1(Ns[1] * K / 2), dQs2(Ns[2] * K / 2);
        asckit::test::GuardedBuffer<aclFloat16> dSc0(Ns[0] * K / 32), dSc1(Ns[1] * K / 32), dSc2(Ns[2] * K / 32);
        asckit::test::GuardedBuffer<float> dCs0(Ns[0]), dCs1(Ns[1]), dCs2(Ns[2]);
        asckit::test::GuardedBuffer<float> dCr0(Ns[0]), dCr1(Ns[1]), dCr2(Ns[2]);
        asckit::test::GuardedBuffer<uint8_t>*    dQs[3]  = { &dQs0, &dQs1, &dQs2 };
        asckit::test::GuardedBuffer<aclFloat16>* dSc[3]  = { &dSc0, &dSc1, &dSc2 };
        asckit::test::GuardedBuffer<float>*      dCs[3]  = { &dCs0, &dCs1, &dCs2 };
        asckit::test::GuardedBuffer<float>*      dCref[3]= { &dCr0, &dCr1, &dCr2 };
        const uint8_t* qs_p[3];
        const aclFloat16* sc_p[3];
        float* c_p[3];
        for (int m = 0; m < 3; ++m) {
            const size_t sB = static_cast<size_t>(Ns[m] * K), sS = sB / 32;
            auto hQ4  = asckit::test::gen_uniform_i8(sB, 0, 15, 870 + m);
            auto hScH = asckit::test::gen_uniform_f16(sS, 0.01f, 0.08f, 880 + m);
            std::vector<uint8_t> aos(sS * 18);
            for (int64_t n = 0; n < Ns[m]; ++n) {
                for (size_t b = 0; b < n_blocks_k; ++b) {
                    uint8_t* blk = aos.data() + (static_cast<size_t>(n) * n_blocks_k + b) * 18;
                    std::memcpy(blk, &hScH[static_cast<size_t>(n) * n_blocks_k + b], 2);
                    const size_t base = static_cast<size_t>(n * K) + b * 32;
                    for (size_t j = 0; j < 16; ++j) {
                        blk[2 + j] = static_cast<uint8_t>((hQ4[base + j] & 0x0F) | ((hQ4[base + j + 16] & 0x0F) << 4));
                    }
                }
            }
            std::vector<uint8_t> qs_nz(sB / 2);
            std::vector<aclFloat16> sc_nz(sS);
            ASSERT_EQ(asckit_ggml_pack_q4_i4nz(Ns[m], K, aos.data(), qs_nz.data(), sc_nz.data()), ASCKIT_OK);
            dQs[m]->upload(qs_nz);
            dSc[m]->upload(sc_nz);
            qs_p[m] = dQs[m]->data();
            sc_p[m] = dSc[m]->data();
            c_p[m]  = dCs[m]->data();
            ASSERT_EQ(asckit_quant_gemv_q4_i4nz(ctx(), 1, Ns[m], K, dA.data(), qs_p[m], sc_p[m], dCref[m]->data()), ASCKIT_OK);
        }
        ASSERT_EQ(asckit_quant_gemv_q4_i4nz_multi(ctx(), K, dA.data(), 3, Ns, qs_p, sc_p, c_p), ASCKIT_OK);
        sync();
        for (int m = 0; m < 3; ++m) {
            dCs[m]->check_guards();
            asckit::test::expect_allclose(dCref[m]->download().data(), dCs[m]->download().data(),
                                          static_cast<size_t>(Ns[m]), 1e-5, 1e-5, "q4_multi_qkv");
        }
    }
}

TEST_F(AsckitFixture, Q4I4NzMulMatIdSharedDownAndSkip) {
    constexpr int64_t N = 256, K = 1024, n_expert = 6, n_used = 4, n_tokens = 2;
    const size_t qs_per_exp = static_cast<size_t>(N * K / 2);
    const size_t sc_per_exp = static_cast<size_t>(N * K / 32);
    const size_t n_blocks_k = static_cast<size_t>(K / 32);

    std::vector<uint8_t>    hQs(n_expert * qs_per_exp);
    std::vector<aclFloat16> hSc(n_expert * sc_per_exp);
    std::vector<std::vector<float>> hB_deq(n_expert, std::vector<float>(static_cast<size_t>(N * K)));

    for (int64_t e = 0; e < n_expert; ++e) {
        auto hQ4  = asckit::test::gen_uniform_i8(static_cast<size_t>(N * K), 0, 15, 920 + static_cast<int>(e));
        auto hScH = asckit::test::gen_uniform_f16(sc_per_exp, 0.01f, 0.06f, 940 + static_cast<int>(e));
        std::vector<uint8_t> aos(sc_per_exp * 18);
        for (int64_t n = 0; n < N; ++n) {
            for (size_t b = 0; b < n_blocks_k; ++b) {
                uint8_t* blk = aos.data() + (static_cast<size_t>(n) * n_blocks_k + b) * 18;
                const aclFloat16 d = hScH[static_cast<size_t>(n) * n_blocks_k + b];
                std::memcpy(blk, &d, 2);
                const float sf = aclFloat16ToFloat(d);
                const size_t base = static_cast<size_t>(n * K) + b * 32;
                for (size_t j = 0; j < 16; ++j) {
                    blk[2 + j] = static_cast<uint8_t>((hQ4[base + j] & 0x0F) | ((hQ4[base + j + 16] & 0x0F) << 4));
                }
                for (int i = 0; i < 32; ++i) {
                    hB_deq[e][base + i] = static_cast<float>(static_cast<int>(hQ4[base + i]) - 8) * sf;
                }
            }
        }
        ASSERT_EQ(asckit_ggml_pack_q4_i4nz(N, K, aos.data(),
                                           hQs.data() + static_cast<size_t>(e) * qs_per_exp,
                                           hSc.data() + static_cast<size_t>(e) * sc_per_exp),
                  ASCKIT_OK);
    }

    asckit::test::GuardedBuffer<uint8_t>    dQs(hQs.size());
    asckit::test::GuardedBuffer<aclFloat16> dSc(hSc.size());
    dQs.upload(hQs);
    dSc.upload(hSc);

    // Includes repeated expert id (2, 2) and -1 skip sentinel.
    const std::vector<int32_t> hIds = { 3, -1, 2, 2,  0, 5, -1, 1 };
    asckit::test::GuardedBuffer<int32_t> dIds(hIds.size());
    dIds.upload(hIds);

    for (int64_t n_b : { int64_t{1}, n_used }) {
        const size_t sA = static_cast<size_t>(n_tokens * n_b * K);
        const size_t sC = static_cast<size_t>(n_tokens * n_used * N);
        auto hA = asckit::test::gen_uniform_f32(sA, -1.0f, 1.0f, 960 + static_cast<int>(n_b));
        asckit::test::GuardedBuffer<float> dA(sA), dC(sC);
        dA.upload(hA);

        ASSERT_EQ(asckit_quant_gemv_q4_i4nz_id(
                      ctx(), N, K, n_expert, n_used, n_b, n_tokens,
                      dA.data(), dQs.data(), qs_per_exp, dSc.data(), sc_per_exp,
                      dIds.data(), dC.data()),
                  ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
        sync();
        dC.check_guards();

        auto got = dC.download();
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t slot = 0; slot < n_used; ++slot) {
                const int64_t job = t * n_used + slot;
                const int32_t eid = hIds[static_cast<size_t>(job)];
                const float* got_row = got.data() + static_cast<size_t>(job * N);
                if (eid < 0) {
                    for (int64_t n = 0; n < N; ++n) {
                        ASSERT_EQ(got_row[n], 0.0f) << "skip slot not zero at job=" << job << " n=" << n;
                    }
                } else {
                    const int64_t a_row = t * n_b + (n_b == 1 ? 0 : slot);
                    std::vector<float> a_vec(hA.begin() + a_row * K, hA.begin() + (a_row + 1) * K);
                    auto ref = asckit::test::ref_gemm(a_vec, hB_deq[eid], {}, 1, N, K, false, true);
                    double dot = 0.0, nr = 0.0, ng = 0.0;
                    for (int64_t n = 0; n < N; ++n) {
                        dot += double(ref[n]) * double(got_row[n]);
                        nr  += double(ref[n]) * double(ref[n]);
                        ng  += double(got_row[n]) * double(got_row[n]);
                    }
                    const double cos = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
                    EXPECT_GT(cos, 0.9999) << "n_b=" << n_b << " job=" << job << " eid=" << eid;
                }
            }
        }
    }
}

namespace {

static void ref_get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]      >> 6) << 4);
    }
}

static size_t ref_kquant_blk_bytes(asckit_kquant_kind_t kind) {
    switch (kind) {
        case ASCKIT_KQUANT_Q4_K: return 144;
        case ASCKIT_KQUANT_Q5_K: return 176;
        case ASCKIT_KQUANT_Q6_K: return 210;
    }
    return 0;
}

static void ref_dequant_kquant(asckit_kquant_kind_t kind,
                               int64_t N,
                               int64_t K,
                               const uint8_t* raw,
                               float* out) {
    const int64_t nb = (N * K) / 256;
    const size_t bsz = ref_kquant_blk_bytes(kind);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* blk = raw + static_cast<size_t>(i) * bsz;
        float* y = out + static_cast<size_t>(i) * 256;
        if (kind == ASCKIT_KQUANT_Q4_K) {
            aclFloat16 dh, mh;
            std::memcpy(&dh, blk + 0, 2);
            std::memcpy(&mh, blk + 2, 2);
            const float d   = aclFloat16ToFloat(dh);
            const float min = aclFloat16ToFloat(mh);
            const uint8_t* scales = blk + 4;
            const uint8_t* q = blk + 16;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                ref_get_scale_min_k4(is + 0, scales, &sc, &m);
                const float d1 = d * sc, m1 = min * m;
                ref_get_scale_min_k4(is + 1, scales, &sc, &m);
                const float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - m2;
                q += 32;
                is += 2;
            }
        } else if (kind == ASCKIT_KQUANT_Q5_K) {
            aclFloat16 dh, mh;
            std::memcpy(&dh, blk + 0, 2);
            std::memcpy(&mh, blk + 2, 2);
            const float d   = aclFloat16ToFloat(dh);
            const float min = aclFloat16ToFloat(mh);
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                ref_get_scale_min_k4(is + 0, scales, &sc, &m);
                const float d1 = d * sc, m1 = min * m;
                ref_get_scale_min_k4(is + 1, scales, &sc, &m);
                const float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4)  + (qh[l] & u2 ? 16 : 0)) - m2;
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        } else {
            const uint8_t* ql = blk + 0;
            const uint8_t* qh = blk + 128;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
            aclFloat16 dh;
            std::memcpy(&dh, blk + 208, 2);
            const float d = aclFloat16ToFloat(dh);
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y  += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
    }
}

static std::vector<uint8_t> gen_kquant_raw(asckit_kquant_kind_t kind, int64_t N, int64_t K, int seed) {
    const int64_t nb = (N * K) / 256;
    const size_t bsz = ref_kquant_blk_bytes(kind);
    std::vector<uint8_t> raw(static_cast<size_t>(nb) * bsz);
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(-12, 12);
    std::uniform_real_distribution<float> f_dist(0.002f, 0.02f);
    for (int64_t i = 0; i < nb; ++i) {
        uint8_t* blk = raw.data() + static_cast<size_t>(i) * bsz;
        for (size_t j = 0; j < bsz; ++j) blk[j] = static_cast<uint8_t>(byte_dist(rng));
        if (kind == ASCKIT_KQUANT_Q4_K || kind == ASCKIT_KQUANT_Q5_K) {
            const aclFloat16 d    = aclFloatToFloat16(f_dist(rng));
            const aclFloat16 dmin = aclFloatToFloat16(f_dist(rng) * 0.5f);
            std::memcpy(blk + 0, &d, 2);
            std::memcpy(blk + 2, &dmin, 2);
        } else {
            const aclFloat16 d = aclFloatToFloat16(f_dist(rng));
            std::memcpy(blk + 208, &d, 2);
            int8_t* sc = reinterpret_cast<int8_t*>(blk + 192);
            for (int j = 0; j < 16; ++j) sc[j] = static_cast<int8_t>(sc_dist(rng));
        }
    }
    return raw;
}

}  // namespace

TEST_F(AsckitFixture, KQuantDequantGemvAndGetRows) {
    const asckit_kquant_kind_t kinds[] = { ASCKIT_KQUANT_Q4_K, ASCKIT_KQUANT_Q5_K, ASCKIT_KQUANT_Q6_K };
    const char* names[] = { "Q4_K", "Q5_K", "Q6_K" };
    const std::pair<int64_t, int64_t> shapes[] = { {16, 256}, {17, 1024}, {32, 3584} };

    for (int ki = 0; ki < 3; ++ki) {
        const auto kind = kinds[ki];
        for (const auto& [N, K] : shapes) {
            auto raw = gen_kquant_raw(kind, N, K, 1100 + ki * 100 + static_cast<int>(N));
            std::vector<float> ref_w(static_cast<size_t>(N * K));
            ref_dequant_kquant(kind, N, K, raw.data(), ref_w.data());

            asckit::test::GuardedBuffer<uint8_t> dB(raw.size());
            asckit::test::GuardedBuffer<aclFloat16> dW16(static_cast<size_t>(N * K));
            dB.upload(raw);

            // 1. Dequant -> F16
            ASSERT_EQ(asckit_ggml_dequant_kquant_f16(ctx(), kind, N, K, dB.data(), dW16.data()), ASCKIT_OK)
                << names[ki] << " " << asckit_ctx_get_last_error(ctx());
            sync();
            dW16.check_guards();
            auto got_w16 = dW16.download();
            std::vector<float> got_w(got_w16.size());
            for (size_t i = 0; i < got_w.size(); ++i) got_w[i] = aclFloat16ToFloat(got_w16[i]);
            asckit::test::expect_allclose(ref_w.data(), got_w.data(), got_w.size(), 5e-3, 3e-3, names[ki]);

            // 2. GEMV -> F32 (M=1 and M=3)
            for (int64_t M : { int64_t{1}, int64_t{3} }) {
                auto hA = asckit::test::gen_uniform_f32(static_cast<size_t>(M * K), -1.0f, 1.0f,
                                                        1300 + ki * 10 + static_cast<int>(M));
                auto ref_c = asckit::test::ref_gemm(hA, ref_w, {}, M, N, K, false, true);
                asckit::test::GuardedBuffer<float> dA(hA.size()), dC(ref_c.size());
                dA.upload(hA);
                ASSERT_EQ(asckit_ggml_gemv_kquant_f32(ctx(), kind, M, N, K, dA.data(), dB.data(), dC.data()), ASCKIT_OK)
                    << names[ki] << " " << asckit_ctx_get_last_error(ctx());
                sync();
                dC.check_guards();
                auto got_c = dC.download();
                auto stats = asckit::test::compare_arrays(ref_c.data(), got_c.data(), got_c.size(), 1.0, 0.2);
                EXPECT_GT(stats.cosine, 0.99999) << names[ki] << " M=" << M << " N=" << N << " K=" << K;
                EXPECT_EQ(stats.errors, 0u) << names[ki] << " max_abs=" << stats.max_abs;
            }

            // 3. GET_ROWS -> F32 (INT32 & INT64, with out-of-bounds sentinel)
            if (N >= 16) {
                const std::vector<int32_t> hIdx32 = { 0, static_cast<int32_t>(N - 1), -1, 5, 1 };
                std::vector<int64_t> hIdx64(hIdx32.begin(), hIdx32.end());
                asckit::test::GuardedBuffer<int32_t> dI32(hIdx32.size());
                asckit::test::GuardedBuffer<int64_t> dI64(hIdx64.size());
                asckit::test::GuardedBuffer<float> dRows(hIdx32.size() * static_cast<size_t>(K));
                dI32.upload(hIdx32);
                dI64.upload(hIdx64);

                std::vector<float> ref_rows(hIdx32.size() * static_cast<size_t>(K), 0.0f);
                for (size_t r = 0; r < hIdx32.size(); ++r) {
                    if (hIdx32[r] >= 0 && hIdx32[r] < N) {
                        std::memcpy(ref_rows.data() + r * static_cast<size_t>(K),
                                    ref_w.data() + static_cast<size_t>(hIdx32[r]) * static_cast<size_t>(K),
                                    static_cast<size_t>(K) * sizeof(float));
                    }
                }

                ASSERT_EQ(asckit_ggml_get_rows_kquant_f32(ctx(), kind, dB.data(), N, K,
                                                          dI32.data(), ACL_INT32, hIdx32.size(), dRows.data()),
                          ASCKIT_OK);
                sync();
                dRows.check_guards();
                asckit::test::expect_allclose(ref_rows.data(), dRows.download().data(), ref_rows.size(), 5e-3, 3e-3, names[ki]);

                ASSERT_EQ(asckit_ggml_get_rows_kquant_f32(ctx(), kind, dB.data(), N, K,
                                                          dI64.data(), ACL_INT64, hIdx64.size(), dRows.data()),
                          ASCKIT_OK);
                sync();
                dRows.check_guards();
                asckit::test::expect_allclose(ref_rows.data(), dRows.download().data(), ref_rows.size(), 5e-3, 3e-3, names[ki]);
            }
        }
    }
}

TEST_F(AsckitFixture, KQuantMulMatId) {
    constexpr int64_t N = 64, K = 512, n_expert = 4, n_used = 3, n_tokens = 2;
    const std::vector<int32_t> hIds = { 2, -1, 2,  0, 3, 1 };
    asckit::test::GuardedBuffer<int32_t> dIds(hIds.size());
    dIds.upload(hIds);

    for (auto kind : { ASCKIT_KQUANT_Q4_K, ASCKIT_KQUANT_Q5_K, ASCKIT_KQUANT_Q6_K }) {
        const size_t stride = static_cast<size_t>((N * K) / 256) * ref_kquant_blk_bytes(kind);
        std::vector<uint8_t> hB(n_expert * stride);
        std::vector<std::vector<float>> ref_w(n_expert, std::vector<float>(static_cast<size_t>(N * K)));
        for (int64_t e = 0; e < n_expert; ++e) {
            auto ex = gen_kquant_raw(kind, N, K, 1500 + static_cast<int>(kind) * 20 + static_cast<int>(e));
            std::memcpy(hB.data() + static_cast<size_t>(e) * stride, ex.data(), stride);
            ref_dequant_kquant(kind, N, K, ex.data(), ref_w[e].data());
        }
        asckit::test::GuardedBuffer<uint8_t> dB(hB.size());
        dB.upload(hB);

        for (int64_t n_b : { int64_t{1}, n_used }) {
            auto hA = asckit::test::gen_uniform_f32(static_cast<size_t>(n_tokens * n_b * K), -1.0f, 1.0f,
                                                    1600 + static_cast<int>(n_b));
            asckit::test::GuardedBuffer<float> dA(hA.size()), dC(static_cast<size_t>(n_tokens * n_used * N));
            dA.upload(hA);
            ASSERT_EQ(asckit_ggml_mul_mat_id_kquant_f32(ctx(), kind, N, K, n_expert, n_used, n_b, n_tokens,
                                                        dA.data(), dB.data(), stride, dIds.data(), dC.data()),
                      ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
            sync();
            dC.check_guards();
            auto got = dC.download();
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int64_t s = 0; s < n_used; ++s) {
                    const int64_t job = t * n_used + s;
                    const int32_t eid = hIds[static_cast<size_t>(job)];
                    const float* row = got.data() + static_cast<size_t>(job * N);
                    if (eid < 0) {
                        for (int64_t n = 0; n < N; ++n) ASSERT_EQ(row[n], 0.0f);
                    } else {
                        const int64_t a_row = t * n_b + (n_b == 1 ? 0 : s);
                        std::vector<float> a_vec(hA.begin() + a_row * K, hA.begin() + (a_row + 1) * K);
                        auto ref = asckit::test::ref_gemm(a_vec, ref_w[eid], {}, 1, N, K, false, true);
                        auto stats = asckit::test::compare_arrays(ref.data(), row, static_cast<size_t>(N), 1.0, 0.2);
                        EXPECT_GT(stats.cosine, 0.99999);
                        EXPECT_EQ(stats.errors, 0u) << "max_abs=" << stats.max_abs;
                    }
                }
            }
        }
    }
}

TEST_F(AsckitFixture, KQuantPlanarRoundTripDequantGemvGetRowsAndId) {
    const asckit_kquant_kind_t kinds[] = { ASCKIT_KQUANT_Q4_K, ASCKIT_KQUANT_Q5_K, ASCKIT_KQUANT_Q6_K };
    const char* names[] = { "Q4_K_planar", "Q5_K_planar", "Q6_K_planar" };
    const std::pair<int64_t, int64_t> shapes[] = { {16, 256}, {17, 1024}, {64, 3584}, {512, 1024} };

    for (int ki = 0; ki < 3; ++ki) {
        const auto kind = kinds[ki];
        for (const auto& [N, K] : shapes) {
            const size_t nb = static_cast<size_t>((N * K) / 256);
            auto raw = gen_kquant_raw(kind, N, K, 2100 + ki * 100 + static_cast<int>(N));
            std::vector<float> ref_w(static_cast<size_t>(N * K));
            ref_dequant_kquant(kind, N, K, raw.data(), ref_w.data());

            std::vector<uint8_t> hQs(nb * 128);
            std::vector<uint8_t> hQh(kind == ASCKIT_KQUANT_Q5_K ? nb * 32 : (kind == ASCKIT_KQUANT_Q6_K ? nb * 64 : 1));
            std::vector<int8_t>  hSc(kind == ASCKIT_KQUANT_Q6_K ? nb * 16 : nb * 8);
            std::vector<int8_t>  hMn(kind == ASCKIT_KQUANT_Q6_K ? 1 : nb * 8);
            std::vector<aclFloat16> hD(nb);
            std::vector<aclFloat16> hNdm(kind == ASCKIT_KQUANT_Q6_K ? 1 : nb);

            uint8_t* pQh = (kind == ASCKIT_KQUANT_Q4_K) ? nullptr : hQh.data();
            int8_t*  pMn = (kind == ASCKIT_KQUANT_Q6_K) ? nullptr : hMn.data();
            aclFloat16* pNdm = (kind == ASCKIT_KQUANT_Q6_K) ? nullptr : hNdm.data();

            ASSERT_EQ(asckit_ggml_pack_kquant_planar(kind, N, K, raw.data(),
                                                     hQs.data(), pQh, hSc.data(), pMn, hD.data(), pNdm), ASCKIT_OK);

            // Round-trip unpack check
            std::vector<uint8_t> rt(raw.size());
            ASSERT_EQ(asckit_ggml_unpack_kquant_planar(kind, N, K,
                                                       hQs.data(), pQh, hSc.data(), pMn, hD.data(), pNdm, rt.data()), ASCKIT_OK);
            std::vector<float> rt_w(ref_w.size());
            ref_dequant_kquant(kind, N, K, rt.data(), rt_w.data());
            asckit::test::expect_allclose(ref_w.data(), rt_w.data(), ref_w.size(), 1e-6, 1e-6, names[ki]);

            asckit::test::GuardedBuffer<uint8_t>    dQs(hQs.size()), dQh(hQh.size());
            asckit::test::GuardedBuffer<int8_t>     dSc(hSc.size()), dMn(hMn.size());
            asckit::test::GuardedBuffer<aclFloat16> dD(hD.size()), dNdm(hNdm.size());
            asckit::test::GuardedBuffer<aclFloat16> dW16(static_cast<size_t>(N * K));
            dQs.upload(hQs); dQh.upload(hQh); dSc.upload(hSc); dMn.upload(hMn); dD.upload(hD); dNdm.upload(hNdm);

            const uint8_t*    dpQh  = (kind == ASCKIT_KQUANT_Q4_K) ? nullptr : dQh.data();
            const int8_t*     dpMn  = (kind == ASCKIT_KQUANT_Q6_K) ? nullptr : dMn.data();
            const aclFloat16* dpNdm = (kind == ASCKIT_KQUANT_Q6_K) ? nullptr : dNdm.data();

            // 1. Dequant -> F16
            ASSERT_EQ(asckit_ggml_dequant_kquant_planar_f16(ctx(), kind, N, K,
                                                            dQs.data(), dpQh, dSc.data(), dpMn, dD.data(), dpNdm,
                                                            dW16.data()), ASCKIT_OK)
                << names[ki] << " " << asckit_ctx_get_last_error(ctx());
            sync();
            dW16.check_guards();
            auto got_w16 = dW16.download();
            std::vector<float> got_w(got_w16.size());
            for (size_t i = 0; i < got_w.size(); ++i) got_w[i] = aclFloat16ToFloat(got_w16[i]);
            asckit::test::expect_allclose(ref_w.data(), got_w.data(), got_w.size(), 5e-3, 3e-3, names[ki]);

            // 2. GEMV -> F32
            for (int64_t M : { int64_t{1}, int64_t{3} }) {
                auto hA = asckit::test::gen_uniform_f32(static_cast<size_t>(M * K), -1.0f, 1.0f, 2300 + ki * 10 + static_cast<int>(M));
                auto ref_c = asckit::test::ref_gemm(hA, ref_w, {}, M, N, K, false, true);
                asckit::test::GuardedBuffer<float> dA(hA.size()), dC(ref_c.size());
                dA.upload(hA);
                ASSERT_EQ(asckit_ggml_gemv_kquant_planar_f32(ctx(), kind, M, N, K, dA.data(),
                                                             dQs.data(), dpQh, dSc.data(), dpMn, dD.data(), dpNdm,
                                                             dC.data()), ASCKIT_OK)
                    << names[ki] << " " << asckit_ctx_get_last_error(ctx());
                sync();
                dC.check_guards();
                auto got_c = dC.download();
                // Register-accumulated FP16 dot + FP32 final reduce: exact cosine >= 0.99999.
                auto stats = asckit::test::compare_arrays(ref_c.data(), got_c.data(), ref_c.size(), 1.0, 0.2);
                EXPECT_GT(stats.cosine, 0.99999) << names[ki] << " M=" << M << " N=" << N << " K=" << K;
                EXPECT_EQ(stats.errors, 0u) << names[ki] << " max_abs=" << stats.max_abs;
            }

            // 3. GET_ROWS -> F32
            const std::vector<int32_t> hIdx = { 0, static_cast<int32_t>(N - 1), -1, 5 };
            asckit::test::GuardedBuffer<int32_t> dIdx(hIdx.size());
            asckit::test::GuardedBuffer<float> dRows(hIdx.size() * static_cast<size_t>(K));
            dIdx.upload(hIdx);
            std::vector<float> ref_rows(hIdx.size() * static_cast<size_t>(K), 0.0f);
            for (size_t r = 0; r < hIdx.size(); ++r) {
                if (hIdx[r] >= 0 && hIdx[r] < N) {
                    std::memcpy(ref_rows.data() + r * static_cast<size_t>(K),
                                ref_w.data() + static_cast<size_t>(hIdx[r]) * static_cast<size_t>(K),
                                static_cast<size_t>(K) * sizeof(float));
                }
            }
            ASSERT_EQ(asckit_ggml_get_rows_kquant_planar_f32(ctx(), kind,
                                                             dQs.data(), dpQh, dSc.data(), dpMn, dD.data(), dpNdm,
                                                             N, K, dIdx.data(), ACL_INT32, hIdx.size(), dRows.data()),
                      ASCKIT_OK);
            sync();
            dRows.check_guards();
            asckit::test::expect_allclose(ref_rows.data(), dRows.download().data(), ref_rows.size(), 5e-3, 3e-3, names[ki]);
        }
    }
}
#endif  // ASCKIT_WITH_GGML_ADAPTER
