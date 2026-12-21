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

    ASSERT_EQ(asckit_gemm_f16(ctx(), tc.M, tc.N, tc.K,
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

    ASSERT_EQ(asckit_gemm_f16(ctx(), tc.M, tc.N, tc.K,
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

    ASSERT_EQ(asckit_gemm_f16_batch(ctx(), batch, M, N, K,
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

        ASSERT_EQ(asckit_gemm_f16_f32_mixed(ctx(), tc.M, tc.N, tc.K,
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

    ASSERT_EQ(asckit_gemm_bf16(ctx(), M, N, K, dA.data(), ASCKIT_NO_TRANS,
                               dB.data(), ASCKIT_TRANS, dCf.data(), ACL_FLOAT, 1.0f, 0.0f),
              ASCKIT_OK);
    ASSERT_EQ(asckit_gemm_bf16(ctx(), M, N, K, dA.data(), ASCKIT_NO_TRANS,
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
        ASSERT_EQ(asckit_gemm_i8(ctx(), tc.M, tc.N, tc.K, dA.data(), tA, dB.data(), tB,
                                 dCi.data(), ACL_INT32, 1.0f), ASCKIT_OK);
        ASSERT_EQ(asckit_gemm_i8(ctx(), tc.M, tc.N, tc.K, dA.data(), tA, dB.data(), tB,
                                 dCf.data(), ACL_FLOAT, 1.0f), ASCKIT_OK);
        ASSERT_EQ(asckit_gemm_i8(ctx(), tc.M, tc.N, tc.K, dA.data(), tA, dB.data(), tB,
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

        ASSERT_EQ(asckit_gemv_f16_f32(ctx(), tc.M, tc.N, tc.K, dA.data(), dB.data(), dC.data()),
                  ASCKIT_OK);
        sync();
        dC.check_guards();
        auto ho = dC.download();
        asckit::test::expect_allclose(ref.data(), ho.data(), sC, 1e-3, 1e-3, tc.name);
    }
}

TEST_F(AsckitFixture, PackAndGemmQ8_0PlanarDecodeAndPrefill) {
    // Tests both M<=4 decode GEMV and M>4 prefill fused dequant+Cube GEMM,
    // plus ggml block_q8_0 (34B AOS) -> planar SOA packer.
    for (const auto& tc : { GemmCase{1,  128, 128,  false, true, 1.0f, 0.0f, "q8_dec_1x128x128"},
                            GemmCase{1,  128, 1024, false, true, 1.0f, 0.0f, "q8_dec_1x128x1024"},
                            GemmCase{3,  53,  96,   false, true, 1.0f, 0.0f, "q8_dec_odd"},
                            GemmCase{1,  17,  4160, false, true, 1.0f, 0.0f, "q8_dec_chunked"},
                            GemmCase{16, 64,  64,   false, true, 1.0f, 0.0f, "q8_pre_16x64x64"},
                            GemmCase{37, 71,  96,   false, true, 1.0f, 0.0f, "q8_pre_odd"} }) {
        const size_t n_blocks_k = static_cast<size_t>(tc.K / 32);
        const size_t sA = static_cast<size_t>(tc.M * tc.K);
        const size_t sB = static_cast<size_t>(tc.N * tc.K);
        const size_t sS = static_cast<size_t>(tc.N) * n_blocks_k;
        const size_t sC = static_cast<size_t>(tc.M * tc.N);

        auto hA   = asckit::test::gen_uniform_f32(sA, -1.0f, 1.0f, 301);
        auto hQs  = asckit::test::gen_uniform_i8(sB, -127, 127, 311);
        auto hScH = asckit::test::gen_uniform_f16(sS, 0.005f, 0.05f, 321);

        // Pack into ggml block_q8_0 AOS format, then roundtrip through asckit_pack_q8_0_planar.
        std::vector<uint8_t> aos(sS * 34);
        for (size_t i = 0; i < sS; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, &hScH[i], sizeof(uint16_t));
            std::memcpy(aos.data() + i * 34, &bits, sizeof(uint16_t));
            std::memcpy(aos.data() + i * 34 + 2, hQs.data() + i * 32, 32);
        }
        std::vector<int8_t> qs_out(sB);
        std::vector<aclFloat16> sc_out(sS);
        ASSERT_EQ(asckit_pack_q8_0_planar(tc.N, tc.K, aos.data(), qs_out.data(), sc_out.data()),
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

        ASSERT_EQ(asckit_gemm_q8_0_planar(ctx(), tc.M, tc.N, tc.K,
                                          dA.data(), dQs.data(), dSc.data(), dC.data()),
                  ASCKIT_OK) << asckit_ctx_get_last_error(ctx());
        sync();
        dC.check_guards();

        auto ho = dC.download();
        const double atol = (tc.M <= 4) ? 2e-3 : 8e-2;
        const double rtol = (tc.M <= 4) ? 2e-3 : 1e-2;
        asckit::test::expect_allclose(ref.data(), ho.data(), sC, atol, rtol, tc.name);
    }
}

TEST_F(AsckitFixture, PackF16NzLayout) {
    constexpr int64_t R = 19, C = 35;
    auto hnd = asckit::test::gen_uniform_f16(R * C, -5.0f, 5.0f, 401);
    const size_t nz_bytes = asckit_f16_nz_bytes(R, C);
    ASSERT_EQ(nz_bytes, 3u * 2u * 256u * 2u);
    std::vector<aclFloat16> hnz(nz_bytes / 2);
    ASSERT_EQ(asckit_pack_f16_nz(R, C, hnd.data(), hnz.data()), ASCKIT_OK);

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
