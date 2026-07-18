#include <cstring>

#include "common.hpp"

TEST_F(AsckitTest, Square_128) {
    check_matmul(128, 128, 128, 0, 0, "Square128");
}
TEST_F(AsckitTest, Square_256) {
    check_matmul(256, 256, 128, 0, 0, "Square256");
}
TEST_F(AsckitTest, Rect_256x128) {
    check_matmul(256, 128, 64, 0, 0, "Rect256x128");
}
TEST_F(AsckitTest, Rect_512x64) {
    check_matmul(512, 64, 128, 0, 0, "Rect512x64");
}
TEST_F(AsckitTest, Tiny_1x1) { check_matmul(1, 1, 64, 0, 0, "1x1"); }
TEST_F(AsckitTest, Tiny_1xN) { check_matmul(1, 256, 64, 0, 0, "1xN"); }
TEST_F(AsckitTest, Tiny_Mx1) { check_matmul(256, 1, 64, 0, 0, "Mx1"); }
TEST_F(AsckitTest, Thin_M1N1_K256) {
    check_matmul(1, 1, 256, 0, 0, "M=N=1_K256");
}
TEST_F(AsckitTest, TransA_64) { check_matmul(64, 64, 128, 1, 0, "TransA"); }
TEST_F(AsckitTest, TransB_64) { check_matmul(64, 64, 128, 0, 1, "TransB"); }
TEST_F(AsckitTest, TransAB_64) {
    check_matmul(64, 64, 64, 1, 1, "TransAB", 5e-2);
}
TEST_F(AsckitTest, TransA_LargeK) {
    check_matmul(64, 64, 512, 1, 0, "TransA_K512", 4e-2);
}
TEST_F(AsckitTest, Odd_113) { check_matmul(113, 113, 31, 0, 0, "Odd113x113"); }
TEST_F(AsckitTest, Odd_47x53) { check_matmul(47, 53, 67, 0, 0, "Odd47x53"); }
TEST_F(AsckitTest, Thin_K1) { check_matmul(64, 64, 1, 0, 0, "K=1"); }
TEST_F(AsckitTest, LargeK_512) {
    check_matmul(64, 64, 512, 0, 0, "K=512", 4e-2);
}
TEST_F(AsckitTest, LargeK_1024) {
    check_matmul(32, 32, 1024, 0, 0, "K=1024", 5e-2);
}
TEST_F(AsckitTest, LLama_VocabProj) {
    check_matmul(16416, 1, 128, 0, 0, "VocabProj");
}
TEST_F(AsckitTest, LLama_AttnOut) {
    check_matmul(128, 1, 16416, 0, 0, "AttnOut", 1.5e-1);
}
TEST_F(AsckitTest, LLama_FFN_Up) {
    check_matmul(4096, 1, 14336, 0, 0, "FFN_Up_14K", 2e-1);
}
TEST_F(AsckitTest, LLama_FFN_N2) {
    check_matmul(4096, 2, 14336, 0, 0, "FFN_N2_14K", 2e-1);
}
TEST_F(AsckitTest, LLama_FFN_Sq) {
    check_matmul(4096, 128, 4096, 0, 0, "FFN_Sq_4K", 1e-1);
}
TEST_F(AsckitTest, NearZero) {
    int M = 64, N = 64, K = 64;
    auto A = random_float_data(M * K, -0.001f, 0.001f),
         B = random_float_data(K * N, -0.001f, 0.001f);
    auto ref = cpu_sgemm(A, B, M, N, K, false, false);
    auto fA = fp32_to_fp16(A), fB = fp32_to_fp16(B);
    std::vector<float> C(M * N);
    ASSERT_EQ(asckit_matmul_f16_f32(M, N, K, (const aclFloat16*)fA.data(), 0,
                                    (const aclFloat16*)fB.data(), 0, C.data(),
                                    1.f, 0.f),
              ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    auto c = compare_results(ref.data(), C.data(), M * N, 1e-4);
    printf("[%s] NearZero M=%d max_err=%.2e\n",
           c.passed(1e-4) ? "PASS" : "FAIL", M, c.max_error);
    EXPECT_TRUE(c.passed(1e-4));
}
TEST_F(AsckitTest, NullA) {
    aclFloat16 B[16];
    float C[16];
    EXPECT_NE(asckit_matmul_f16_f32(4, 4, 4, nullptr, 0, B, 0, C, 1.f, 0.f),
              ACL_SUCCESS);
}
TEST_F(AsckitTest, NullC) {
    aclFloat16 A[16], B[16];
    EXPECT_NE(asckit_matmul_f16_f32(4, 4, 4, A, 0, B, 0, nullptr, 1.f, 0.f),
              ACL_SUCCESS);
}

// --- INT8 helpers ---
static std::vector<int8_t> rand_i8(size_t n, unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-128, 127);
    std::vector<int8_t> d(n);
    for (auto& v : d) v = (int8_t)dist(rng);
    return d;
}
static void check_i8(int M, int N, int K, int tA, int tB, const char* l) {
    int sA = tA ? K * M : M * K, sB = tB ? N * K : K * N;
    auto A = rand_i8(sA), B = rand_i8(sB);
    std::vector<int32_t> C(M * N);
    ASSERT_EQ(asckit_matmul_i8_i32(M, N, K, A.data(), tA, B.data(), tB,
                                   C.data(), 1.f, 0.f),
              ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    std::vector<float> Af(A.begin(), A.end()), Bf(B.begin(), B.end());
    auto ref = cpu_sgemm(Af, Bf, M, N, K, tA, tB);
    std::vector<int32_t> ref_i(M * N);
    for (size_t i = 0; i < ref_i.size(); i++)
        ref_i[i] = (int32_t)roundf(ref[i]);
    auto c =
        compare_results((float*)ref_i.data(), (float*)C.data(), M * N, 0.5);
    printf("[%s] INT8 %s M=%d N=%d K=%d max_err=%.1f\n",
           c.passed(0.5) ? "PASS" : "FAIL", l, M, N, K, c.max_error);
    EXPECT_TRUE(c.passed(0.5));
}

TEST_F(AsckitTest, I8_Small32) { check_i8(32, 32, 32, 0, 0, "Small32"); }
TEST_F(AsckitTest, I8_Mid128) { check_i8(128, 128, 128, 0, 0, "Mid128"); }
TEST_F(AsckitTest, I8_Rect) { check_i8(64, 128, 32, 0, 0, "Rect"); }
TEST_F(AsckitTest, I8_TransA) { check_i8(64, 64, 32, 1, 0, "TransA"); }
TEST_F(AsckitTest, I8_TransB) { check_i8(64, 64, 32, 0, 1, "TransB"); }
TEST_F(AsckitTest, I8_TransAB) { check_i8(64, 64, 64, 1, 1, "TransAB"); }
TEST_F(AsckitTest, I8_Tiny_1x1) { check_i8(1, 1, 64, 0, 0, "1x1"); }
TEST_F(AsckitTest, I8_Thin_K1) { check_i8(64, 64, 1, 0, 0, "K=1"); }
TEST_F(AsckitTest, I8_LargeK_256) { check_i8(32, 32, 256, 0, 0, "K=256"); }
TEST_F(AsckitTest, I8_LargeK_512) { check_i8(32, 32, 512, 0, 0, "K=512"); }
TEST_F(AsckitTest, I8_LargeM_N1) { check_i8(256, 1, 32, 0, 0, "M=256,N=1"); }
TEST_F(AsckitTest, I8_M1_LargeN) { check_i8(1, 256, 32, 0, 0, "M=1,N=256"); }
TEST_F(AsckitTest, I8_Odd_113) { check_i8(113, 53, 31, 0, 0, "Odd113x53x31"); }
TEST_F(AsckitTest, I8_Odd_17x23) { check_i8(17, 23, 47, 0, 0, "Odd17x23x47"); }
TEST_F(AsckitTest, I8_Large_512) { check_i8(512, 512, 128, 0, 0, "Large512"); }
TEST_F(AsckitTest, I8_LargeM_4096) {
    check_i8(4096, 1, 128, 0, 0, "LargeM4096");
}
TEST_F(AsckitTest, I8_BoundaryVals) {
    int M = 4, N = 4, K = 4;
    int8_t A[16] = {-128, 127, -128, 127, 0,   1,  -1,  100,
                    -100, 64,  -64,  32,  -32, 16, -16, 8};
    int8_t B[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::vector<int32_t> C(M * N);
    ASSERT_EQ(
        asckit_matmul_i8_i32(M, N, K, A, false, B, false, C.data(), 1.f, 0.f),
        ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    int e = 0;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            int ref = 0;
            for (int k = 0; k < K; k++) ref += A[i * K + k] * B[k * N + j];
            if (C[i * N + j] != ref) e++;
        }
    printf("[%s] I8_BoundaryVals errors=%d\n", e ? "FAIL" : "PASS", e);
    EXPECT_EQ(e, 0);
}
TEST_F(AsckitTest, I8_NullA) {
    int8_t B[32];
    int32_t C[32];
    EXPECT_NE(asckit_matmul_i8_i32(4, 4, 4, nullptr, 0, B, 0, C, 1.f, 0.f),
              ACL_SUCCESS);
}
TEST_F(AsckitTest, I8_NullC) {
    int8_t A[32], B[32];
    EXPECT_NE(asckit_matmul_i8_i32(4, 4, 4, A, 0, B, 0, nullptr, 1.f, 0.f),
              ACL_SUCCESS);
}

// --- INT8→FP32 helpers ---
static void check_i8f32(int M, int N, int K, int tA, int tB, const char* l,
                        double tol = 3e-2) {
    int sA = tA ? K * M : M * K, sB = tB ? N * K : K * N;
    auto A = rand_i8(sA), B = rand_i8(sB);
    std::vector<float> C(M * N);
    ASSERT_EQ(asckit_matmul_i8_f32(M, N, K, A.data(), tA, B.data(), tB,
                                   C.data(), 1.f, 0.f),
              ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    std::vector<float> Af(A.begin(), A.end()), Bf(B.begin(), B.end());
    auto ref = cpu_sgemm(Af, Bf, M, N, K, tA, tB);
    auto c = compare_results(ref.data(), C.data(), M * N, tol);
    printf("[%s] I8F32 %s M=%d N=%d K=%d max_err=%.2e errors=%zu/%zu\n",
           c.passed(tol) ? "PASS" : "FAIL", l, M, N, K, c.max_error, c.errors,
           c.total);
    EXPECT_TRUE(c.passed(tol));
}

TEST_F(AsckitTest, I8F32_Small32) { check_i8f32(32, 32, 32, 0, 0, "Small32"); }
TEST_F(AsckitTest, I8F32_Mid128) { check_i8f32(128, 128, 128, 0, 0, "Mid128"); }
TEST_F(AsckitTest, I8F32_Rect) { check_i8f32(64, 128, 32, 0, 0, "Rect"); }
TEST_F(AsckitTest, I8F32_TransA) { check_i8f32(64, 64, 32, 1, 0, "TransA"); }
TEST_F(AsckitTest, I8F32_TransB) { check_i8f32(64, 64, 32, 0, 1, "TransB"); }
TEST_F(AsckitTest, I8F32_TransAB) { check_i8f32(64, 64, 64, 1, 1, "TransAB"); }
TEST_F(AsckitTest, I8F32_Tiny_1x1) { check_i8f32(1, 1, 64, 0, 0, "1x1"); }
TEST_F(AsckitTest, I8F32_Thin_K1) { check_i8f32(64, 64, 1, 0, 0, "K=1"); }
TEST_F(AsckitTest, I8F32_LargeM_N1) {
    check_i8f32(256, 1, 32, 0, 0, "M=256,N=1");
}
TEST_F(AsckitTest, I8F32_M1_LargeN) {
    check_i8f32(1, 256, 32, 0, 0, "M=1,N=256");
}
TEST_F(AsckitTest, I8F32_Odd_113) {
    check_i8f32(113, 53, 31, 0, 0, "Odd113x53x31");
}
TEST_F(AsckitTest, I8F32_Odd_17x23) {
    check_i8f32(17, 23, 47, 0, 0, "Odd17x23x47");
}
TEST_F(AsckitTest, I8F32_Large_512) {
    check_i8f32(512, 512, 128, 0, 0, "Large512");
}
TEST_F(AsckitTest, I8F32_LargeM_4096) {
    check_i8f32(4096, 1, 128, 0, 0, "LargeM4096");
}
TEST_F(AsckitTest, I8F32_LargeK_256) {
    check_i8f32(32, 32, 256, 0, 0, "K=256");
}
TEST_F(AsckitTest, I8F32_LargeK_512) {
    check_i8f32(32, 32, 512, 0, 0, "K=512");
}
TEST_F(AsckitTest, I8F32_BoundaryVals) {
    int M = 4, N = 4, K = 4;
    int8_t A[16] = {-128, 127, -128, 127, 0,   1,  -1,  100,
                    -100, 64,  -64,  32,  -32, 16, -16, 8};
    int8_t B[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::vector<float> C(M * N);
    ASSERT_EQ(
        asckit_matmul_i8_f32(M, N, K, A, false, B, false, C.data(), 1.f, 0.f),
        ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    int e = 0;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float exp = 0;
            for (int k = 0; k < K; k++) exp += A[i * K + k] * B[k * N + j];
            if (std::fabs(C[i * N + j] - exp) > 1e-5) {
                if (e < 5)
                    printf("  [%d,%d] %.1f!=%.1f\n", i, j, C[i * N + j], exp);
                e++;
            }
        }
    printf("[%s] I8F32_BoundaryVals errors=%d\n", e ? "FAIL" : "PASS", e);
    EXPECT_EQ(e, 0);
}
TEST_F(AsckitTest, I8F32_NullA) {
    int8_t B[32];
    float C[32];
    EXPECT_NE(asckit_matmul_i8_f32(4, 4, 4, nullptr, 0, B, 0, C, 1.f, 0.f),
              ACL_SUCCESS);
}
TEST_F(AsckitTest, I8F32_NullC) {
    int8_t A[32], B[32];
    EXPECT_NE(asckit_matmul_i8_f32(4, 4, 4, A, 0, B, 0, nullptr, 1.f, 0.f),
              ACL_SUCCESS);
}
