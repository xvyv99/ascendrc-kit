#include "aclnn_mm_custom.h"
#include "common.hpp"

static TestResult run_mm(int M, int N, int K, bool transA, bool transB,
                         const std::vector<float>& A,
                         const std::vector<float>& B) {
    TestResult r;
    auto fA = fp32_to_fp16(A), fB = fp32_to_fp16(B);
    size_t nA = fA.size() * sizeof(aclFloat16),
           nB = fB.size() * sizeof(aclFloat16), nC = M * N * sizeof(float);
    void *dA = dev_malloc(nA), *dB = dev_malloc(nB), *dC = dev_malloc(nC);
    h2d(dA, fA.data(), nA);
    h2d(dB, fB.data(), nB);
    int64_t sA[] = {M, K}, sB[] = {K, N}, sC[] = {M, N};
    auto* tA = make_tensor(sA, 2, ACL_FLOAT16, dA);
    auto* tB = make_tensor(sB, 2, ACL_FLOAT16, dB);
    auto* tC = make_tensor(sC, 2, ACL_FLOAT, dC);
    if (!tA || !tB || !tC) goto cleanup;
    {
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        if (aclnnMmCustomGetWorkspaceSize(tA, tB, transA, transB, tC, &ws, &ex))
            goto cleanup;
        void* w = ws > 0 ? dev_malloc(ws) : nullptr;
        aclrtStream st = nullptr;
        aclrtCreateStream(&st);
        int stat = aclnnMmCustom(w, ws, ex, st);
        aclrtSynchronizeStream(st);
        aclrtDestroyStream(st);
        if (w) aclrtFree(w);
        if (stat) goto cleanup;
    }
    r.output.resize(M * N);
    d2h(r.output.data(), dC, nC);
    r.success = true;
cleanup:
    if (tC) aclDestroyTensor(tC);
    if (tB) aclDestroyTensor(tB);
    if (tA) aclDestroyTensor(tA);
    aclrtFree(dA);
    aclrtFree(dB);
    aclrtFree(dC);
    return r;
}

class MmCustomTest : public KernelTest {};

TEST_F(MmCustomTest, Square_128) {
    test_2d(128, 128, 128, 0, 0, "Square128",
            [](auto& A, auto& B) { return run_mm(128, 128, 128, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Square_256) {
    test_2d(256, 256, 256, 0, 0, "Square256",
            [](auto& A, auto& B) { return run_mm(256, 256, 256, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Rect_256x512) {
    test_2d(256, 512, 128, 0, 0, "Rect256x512",
            [](auto& A, auto& B) { return run_mm(256, 512, 128, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Rect_512x256) {
    test_2d(512, 256, 128, 0, 0, "Rect512x256",
            [](auto& A, auto& B) { return run_mm(512, 256, 128, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Tiny_1x1) {
    test_2d(1, 1, 1, 0, 0, "1x1",
            [](auto& A, auto& B) { return run_mm(1, 1, 1, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Tiny_1xN) {
    test_2d(1, 128, 64, 0, 0, "1xN",
            [](auto& A, auto& B) { return run_mm(1, 128, 64, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Tiny_Mx1) {
    test_2d(128, 1, 64, 0, 0, "Mx1",
            [](auto& A, auto& B) { return run_mm(128, 1, 64, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Thin_K1) {
    test_2d(64, 64, 1, 0, 0, "K=1",
            [](auto& A, auto& B) { return run_mm(64, 64, 1, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Thin_M1N1) {
    test_2d(1, 1, 256, 0, 0, "M=N=1",
            [](auto& A, auto& B) { return run_mm(1, 1, 256, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Prime_113) {
    test_2d(113, 113, 11, 0, 0, "113x113x11",
            [](auto& A, auto& B) { return run_mm(113, 113, 11, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Odd_17x23) {
    test_2d(17, 23, 31, 0, 0, "17x23x31",
            [](auto& A, auto& B) { return run_mm(17, 23, 31, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Odd_47x53) {
    test_2d(47, 53, 37, 0, 0, "47x53x37",
            [](auto& A, auto& B) { return run_mm(47, 53, 37, 0, 0, A, B); });
}
TEST_F(MmCustomTest, LargeOdd_257) {
    test_2d(257, 257, 127, 0, 0, "257x257",
            [](auto& A, auto& B) { return run_mm(257, 257, 127, 0, 0, A, B); });
}
TEST_F(MmCustomTest, LargeK_512) {
    test_2d(
        64, 64, 512, 0, 0, "K=512",
        [](auto& A, auto& B) { return run_mm(64, 64, 512, 0, 0, A, B); }, 4e-2);
}
TEST_F(MmCustomTest, LargeK_1024) {
    test_2d(
        32, 32, 1024, 0, 0, "K=1024",
        [](auto& A, auto& B) { return run_mm(32, 32, 1024, 0, 0, A, B); },
        5e-2);
}
TEST_F(MmCustomTest, TransA_128) {
    test_2d(128, 128, 256, 1, 0, "TransA",
            [](auto& A, auto& B) { return run_mm(128, 128, 256, 1, 0, A, B); });
}
TEST_F(MmCustomTest, TransB_128) {
    test_2d(128, 256, 64, 0, 1, "TransB",
            [](auto& A, auto& B) { return run_mm(128, 256, 64, 0, 1, A, B); });
}
TEST_F(MmCustomTest, TransAB_128) {
    test_2d(
        128, 128, 128, 1, 1, "TransAB",
        [](auto& A, auto& B) { return run_mm(128, 128, 128, 1, 1, A, B); },
        5e-2);
}
TEST_F(MmCustomTest, TransA_LargeK) {
    test_2d(
        64, 64, 512, 1, 0, "TransA_K512",
        [](auto& A, auto& B) { return run_mm(64, 64, 512, 1, 0, A, B); }, 4e-2);
}
TEST_F(MmCustomTest, Llama_16x1_K4) {
    test_2d(
        16, 1, 4, 0, 0, "16x1_K4",
        [](auto& A, auto& B) { return run_mm(16, 1, 4, 0, 0, A, B); }, 1e-2);
}
TEST_F(MmCustomTest, Llama_1056x1_K129) {
    test_2d(1056, 1, 129, 0, 0, "1056x1_K129",
            [](auto& A, auto& B) { return run_mm(1056, 1, 129, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Llama_1057x1_K129) {
    test_2d(1057, 1, 129, 0, 0, "1057x1_K129",
            [](auto& A, auto& B) { return run_mm(1057, 1, 129, 0, 0, A, B); });
}
TEST_F(MmCustomTest, Llama_16x1_K67) {
    test_2d(
        16, 1, 67, 0, 0, "16x1_K67",
        [](auto& A, auto& B) { return run_mm(16, 1, 67, 0, 0, A, B); }, 1e-2);
}

TEST_F(MmCustomTest, NearZero) {
    int M = 64, N = 64, K = 64;
    auto A = random_float_data(M * K, -0.001f, 0.001f),
         B = random_float_data(K * N, -0.001f, 0.001f);
    auto ref = cpu_sgemm(A, B, M, N, K, false, false);
    auto r = run_mm(M, N, K, false, false, A, B);
    ASSERT_TRUE(r.success);
    auto c = compare_results(ref.data(), r.output.data(), M * N, 1e-4);
    printf("[%s] NearZero M=%d max_err=%.2e\n",
           c.passed(1e-4) ? "PASS" : "FAIL", M, c.max_error);
    EXPECT_TRUE(c.passed(1e-4));
}
