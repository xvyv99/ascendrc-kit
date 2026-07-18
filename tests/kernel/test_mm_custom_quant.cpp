#include "aclnn_mm_custom_quant.h"
#include "common.hpp"

static TestResult run_quant(int M, int N, int K, bool transA, bool transB,
                            const std::vector<float>& A,
                            const std::vector<float>& B) {
    TestResult r;
    auto fA = fp32_to_fp16(A), fB = fp32_to_fp16(B);
    size_t nA = fA.size() * sizeof(aclFloat16),
           nB = fB.size() * sizeof(aclFloat16), nC = M * N * sizeof(aclFloat16);
    void *dA = dev_malloc(nA), *dB = dev_malloc(nB), *dC = dev_malloc(nC);
    h2d(dA, fA.data(), nA);
    h2d(dB, fB.data(), nB);
    int64_t sA[] = {M, K}, sB[] = {K, N}, sC[] = {M, N};
    auto* tA = make_tensor(sA, 2, ACL_FLOAT16, dA);
    auto* tB = make_tensor(sB, 2, ACL_FLOAT16, dB);
    auto* tC = make_tensor(sC, 2, ACL_FLOAT16, dC);
    if (!tA || !tB || !tC) goto fail;
    {
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        if (aclnnMmCustomQuantGetWorkspaceSize(tA, tB, transA, transB, tC, &ws,
                                               &ex))
            goto fail;
        void* w = ws > 0 ? dev_malloc(ws) : nullptr;
        aclrtStream st = nullptr;
        aclrtCreateStream(&st);
        int s = aclnnMmCustomQuant(w, ws, ex, st);
        aclrtSynchronizeStream(st);
        aclrtDestroyStream(st);
        if (w) aclrtFree(w);
        if (s) goto fail;
    }
    {
        std::vector<aclFloat16> cFp16(M * N);
        d2h(cFp16.data(), dC, cFp16.size() * sizeof(aclFloat16));
        r.output = fp16_to_fp32(cFp16);
        r.success = true;
    }
fail:
    if (tC) aclDestroyTensor(tC);
    if (tB) aclDestroyTensor(tB);
    if (tA) aclDestroyTensor(tA);
    aclrtFree(dA);
    aclrtFree(dB);
    aclrtFree(dC);
    return r;
}

class MmCustomQuantTest : public KernelTest {};

TEST_F(MmCustomQuantTest, Basic_128) {
    test_2d(128, 128, 128, 0, 0, "Basic128", [](auto& A, auto& B) {
        return run_quant(128, 128, 128, 0, 0, A, B);
    });
}
TEST_F(MmCustomQuantTest, TransA) {
    test_2d(
        128, 256, 128, 1, 0, "TransA",
        [](auto& A, auto& B) { return run_quant(128, 256, 128, 1, 0, A, B); },
        1.5e-1);
}
TEST_F(MmCustomQuantTest, Tiny) {
    test_2d(16, 16, 16, 0, 0, "Tiny",
            [](auto& A, auto& B) { return run_quant(16, 16, 16, 0, 0, A, B); });
}
TEST_F(MmCustomQuantTest, TransB_64) {
    test_2d(64, 32, 64, 0, 1, "TransB",
            [](auto& A, auto& B) { return run_quant(64, 32, 64, 0, 1, A, B); });
}
TEST_F(MmCustomQuantTest, NearZero) {
    test_2d(32, 32, 32, 0, 0, "NearZero",
            [](auto& A, auto& B) { return run_quant(32, 32, 32, 0, 0, A, B); });
}
TEST_F(MmCustomQuantTest, LargeK_1024) {
    test_2d(
        16, 1024, 16, 0, 0, "LargeK_1024",
        [](auto& A, auto& B) { return run_quant(16, 1024, 16, 0, 0, A, B); },
        1e-1);
}
TEST_F(MmCustomQuantTest, TransAB_64) {
    test_2d(
        64, 128, 64, 1, 1, "TransAB",
        [](auto& A, auto& B) { return run_quant(64, 128, 64, 1, 1, A, B); },
        6e-2);
}
TEST_F(MmCustomQuantTest, Tiny_1x1) {
    test_2d(1, 64, 1, 0, 0, "1x1",
            [](auto& A, auto& B) { return run_quant(1, 64, 1, 0, 0, A, B); });
}
TEST_F(MmCustomQuantTest, Thin_K1) {
    test_2d(64, 1, 64, 0, 0, "K=1",
            [](auto& A, auto& B) { return run_quant(64, 1, 64, 0, 0, A, B); });
}
TEST_F(MmCustomQuantTest, LargeK_512) {
    test_2d(
        32, 512, 32, 0, 0, "LargeK_512",
        [](auto& A, auto& B) { return run_quant(32, 512, 32, 0, 0, A, B); },
        8e-2);
}
