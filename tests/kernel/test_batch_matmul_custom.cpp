#include "aclnn_batch_matmul_custom.h"
#include "common.hpp"

class BatchMatmulCustomTest : public KernelTest {};

static TestResult run(const std::vector<int64_t>& sA,
                      const std::vector<int64_t>& sB,
                      const std::vector<int64_t>& sC, bool transA, bool transB,
                      const std::vector<float>& A,
                      const std::vector<float>& B) {
    TestResult r;
    auto fA = fp32_to_fp16(A), fB = fp32_to_fp16(B);
    size_t nA = fA.size() * sizeof(aclFloat16),
           nB = fB.size() * sizeof(aclFloat16);
    size_t nC = 1;
    for (auto d : sC) nC *= d;
    nC *= sizeof(float);
    void *dA = dev_malloc(nA), *dB = dev_malloc(nB), *dC = dev_malloc(nC);
    h2d(dA, fA.data(), nA);
    h2d(dB, fB.data(), nB);
    auto* tA = make_tensor(sA.data(), (int64_t)sA.size(), ACL_FLOAT16, dA);
    auto* tB = make_tensor(sB.data(), (int64_t)sB.size(), ACL_FLOAT16, dB);
    auto* tC = make_tensor(sC.data(), (int64_t)sC.size(), ACL_FLOAT, dC);
    if (!tA || !tB || !tC) goto cl;
    {
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        if (aclnnBatchMatmulCustomGetWorkspaceSize(tA, tB, transA, transB, tC,
                                                   &ws, &ex))
            goto cl;
        void* w = ws > 0 ? dev_malloc(ws) : nullptr;
        aclrtStream st = nullptr;
        aclrtCreateStream(&st);
        int stat = aclnnBatchMatmulCustom(w, ws, ex, st);
        aclrtSynchronizeStream(st);
        aclrtDestroyStream(st);
        if (w) aclrtFree(w);
        if (stat) goto cl;
    }
    r.output.resize(nC / sizeof(float));
    d2h(r.output.data(), dC, nC);
    r.success = true;
cl:
    if (tC) aclDestroyTensor(tC);
    if (tB) aclDestroyTensor(tB);
    if (tA) aclDestroyTensor(tA);
    aclrtFree(dA);
    aclrtFree(dB);
    aclrtFree(dC);
    return r;
}

TEST_F(BatchMatmulCustomTest, B4x32) {
    test_batch(4, 32, 32, 32, 0, 0, "B4x32", [](auto& A, auto& B) {
        return run({4, 32, 32}, {4, 32, 32}, {4, 32, 32}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, B8x64) {
    test_batch(8, 64, 64, 64, 0, 0, "B8x64", [](auto& A, auto& B) {
        return run({8, 64, 64}, {8, 64, 64}, {8, 64, 64}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, B2x128) {
    test_batch(2, 128, 128, 128, 0, 0, "B2x128", [](auto& A, auto& B) {
        return run({2, 128, 128}, {2, 128, 128}, {2, 128, 128}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, B1) {
    test_batch(1, 128, 128, 128, 0, 0, "B=1", [](auto& A, auto& B) {
        return run({1, 128, 128}, {1, 128, 128}, {1, 128, 128}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, B16x16) {
    test_batch(16, 16, 16, 16, 0, 0, "B16x16", [](auto& A, auto& B) {
        return run({16, 16, 16}, {16, 16, 16}, {16, 16, 16}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, B32x8) {
    test_batch(32, 8, 8, 8, 0, 0, "B32x8", [](auto& A, auto& B) {
        return run({32, 8, 8}, {32, 8, 8}, {32, 8, 8}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, B64x1x1) {
    test_batch(64, 1, 1, 1, 0, 0, "B64x1x1", [](auto& A, auto& B) {
        return run({64, 1, 1}, {64, 1, 1}, {64, 1, 1}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, TransA) {
    test_batch(8, 16, 32, 16, 1, 0, "TransA", [](auto& A, auto& B) {
        return run({8, 16, 32}, {8, 32, 16}, {8, 16, 16}, 1, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, TransB) {
    test_batch(4, 32, 64, 16, 0, 1, "TransB", [](auto& A, auto& B) {
        return run({4, 32, 16}, {4, 16, 64}, {4, 32, 64}, 0, 1, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, TransAB) {
    test_batch(
        4, 32, 32, 32, 1, 1, "TransAB",
        [](auto& A, auto& B) {
            return run({4, 32, 32}, {4, 32, 32}, {4, 32, 32}, 1, 1, A, B);
        },
        5e-2);
}
TEST_F(BatchMatmulCustomTest, OddDims) {
    test_batch(3, 17, 23, 11, 0, 0, "Odd", [](auto& A, auto& B) {
        return run({3, 17, 23}, {3, 23, 11}, {3, 17, 11}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, Batch_K1) {
    test_batch(4, 32, 32, 1, 0, 0, "K=1", [](auto& A, auto& B) {
        return run({4, 32, 1}, {4, 1, 32}, {4, 32, 32}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, Batch_M1) {
    test_batch(8, 1, 32, 32, 0, 0, "M=1", [](auto& A, auto& B) {
        return run({8, 1, 32}, {8, 32, 32}, {8, 1, 32}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, Batch_N1) {
    test_batch(8, 32, 32, 1, 0, 0, "N=1", [](auto& A, auto& B) {
        return run({8, 32, 32}, {8, 32, 1}, {8, 32, 1}, 0, 0, A, B);
    });
}
TEST_F(BatchMatmulCustomTest, Batch_LargeK) {
    test_batch(
        4, 32, 32, 512, 0, 0, "LargeK",
        [](auto& A, auto& B) {
            return run({4, 32, 512}, {4, 512, 32}, {4, 32, 32}, 0, 0, A, B);
        },
        5e-2);
}
