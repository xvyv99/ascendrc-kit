#include "aclnn_matmul_custom.h"
#include "common.hpp"

class MatmulCustomTest : public KernelTest {};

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
        if (aclnnMatmulCustomGetWorkspaceSize(tA, tB, transA, transB, tC, &ws,
                                              &ex))
            goto cl;
        void* w = ws > 0 ? dev_malloc(ws) : nullptr;
        aclrtStream st = nullptr;
        aclrtCreateStream(&st);
        int stat = aclnnMatmulCustom(w, ws, ex, st);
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

// 2D
TEST_F(MatmulCustomTest, Basic2D_128) {
    test_2d(128, 128, 128, 0, 0, "2D128", [](auto& A, auto& B) {
        return run({128, 128}, {128, 128}, {128, 128}, 0, 0, A, B);
    });
}
TEST_F(MatmulCustomTest, Basic2D_1x1) {
    test_2d(1, 64, 1, 0, 0, "1x1", [](auto& A, auto& B) {
        return run({1, 64}, {64, 1}, {1, 1}, 0, 0, A, B);
    });
}
TEST_F(MatmulCustomTest, Basic2D_K1) {
    test_2d(64, 1, 64, 0, 0, "K=1", [](auto& A, auto& B) {
        return run({64, 1}, {1, 64}, {64, 64}, 0, 0, A, B);
    });
}
TEST_F(MatmulCustomTest, Basic2D_Prime) {
    test_2d(113, 53, 17, 0, 0, "Prime", [](auto& A, auto& B) {
        return run({113, 17}, {17, 53}, {113, 53}, 0, 0, A, B);
    });
}
TEST_F(MatmulCustomTest, TransA) {
    test_2d(128, 128, 256, 1, 0, "TransA", [](auto& A, auto& B) {
        return run({128, 256}, {256, 128}, {128, 128}, 1, 0, A, B);
    });
}
TEST_F(MatmulCustomTest, TransB) {
    test_2d(128, 256, 64, 0, 1, "TransB", [](auto& A, auto& B) {
        return run({128, 64}, {64, 256}, {128, 256}, 0, 1, A, B);
    });
}
TEST_F(MatmulCustomTest, TransAB) {
    test_2d(
        64, 64, 128, 1, 1, "TransAB",
        [](auto& A, auto& B) {
            return run({64, 128}, {128, 64}, {64, 64}, 1, 1, A, B);
        },
        5e-2);
}
TEST_F(MatmulCustomTest, LargeK_1024) {
    test_2d(
        32, 32, 1024, 0, 0, "LargeK",
        [](auto& A, auto& B) {
            return run({32, 1024}, {1024, 32}, {32, 32}, 0, 0, A, B);
        },
        5e-2);
}

// 3D batch — use test_batch helper
TEST_F(MatmulCustomTest, Batch3D_4x64) {
    test_batch(4, 64, 64, 64, 0, 0, "B3D_4x64", [](auto& A, auto& B) {
        return run({4, 64, 64}, {4, 64, 64}, {4, 64, 64}, 0, 0, A, B);
    });
}
TEST_F(MatmulCustomTest, Batch3D_1x128) {
    test_batch(1, 128, 128, 128, 0, 0, "B3D_1x128", [](auto& A, auto& B) {
        return run({1, 128, 128}, {1, 128, 128}, {1, 128, 128}, 0, 0, A, B);
    });
}
TEST_F(MatmulCustomTest, Batch3D_Large) {
    test_batch(8, 128, 64, 128, 0, 0, "B3D_Large", [](auto& A, auto& B) {
        return run({8, 128, 64}, {8, 64, 128}, {8, 128, 128}, 0, 0, A, B);
    });
}
TEST_F(MatmulCustomTest, Batch3D_TransA) {
    test_batch(4, 64, 64, 64, 1, 0, "TransA", [](auto& A, auto& B) {
        return run({4, 64, 64}, {4, 64, 64}, {4, 64, 64}, 1, 0, A, B);
    });
}
TEST_F(MatmulCustomTest, Batch3D_TransB) {
    test_batch(3, 32, 48, 16, 0, 1, "TransB", [](auto& A, auto& B) {
        return run({3, 32, 16}, {3, 16, 48}, {3, 32, 48}, 0, 1, A, B);
    });
}
TEST_F(MatmulCustomTest, Batch3D_K1) {
    test_batch(4, 32, 32, 1, 0, 0, "B3D_K1", [](auto& A, auto& B) {
        return run({4, 32, 1}, {4, 1, 32}, {4, 32, 32}, 0, 0, A, B);
    });
}

// 4D/5D — batch_ref can't express ND so inline these
TEST_F(MatmulCustomTest, Batch4D) {
    int B1 = 2, B2 = 3, M = 32, K = 32, N = 32, Tot = B1 * B2;
    auto A = random_float_data(Tot * M * K),
         Bv = random_float_data(Tot * K * N);
    auto ref = batch_ref(A, Bv, Tot, M, N, K, false, false);
    auto r = run({B1, B2, M, K}, {B1, B2, K, N}, {B1, B2, M, N}, false, false,
                 A, Bv);
    ASSERT_TRUE(r.success);
    EXPECT_TRUE(compare_results(ref.data(), r.output.data(), Tot * M * N, 3e-2)
                    .passed());
}
TEST_F(MatmulCustomTest, Batch5D) {
    int B1 = 2, B2 = 2, B3 = 2, M = 16, K = 16, N = 16, Tot = B1 * B2 * B3;
    auto A = random_float_data(Tot * M * K),
         Bv = random_float_data(Tot * K * N);
    auto ref = batch_ref(A, Bv, Tot, M, N, K, false, false);
    auto r = run({B1, B2, B3, M, K}, {B1, B2, B3, K, N}, {B1, B2, B3, M, N},
                 false, false, A, Bv);
    ASSERT_TRUE(r.success);
    EXPECT_TRUE(compare_results(ref.data(), r.output.data(), Tot * M * N, 3e-2)
                    .passed());
}
