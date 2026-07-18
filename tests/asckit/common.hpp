#pragma once
#include <gtest/gtest.h>

#include <cstdio>
#include <vector>

#include "../test_utils.hpp"
#include "acl/acl.h"
#include "asckit.h"

struct AsckitTest : ::testing::Test {
    static void SetUpTestSuite() { ASSERT_EQ(asckit_init(), ACL_SUCCESS); }
    static void TearDownTestSuite() { ASSERT_EQ(asckit_fini(), ACL_SUCCESS); }
};

// FP16×FP16→FP32 matmul: generate data, run, compare with cpu_sgemm
inline void check_matmul(int M, int N, int K, int tA, int tB, const char* label,
                         double tol = 3e-2) {
    int sA = tA ? K * M : M * K, sB = tB ? N * K : K * N;
    auto A = random_float_data(sA), B = random_float_data(sB);
    auto ref = cpu_sgemm(A, B, M, N, K, tA, tB);

    auto fA = fp32_to_fp16(A), fB = fp32_to_fp16(B);
    std::vector<float> C(M * N);
    ASSERT_EQ(asckit_matmul_f16_f32(M, N, K, (const aclFloat16*)fA.data(), tA,
                                    (const aclFloat16*)fB.data(), tB, C.data(),
                                    1.f, 0.f),
              ACL_SUCCESS)
        << label;
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);

    auto c = compare_results(ref.data(), C.data(), M * N, tol);
    printf("[%s] %s M=%d N=%d K=%d max_err=%.2e errors=%zu/%zu\n",
           c.passed(tol) ? "PASS" : "FAIL", label, M, N, K, c.max_error,
           c.errors, c.total);
    EXPECT_TRUE(c.passed(tol));
}

// Batch matmul: generate data, run, compare with batch_ref
inline void check_batch(int B, int M, int N, int K, int tA, int tB,
                        const char* label, double tol = 3e-2) {
    int sA = tA ? B * K * M : B * M * K, sB = tB ? B * N * K : B * K * N;
    auto A = random_float_data(sA), Bv = random_float_data(sB);
    auto ref = batch_ref(A, Bv, B, M, N, K, tA, tB);

    auto fA = fp32_to_fp16(A), fB = fp32_to_fp16(Bv);
    std::vector<float> C(B * M * N);
    ASSERT_EQ(asckit_matmul_batch_f16_f32(
                  B, M, N, K, (const aclFloat16*)fA.data(), tA,
                  (const aclFloat16*)fB.data(), tB, C.data(), 1.f, 0.f),
              ACL_SUCCESS)
        << label;
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);

    auto c = compare_results(ref.data(), C.data(), B * M * N, tol);
    printf("[%s] %s B=%d M=%d N=%d K=%d max_err=%.2e errors=%zu/%zu\n",
           c.passed(tol) ? "PASS" : "FAIL", label, B, M, N, K, c.max_error,
           c.errors, c.total);
    EXPECT_TRUE(c.passed(tol));
}
