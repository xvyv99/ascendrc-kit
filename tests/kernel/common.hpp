#pragma once
#include <gtest/gtest.h>

#include <cstdio>
#include <functional>
#include <vector>

#include "../test_utils.hpp"
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"

struct KernelTest : ::testing::Test {
    static void SetUpTestSuite() {
        ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
        ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
    }
    static void TearDownTestSuite() {
        aclrtResetDevice(0);
        aclFinalize();
    }
};

struct TestResult {
    std::vector<float> output;
    bool success = false;
};

inline void* dev_malloc(size_t n) {
    void* p = nullptr;
    aclrtMalloc(&p, n, ACL_MEM_MALLOC_HUGE_FIRST);
    return p;
}
inline aclTensor* make_tensor(const int64_t* d, int64_t n, aclDataType dt,
                              void* data = nullptr) {
    return aclCreateTensor(d, n, dt, nullptr, 0, ACL_FORMAT_ND, d, n, data);
}
inline void h2d(void* d, const void* s, size_t n) {
    aclrtMemcpy(d, n, s, n, ACL_MEMCPY_HOST_TO_DEVICE);
}
inline void d2h(void* d, const void* s, size_t n) {
    aclrtMemcpy(d, n, s, n, ACL_MEMCPY_DEVICE_TO_HOST);
}

// RunFunc: given (A_f32, B_f32) data, returns TestResult
using RunFunc = std::function<TestResult(const std::vector<float>&,
                                         const std::vector<float>&)>;

// 2D matmul: generate data, run operator, compare with cpu_sgemm
inline void test_2d(int M, int N, int K, bool tA, bool tB, const char* label,
                    RunFunc run, double tol = 3e-2) {
    int sA = tA ? K * M : M * K, sB = tB ? N * K : K * N;
    auto A = random_float_data(sA), B = random_float_data(sB);
    auto ref = cpu_sgemm(A, B, M, N, K, tA, tB);
    auto r = run(A, B);
    ASSERT_TRUE(r.success) << label;
    auto c = compare_results(ref.data(), r.output.data(), M * N, tol);
    printf("[%s] %s M=%d N=%d K=%d max_err=%.2e errors=%zu/%zu\n",
           c.passed(tol) ? "PASS" : "FAIL", label, M, N, K, c.max_error,
           c.errors, c.total);
    EXPECT_TRUE(c.passed(tol));
}

// 3D batch matmul: generate data, run operator, compare with batch_ref
inline void test_batch(int B, int M, int N, int K, bool tA, bool tB,
                       const char* label, RunFunc run, double tol = 3e-2) {
    int sA = tA ? B * K * M : B * M * K, sB = tB ? B * N * K : B * K * N;
    auto A = random_float_data(sA), Bv = random_float_data(sB);
    auto ref = batch_ref(A, Bv, B, M, N, K, tA, tB);
    auto r = run(A, Bv);
    ASSERT_TRUE(r.success) << label;
    auto c = compare_results(ref.data(), r.output.data(), B * M * N, tol);
    printf("[%s] %s B=%d M=%d N=%d K=%d max_err=%.2e errors=%zu/%zu\n",
           c.passed(tol) ? "PASS" : "FAIL", label, B, M, N, K, c.max_error,
           c.errors, c.total);
    EXPECT_TRUE(c.passed(tol));
}
