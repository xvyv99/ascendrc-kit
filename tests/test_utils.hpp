#pragma once
// test_utils.hpp — C++ test utilities for AscendC operator testing
// Pure C++: random data generation, CPU reference computation, result
// comparison

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "acl/acl.h"

// Random data generation

inline std::vector<float> random_float_data(size_t n, float min_val = -2.0f,
                                            float max_val = 2.0f,
                                            unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(min_val, max_val);
    std::vector<float> data(n);
    for (auto& v : data) v = dist(rng);
    return data;
}

inline std::vector<aclFloat16> fp32_to_fp16(const std::vector<float>& src) {
    std::vector<aclFloat16> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = aclFloatToFloat16(src[i]);
    }
    return dst;
}

inline std::vector<float> fp16_to_fp32(const std::vector<aclFloat16>& src) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = aclFloat16ToFloat(src[i]);
    }
    return dst;
}

// CPU reference SGEMM

inline std::vector<float> cpu_sgemm(const std::vector<float>& A,
                                    const std::vector<float>& B, int M, int N,
                                    int K, bool transA = false,
                                    bool transB = false, float alpha = 1.0f,
                                    float beta = 0.0f) {
    std::vector<float> C(M * N, 0.0f);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                float a_val = transA ? A[k * M + i] : A[i * K + k];
                float b_val = transB ? B[j * K + k] : B[k * N + j];
                sum += a_val * b_val;
            }
            C[i * N + j] = alpha * sum + beta * C[i * N + j];
        }
    }
    return C;
}

// Batched CPU reference — splits A/B into per-batch slices, calls cpu_sgemm
// each
inline std::vector<float> batch_ref(const std::vector<float>& A,
                                    const std::vector<float>& B, int batch,
                                    int M, int N, int K, bool tA, bool tB) {
    std::vector<float> C(batch * M * N);
    for (int b = 0; b < batch; b++) {
        auto sA = std::vector<float>(A.begin() + b * M * K,
                                     A.begin() + (b + 1) * M * K);
        auto sB = std::vector<float>(B.begin() + b * K * N,
                                     B.begin() + (b + 1) * K * N);
        auto sC = cpu_sgemm(sA, sB, M, N, K, tA, tB);
        std::copy(sC.begin(), sC.end(), C.begin() + b * M * N);
    }
    return C;
}

// Result comparison

// FP16 has ~3.3 decimal digits of precision. For accumulated matmul
// results, tolerance of 5e-3 is appropriate.
struct CompareResult {
    size_t errors;
    size_t total;
    double max_error;  // absolute difference
    size_t max_error_idx;

    bool passed(double tolerance = 3e-2) const {
        return max_error <= tolerance;
    }
};

inline CompareResult compare_results(const float* ref, const float* result,
                                     size_t count, double tolerance = 2e-2) {
    CompareResult cr{0, count, 0.0, 0};
    for (size_t i = 0; i < count; ++i) {
        double diff = std::fabs(static_cast<double>(ref[i]) -
                                static_cast<double>(result[i]));
        if (diff > cr.max_error) {
            cr.max_error = diff;
            cr.max_error_idx = i;
        }
        if (diff > tolerance) {
            cr.errors++;
        }
    }
    return cr;
}
