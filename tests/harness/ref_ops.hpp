#pragma once

#include <cstdint>
#include <vector>

namespace asckit::test {

// FP64-accumulated CPU reference GEMM: C = alpha * op(A) * op(B) + beta * C.
inline std::vector<float> ref_gemm(const std::vector<float>& A,
                                   const std::vector<float>& B,
                                   const std::vector<float>& C_init,
                                   int64_t M, int64_t N, int64_t K,
                                   bool transA, bool transB,
                                   float alpha = 1.0f, float beta = 0.0f) {
    std::vector<float> C(static_cast<size_t>(M * N), 0.0f);
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const double a = transA ? A[static_cast<size_t>(k * M + i)]
                                        : A[static_cast<size_t>(i * K + k)];
                const double b = transB ? B[static_cast<size_t>(j * K + k)]
                                        : B[static_cast<size_t>(k * N + j)];
                acc += a * b;
            }
            const double prev = (beta != 0.0f && !C_init.empty())
                ? static_cast<double>(C_init[static_cast<size_t>(i * N + j)])
                : 0.0;
            C[static_cast<size_t>(i * N + j)] =
                static_cast<float>(static_cast<double>(alpha) * acc +
                                   static_cast<double>(beta) * prev);
        }
    }
    return C;
}

inline std::vector<int32_t> ref_gemm_i8(const std::vector<int8_t>& A,
                                        const std::vector<int8_t>& B,
                                        int64_t M, int64_t N, int64_t K,
                                        bool transA, bool transB) {
    std::vector<int32_t> C(static_cast<size_t>(M * N), 0);
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            int32_t acc = 0;
            for (int64_t k = 0; k < K; ++k) {
                const int32_t a = transA ? A[static_cast<size_t>(k * M + i)]
                                         : A[static_cast<size_t>(i * K + k)];
                const int32_t b = transB ? B[static_cast<size_t>(j * K + k)]
                                         : B[static_cast<size_t>(k * N + j)];
                acc += a * b;
            }
            C[static_cast<size_t>(i * N + j)] = acc;
        }
    }
    return C;
}

}  // namespace asckit::test
