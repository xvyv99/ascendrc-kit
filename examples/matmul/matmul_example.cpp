// matmul_example.cpp — FP16×FP16→FP32 matrix multiply via asckit
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "asckit.h"

int main() {
    // A[M×K] × B[K×N] = C[M×N]
    int M = 4, K = 8, N = 4;

    // Input matrices (FP32 values, will be converted to FP16 by asckit)
    std::vector<float> A_f32 = {
        1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,
        9.0f,  10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f,
        17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f,
        25.0f, 26.0f, 27.0f, 28.0f, 29.0f, 30.0f, 31.0f, 32.0f,
    };
    std::vector<float> B_f32 = {
        1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
    };

    // Convert FP32 → FP16
    std::vector<aclFloat16> A_f16(A_f32.size());
    std::vector<aclFloat16> B_f16(B_f32.size());
    for (size_t i = 0; i < A_f32.size(); i++)
        A_f16[i] = aclFloatToFloat16(A_f32[i]);
    for (size_t i = 0; i < B_f32.size(); i++)
        B_f16[i] = aclFloatToFloat16(B_f32[i]);

    // Init asckit
    aclError ret = asckit_init();
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "asckit_init failed: %d\n", ret);
        return 1;
    }

    std::vector<float> C(M * N, 0.0f);

    // C = A × B  (FP16 input, FP32 output)
    ret = asckit_matmul_f16_f32(M, N, K, A_f16.data(), ASCKIT_NO_TRANS,
                                B_f16.data(), ASCKIT_NO_TRANS, C.data(), 1.0f,
                                0.0f);
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "asckit_matmul_f16_f32 failed: %d\n", ret);
        asckit_fini();
        return 1;
    }
    asckit_sync();

    // Print results
    printf("A[%d×%d] × B[%d×%d] = C[%d×%d]\n\n", M, K, K, N, M, N);
    for (int i = 0; i < M; i++) {
        printf("  C[%d] = [", i);
        for (int j = 0; j < N; j++) printf(" %8.2f", C[i * N + j]);
        printf(" ]\n");
    }

    asckit_fini();
    return 0;
}
