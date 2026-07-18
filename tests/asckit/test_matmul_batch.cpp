#include "common.hpp"

TEST_F(AsckitTest, B4x32) { check_batch(4, 32, 32, 32, 0, 0, "B4x32"); }
TEST_F(AsckitTest, B1x128) { check_batch(1, 128, 128, 128, 0, 0, "B1x128"); }
TEST_F(AsckitTest, B8x64) { check_batch(8, 64, 64, 64, 0, 0, "B8x64"); }
TEST_F(AsckitTest, B16x16) { check_batch(16, 16, 16, 16, 0, 0, "B16x16"); }
TEST_F(AsckitTest, B32x8) { check_batch(32, 8, 8, 8, 0, 0, "B32x8"); }
TEST_F(AsckitTest, TransA) { check_batch(8, 16, 32, 16, 1, 0, "TransA"); }
TEST_F(AsckitTest, TransB) { check_batch(4, 32, 64, 16, 0, 1, "TransB"); }
TEST_F(AsckitTest, TransAB) {
    check_batch(4, 32, 32, 32, 1, 1, "TransAB", 5e-2);
}
TEST_F(AsckitTest, K1) { check_batch(4, 32, 1, 32, 0, 0, "K=1"); }
TEST_F(AsckitTest, LargeK) {
    check_batch(4, 32, 512, 32, 0, 0, "LargeK", 5e-2);
}
TEST_F(AsckitTest, RectBatch) {
    check_batch(4, 64, 128, 32, 0, 0, "RectBatch");
}
TEST_F(AsckitTest, OddDims) { check_batch(3, 17, 23, 11, 0, 0, "OddDims"); }
TEST_F(AsckitTest, LLama_MHA) {
    check_batch(4, 128, 128, 4096, 0, 0, "LLamaMHA");
}
TEST_F(AsckitTest, LLama_MHA4) {
    check_batch(4, 128, 4, 4096, 0, 0, "LLamaMHA4");
}
TEST_F(AsckitTest, LLama_FFN_Batch) {
    check_batch(4, 4096, 4096, 14336, 0, 0, "LLamaFFN", 2e-1);
}
TEST_F(AsckitTest, BatchZero) {
    aclFloat16 A[32], Bv[32];
    float C[32];
    EXPECT_NE(asckit_matmul_batch_f16_f32(0, 4, 4, 4, A, 0, Bv, 0, C, 1.f, 0.f),
              ACL_SUCCESS);
}
