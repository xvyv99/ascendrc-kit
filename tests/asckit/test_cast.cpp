#include <cstring>

#include "common.hpp"

TEST_F(AsckitTest, F32ToF16) {
    int n = 256;
    auto src = random_float_data(n);
    std::vector<aclFloat16> dst(n);
    ASSERT_EQ(asckit_cast_f32_f16(src.data(), dst.data(), n), ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    auto back = fp16_to_fp32(dst);
    auto c = compare_results(src.data(), back.data(), n, 1e-3);
    printf("[%s] F32→F16 n=%d max_err=%.2e\n", c.passed(1e-3) ? "PASS" : "FAIL",
           n, c.max_error);
    EXPECT_TRUE(c.passed(1e-3));
}
TEST_F(AsckitTest, Cast_NullSrc) {
    aclFloat16 dst;
    EXPECT_NE(asckit_cast_f32_f16(nullptr, &dst, 1), ACL_SUCCESS);
}
TEST_F(AsckitTest, Cast_NullDst) {
    float src = 1.0f;
    EXPECT_NE(asckit_cast_f32_f16(&src, nullptr, 1), ACL_SUCCESS);
}
TEST_F(AsckitTest, I32ToF32) {
    int n = 256;
    std::vector<int32_t> src(n);
    for (int i = 0; i < n; i++) src[i] = i - 128;
    std::vector<float> dst(n);
    ASSERT_EQ(asckit_cast_i32_f32(src.data(), dst.data(), n), ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    for (int i = 0; i < n; i++) EXPECT_FLOAT_EQ(dst[i], (float)src[i]);
}
TEST_F(AsckitTest, I32ToF32_Small) {
    int n = 32;
    int32_t src[32];
    float dst[32];
    for (int i = 0; i < n; i++) src[i] = (i % 200) - 100;
    ASSERT_EQ(asckit_cast_i32_f32(src, dst, n), ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    for (int i = 0; i < n; i++) EXPECT_FLOAT_EQ(dst[i], (float)src[i]);
}
TEST_F(AsckitTest, I32ToF32_Big) {
    int n = 4096;
    std::vector<int32_t> src(n);
    for (int i = 0; i < n; i++) src[i] = (i % 10000) - 5000;
    std::vector<float> dst(n);
    ASSERT_EQ(asckit_cast_i32_f32(src.data(), dst.data(), n), ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    int e = 0;
    float Em = 0;
    for (int i = 0; i < n; i++) {
        float d = dst[i] - (float)src[i];
        if (d < 0) d = -d;
        if (d > Em) Em = d;
        if (d > 1e-5 && e++ < 1) printf("  [%d] err=%.2e\n", i, d);
    }
    printf("[%s] I32→F32 n=%d max_err=%.2e errors=%d\n", e ? "FAIL" : "PASS", n,
           Em, e);
    EXPECT_EQ(e, 0);
}
TEST_F(AsckitTest, F16ToI8) {
    int n = 256;
    std::vector<aclFloat16> src(n);
    for (int i = 0; i < n; i++)
        src[i] = aclFloatToFloat16((float)((i % 255) - 127));
    int8_t dst[256] = {};
    ASSERT_EQ(asckit_cast_f16_i8(src.data(), dst, n), ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    int e = 0;
    for (int i = 0; i < n && e < 5; i++)
        if (dst[i] != (int8_t)roundf(aclFloat16ToFloat(src[i]))) {
            printf("  [%d] %d != %d\n", i, dst[i],
                   (int8_t)roundf(aclFloat16ToFloat(src[i])));
            e++;
        }
    EXPECT_EQ(e, 0);
}
TEST_F(AsckitTest, F16ToI8_RoundTrip) {
    int n = 256;
    int8_t orig[256];
    for (int i = 0; i < n; i++) orig[i] = (i % 200) - 100;
    aclFloat16 tmp[256];
    for (int i = 0; i < n; i++) tmp[i] = aclFloatToFloat16((float)orig[i]);
    int8_t back[256];
    ASSERT_EQ(asckit_cast_f16_i8(tmp, back, n), ACL_SUCCESS);
    ASSERT_EQ(asckit_sync(), ACL_SUCCESS);
    int e = 0;
    for (int i = 0; i < n && e < 5; i++)
        if (back[i] != orig[i]) {
            printf("  [%d] %d != %d\n", i, back[i], orig[i]);
            e++;
        }
    EXPECT_EQ(e, 0);
}
