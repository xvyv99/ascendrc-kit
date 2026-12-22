#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "asckit/asckit.h"
#include "harness/buffer.hpp"
#include "harness/compare.hpp"
#include "harness/data_gen.hpp"
#include "harness/test_env.hpp"

using asckit::test::AsckitFixture;

namespace {

// Explicitly covers tiny tails, non-16/32/128 multiples, tile boundaries (8192),
// and the legacy CastI32ToF32Custom failure threshold (262144).
const std::vector<int64_t> kCastSizes = {
    1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 113, 127, 128, 129,
    255, 256, 4096, 8191, 8192, 8193, 16385, 262144, 300000
};

class CastSizeTest : public asckit::test::AsckitFixture,
                     public ::testing::WithParamInterface<int64_t> {};

}  // namespace

TEST_P(CastSizeTest, F32ToF16) {
    const int64_t n = GetParam();
    auto hx = asckit::test::gen_uniform_f32(static_cast<size_t>(n), -100.0f, 100.0f, 101);
    std::vector<float> ref(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        ref[static_cast<size_t>(i)] = aclFloat16ToFloat(aclFloatToFloat16(hx[static_cast<size_t>(i)]));
    }

    asckit::test::GuardedBuffer<float>      d_src(static_cast<size_t>(n));
    asckit::test::GuardedBuffer<aclFloat16> d_dst(static_cast<size_t>(n));
    d_src.upload(hx);

    ASSERT_EQ(asckit_core_cast(ctx(), d_src.data(), ACL_FLOAT, d_dst.data(), ACL_FLOAT16, n), ASCKIT_OK);
    sync();
    d_dst.check_guards();

    auto ho_h = d_dst.download();
    std::vector<float> ho(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        ho[static_cast<size_t>(i)] = aclFloat16ToFloat(ho_h[static_cast<size_t>(i)]);
    }
    asckit::test::expect_allclose(ref.data(), ho.data(), static_cast<size_t>(n), 1e-3, 2e-3, "f32->f16");
}

TEST_P(CastSizeTest, F16ToF32) {
    const int64_t n = GetParam();
    auto hx = asckit::test::gen_uniform_f16(static_cast<size_t>(n), -100.0f, 100.0f, 102);
    std::vector<float> ref(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        ref[static_cast<size_t>(i)] = aclFloat16ToFloat(hx[static_cast<size_t>(i)]);
    }

    asckit::test::GuardedBuffer<aclFloat16> d_src(static_cast<size_t>(n));
    asckit::test::GuardedBuffer<float>      d_dst(static_cast<size_t>(n));
    d_src.upload(hx);

    ASSERT_EQ(asckit_core_cast(ctx(), d_src.data(), ACL_FLOAT16, d_dst.data(), ACL_FLOAT, n), ASCKIT_OK);
    sync();
    d_dst.check_guards();

    auto ho = d_dst.download();
    asckit::test::expect_allclose(ref.data(), ho.data(), static_cast<size_t>(n), 0.0, 0.0, "f16->f32");
}

TEST_P(CastSizeTest, F32ToBf16AndBack) {
    const int64_t n = GetParam();
    auto hx = asckit::test::gen_uniform_f32(static_cast<size_t>(n), -100.0f, 100.0f, 103);
    std::vector<float> ref(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        ref[static_cast<size_t>(i)] = asckit::test::bf16_to_float(
            asckit::test::float_to_bf16_rne(hx[static_cast<size_t>(i)]));
    }

    asckit::test::GuardedBuffer<float>    d_src(static_cast<size_t>(n));
    asckit::test::GuardedBuffer<uint16_t> d_bf(static_cast<size_t>(n));
    asckit::test::GuardedBuffer<float>    d_out(static_cast<size_t>(n));
    d_src.upload(hx);

    ASSERT_EQ(asckit_core_cast(ctx(), d_src.data(), ACL_FLOAT, d_bf.data(), ACL_BF16, n), ASCKIT_OK);
    ASSERT_EQ(asckit_core_cast(ctx(), d_bf.data(), ACL_BF16, d_out.data(), ACL_FLOAT, n), ASCKIT_OK);
    sync();
    d_bf.check_guards();
    d_out.check_guards();

    auto ho = d_out.download();
    asckit::test::expect_allclose(ref.data(), ho.data(), static_cast<size_t>(n), 1e-2, 1e-2, "f32->bf16->f32");
}

TEST_P(CastSizeTest, I32ToF32) {
    const int64_t n = GetParam();
    auto hx = asckit::test::gen_uniform_i32(static_cast<size_t>(n), -100000, 100000, 104);
    std::vector<float> ref(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        ref[static_cast<size_t>(i)] = static_cast<float>(hx[static_cast<size_t>(i)]);
    }

    asckit::test::GuardedBuffer<int32_t> d_src(static_cast<size_t>(n));
    asckit::test::GuardedBuffer<float>   d_dst(static_cast<size_t>(n));
    d_src.upload(hx);

    ASSERT_EQ(asckit_core_cast(ctx(), d_src.data(), ACL_INT32, d_dst.data(), ACL_FLOAT, n), ASCKIT_OK);
    sync();
    d_dst.check_guards();

    auto ho = d_dst.download();
    asckit::test::expect_allclose(ref.data(), ho.data(), static_cast<size_t>(n), 0.0, 0.0, "i32->f32");
}

TEST_P(CastSizeTest, F32ToI32) {
    const int64_t n = GetParam();
    auto hx = asckit::test::gen_uniform_f32(static_cast<size_t>(n), -10000.0f, 10000.0f, 105);
    std::vector<int32_t> ref(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        ref[static_cast<size_t>(i)] = static_cast<int32_t>(std::rint(hx[static_cast<size_t>(i)]));
    }

    asckit::test::GuardedBuffer<float>   d_src(static_cast<size_t>(n));
    asckit::test::GuardedBuffer<int32_t> d_dst(static_cast<size_t>(n));
    d_src.upload(hx);

    ASSERT_EQ(asckit_core_cast(ctx(), d_src.data(), ACL_FLOAT, d_dst.data(), ACL_INT32, n), ASCKIT_OK);
    sync();
    d_dst.check_guards();

    auto ho = d_dst.download();
    asckit::test::expect_allclose(ref.data(), ho.data(), static_cast<size_t>(n), 0.0, 0.0, "f32->i32");
}

TEST_P(CastSizeTest, F16ToI8) {
    const int64_t n = GetParam();
    auto hx = asckit::test::gen_uniform_f16(static_cast<size_t>(n), -127.0f, 127.0f, 106);
    std::vector<int8_t> ref(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        float v = std::rint(aclFloat16ToFloat(hx[static_cast<size_t>(i)]));
        if (v < -128.0f) v = -128.0f;
        if (v >  127.0f) v =  127.0f;
        ref[static_cast<size_t>(i)] = static_cast<int8_t>(v);
    }

    asckit::test::GuardedBuffer<aclFloat16> d_src(static_cast<size_t>(n));
    asckit::test::GuardedBuffer<int8_t>     d_dst(static_cast<size_t>(n));
    d_src.upload(hx);

    ASSERT_EQ(asckit_core_cast(ctx(), d_src.data(), ACL_FLOAT16, d_dst.data(), ACL_INT8, n), ASCKIT_OK);
    sync();
    d_dst.check_guards();

    auto ho = d_dst.download();
    asckit::test::expect_allclose(ref.data(), ho.data(), static_cast<size_t>(n), 0.0, 0.0, "f16->i8");
}

TEST_P(CastSizeTest, I8ToF16) {
    const int64_t n = GetParam();
    auto hx = asckit::test::gen_uniform_i8(static_cast<size_t>(n), -128, 127, 107);
    std::vector<float> ref(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        ref[static_cast<size_t>(i)] = static_cast<float>(hx[static_cast<size_t>(i)]);
    }

    asckit::test::GuardedBuffer<int8_t>     d_src(static_cast<size_t>(n));
    asckit::test::GuardedBuffer<aclFloat16> d_dst(static_cast<size_t>(n));
    d_src.upload(hx);

    ASSERT_EQ(asckit_core_cast(ctx(), d_src.data(), ACL_INT8, d_dst.data(), ACL_FLOAT16, n), ASCKIT_OK);
    sync();
    d_dst.check_guards();

    auto ho_h = d_dst.download();
    std::vector<float> ho(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        ho[static_cast<size_t>(i)] = aclFloat16ToFloat(ho_h[static_cast<size_t>(i)]);
    }
    asckit::test::expect_allclose(ref.data(), ho.data(), static_cast<size_t>(n), 0.0, 0.0, "i8->f16");
}

TEST_P(CastSizeTest, CopyBytes) {
    const size_t nbytes = static_cast<size_t>(GetParam());
    auto hx = asckit::test::gen_uniform_bytes(nbytes, 108);

    asckit::test::GuardedBuffer<uint8_t> d_src(nbytes);
    asckit::test::GuardedBuffer<uint8_t> d_dst(nbytes);
    d_src.upload(hx);

    ASSERT_EQ(asckit_core_copy(ctx(), d_src.data(), d_dst.data(), nbytes), ASCKIT_OK);
    sync();
    d_dst.check_guards();

    auto ho = d_dst.download();
    ASSERT_EQ(ho, hx);
}

INSTANTIATE_TEST_SUITE_P(AllSizes, CastSizeTest, ::testing::ValuesIn(kCastSizes));

TEST_F(AsckitFixture, CastTensorView) {
    constexpr int64_t n0 = 37, n1 = 19;
    constexpr int64_t n  = n0 * n1;
    auto hx = asckit::test::gen_uniform_f32(static_cast<size_t>(n), -10.0f, 10.0f, 201);

    asckit::test::GuardedBuffer<float>      d_src(static_cast<size_t>(n));
    asckit::test::GuardedBuffer<aclFloat16> d_dst(static_cast<size_t>(n));
    d_src.upload(hx);

    asckit_tensor_t ts = asckit_make_tensor_2d(d_src.data(), ACL_FLOAT, n0, n1);
    asckit_tensor_t td = asckit_make_tensor_2d(d_dst.data(), ACL_FLOAT16, n0, n1);
    ASSERT_EQ(asckit_core_cast_tensor(ctx(), &ts, &td), ASCKIT_OK);
    sync();
    d_dst.check_guards();

    auto ho = d_dst.download();
    for (int64_t i = 0; i < n; ++i) {
        EXPECT_NEAR(aclFloat16ToFloat(ho[static_cast<size_t>(i)]),
                    aclFloat16ToFloat(aclFloatToFloat16(hx[static_cast<size_t>(i)])),
                    1e-3);
    }

    // Mismatched shape must be rejected.
    asckit_tensor_t bad = asckit_make_tensor_2d(d_dst.data(), ACL_FLOAT16, n0 + 1, n1);
    EXPECT_EQ(asckit_core_cast_tensor(ctx(), &ts, &bad), ASCKIT_ERR_INVALID_ARG);
}
