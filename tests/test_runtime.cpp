#include <cstdint>
#include <gtest/gtest.h>

#include "acl/acl.h"
#include "asckit/asckit.h"
#include "harness/test_env.hpp"

TEST(RuntimeTest, StatusStringsAreNonEmpty) {
    EXPECT_STREQ(asckit_status_str(ASCKIT_OK), "ASCKIT_OK");
    EXPECT_NE(asckit_status_str(ASCKIT_ERR_INVALID_ARG)[0], '\0');
    EXPECT_NE(asckit_status_str(ASCKIT_ERR_UNSUPPORTED)[0], '\0');
    EXPECT_NE(asckit_status_str(ASCKIT_ERR_OOM)[0], '\0');
    EXPECT_NE(asckit_status_str(ASCKIT_ERR_KERNEL_LOAD)[0], '\0');
    EXPECT_NE(asckit_status_str(ASCKIT_ERR_KERNEL_LAUNCH)[0], '\0');
    EXPECT_NE(asckit_status_str(ASCKIT_ERR_ACL)[0], '\0');
    EXPECT_NE(asckit_status_str(ASCKIT_ERR_NOT_INITIALIZED)[0], '\0');
}

TEST(RuntimeTest, AlignedMallocGuaranteesAlignment) {
    const size_t alignments[] = { 32, 64, 128, 256, 512 };
    for (size_t align : alignments) {
        void* p = nullptr;
        ASSERT_EQ(asckit_malloc(13, align, &p), ASCKIT_OK);
        ASSERT_NE(p, nullptr);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(p) % align, 0u) << "align=" << align;
        EXPECT_EQ(asckit_free(p), ASCKIT_OK);
    }
    EXPECT_EQ(asckit_free(nullptr), ASCKIT_OK);
}

TEST(RuntimeTest, AlignedMallocRejectsBadArgs) {
    void* p = nullptr;
    EXPECT_EQ(asckit_malloc(64, 128, nullptr), ASCKIT_ERR_INVALID_ARG);
    EXPECT_EQ(asckit_malloc(64, 48, &p), ASCKIT_ERR_INVALID_ARG);
}

TEST(RuntimeTest, ContextExternalStreamAndCallerOwnedAcl) {
    aclrtStream stream = nullptr;
    ASSERT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);

    asckit_ctx_desc_t desc = asckit_ctx_desc_default();
    desc.device_id            = 0;
    desc.external_stream      = stream;
    desc.manage_acl_lifecycle = 0;
    desc.workspace_init_bytes = 4096;

    asckit_ctx_t ctx = nullptr;
    ASSERT_EQ(asckit_ctx_create(&desc, &ctx), ASCKIT_OK);
    EXPECT_EQ(asckit_ctx_get_stream(ctx), stream);
    EXPECT_EQ(asckit_ctx_get_device(ctx), 0);
    EXPECT_EQ(asckit_ctx_sync(ctx), ASCKIT_OK);
    EXPECT_EQ(asckit_ctx_destroy(ctx), ASCKIT_OK);

    EXPECT_EQ(aclrtDestroyStream(stream), ACL_SUCCESS);
}

TEST(RuntimeTest, InvalidArgsReturnStructuredErrors) {
    EXPECT_EQ(asckit_ctx_create(nullptr, nullptr), ASCKIT_ERR_INVALID_ARG);
    EXPECT_EQ(asckit_ctx_sync(nullptr), ASCKIT_ERR_INVALID_ARG);
    EXPECT_EQ(asckit_core_cast(nullptr, nullptr, ACL_FLOAT, nullptr, ACL_FLOAT16, 16),
              ASCKIT_ERR_INVALID_ARG);

    asckit_ctx_t ctx = asckit::test::AsckitEnv::ctx();
    EXPECT_EQ(asckit_core_cast(ctx, nullptr, ACL_FLOAT, nullptr, ACL_FLOAT16, 16),
              ASCKIT_ERR_INVALID_ARG);
    EXPECT_NE(asckit_ctx_get_last_error(ctx)[0], '\0');

    uint8_t dummy = 0;
    EXPECT_EQ(asckit_core_cast(ctx, &dummy, ACL_INT8, &dummy, ACL_INT32, 16),
              ASCKIT_ERR_UNSUPPORTED);
    EXPECT_NE(asckit_ctx_get_last_error(ctx)[0], '\0');
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    asckit::test::ensure_global_env();
    return RUN_ALL_TESTS();
}
