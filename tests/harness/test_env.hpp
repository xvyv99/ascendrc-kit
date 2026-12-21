#pragma once

#include <gtest/gtest.h>
#include "asckit/asckit.hpp"

namespace asckit::test {

class AsckitEnv : public ::testing::Environment {
public:
    void SetUp() override {
        asckit_ctx_desc_t desc = asckit_ctx_desc_default();
        desc.device_id            = 0;
        desc.manage_acl_lifecycle = 1;
        ASSERT_EQ(asckit_ctx_create(&desc, &ctx_), ASCKIT_OK);
    }

    void TearDown() override {
        if (ctx_ != nullptr) {
            EXPECT_EQ(asckit_ctx_destroy(ctx_), ASCKIT_OK);
            ctx_ = nullptr;
        }
    }

    static asckit_ctx_t ctx() { return ctx_; }

private:
    static inline asckit_ctx_t ctx_ = nullptr;
};

class AsckitFixture : public ::testing::Test {
protected:
    asckit_ctx_t ctx() const { return AsckitEnv::ctx(); }
    void sync() { ASSERT_EQ(asckit_ctx_sync(ctx()), ASCKIT_OK) << asckit_ctx_get_last_error(ctx()); }
};

inline void ensure_global_env() {
    static bool registered = false;
    if (!registered) {
        ::testing::AddGlobalTestEnvironment(new AsckitEnv());
        registered = true;
    }
}

}  // namespace asckit::test
