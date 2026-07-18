#include "common.hpp"

TEST_F(AsckitTest, InitFini) {
    ASSERT_EQ(asckit_fini(), ACL_SUCCESS);
    ASSERT_EQ(asckit_init(), ACL_SUCCESS);
}

TEST_F(AsckitTest, DoubleInit) {
    ASSERT_EQ(asckit_init(), ACL_SUCCESS);
    ASSERT_EQ(asckit_init(), ACL_SUCCESS);
}
