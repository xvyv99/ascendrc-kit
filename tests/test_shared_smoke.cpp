#include <cstdio>
#include "asckit/asckit.hpp"

int main() {
    asckit::Context ctx;
    constexpr int64_t n = 1024;
    asckit::DeviceBuffer<float>      src(n);
    asckit::DeviceBuffer<aclFloat16> dst(n);
    asckit::check(asckit_core_cast(ctx.get(), src.data(), ACL_FLOAT, dst.data(), ACL_FLOAT16, n),
                  ctx.get(), "asckit_core_cast");
    ctx.sync();
    std::printf("shared smoke OK\n");
    return 0;
}
