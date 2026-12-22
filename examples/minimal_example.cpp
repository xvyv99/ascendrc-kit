#include <cstdio>
#include <vector>
#include "asckit/asckit.hpp"

int main() {
    asckit::Context ctx;
    constexpr int64_t n = 257;  // intentionally unaligned

    std::vector<float> host_in(n);
    for (int64_t i = 0; i < n; ++i) {
        host_in[static_cast<size_t>(i)] = static_cast<float>(i) * 0.25f;
    }

    asckit::DeviceBuffer<float>      d_f32(n);
    asckit::DeviceBuffer<aclFloat16> d_f16(n);
    asckit::DeviceBuffer<float>      d_out(n);

    aclrtMemcpy(d_f32.data(), d_f32.bytes(), host_in.data(), d_f32.bytes(), ACL_MEMCPY_HOST_TO_DEVICE);
    asckit::check(asckit_core_cast(ctx.get(), d_f32.data(), ACL_FLOAT, d_f16.data(), ACL_FLOAT16, n), ctx.get());
    asckit::check(asckit_core_cast(ctx.get(), d_f16.data(), ACL_FLOAT16, d_out.data(), ACL_FLOAT, n), ctx.get());
    ctx.sync();

    std::vector<float> host_out(n);
    aclrtMemcpy(host_out.data(), d_out.bytes(), d_out.data(), d_out.bytes(), ACL_MEMCPY_DEVICE_TO_HOST);

    std::printf("asckit minimal example: host_out[0]=%.2f host_out[%lld]=%.2f\n",
                host_out[0], static_cast<long long>(n - 1), host_out[n - 1]);
    return 0;
}
