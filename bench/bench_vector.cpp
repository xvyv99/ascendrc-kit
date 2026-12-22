#include <cstdio>
#include <cstring>
#include <vector>
#include "bench_common.hpp"

int main(int argc, char** argv) {
    bool csv = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--csv") == 0) csv = true;
    }

    asckit::Context ctx;
    if (csv) {
        std::printf("op,n,min_ms,p50_ms,p95_ms,gbps,pct_of_33gbps\n");
    }

    const std::vector<int64_t> sizes = { 65536, 1048576, 4194304, 16777216 };
    for (int64_t n : sizes) {
        asckit::DeviceBuffer<float>      f32_a(static_cast<size_t>(n));
        asckit::DeviceBuffer<float>      f32_b(static_cast<size_t>(n));
        asckit::DeviceBuffer<aclFloat16> f16_a(static_cast<size_t>(n));

        auto r_copy = asckit::bench::run_bench(ctx.get(), [&]() {
            return asckit_core_copy(ctx.get(), f32_a.data(), f32_b.data(), f32_a.bytes());
        });
        asckit::bench::print_bw_row("copy_bytes", n * 4, 2.0 * static_cast<double>(f32_a.bytes()), r_copy, csv);

        auto r_c1 = asckit::bench::run_bench(ctx.get(), [&]() {
            return asckit_core_cast(ctx.get(), f32_a.data(), ACL_FLOAT, f16_a.data(), ACL_FLOAT16, n);
        });
        asckit::bench::print_bw_row("cast_f32_f16", n, static_cast<double>(n) * (4 + 2), r_c1, csv);

        auto r_c2 = asckit::bench::run_bench(ctx.get(), [&]() {
            return asckit_core_cast(ctx.get(), f16_a.data(), ACL_FLOAT16, f32_a.data(), ACL_FLOAT, n);
        });
        asckit::bench::print_bw_row("cast_f16_f32", n, static_cast<double>(n) * (2 + 4), r_c2, csv);
    }

    return 0;
}
