#pragma once

#include <algorithm>
#include <cstdio>
#include <vector>
#include "acl/acl_rt.h"
#include "asckit/asckit.hpp"

namespace asckit::bench {

// Measured Ascend 310B1 unified memory bandwidth ceiling (GB/s).
static constexpr double kPeakMemBwGBs = 33.0;

struct BenchResult {
    double min_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
};

template <typename Fn>
inline BenchResult run_bench(asckit_ctx_t ctx, Fn&& fn, int warmup = 5, int iters = 30) {
    aclrtStream stream = asckit_ctx_get_stream(ctx);
    for (int i = 0; i < warmup; ++i) {
        asckit::check(fn(), ctx, "bench warmup");
    }
    asckit::check(asckit_ctx_sync(ctx), ctx, "bench warmup sync");

    aclrtEvent start = nullptr, stop = nullptr;
    aclrtCreateEvent(&start);
    aclrtCreateEvent(&stop);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        aclrtRecordEvent(start, stream);
        asckit::check(fn(), ctx, "bench iter");
        aclrtRecordEvent(stop, stream);
        asckit::check(asckit_ctx_sync(ctx), ctx, "bench sync");
        float ms = 0.0f;
        aclrtEventElapsedTime(&ms, start, stop);
        samples.push_back(static_cast<double>(ms));
    }

    aclrtDestroyEvent(start);
    aclrtDestroyEvent(stop);

    std::sort(samples.begin(), samples.end());
    BenchResult r;
    r.min_ms = samples.front();
    r.p50_ms = samples[samples.size() / 2];
    r.p95_ms = samples[(samples.size() * 95) / 100];
    return r;
}

inline void print_bw_row(const char* name, int64_t n, double bytes_moved,
                         const BenchResult& r, bool csv) {
    const double gbs = (bytes_moved / 1e9) / (r.p50_ms / 1e3);
    const double pct = (gbs / kPeakMemBwGBs) * 100.0;
    if (csv) {
        std::printf("%s,%lld,%.4f,%.4f,%.4f,%.2f,%.1f\n",
                    name, static_cast<long long>(n),
                    r.min_ms, r.p50_ms, r.p95_ms, gbs, pct);
    } else {
        std::printf("%-18s n=%-8lld min=%7.4f ms  p50=%7.4f ms  p95=%7.4f ms  %6.2f GB/s (%5.1f%% of 33 GB/s)\n",
                    name, static_cast<long long>(n),
                    r.min_ms, r.p50_ms, r.p95_ms, gbs, pct);
    }
}

}  // namespace asckit::bench
