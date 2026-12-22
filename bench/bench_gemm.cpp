#include <cstdio>
#include <cstring>
#include <vector>
#include "bench_common.hpp"

namespace {

static constexpr double kPeakFp16Tflops = 9.94;
static constexpr double kPeakI8Tops     = 19.87;

void print_compute_row(const char* name, int64_t M, int64_t N, int64_t K,
                       double peak_t, const char* unit,
                       const asckit::bench::BenchResult& r, bool csv) {
    const double ops  = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    const double tops = (ops / 1e12) / (r.p50_ms / 1e3);
    const double pct  = (tops / peak_t) * 100.0;
    if (csv) {
        std::printf("%s,%lld,%lld,%lld,%.4f,%.4f,%.4f,%.3f,%.1f\n",
                    name, (long long)M, (long long)N, (long long)K,
                    r.min_ms, r.p50_ms, r.p95_ms, tops, pct);
    } else {
        std::printf("%-20s %4lldx%-4lldx%-4lld min=%7.4f ms  p50=%7.4f ms  %6.3f %s (%5.1f%%)\n",
                    name, (long long)M, (long long)N, (long long)K,
                    r.min_ms, r.p50_ms, tops, unit, pct);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool csv = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--csv") == 0) csv = true;
    }

    asckit::Context ctx;
    if (csv) {
        std::printf("op,M,N,K,min_ms,p50_ms,p95_ms,tflops_or_tops,pct_of_peak\n");
    }

    struct Shape { int64_t M, N, K; };
    const std::vector<Shape> gemm_shapes = {
        { 512,  512,  512  },
        { 1024, 1024, 1024 },
        { 128,  1024, 1024 },   // Qwen3-0.6B prefill Q/O
        { 128,  3072, 1024 },   // Qwen3-0.6B prefill FFN gate/up
        { 512,  3072, 1024 },   // Qwen3-0.6B pp=512 FFN gate/up
    };

    for (const auto& s : gemm_shapes) {
        asckit::DeviceBuffer<aclFloat16> dA(static_cast<size_t>(s.M * s.K));
        asckit::DeviceBuffer<aclFloat16> dB(static_cast<size_t>(s.K * s.N));
        asckit::DeviceBuffer<aclFloat16> dCf16(static_cast<size_t>(s.M * s.N));
        asckit::DeviceBuffer<float>      dCf32(static_cast<size_t>(s.M * s.N));
        asckit::DeviceBuffer<int8_t>     dAi8(static_cast<size_t>(s.M * s.K));
        asckit::DeviceBuffer<int8_t>     dBi8(static_cast<size_t>(s.K * s.N));
        asckit::DeviceBuffer<int32_t>    dCi32(static_cast<size_t>(s.M * s.N));

        auto r1 = asckit::bench::run_bench(ctx.get(), [&]() {
            return asckit_core_gemm_f16(ctx.get(), s.M, s.N, s.K, dA.data(), ASCKIT_NO_TRANS,
                                        dB.data(), ASCKIT_TRANS, dCf16.data(), ACL_FLOAT16, 1.0f, 0.0f);
        }, 3, 15);
        print_compute_row("gemm_f16_f16_NT", s.M, s.N, s.K, kPeakFp16Tflops, "TFLOPS", r1, csv);

        auto r2 = asckit::bench::run_bench(ctx.get(), [&]() {
            return asckit_core_gemm_f16(ctx.get(), s.M, s.N, s.K, dA.data(), ASCKIT_NO_TRANS,
                                        dB.data(), ASCKIT_TRANS, dCf32.data(), ACL_FLOAT, 1.0f, 0.0f);
        }, 3, 15);
        print_compute_row("gemm_f16_f32_NT", s.M, s.N, s.K, kPeakFp16Tflops, "TFLOPS", r2, csv);

        auto r3 = asckit::bench::run_bench(ctx.get(), [&]() {
            return asckit_core_gemm_i8(ctx.get(), s.M, s.N, s.K, dAi8.data(), ASCKIT_NO_TRANS,
                                       dBi8.data(), ASCKIT_TRANS, dCi32.data(), ACL_INT32, 1.0f);
        }, 3, 10);
        print_compute_row("gemm_i8_i32_NT", s.M, s.N, s.K, kPeakI8Tops, "TOPS", r3, csv);

        if (s.K % 32 == 0) {
            asckit::DeviceBuffer<float>      dAf32(static_cast<size_t>(s.M * s.K));
            asckit::DeviceBuffer<int8_t>     dQs(static_cast<size_t>(s.N * s.K));
            asckit::DeviceBuffer<aclFloat16> dSc(static_cast<size_t>(s.N * (s.K / 32)));
            auto rq8 = asckit::bench::run_bench(ctx.get(), [&]() {
                return asckit_quant_gemm_q8_planar(ctx.get(), s.M, s.N, s.K, dAf32.data(), dQs.data(), dSc.data(), dCf32.data());
            }, 2, 6);
            print_compute_row("gemm_q8_f32_NT", s.M, s.N, s.K, kPeakFp16Tflops, "TFLOPS", rq8, csv);
        }
    }

    // Decode bandwidth benchmarks (Qwen3-0.6B shapes, M=1).
    const std::vector<Shape> decode_shapes = {
        { 1, 1024, 1024 },
        { 1, 3072, 1024 },
    };
    for (const auto& s : decode_shapes) {
        asckit::DeviceBuffer<float>      dA(static_cast<size_t>(s.M * s.K));
        asckit::DeviceBuffer<aclFloat16> dBf16(static_cast<size_t>(s.N * s.K));
        asckit::DeviceBuffer<int8_t>     dQs(static_cast<size_t>(s.N * s.K));
        asckit::DeviceBuffer<aclFloat16> dSc(static_cast<size_t>(s.N * (s.K / 32)));
        asckit::DeviceBuffer<float>      dC(static_cast<size_t>(s.M * s.N));

        auto rf = asckit::bench::run_bench(ctx.get(), [&]() {
            return asckit_core_gemv_f16(ctx.get(), s.M, s.N, s.K, dA.data(), dBf16.data(), dC.data());
        }, 3, 15);
        asckit::bench::print_bw_row("gemv_f16_decode", s.N * s.K,
                                    static_cast<double>(s.N * s.K * 2), rf, csv);

        auto rq = asckit::bench::run_bench(ctx.get(), [&]() {
            return asckit_quant_gemm_q8_planar(ctx.get(), s.M, s.N, s.K, dA.data(), dQs.data(), dSc.data(), dC.data());
        }, 3, 15);
        asckit::bench::print_bw_row("gemv_q8_decode", s.N * s.K,
                                    static_cast<double>(s.N * s.K + s.N * (s.K / 32) * 2), rq, csv);
    }

    return 0;
}
