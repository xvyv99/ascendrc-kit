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
        std::printf("op,n,min_ms,p50_ms,p95_ms,gbs,pct_of_33gbs\n");
    }

    // Qwen3-0.6B shapes: hidden=1024, ff=3072, n_head=16, head_dim=128, pp=128, ctx=512
    const int64_t pp = 128, H = 1024, FF = 3072, nH = 16, D = 128, seq = 512, V = 151936;
    const int64_t n_act = pp * H;
    const int64_t n_ff  = pp * FF;

    asckit::DeviceBuffer<float> dX(static_cast<size_t>(n_ff));
    asckit::DeviceBuffer<float> dY(static_cast<size_t>(n_ff));
    asckit::DeviceBuffer<float> dZ(static_cast<size_t>(n_ff));
    asckit::DeviceBuffer<float> dW(static_cast<size_t>(H));
    asckit::DeviceBuffer<float> dM(static_cast<size_t>(nH * pp * seq));
    asckit::DeviceBuffer<float> dQ(static_cast<size_t>(nH * D * pp));
    asckit::DeviceBuffer<float> dQo(static_cast<size_t>(nH * D * pp));
    asckit::DeviceBuffer<int32_t> dPos(static_cast<size_t>(pp));
    asckit::DeviceBuffer<float> dSmIn(static_cast<size_t>(nH * pp * seq));
    asckit::DeviceBuffer<float> dSmOut(static_cast<size_t>(nH * pp * seq));
    asckit::DeviceBuffer<aclFloat16> dEmb(static_cast<size_t>(1024 * H));
    asckit::DeviceBuffer<aclFloat16> dEmbOut(static_cast<size_t>(pp * H));
    asckit::DeviceBuffer<int32_t> dIdx(static_cast<size_t>(pp));
    asckit::DeviceBuffer<float> dKvSrc(static_cast<size_t>(pp * 8 * D));
    asckit::DeviceBuffer<float> dKvDst(static_cast<size_t>(seq * 8 * D));
    (void)V;

    // 1. ewise add 128x1024 (2R + 1W)
    auto r_add = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_core_ewise(ctx.get(), ASCKIT_EWISE_ADD, ACL_FLOAT,
                                   dX.data(), dY.data(), dZ.data(), pp, H, pp, H);
    });
    asckit::bench::print_bw_row("ewise_add_128x1024", n_act, double(n_act * 4 * 3), r_add, csv);

    // 2. swiglu 128x3072 (2R + 1W)
    auto r_glu = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_core_glu(ctx.get(), ASCKIT_GLU_SWIGLU, ACL_FLOAT,
                          dX.data(), dY.data(), dZ.data(), n_ff);
    });
    asckit::bench::print_bw_row("swiglu_128x3072", n_ff, double(n_ff * 4 * 3), r_glu, csv);

    // 3. rms_norm 128x1024 & 1x1024 (1R + 1W + W)
    auto r_rmsp = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_core_rms_norm_f32(ctx.get(), pp, H, dX.data(), dW.data(), dZ.data(), 1e-6f);
    });
    asckit::bench::print_bw_row("rms_128x1024", n_act, double(n_act * 4 * 2 + H * 4), r_rmsp, csv);

    auto r_rmsd = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_core_rms_norm_f32(ctx.get(), 1, H, dX.data(), dW.data(), dZ.data(), 1e-6f);
    });
    asckit::bench::print_bw_row("rms_1x1024", H, double(H * 4 * 3), r_rmsd, csv);

    // 4. add_rms_norm 128x1024 (2R + 2W)
    auto r_armsp = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_llm_add_rms_norm_f32(ctx.get(), pp, H, dX.data(), dY.data(), dW.data(),
                                       dZ.data(), dY.data(), 1e-6f);
    });
    asckit::bench::print_bw_row("add_rms_128x1024", n_act, double(n_act * 4 * 4 + H * 4), r_armsp, csv);

    // 5. rope neox 128x16x128 and decode 128x16x1 (1R + 1W)
    auto r_rope_p = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_llm_rope_f32(ctx.get(), dQ.data(), dPos.data(), nullptr, dQo.data(),
                               D, nH, pp, D, ASCKIT_ROPE_NEOX, 4096, 1000000.0f,
                               1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    });
    asckit::bench::print_bw_row("rope_16x128x128", pp * nH * D, double(pp * nH * D * 4 * 2), r_rope_p, csv);

    auto r_rope_d = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_llm_rope_f32(ctx.get(), dQ.data(), dPos.data(), nullptr, dQo.data(),
                               D, nH, 1, D, ASCKIT_ROPE_NEOX, 4096, 1000000.0f,
                               1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    });
    asckit::bench::print_bw_row("rope_16x128x1", nH * D, double(nH * D * 4 * 2), r_rope_d, csv);

    // 6. softmax 16*128 x 512 with mask and 16 x 512 (2R + 1W)
    const int64_t sm_rows = nH * pp;
    auto r_smp = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_core_softmax_f32(ctx.get(), sm_rows, seq, dSmIn.data(),
                                  dM.data(), ACL_FLOAT, pp, dSmOut.data(), 0.0883883f);
    });
    asckit::bench::print_bw_row("sm_2048x512_m", sm_rows * seq, double(sm_rows * seq * 4 * 3), r_smp, csv);

    auto r_smd = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_core_softmax_f32(ctx.get(), nH, seq, dSmIn.data(),
                                  dM.data(), ACL_FLOAT, 1, dSmOut.data(), 0.0883883f);
    });
    asckit::bench::print_bw_row("sm_16x512_m", nH * seq, double(nH * seq * 4 * 2 + seq * 4), r_smd, csv);

    // 7. get_rows f16 128 x 1024 and set_rows f32 128 x 1024
    auto r_gr = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_core_get_rows(ctx.get(), ACL_FLOAT16, dEmb.data(), 1024, H,
                               dIdx.data(), ACL_INT32, pp, dEmbOut.data());
    });
    asckit::bench::print_bw_row("get_rows_128x1024", pp * H, double(pp * H * 2 * 2), r_gr, csv);

    auto r_sr = asckit::bench::run_bench(ctx.get(), [&]() {
        return asckit_core_set_rows(ctx.get(), ACL_FLOAT, dKvSrc.data(),
                               dIdx.data(), ACL_INT32, pp, dKvDst.data(), seq, 8 * D);
    });
    asckit::bench::print_bw_row("set_rows_128x1024", pp * 8 * D, double(pp * 8 * D * 4 * 2), r_sr, csv);

    return 0;
}
