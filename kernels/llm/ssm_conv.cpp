#include "kernel_operator.h"
#include "abi_params.h"

namespace {

// Causal 1D depthwise convolution (GGML_OP_SSM_CONV, FP32):
//   sx:  [ncs, d_inner, n_s]   where ncs = d_conv - 1 + n_t
//   c:   [d_conv, d_inner]
//   dst: [d_inner, n_t, n_s]
//   dst[r, t, s] = sum_{k=0}^{d_conv-1} sx[t + k, r, s] * c[k, r]
//
// Tiles d_inner (R channels) and n_t (T_TILE tokens) inside UB to stay well under 248 KB
// while converting strided GM loads into coalesced bursts whenever possible.
__aicore__ inline void ssm_conv_f32_impl(const asckit_ssm_conv_params_t& p) {
    const uint32_t d_conv  = p.d_conv;
    const uint32_t d_inner = p.d_inner;
    const uint32_t n_t     = p.n_t;
    const uint32_t n_s     = p.n_s;
    if (d_conv == 0u || d_inner == 0u || n_t == 0u || n_s == 0u) return;

    const uint32_t ncs = d_conv - 1u + n_t;

    AscendC::GlobalTensor<float> gSx, gC, gDst;
    gSx.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.sx)),
                        static_cast<uint64_t>(n_s) * d_inner * ncs);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.c)),
                       static_cast<uint64_t>(d_inner) * d_conv);
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.dst)),
                         static_cast<uint64_t>(n_s) * n_t * d_inner);

    // Fast path for Qwen3.5/Qwen4 standard d_conv == 4 and aligned d_inner.
    if (d_conv == 4u && (n_t == 1u || n_t <= 64u) && d_inner >= 8u) {
        constexpr uint32_t kR = 128u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bC, bSx, bOut;
        pipe.InitBuffer(bC,   kR * 4u * sizeof(float));
        pipe.InitBuffer(bSx,  kR * 68u * sizeof(float));
        pipe.InitBuffer(bOut, kR * 64u * sizeof(float));
        auto ubC   = bC.Get<float>();
        auto ubSx  = bSx.Get<float>();
        auto ubOut = bOut.Get<float>();

        const uint32_t c_len = (ncs + 7u) & ~7u;
        for (uint32_t r0 = 0u; r0 < d_inner; r0 += kR) {
            const uint32_t rn = (d_inner - r0 < kR) ? (d_inner - r0) : kR;
            const uint32_t rn_c_elems = (rn * 4u + 7u) & ~7u;
            AscendC::DataCopy(ubC, gC[static_cast<uint64_t>(r0) * 4u], rn_c_elems);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t s = 0u; s < n_s; ++s) {
                const uint64_t sx_base = (static_cast<uint64_t>(s) * d_inner + r0) * ncs;
                // Bulk load rn * ncs floats as one contiguous burst if possible.
                const uint64_t total_sx = static_cast<uint64_t>(rn) * ncs;
                const uint32_t pad_sx   = static_cast<uint32_t>((total_sx + 7u) & ~7u);
                if (pad_sx <= kR * 68u && (sx_base + pad_sx) <= static_cast<uint64_t>(n_s) * d_inner * ncs) {
                    AscendC::DataCopy(ubSx, gSx[sx_base], pad_sx);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t t = 0u; t < n_t; ++t) {
                        for (uint32_t i = 0u; i < rn; ++i) {
                            const uint32_t co = i * 4u;
                            const uint32_t so = i * ncs + t;
                            const float v = ubSx.GetValue(so)      * ubC.GetValue(co)
                                          + ubSx.GetValue(so + 1u) * ubC.GetValue(co + 1u)
                                          + ubSx.GetValue(so + 2u) * ubC.GetValue(co + 2u)
                                          + ubSx.GetValue(so + 3u) * ubC.GetValue(co + 3u);
                            ubOut.SetValue(i, v);
                        }
                        const uint32_t out_n = (rn + 7u) & ~7u;
                        AscendC::PipeBarrier<PIPE_ALL>();
                        if (rn == out_n) {
                            AscendC::DataCopy(gDst[(static_cast<uint64_t>(s) * n_t + t) * d_inner + r0],
                                              ubOut, rn);
                        } else {
                            for (uint32_t i = 0u; i < rn; ++i) {
                                gDst.SetValue((static_cast<uint64_t>(s) * n_t + t) * d_inner + r0 + i,
                                              ubOut.GetValue(i));
                            }
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                } else {
                    (void)c_len;
                    for (uint32_t t = 0u; t < n_t; ++t) {
                        const uint64_t dst_base = (static_cast<uint64_t>(s) * n_t + t) * d_inner + r0;
                        for (uint32_t i = 0u; i < rn; ++i) {
                            const uint64_t so = sx_base + static_cast<uint64_t>(i) * ncs + t;
                            const uint32_t co = i * 4u;
                            const float v = gSx.GetValue(so)      * ubC.GetValue(co)
                                          + gSx.GetValue(so + 1u) * ubC.GetValue(co + 1u)
                                          + gSx.GetValue(so + 2u) * ubC.GetValue(co + 2u)
                                          + gSx.GetValue(so + 3u) * ubC.GetValue(co + 3u);
                            gDst.SetValue(dst_base + i, v);
                        }
                    }
                }
            }
        }
        return;
    }

    // General path: any d_conv, any n_t, any d_inner.
    for (uint32_t s = 0u; s < n_s; ++s) {
        for (uint32_t t = 0u; t < n_t; ++t) {
            const uint64_t dst_base = (static_cast<uint64_t>(s) * n_t + t) * d_inner;
            for (uint32_t r = 0u; r < d_inner; ++r) {
                const uint64_t sx_base = (static_cast<uint64_t>(s) * d_inner + r) * ncs + t;
                const uint64_t c_base  = static_cast<uint64_t>(r) * d_conv;
                float sum = 0.0f;
                for (uint32_t k = 0u; k < d_conv; ++k) {
                    sum += gSx.GetValue(sx_base + k) * gC.GetValue(c_base + k);
                }
                gDst.SetValue(dst_base + r, sum);
            }
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_ssm_conv_f32(asckit_ssm_conv_params_t p) {
    ssm_conv_f32_impl(p);
}
