#pragma once

#include <cmath>
#include <vector>

#include "acl/acl_rt.h"
#include "runtime/context.hpp"
#include "runtime/memory.hpp"

namespace asckit::llm {

// Lazily build and cache a 2 MB [4096, 64] FP32 cos/sin LUT on ctx for NeoX head_dim=128.
inline bool ensure_rope_lut_d128(asckit_ctx_t ctx, float freq_base) {
    constexpr uint32_t kLutRows = 4096u;
    constexpr uint32_t kHalfD   = 64u;
    if (ctx->rope_cos_lut != nullptr && ctx->rope_sin_lut != nullptr &&
        ctx->rope_lut_rows == kLutRows && ctx->rope_lut_hd == kHalfD &&
        ctx->rope_lut_base == freq_base) {
        return true;
    }
    if (ctx->rope_cos_lut != nullptr) {
        asckit::runtime::aligned_free(ctx->rope_cos_lut);
        ctx->rope_cos_lut = nullptr;
    }
    if (ctx->rope_sin_lut != nullptr) {
        asckit::runtime::aligned_free(ctx->rope_sin_lut);
        ctx->rope_sin_lut = nullptr;
    }
    const size_t n_el  = static_cast<size_t>(kLutRows) * kHalfD;
    const size_t bytes = n_el * sizeof(float);
    std::vector<float> h_cos(n_el), h_sin(n_el);
    std::vector<double> inv_f(kHalfD);
    const double theta_scale = std::pow(static_cast<double>(freq_base), -2.0 / 128.0);
    double cur = 1.0;
    for (uint32_t i = 0; i < kHalfD; ++i) {
        inv_f[i] = cur;
        cur *= theta_scale;
    }
    for (uint32_t r = 0; r < kLutRows; ++r) {
        const double rd = static_cast<double>(r);
        float* cr = h_cos.data() + static_cast<size_t>(r) * kHalfD;
        float* sr = h_sin.data() + static_cast<size_t>(r) * kHalfD;
        for (uint32_t i = 0; i < kHalfD; ++i) {
            const double ang = rd * inv_f[i];
            cr[i] = static_cast<float>(std::cos(ang));
            sr[i] = static_cast<float>(std::sin(ang));
        }
    }
    void* d_cos = nullptr;
    void* d_sin = nullptr;
    if (ctx->ensure_device() == ASCKIT_OK &&
        asckit::runtime::aligned_malloc(bytes, 512, &d_cos) == ASCKIT_OK &&
        asckit::runtime::aligned_malloc(bytes, 512, &d_sin) == ASCKIT_OK &&
        aclrtMemcpy(d_cos, bytes, h_cos.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
        aclrtMemcpy(d_sin, bytes, h_sin.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) {
        ctx->rope_cos_lut  = static_cast<float*>(d_cos);
        ctx->rope_sin_lut  = static_cast<float*>(d_sin);
        ctx->rope_lut_rows = kLutRows;
        ctx->rope_lut_hd   = kHalfD;
        ctx->rope_lut_base = freq_base;
        return true;
    }
    if (d_cos != nullptr) asckit::runtime::aligned_free(d_cos);
    if (d_sin != nullptr) asckit::runtime::aligned_free(d_sin);
    ctx->rope_lut_rows = 0;
    return false;
}

}  // namespace asckit::llm
