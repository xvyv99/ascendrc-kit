#pragma once

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "acl/acl_base.h"

namespace asckit::test {

inline uint16_t float_to_bf16_rne(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu && mant != 0) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    const uint32_t rounding = 0x7FFFu + ((x >> 16) & 1u);
    return static_cast<uint16_t>((x + rounding) >> 16);
}

inline float bf16_to_float(uint16_t b) {
    const uint32_t x = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

inline std::vector<float> gen_uniform_f32(size_t n, float lo = -10.0f, float hi = 10.0f,
                                          uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (auto& v : out) v = dist(rng);
    return out;
}

inline std::vector<aclFloat16> gen_uniform_f16(size_t n, float lo = -10.0f, float hi = 10.0f,
                                               uint32_t seed = 42) {
    auto f = gen_uniform_f32(n, lo, hi, seed);
    std::vector<aclFloat16> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = aclFloatToFloat16(f[i]);
    return out;
}

inline std::vector<uint16_t> gen_uniform_bf16(size_t n, float lo = -10.0f, float hi = 10.0f,
                                              uint32_t seed = 42) {
    auto f = gen_uniform_f32(n, lo, hi, seed);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = float_to_bf16_rne(f[i]);
    return out;
}

inline std::vector<int32_t> gen_uniform_i32(size_t n, int32_t lo = -100000, int32_t hi = 100000,
                                            uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> dist(lo, hi);
    std::vector<int32_t> out(n);
    for (auto& v : out) v = dist(rng);
    return out;
}

inline std::vector<int8_t> gen_uniform_i8(size_t n, int8_t lo = -128, int8_t hi = 127,
                                          uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    std::vector<int8_t> out(n);
    for (auto& v : out) v = static_cast<int8_t>(dist(rng));
    return out;
}

inline std::vector<uint8_t> gen_uniform_bytes(size_t n, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    std::vector<uint8_t> out(n);
    for (auto& v : out) v = static_cast<uint8_t>(dist(rng));
    return out;
}

}  // namespace asckit::test
