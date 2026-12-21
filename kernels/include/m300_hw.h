#pragma once

#include <stdint.h>

namespace asckit::hw {

// Verified Ascend 310B1 (dav-m300) on-chip capacities from Ascend310B1.ini.
static constexpr uint32_t kAiCoreCount   = 1;
static constexpr uint32_t kL1Bytes       = 1048576;  // 1 MB
static constexpr uint32_t kL0ABytes      = 65536;    // 64 KB
static constexpr uint32_t kL0BBytes      = 65536;    // 64 KB
static constexpr uint32_t kL0CBytes      = 131072;   // 128 KB
static constexpr uint32_t kUbBytes       = 253952;   // 248 KB
static constexpr uint32_t kL2Bytes       = 4194304;  // 4 MB
static constexpr uint32_t kUbBlockBytes  = 32;
static constexpr uint32_t kCubeM         = 16;
static constexpr uint32_t kCubeN         = 16;
static constexpr uint32_t kCubeKF16      = 16;
static constexpr uint32_t kCubeKI8       = 32;

__aicore__ inline uint32_t align_up_u32(uint32_t x, uint32_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

__aicore__ inline uint64_t align_up_u64(uint64_t x, uint64_t a) {
    return (x + a - 1ull) & ~(a - 1ull);
}

}  // namespace asckit::hw
