// op_kernel/common/utils.h — Shared kernel utilities
#pragma once

#include <cstdint>

__aicore__ inline uint32_t Ceiling(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}
