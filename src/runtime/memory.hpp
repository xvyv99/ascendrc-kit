#pragma once

#include <cstddef>
#include "asckit/types.h"

namespace asckit::runtime {

// RC-safe aligned allocator: guarantees `alignment`-byte alignment (power of 2).
asckit_status_t aligned_malloc(size_t size, size_t alignment, void** out_ptr);
asckit_status_t aligned_free(void* ptr);

inline size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

}  // namespace asckit::runtime
