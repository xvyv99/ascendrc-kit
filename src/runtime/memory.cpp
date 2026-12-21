#include "runtime/memory.hpp"

#include <cstdint>
#include <limits>
#include "acl/acl_rt.h"

namespace asckit::runtime {

namespace {

// Store raw pointer immediately before aligned address so aligned_free() works
// even when RC mode returns non-aligned addresses from aclrtMallocHost.
constexpr size_t kDefaultAlign = 128;

bool is_power_of_two(size_t x) {
    return x != 0 && (x & (x - 1)) == 0;
}

}  // namespace

asckit_status_t aligned_malloc(size_t size, size_t alignment, void** out_ptr) {
    if (out_ptr == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    *out_ptr = nullptr;

    if (alignment == 0) {
        alignment = kDefaultAlign;
    }
    if (!is_power_of_two(alignment)) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    if (alignment < alignof(void*)) {
        alignment = alignof(void*);
    }

    const size_t effective_size = (size == 0) ? alignment : size;
    const size_t overhead       = sizeof(void*) + (alignment - 1);
    if (effective_size > std::numeric_limits<size_t>::max() - overhead) {
        return ASCKIT_ERR_OOM;
    }
    const size_t alloc_size = effective_size + overhead;

    void* raw = nullptr;
    aclError err = aclrtMalloc(&raw, alloc_size, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (err != ACL_SUCCESS || raw == nullptr) {
        return ASCKIT_ERR_OOM;
    }

    const uintptr_t raw_addr     = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned_addr = (raw_addr + sizeof(void*) + (alignment - 1)) &
                                   ~static_cast<uintptr_t>(alignment - 1);
    void** slot = reinterpret_cast<void**>(aligned_addr);
    slot[-1]    = raw;

    *out_ptr = reinterpret_cast<void*>(aligned_addr);
    return ASCKIT_OK;
}

asckit_status_t aligned_free(void* ptr) {
    if (ptr == nullptr) {
        return ASCKIT_OK;
    }
    void** slot = reinterpret_cast<void**>(ptr);
    void*  raw  = slot[-1];
    aclError err = aclrtFree(raw);
    return (err == ACL_SUCCESS) ? ASCKIT_OK : ASCKIT_ERR_ACL;
}

}  // namespace asckit::runtime
