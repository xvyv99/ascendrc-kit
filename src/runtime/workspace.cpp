#include "runtime/workspace.hpp"

#include <algorithm>
#include "runtime/memory.hpp"

namespace asckit::runtime {

WorkspaceArena::~WorkspaceArena() {
    release();
}

asckit_status_t WorkspaceArena::reserve(size_t bytes) {
    if (bytes <= capacity_) {
        return ASCKIT_OK;
    }
    const size_t new_cap = std::max(bytes, std::max(capacity_ * 2, static_cast<size_t>(1 << 20)));
    void* new_base = nullptr;
    asckit_status_t st = aligned_malloc(new_cap, 128, &new_base);
    if (st != ASCKIT_OK) {
        return st;
    }
    // Caller must only grow/reallocate when stream is idle or old base unused.
    release();
    base_     = new_base;
    capacity_ = new_cap;
    offset_   = 0;
    return ASCKIT_OK;
}

asckit_status_t WorkspaceArena::alloc(size_t bytes, size_t alignment, void** out_ptr) {
    if (out_ptr == nullptr) {
        return ASCKIT_ERR_INVALID_ARG;
    }
    *out_ptr = nullptr;
    if (bytes == 0) {
        return ASCKIT_OK;
    }
    if (alignment == 0) {
        alignment = 128;
    }

    const size_t start = align_up(offset_, alignment);
    const size_t end   = start + bytes;
    if (end < start) {
        return ASCKIT_ERR_OOM;
    }

    if (end > capacity_) {
        // Reserve returns a fresh buffer; reset offset only if arena was unused.
        if (offset_ != 0) {
            return ASCKIT_ERR_OOM;
        }
        asckit_status_t st = reserve(end);
        if (st != ASCKIT_OK) {
            return st;
        }
        offset_  = bytes;
        *out_ptr = base_;
        return ASCKIT_OK;
    }

    *out_ptr = static_cast<char*>(base_) + start;
    offset_  = end;
    return ASCKIT_OK;
}

void WorkspaceArena::reset() noexcept {
    offset_ = 0;
}

void WorkspaceArena::release() noexcept {
    if (base_ != nullptr) {
        aligned_free(base_);
        base_     = nullptr;
        capacity_ = 0;
        offset_   = 0;
    }
}

}  // namespace asckit::runtime
