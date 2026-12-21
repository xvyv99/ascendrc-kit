#pragma once

#include <cstddef>
#include "asckit/types.h"

namespace asckit::runtime {

// Single-stream bump arena for transient device scratch buffers.
// Avoids per-op aclrtMalloc/aclrtFree overhead; call reset() only after stream sync.
class WorkspaceArena {
public:
    WorkspaceArena() = default;
    ~WorkspaceArena();

    WorkspaceArena(const WorkspaceArena&) = delete;
    WorkspaceArena& operator=(const WorkspaceArena&) = delete;

    asckit_status_t reserve(size_t bytes);
    asckit_status_t alloc(size_t bytes, size_t alignment, void** out_ptr);
    void            reset() noexcept;
    void            release() noexcept;

    size_t capacity() const noexcept { return capacity_; }
    size_t used() const noexcept { return offset_; }

private:
    void*  base_     = nullptr;
    size_t capacity_ = 0;
    size_t offset_   = 0;
};

}  // namespace asckit::runtime
