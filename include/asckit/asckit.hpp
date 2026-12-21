#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include "asckit/asckit.h"

namespace asckit {

class Error : public std::runtime_error {
public:
    Error(asckit_status_t status, const std::string& msg)
        : std::runtime_error(msg), status_(status) {}

    asckit_status_t status() const noexcept { return status_; }

private:
    asckit_status_t status_;
};

inline void check(asckit_status_t status, asckit_ctx_t ctx = nullptr,
                  const char* what = "asckit call") {
    if (status == ASCKIT_OK) {
        return;
    }
    std::string msg = what;
    msg += " failed: ";
    msg += asckit_status_str(status);
    if (ctx != nullptr) {
        const char* detail = asckit_ctx_get_last_error(ctx);
        if (detail != nullptr && detail[0] != '\0') {
            msg += " (";
            msg += detail;
            msg += ")";
        }
    }
    throw Error(status, msg);
}

class Context {
public:
    explicit Context(const asckit_ctx_desc_t& desc = asckit_ctx_desc_default()) {
        check(asckit_ctx_create(&desc, &ctx_), nullptr, "asckit_ctx_create");
    }

    ~Context() { reset(); }

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    Context(Context&& other) noexcept : ctx_(std::exchange(other.ctx_, nullptr)) {}
    Context& operator=(Context&& other) noexcept {
        if (this != &other) {
            reset();
            ctx_ = std::exchange(other.ctx_, nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (ctx_ != nullptr) {
            asckit_ctx_destroy(ctx_);
            ctx_ = nullptr;
        }
    }

    void sync() { check(asckit_ctx_sync(ctx_), ctx_, "asckit_ctx_sync"); }

    asckit_ctx_t get() const noexcept { return ctx_; }
    aclrtStream  stream() const noexcept { return asckit_ctx_get_stream(ctx_); }

private:
    asckit_ctx_t ctx_ = nullptr;
};

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(size_t count, size_t alignment = 128) : count_(count) {
        if (count == 0) {
            return;
        }
        void* p = nullptr;
        check(asckit_malloc(count * sizeof(T), alignment, &p), nullptr, "asckit_malloc");
        ptr_ = static_cast<T*>(p);
    }

    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          count_(std::exchange(other.count_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_   = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            asckit_free(ptr_);
            ptr_   = nullptr;
            count_ = 0;
        }
    }

    T*       data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t   size() const noexcept { return count_; }
    size_t   bytes() const noexcept { return count_ * sizeof(T); }

private:
    T*     ptr_   = nullptr;
    size_t count_ = 0;
};

}  // namespace asckit
