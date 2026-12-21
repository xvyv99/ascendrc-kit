#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include "acl/acl_rt.h"
#include "asckit/context.h"

namespace asckit::test {

// Allocates device memory with 128-byte guard sentinels before and after the payload
// so out-of-bounds kernel writes are caught immediately during unit tests.
template <typename T>
class GuardedBuffer {
public:
    static constexpr size_t  kGuardBytes = 128;
    static constexpr uint8_t kSentinel   = 0xA5;

    explicit GuardedBuffer(size_t count) : count_(count), payload_bytes_(count * sizeof(T)) {
        total_bytes_ = kGuardBytes + payload_bytes_ + kGuardBytes;
        EXPECT_EQ(asckit_malloc(total_bytes_, 128, &raw_), ASCKIT_OK);
        if (raw_ != nullptr) {
            std::vector<uint8_t> guard(kGuardBytes, kSentinel);
            EXPECT_EQ(aclrtMemcpy(raw_, kGuardBytes, guard.data(), kGuardBytes,
                                  ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
            EXPECT_EQ(aclrtMemcpy(static_cast<uint8_t*>(raw_) + kGuardBytes + payload_bytes_,
                                  kGuardBytes, guard.data(), kGuardBytes,
                                  ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        }
    }

    ~GuardedBuffer() {
        if (raw_ != nullptr) {
            asckit_free(raw_);
            raw_ = nullptr;
        }
    }

    GuardedBuffer(const GuardedBuffer&) = delete;
    GuardedBuffer& operator=(const GuardedBuffer&) = delete;

    T* data() noexcept {
        return reinterpret_cast<T*>(static_cast<uint8_t*>(raw_) + kGuardBytes);
    }

    const T* data() const noexcept {
        return reinterpret_cast<const T*>(static_cast<const uint8_t*>(raw_) + kGuardBytes);
    }

    size_t size() const noexcept { return count_; }
    size_t bytes() const noexcept { return payload_bytes_; }

    void upload(const std::vector<T>& host) {
        ASSERT_EQ(host.size(), count_);
        if (payload_bytes_ > 0) {
            ASSERT_EQ(aclrtMemcpy(data(), payload_bytes_, host.data(), payload_bytes_,
                                  ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        }
    }

    std::vector<T> download() const {
        std::vector<T> host(count_);
        if (payload_bytes_ > 0) {
            EXPECT_EQ(aclrtMemcpy(host.data(), payload_bytes_, data(), payload_bytes_,
                                  ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        }
        return host;
    }

    void check_guards() const {
        std::vector<uint8_t> head(kGuardBytes, 0);
        std::vector<uint8_t> tail(kGuardBytes, 0);
        ASSERT_EQ(aclrtMemcpy(head.data(), kGuardBytes, raw_, kGuardBytes,
                              ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(tail.data(), kGuardBytes,
                              static_cast<const uint8_t*>(raw_) + kGuardBytes + payload_bytes_,
                              kGuardBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        for (size_t i = 0; i < kGuardBytes; ++i) {
            ASSERT_EQ(head[i], kSentinel) << "Head sentinel corrupted at byte " << i;
            ASSERT_EQ(tail[i], kSentinel) << "Tail sentinel corrupted at byte " << i;
        }
    }

private:
    size_t count_         = 0;
    size_t payload_bytes_ = 0;
    size_t total_bytes_   = 0;
    void*  raw_           = nullptr;
};

}  // namespace asckit::test
