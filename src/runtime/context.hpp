#pragma once

#include <cstdint>
#include <string>

#include "acl/acl_rt.h"
#include "asckit/context.h"
#include "runtime/kernel_loader.hpp"
#include "runtime/workspace.hpp"

struct asckit_ctx {
    int32_t                        device_id            = 0;
    aclrtStream                    stream               = nullptr;
    bool                           owns_stream          = false;
    bool                           manage_acl_lifecycle = false;
    asckit::runtime::KernelLoader  loader;
    asckit::runtime::WorkspaceArena arena;
    std::string                    last_error;
    int32_t                        last_acl_error       = 0;

    void clear_error() {
        last_error.clear();
        last_acl_error = 0;
    }

    asckit_status_t fail(asckit_status_t st, std::string msg, int32_t acl_err = 0) {
        last_error     = std::move(msg);
        last_acl_error = acl_err;
        return st;
    }

    asckit_status_t ensure_device();
};
