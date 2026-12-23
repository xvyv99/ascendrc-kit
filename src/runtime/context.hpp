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

    // Lazily cached FP32 RoPE cos/sin LUT [rope_lut_rows, rope_lut_hd].
    float*                         rope_cos_lut         = nullptr;
    float*                         rope_sin_lut         = nullptr;
    uint32_t                       rope_lut_rows        = 0;
    uint32_t                       rope_lut_hd          = 0;
    float                          rope_lut_base        = 0.0f;

    // Lazily allocated SVM ring for vector-chain descriptor batches (64 * 32 * 56 B = 112 KB).
    uint8_t*                       vec_desc_ring        = nullptr;
    uint32_t                       vec_desc_slot        = 0;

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
