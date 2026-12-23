#include "context.hpp"
#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>

namespace ggml_ascendrc {

static asckit_ctx_desc_t make_desc(int device_id) {
    asckit_ctx_desc_t d = asckit_ctx_desc_default();
    d.device_id = device_id;
    d.manage_acl_lifecycle = 0;  // owned by ggml_backend_ascendrc_reg()
    return d;
}

AscendRCContext::AscendRCContext(int device_id)
    : device_(device_id), ctx_(make_desc(device_id)) {
    const char * df = std::getenv("GGML_ASCENDRC_DISABLE_FUSION");
    if (df && std::strcmp(df, "1") == 0) {
        disable_fusion = true;
    }
}

AscendRCContext::~AscendRCContext() {
    if (scratch_ != nullptr) {
        asckit_ctx_sync(ctx_.get());
        asckit_free(scratch_);
        scratch_       = nullptr;
        scratch_bytes_ = 0;
    }
}

void AscendRCContext::sync() {
    asckit_status_t st = asckit_ctx_sync(ctx_.get());
    if (st != ASCKIT_OK) {
        GGML_LOG_ERROR("AscendRC: sync failed: %s (%s)\n",
                       asckit_status_str(st), asckit_ctx_get_last_error(ctx_.get()));
    }
}

void * AscendRCContext::ensure_scratch(size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    if (bytes <= scratch_bytes_ && scratch_ != nullptr) {
        return scratch_;
    }
    // Grow geometrically to avoid frequent reallocations.
    size_t new_bytes = scratch_bytes_ > 0 ? scratch_bytes_ : (1u << 20);
    while (new_bytes < bytes) {
        new_bytes *= 2;
    }
    if (scratch_ != nullptr) {
        sync();
        asckit_free(scratch_);
        scratch_       = nullptr;
        scratch_bytes_ = 0;
    }
    void * ptr = nullptr;
    asckit_status_t st = asckit_malloc(new_bytes, 128, &ptr);
    if (st != ASCKIT_OK || ptr == nullptr) {
        GGML_ABORT("AscendRC: failed to allocate %zu bytes scratch: %s",
                   new_bytes, asckit_status_str(st));
    }
    scratch_       = ptr;
    scratch_bytes_ = new_bytes;
    return scratch_;
}

}  // namespace ggml_ascendrc
