#pragma once

#include <cstdint>
#include <limits>
#include <string>

#include "asckit/context.h"
#include "runtime/context.hpp"

namespace asckit::ops {

inline uint64_t dev_addr(const void* p) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

inline bool fits_u32(int64_t v) {
    return v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
}

inline bool dims_fit_u32(int64_t m, int64_t n, int64_t k) {
    return m > 0 && n > 0 && k > 0 && fits_u32(m) && fits_u32(n) && fits_u32(k);
}

inline asckit_status_t launch_bundle(asckit_ctx_t ctx,
                                     const char*  bundle,
                                     const char*  entry,
                                     void*        args,
                                     uint32_t     args_size) {
    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) return st;

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry(bundle, entry, &stub, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err);

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, args, args_size, ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err, rt_err);
    return ASCKIT_OK;
}

}  // namespace asckit::ops
