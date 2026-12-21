#pragma once

#include <stdint.h>

#ifdef __cplusplus
#include <type_traits>
extern "C" {
#endif

// Shared host <-> device POD parameter definitions.
// Kept strictly trivially copyable and 8-byte aligned.

typedef struct asckit_unary_params {
    const void* src;
    void*       dst;
    uint64_t    n;
} asckit_unary_params_t;

#ifdef __cplusplus
}  // extern "C"

static_assert(std::is_trivially_copyable<asckit_unary_params_t>::value,
              "asckit_unary_params_t must be trivially copyable");
static_assert(sizeof(asckit_unary_params_t) % 8 == 0,
              "asckit_unary_params_t must be 8-byte aligned");
#endif
