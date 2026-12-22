#pragma once

#include <acl/acl_base.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#  define ASCKIT_API __attribute__((visibility("default")))
#else
#  define ASCKIT_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ASCKIT_VERSION_MAJOR 0
#define ASCKIT_VERSION_MINOR 3
#define ASCKIT_VERSION_PATCH 0

#define ASCKIT_NO_TRANS 0
#define ASCKIT_TRANS    1

#define ASCKIT_MAX_DIMS 4

typedef enum asckit_status {
    ASCKIT_OK                  = 0,
    ASCKIT_ERR_INVALID_ARG     = 1,
    ASCKIT_ERR_UNSUPPORTED     = 2,
    ASCKIT_ERR_OOM             = 3,
    ASCKIT_ERR_KERNEL_LOAD     = 4,
    ASCKIT_ERR_KERNEL_LAUNCH   = 5,
    ASCKIT_ERR_ACL             = 6,
    ASCKIT_ERR_NOT_INITIALIZED = 7,
} asckit_status_t;

ASCKIT_API const char* asckit_status_str(asckit_status_t status);

/* Lightweight stack tensor view reusing official aclDataType / aclFormat
 * from acl/acl_base.h (libascendcl.so) with zero heap allocation and no
 * dependency on libnnopbase.so / GE.
 *
 * Dimension order mirrors ggml: ne[0] is the innermost (contiguous) dimension.
 * Byte strides nb[i] == 0 indicate contiguous packed layout.
 * Quantized planar weights (e.g. Q8_0_PLANAR) are passed directly as
 * (const int8_t* qs, const aclFloat16* scales) buffer pairs in op APIs.
 */
typedef struct asckit_tensor {
    void*       data;
    aclDataType dtype;
    aclFormat   format;
    int32_t     ndim;
    int64_t     ne[ASCKIT_MAX_DIMS];
    int64_t     nb[ASCKIT_MAX_DIMS];
} asckit_tensor_t;

static inline size_t asckit_dtype_size(aclDataType dtype) {
    switch (dtype) {
        case ACL_FLOAT:   return 4;
        case ACL_FLOAT16: return 2;
        case ACL_BF16:    return 2;
        case ACL_INT32:   return 4;
        case ACL_UINT32:  return 4;
        case ACL_INT16:   return 2;
        case ACL_UINT16:  return 2;
        case ACL_INT8:    return 1;
        case ACL_UINT8:   return 1;
        default:          return 0;
    }
}

static inline asckit_tensor_t asckit_make_tensor_1d(
    void* data, aclDataType dtype, int64_t n0) {
    asckit_tensor_t t;
    t.data   = data;
    t.dtype  = dtype;
    t.format = ACL_FORMAT_ND;
    t.ndim   = 1;
    t.ne[0]  = n0; t.ne[1] = 1; t.ne[2] = 1; t.ne[3] = 1;
    t.nb[0]  = 0;  t.nb[1] = 0; t.nb[2] = 0; t.nb[3] = 0;
    return t;
}

static inline asckit_tensor_t asckit_make_tensor_2d(
    void* data, aclDataType dtype, int64_t n0, int64_t n1) {
    asckit_tensor_t t;
    t.data   = data;
    t.dtype  = dtype;
    t.format = ACL_FORMAT_ND;
    t.ndim   = 2;
    t.ne[0]  = n0; t.ne[1] = n1; t.ne[2] = 1; t.ne[3] = 1;
    t.nb[0]  = 0;  t.nb[1] = 0;  t.nb[2] = 0; t.nb[3] = 0;
    return t;
}

#ifdef __cplusplus
}  /* extern "C" */
#endif
