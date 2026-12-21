#pragma once

#include <acl/acl_rt.h>
#include "asckit/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct asckit_ctx* asckit_ctx_t;

/* Configuration for creating an asckit context on Ascend 310B (single AI Core). */
typedef struct asckit_ctx_desc {
    int32_t     device_id;             /* Default: 0. */
    aclrtStream external_stream;       /* Optional caller-owned stream; NULL = create one. */
    int32_t     manage_acl_lifecycle;  /* 1 = call aclInit/aclFinalize, 0 = caller owns ACL. */
    size_t      workspace_init_bytes;  /* Initial arena bytes; 0 = lazy allocation. */
} asckit_ctx_desc_t;

static inline asckit_ctx_desc_t asckit_ctx_desc_default(void) {
    asckit_ctx_desc_t d;
    d.device_id            = 0;
    d.external_stream      = NULL;
    d.manage_acl_lifecycle = 1;
    d.workspace_init_bytes = 0;
    return d;
}

ASCKIT_API asckit_status_t asckit_ctx_create(const asckit_ctx_desc_t* desc,
                                             asckit_ctx_t*            out_ctx);

ASCKIT_API asckit_status_t asckit_ctx_destroy(asckit_ctx_t ctx);

/* Synchronize the context's single stream and rewind transient scratch allocations. */
ASCKIT_API asckit_status_t asckit_ctx_sync(asckit_ctx_t ctx);

ASCKIT_API aclrtStream     asckit_ctx_get_stream(asckit_ctx_t ctx);
ASCKIT_API int32_t         asckit_ctx_get_device(asckit_ctx_t ctx);
ASCKIT_API const char*     asckit_ctx_get_last_error(asckit_ctx_t ctx);
ASCKIT_API int32_t         asckit_ctx_get_last_acl_error(asckit_ctx_t ctx);

/* RC-safe aligned allocation helper (guarantees `alignment`-byte alignment, default 128B). */
ASCKIT_API asckit_status_t asckit_malloc(size_t size, size_t alignment, void** out_ptr);
ASCKIT_API asckit_status_t asckit_free(void* ptr);

#ifdef __cplusplus
}  /* extern "C" */
#endif
