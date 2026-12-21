#pragma once

#include "asckit/context.h"
#include "asckit/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* All operators enqueue asynchronously onto ctx's single aclrtStream.
 * Call asckit_ctx_sync(ctx) before reading outputs on the host.
 */

/* -- Type cast & contiguous byte copy -------------------------------------- */

/* Supported (src_dtype -> dst_dtype) pairs on Ascend 310B1 (dav-m300):
 *   ACL_FLOAT   <-> ACL_FLOAT16
 *   ACL_FLOAT   <-> ACL_BF16
 *   ACL_FLOAT   <-> ACL_INT32
 *   ACL_FLOAT16 <-> ACL_INT8
 */
ASCKIT_API asckit_status_t asckit_cast(asckit_ctx_t ctx,
                                       const void*  src, aclDataType src_dtype,
                                       void*        dst, aclDataType dst_dtype,
                                       int64_t      n);

ASCKIT_API asckit_status_t asckit_copy_bytes(asckit_ctx_t ctx,
                                             const void*  src,
                                             void*        dst,
                                             size_t       nbytes);

/* Tensor-view cast (currently requires contiguous ND tensors with matching element count). */
ASCKIT_API asckit_status_t asckit_cast_tensor(asckit_ctx_t           ctx,
                                              const asckit_tensor_t* src,
                                              asckit_tensor_t*       dst);

#ifdef __cplusplus
}  /* extern "C" */
#endif
