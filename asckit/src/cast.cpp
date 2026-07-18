#include "aclnn_cast_custom.h"
#include "aclnn_cast_f16_to_i8_custom.h"
#include "aclnn_cast_i32_to_f32_custom.h"
#include "asckit.h"
#include "internal.h"

template <typename SrcT, typename DstT>
static aclError cast_impl(const SrcT* src, DstT* dst, int n,
                          aclDataType srcType, aclDataType dstType,
                          aclError (*getWs)(const aclTensor*, const aclTensor*,
                                            uint64_t*, aclOpExecutor**),
                          aclError (*execute)(void*, uint64_t, aclOpExecutor*,
                                              aclrtStream)) {
    if (!src || !dst) return ACL_ERROR_INVALID_PARAM;
    if (n <= 0) return ACL_ERROR_INVALID_PARAM;
    if (!g_initialized) return ACL_ERROR_UNINITIALIZE;

    int64_t shape[] = {n};
    aclTensor* tSrc = make_tensor(shape, 1, srcType, (void*)src);
    aclTensor* tDst = make_tensor(shape, 1, dstType, (void*)dst);
    if (!tSrc || !tDst) {
        if (tSrc) aclDestroyTensor(tSrc);
        if (tDst) aclDestroyTensor(tDst);
        return ACL_ERROR_INTERNAL_ERROR;
    }

    uint64_t wsSize = 0; aclOpExecutor* exec = nullptr; void* ws = nullptr;
    aclError ret = getWs(tSrc, tDst, &wsSize, &exec);
    if (ret != ACL_SUCCESS) goto cleanup;

    if (wsSize > 0) {
        ret = aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) goto cleanup;
        g_pending_workspaces.push_back(ws);
    }
    ret = execute(ws, wsSize, exec, g_stream);

cleanup:
    aclDestroyTensor(tSrc); aclDestroyTensor(tDst);
    return ret;
}

aclError asckit_cast_f32_f16(const float* src, aclFloat16* dst, int n) {
    return cast_impl(src, dst, n, ACL_FLOAT, ACL_FLOAT16,
                     aclnnCastCustomGetWorkspaceSize, aclnnCastCustom);
}

aclError asckit_cast_i32_f32(const int32_t* src, float* dst, int n) {
    return cast_impl(src, dst, n, ACL_INT32, ACL_FLOAT,
                     aclnnCastI32ToF32CustomGetWorkspaceSize,
                     aclnnCastI32ToF32Custom);
}

aclError asckit_cast_f16_i8(const aclFloat16* src, int8_t* dst, int n) {
    return cast_impl(src, dst, n, ACL_FLOAT16, ACL_INT8,
                     aclnnCastF16ToI8CustomGetWorkspaceSize,
                     aclnnCastF16ToI8Custom);
}
