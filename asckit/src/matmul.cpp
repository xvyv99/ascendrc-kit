#include "aclnn_batch_matmul_custom.h"
#include "aclnn_mm_custom.h"
#include "asckit.h"
#include "internal.h"

aclError asckit_matmul_f16_f32(int M, int N, int K, const aclFloat16* A,
                               int transA, const aclFloat16* B, int transB,
                               float* C, float /*alpha*/, float /*beta*/) {
    if (!A || !B || !C) return ACL_ERROR_INVALID_PARAM;
    if (M <= 0 || N <= 0 || K <= 0) return ACL_ERROR_INVALID_PARAM;
    if (!is_valid_trans(transA) || !is_valid_trans(transB)) return ACL_ERROR_INVALID_PARAM;
    if (!g_initialized) return ACL_ERROR_UNINITIALIZE;

    int64_t shapeA[] = {M, K}, shapeB[] = {K, N}, shapeC[] = {M, N};
    aclTensor* tA = make_tensor(shapeA, 2, ACL_FLOAT16, (void*)A);
    aclTensor* tB = make_tensor(shapeB, 2, ACL_FLOAT16, (void*)B);
    aclTensor* tC = make_tensor(shapeC, 2, ACL_FLOAT, (void*)C);
    if (!tA || !tB || !tC) {
        if (tA) aclDestroyTensor(tA); if (tB) aclDestroyTensor(tB);
        if (tC) aclDestroyTensor(tC);
        return ACL_ERROR_INTERNAL_ERROR;
    }

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspace = nullptr;
    aclError ret = aclnnMmCustomGetWorkspaceSize(
        tA, tB, (bool)transA, (bool)transB, tC, &wsSize, &executor);
    if (ret != ACL_SUCCESS) goto cleanup;

    if (wsSize > 0) {
        ret = aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) goto cleanup;
        g_pending_workspaces.push_back(workspace);
    }

    ret = aclnnMmCustom(workspace, wsSize, executor, g_stream);

cleanup:
    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
    return ret;
}

aclError asckit_matmul_batch_f16_f32(int batch, int M, int N, int K,
                                     const aclFloat16* A, int transA,
                                     const aclFloat16* B, int transB, float* C,
                                     float /*alpha*/, float /*beta*/) {
    if (!A || !B || !C) return ACL_ERROR_INVALID_PARAM;
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return ACL_ERROR_INVALID_PARAM;
    if (!is_valid_trans(transA) || !is_valid_trans(transB)) return ACL_ERROR_INVALID_PARAM;
    if (!g_initialized) return ACL_ERROR_UNINITIALIZE;

    int64_t shapeA[] = {batch, M, K}, shapeB[] = {batch, K, N},
            shapeC[] = {batch, M, N};
    aclTensor* tA = make_tensor(shapeA, 3, ACL_FLOAT16, (void*)A);
    aclTensor* tB = make_tensor(shapeB, 3, ACL_FLOAT16, (void*)B);
    aclTensor* tC = make_tensor(shapeC, 3, ACL_FLOAT, (void*)C);
    if (!tA || !tB || !tC) {
        if (tA) aclDestroyTensor(tA); if (tB) aclDestroyTensor(tB);
        if (tC) aclDestroyTensor(tC);
        return ACL_ERROR_INTERNAL_ERROR;
    }

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspace = nullptr;
    aclError ret = aclnnBatchMatmulCustomGetWorkspaceSize(
        tA, tB, (bool)transA, (bool)transB, tC, &wsSize, &executor);
    if (ret != ACL_SUCCESS) goto cleanup;

    if (wsSize > 0) {
        ret = aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) goto cleanup;
        g_pending_workspaces.push_back(workspace);
    }

    ret = aclnnBatchMatmulCustom(workspace, wsSize, executor, g_stream);

cleanup:
    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
    return ret;
}
