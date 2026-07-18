#include "aclnn_cast_i32_to_f32_custom.h"
#include "aclnn_mm_custom_int8.h"
#include "asckit.h"
#include "internal.h"

aclError asckit_matmul_i8_i32(int M, int N, int K, const int8_t* A, int transA,
                              const int8_t* B, int transB, int32_t* C,
                              float /*alpha*/, float /*beta*/) {
    if (!A || !B || !C) return ACL_ERROR_INVALID_PARAM;
    if (M <= 0 || N <= 0 || K <= 0) return ACL_ERROR_INVALID_PARAM;
    if (!is_valid_trans(transA) || !is_valid_trans(transB)) return ACL_ERROR_INVALID_PARAM;
    if (!g_initialized) return ACL_ERROR_UNINITIALIZE;

    int64_t sA[] = {M, K}, sB[] = {K, N}, sC[] = {M, N};
    aclTensor* tA = make_tensor(sA, 2, ACL_INT8, (void*)A);
    aclTensor* tB = make_tensor(sB, 2, ACL_INT8, (void*)B);
    aclTensor* tC = make_tensor(sC, 2, ACL_INT32, (void*)C);
    if (!tA || !tB || !tC) {
        if (tA) aclDestroyTensor(tA); if (tB) aclDestroyTensor(tB);
        if (tC) aclDestroyTensor(tC);
        return ACL_ERROR_INTERNAL_ERROR;
    }

    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    void* ws = nullptr;
    aclError ret = aclnnMmCustomInt8GetWorkspaceSize(
        tA, tB, (bool)transA, (bool)transB, tC, &wsSize, &exec);
    if (ret != ACL_SUCCESS) goto cleanup;

    if (wsSize > 0) {
        ret = aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) goto cleanup;
        aclrtMemset(ws, wsSize, 0, wsSize);
        g_pending_workspaces.push_back(ws);
    }

    ret = aclnnMmCustomInt8(ws, wsSize, exec, g_stream);

cleanup:
    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
    return ret;
}

aclError asckit_matmul_i8_f32(int M, int N, int K, const int8_t* A, int transA,
                              const int8_t* B, int transB, float* C,
                              float /*alpha*/, float /*beta*/) {
    if (!A || !B || !C) return ACL_ERROR_INVALID_PARAM;
    if (M <= 0 || N <= 0 || K <= 0) return ACL_ERROR_INVALID_PARAM;
    if (!is_valid_trans(transA) || !is_valid_trans(transB)) return ACL_ERROR_INVALID_PARAM;
    if (!g_initialized) return ACL_ERROR_UNINITIALIZE;

    int64_t count = (int64_t)M * N;
    int64_t sAB[] = {M, K}, sBA[] = {K, N}, sMN[] = {M, N}, s1D[] = {count};

    int32_t* tempC = nullptr;
    aclError ret = aclrtMalloc((void**)&tempC, count * sizeof(int32_t),
                               ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    g_pending_workspaces.push_back(tempC);

    aclTensor *tA = nullptr, *tB = nullptr, *tCi = nullptr, *tSrc = nullptr, *tDst = nullptr;
    uint64_t ws1 = 0, ws2 = 0;
    aclOpExecutor *e1 = nullptr, *e2 = nullptr;
    void *w1 = nullptr, *w2 = nullptr;

    tA = make_tensor(sAB, 2, ACL_INT8, (void*)A);
    tB = make_tensor(sBA, 2, ACL_INT8, (void*)B);
    tCi = make_tensor(sMN, 2, ACL_INT32, (void*)tempC);
    if (!tA || !tB || !tCi) { ret = ACL_ERROR_INTERNAL_ERROR; goto cleanup; }

    ret = aclnnMmCustomInt8GetWorkspaceSize(tA, tB, (bool)transA, (bool)transB,
                                            tCi, &ws1, &e1);
    if (ret != ACL_SUCCESS) goto cleanup;
    if (ws1 > 0) {
        ret = aclrtMalloc(&w1, ws1, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) goto cleanup;
        aclrtMemset(w1, ws1, 0, ws1);
        g_pending_workspaces.push_back(w1);
    }
    ret = aclnnMmCustomInt8(w1, ws1, e1, g_stream);
    if (ret != ACL_SUCCESS) goto cleanup;

    tSrc = make_tensor(s1D, 1, ACL_INT32, (void*)tempC);
    tDst = make_tensor(s1D, 1, ACL_FLOAT, (void*)C);
    if (!tSrc || !tDst) { ret = ACL_ERROR_INTERNAL_ERROR; goto cleanup; }

    ret = aclnnCastI32ToF32CustomGetWorkspaceSize(tSrc, tDst, &ws2, &e2);
    if (ret != ACL_SUCCESS) goto cleanup;
    if (ws2 > 0) {
        ret = aclrtMalloc(&w2, ws2, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) goto cleanup;
        g_pending_workspaces.push_back(w2);
    }
    ret = aclnnCastI32ToF32Custom(w2, ws2, e2, g_stream);

cleanup:
    if (tDst) aclDestroyTensor(tDst); if (tSrc) aclDestroyTensor(tSrc);
    if (tCi) aclDestroyTensor(tCi); if (tB) aclDestroyTensor(tB); if (tA) aclDestroyTensor(tA);
    return ret;
}
