#include "asckit.h"
#include "internal.h"
#include <cstdio>

aclrtStream g_stream = nullptr;
bool g_initialized = false;
std::vector<void*> g_pending_workspaces;

static void flush_workspaces() {
    for (void* p : g_pending_workspaces) aclrtFree(p);
    g_pending_workspaces.clear();
}

aclError asckit_init(void) {
    if (g_initialized) return ACL_SUCCESS;

    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "asckit_init: aclInit failed ret=%d\n", ret);
        return ret;
    }

    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "asckit_init: aclrtSetDevice(0) failed ret=%d\n", ret);
        aclFinalize();
        return ret;
    }

    ret = aclrtCreateStream(&g_stream);
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "asckit_init: aclrtCreateStream failed ret=%d\n", ret);
        aclrtResetDevice(0);
        aclFinalize();
        return ret;
    }

    g_initialized = true;
    return ACL_SUCCESS;
}

aclError asckit_sync(void) {
    if (!g_initialized) return ACL_ERROR_UNINITIALIZE;
    aclError ret = aclrtSynchronizeStream(g_stream);
    flush_workspaces();
    return ret;
}

aclError asckit_fini(void) {
    if (!g_initialized) return ACL_SUCCESS;

    aclrtSynchronizeStream(g_stream);
    flush_workspaces();

    if (g_stream) {
        aclrtDestroyStream(g_stream);
        g_stream = nullptr;
    }

    aclrtResetDevice(0);
    aclError ret = aclFinalize();
    g_initialized = false;
    return ret;
}
