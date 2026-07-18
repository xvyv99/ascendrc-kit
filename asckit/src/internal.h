#pragma once
#include <vector>
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"

extern aclrtStream g_stream;
extern bool g_initialized;
extern std::vector<void*> g_pending_workspaces;

inline aclTensor* make_tensor(const int64_t* dims, int64_t ndim,
                              aclDataType dtype, void* data) {
    return aclCreateTensor(dims, ndim, dtype, nullptr, 0, ACL_FORMAT_ND, dims,
                           ndim, data);
}

inline bool is_valid_trans(int t) { return t == 0 || t == 1; }
