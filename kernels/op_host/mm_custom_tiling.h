#ifndef MATMUL_CUSTOM_TILING_H
#define MATMUL_CUSTOM_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MmCustomTilingData)
TILING_DATA_FIELD_DEF(uint64_t, localMemSize);
TILING_DATA_FIELD_DEF(bool, isTransA);
TILING_DATA_FIELD_DEF(bool, isTransB);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MmCustom, MmCustomTilingData)
REGISTER_TILING_DATA_CLASS(MmCustomInt8, MmCustomTilingData)
}  // namespace optiling

#endif  // MATMUL_CUSTOM_TILING_H
