#ifndef BATCH_MATMUL_CUSTOM_TILING_H
#define BATCH_MATMUL_CUSTOM_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BatchMatmulCustomTilingData)
TILING_DATA_FIELD_DEF(uint64_t, localMemSize);
TILING_DATA_FIELD_DEF(uint64_t, a_stride);
TILING_DATA_FIELD_DEF(uint64_t, b_stride);
TILING_DATA_FIELD_DEF(uint64_t, c_stride);
TILING_DATA_FIELD_DEF(uint64_t, batch);
TILING_DATA_FIELD_DEF(bool, isTransA);
TILING_DATA_FIELD_DEF(bool, isTransB);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatchMatmulCustom, BatchMatmulCustomTilingData)
}  // namespace optiling

#endif  // BATCH_MATMUL_CUSTOM_TILING_H
