#ifndef CAST_CUSTOM_TILING_H
#define CAST_CUSTOM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength);
TILING_DATA_FIELD_DEF(uint32_t, tileNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CastCustom, TilingData)
REGISTER_TILING_DATA_CLASS(CastI32ToF32Custom, TilingData)
REGISTER_TILING_DATA_CLASS(CastF16ToI8Custom, TilingData)
}  // namespace optiling
#endif  // CAST_CUSTOM_TILING_H
