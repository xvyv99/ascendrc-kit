#include <algorithm>

#include "mm_custom_quant_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

using namespace matmul_tiling;

namespace optiling {

// FP16×FP16→FP16 quant
static ge::graphStatus TilingFunc(gert::TilingContext *ctx) {
    auto p = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    const auto *a = ctx->GetAttrs();
    const bool *tA = a->GetAttrPointer<bool>(0);
    const bool *tB = a->GetAttrPointer<bool>(1);
    auto sA = ctx->GetInputTensor(0)->GetOriginShape();
    auto sB = ctx->GetInputTensor(1)->GetOriginShape();
    int32_t M = sA.GetDim(0), N = sB.GetDim(1), K = sA.GetDim(1);
    int32_t bM = std::min(128, std::max(16, (M / 16) * 16));
    int32_t bN = std::min(128, std::max(16, (N / 16) * 16));
    MatmulApiTiling t(p);
    t.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    t.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    t.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    t.SetShape(M, N, K);
    t.SetOrgShape(M, N, K);
    t.SetFixSplit(bM, bN, -1);
    t.SetBias(false);
    t.SetBufferSpace(-1, -1, -1);
    t.SetDequantType(DequantType::SCALAR);
    MmCustomQuantTilingData td;
    if (t.GetTiling(td.cubeTilingData) == -1) return ge::GRAPH_FAILED;
    uint64_t lms;
    p.GetCoreMemSize(platform_ascendc::CoreMemType::UB, lms);
    td.set_localMemSize(lms);
    td.set_isTransA(*tA);
    td.set_isTransB(*tB);
    td.set_quantScale(1.0f);
    ctx->SetBlockDim(1);
    td.SaveToBuffer(ctx->GetRawTilingData()->GetData(),
                    ctx->GetRawTilingData()->GetCapacity());
    ctx->GetRawTilingData()->SetDataSize(td.GetDataSize());
    size_t *w = ctx->GetWorkspaceSizes(1);
    w[0] = p.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
class MmCustomQuant : public OpDef {
   public:
    explicit MmCustomQuant(const char *n) : OpDef(n) {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Attr("isTransA").AttrType(OPTIONAL).Bool(false);
        this->Attr("isTransB").AttrType(OPTIONAL).Bool(false);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend310b");
    }
};
OP_ADD(MmCustomQuant);
}  // namespace ops
