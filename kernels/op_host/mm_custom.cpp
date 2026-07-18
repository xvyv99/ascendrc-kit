#include <algorithm>

#include "mm_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

using namespace matmul_tiling;

namespace optiling {
/**
 * @brief  Generate matmul tiling (FP16×FP16→FP32).
 * @param  context: Tiling kernel context.
 * @retval Status of GetTiling (GRAPH_SUCCESS or GRAPH_FAILED).
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    auto ascendcPlatform =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const bool *isTransA = attrs->GetAttrPointer<bool>(0);
    const bool *isTransB = attrs->GetAttrPointer<bool>(1);

    auto tensor_a = context->GetInputTensor(0);
    auto tensor_b = context->GetInputTensor(1);

    auto shape_a = tensor_a->GetOriginShape();
    auto shape_b = tensor_b->GetOriginShape();

    int32_t M = shape_a.GetDim(0);
    int32_t N = shape_b.GetDim(1);
    int32_t K = shape_a.GetDim(1);
    // Adaptive baseM/baseN: clamp to [16, 128], floor-aligned to 16
    // Note: M or N < 16 requires a vector fallback (not implemented yet)
    int32_t baseM = std::min(128, std::max(16, (M / 16) * 16));
    int32_t baseN = std::min(128, std::max(16, (N / 16) * 16));
    MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND,
                        matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetBType(TPosition::GM, CubeFormat::ND,
                        matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetCType(TPosition::GM, CubeFormat::ND,
                        matmul_tiling::DataType::DT_FLOAT);
    cubeTiling.SetShape(M, N, K);
    cubeTiling.SetOrgShape(M, N, K);
    cubeTiling.SetFixSplit(baseM, baseN, -1);
    cubeTiling.SetBias(false);
    cubeTiling.SetBufferSpace(-1, -1, -1);
    MmCustomTilingData tiling;
    if (cubeTiling.GetTiling(tiling.cubeTilingData) ==
        -1) {  // Get matmul tiling.
        return ge::GRAPH_FAILED;
    }

    uint64_t localMemSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,
                                   localMemSize);
    tiling.set_localMemSize(localMemSize);
    tiling.set_isTransA(*isTransA);
    tiling.set_isTransB(*isTransB);

    context->SetBlockDim(1);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t userWorkspaceSize = 0;
    size_t systemWorkspaceSize =
        static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

// INT8×INT8→INT32 native (no dequant)
static ge::graphStatus TilingFuncInt8(gert::TilingContext *context) {
    auto p = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const bool *isTransA = attrs->GetAttrPointer<bool>(0);
    const bool *isTransB = attrs->GetAttrPointer<bool>(1);
    auto sA = context->GetInputTensor(0)->GetOriginShape();
    auto sB = context->GetInputTensor(1)->GetOriginShape();
    int32_t M = sA.GetDim(0), N = sB.GetDim(1), K = sA.GetDim(1);

    MatmulApiTiling t(p);
    t.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8);
    t.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8);
    t.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_INT32);
    t.SetShape(M, N, K);
    t.SetOrgShape(M, N, K);
    t.SetBias(false);
    t.SetBufferSpace(-1, -1, -1);

    MmCustomTilingData td;
    if (t.GetTiling(td.cubeTilingData) == -1) return ge::GRAPH_FAILED;
    uint64_t lms;
    p.GetCoreMemSize(platform_ascendc::CoreMemType::UB, lms);
    td.set_localMemSize(lms);
    td.set_isTransA(*isTransA);
    td.set_isTransB(*isTransB);
    context->SetBlockDim(1);
    td.SaveToBuffer(context->GetRawTilingData()->GetData(),
                    context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(td.GetDataSize());
    size_t *w = context->GetWorkspaceSizes(1);
    w[0] = p.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ops {
class MmCustom : public OpDef {
   public:
    explicit MmCustom(const char *name) : OpDef(name) {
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
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});

        this->Attr("isTransA").AttrType(OPTIONAL).Bool(false);
        this->Attr("isTransB").AttrType(OPTIONAL).Bool(false);

        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend310b");
    }
};

OP_ADD(MmCustom);

// MmCustomInt8: INT8×INT8→INT32 (native, no dequant/bias)
class MmCustomInt8 : public OpDef {
   public:
    explicit MmCustomInt8(const char *name) : OpDef(name) {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Attr("isTransA").AttrType(OPTIONAL).Bool(false);
        this->Attr("isTransB").AttrType(OPTIONAL).Bool(false);
        this->AICore()
            .SetTiling(optiling::TilingFuncInt8)
            .AddConfig("ascend310b");
    }
};
OP_ADD(MmCustomInt8);

}  // namespace ops
