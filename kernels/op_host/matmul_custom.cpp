#include <cassert>
#include <cstdio>

#include "matmul_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

using namespace matmul_tiling;

namespace optiling {
/**
 * @brief  Generate matmul tiling.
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

    const size_t dim_num_a = shape_a.GetDimNum();
    const size_t dim_num_b = shape_b.GetDimNum();

    assert(dim_num_a == dim_num_b);
    assert(dim_num_a >= 2);

    int32_t B = 1;
    if (dim_num_a > 2) {
        for (int32_t i = 0; i < dim_num_a - 2; ++i) {
            B *= shape_a.GetDim(i);
        }
    }

    int32_t M = shape_a.GetDim(dim_num_a - 2);
    int32_t N = shape_b.GetDim(dim_num_b - 1);
    int32_t K = shape_a.GetDim(dim_num_a - 1);
    int32_t baseM = 16;
    int32_t baseN = 16;
    MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND,
                        matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetBType(TPosition::GM, CubeFormat::ND,
                        matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetCType(TPosition::GM, CubeFormat::ND,
                        matmul_tiling::DataType::DT_FLOAT);
    cubeTiling.SetBiasType(matmul_tiling::TPosition::GM,
                           matmul_tiling::CubeFormat::ND,
                           matmul_tiling::DataType::DT_FLOAT);
    cubeTiling.SetShape(M, N, K);
    cubeTiling.SetOrgShape(M, N, K);
    cubeTiling.SetFixSplit(baseM, baseN, -1);
    cubeTiling.SetBias(false);
    cubeTiling.SetBufferSpace(-1, -1, -1);

    MatmulCustomTilingData tiling;
    if (cubeTiling.GetTiling(tiling.cubeTilingData) ==
        -1) {  // Get matmul tiling.
        printf("Error in tiling");
        return ge::GRAPH_FAILED;
    }

    uint64_t localMemSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,
                                   localMemSize);
    tiling.set_localMemSize(localMemSize);

    tiling.set_isTransA(*isTransA);
    tiling.set_isTransB(*isTransB);

    tiling.set_a_stride(M * K);
    tiling.set_b_stride(K * N);
    tiling.set_c_stride(M * N);
    tiling.set_batch(B);

    if (ascendcPlatform.GetSocVersion() ==
        platform_ascendc::SocVersion::ASCEND310P) {
        context->SetTilingKey(2);
    } else {
        context->SetTilingKey(1);
    }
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
}  // namespace optiling

namespace ops {
class MatmulCustom : public OpDef {
   public:
    explicit MatmulCustom(const char *name) : OpDef(name) {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});

        this->Attr("isTransA").AttrType(OPTIONAL).Bool(false);
        this->Attr("isTransB").AttrType(OPTIONAL).Bool(false);

        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend310b");
    }
};

OP_ADD(MatmulCustom);
}  // namespace ops
