#include "kernel_operator.h"
#include "lib/matmul_intf.h"
using namespace matmul;

// FP16×FP16→FP16 quant (confirmed working on 310B)
extern "C" __global__ __aicore__ void mm_custom_quant(GM_ADDR a, GM_ADDR b,
                                                      GM_ADDR c,
                                                      GM_ADDR workspace,
                                                      GM_ADDR tilingGM) {
    GET_TILING_DATA(tilingData, tilingGM);
    uint32_t M = tilingData.cubeTilingData.M, Ka = tilingData.cubeTilingData.Ka;
    uint32_t Kb = tilingData.cubeTilingData.Kb, N = tilingData.cubeTilingData.N;

    AscendC::GlobalTensor<half> aG, bG, cG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a), M * Ka);
    bG.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(b), Kb * N);
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(c), M * N);

    AscendC::TPipe pipe;
    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>>
        mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm,
                      &tilingData.cubeTilingData);
    float q = tilingData.quantScale;
    uint64_t ans = static_cast<uint64_t>(*reinterpret_cast<int32_t*>(&q));
    mm.SetQuantScalar(ans);
    mm.SetTensorA(aG, tilingData.isTransA);
    mm.SetTensorB(bG, tilingData.isTransB);
    mm.SetTail(M % tilingData.cubeTilingData.singleCoreM,
               N % tilingData.cubeTilingData.singleCoreN);
    mm.DisableBias();
    mm.IterateAll(cG);
    mm.End();
}
