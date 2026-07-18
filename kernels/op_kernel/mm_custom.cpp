#include "../common/utils.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace matmul;

template <typename aType, typename bType, typename cType>
class MmKernel {
   public:
    __aicore__ inline MmKernel(){};
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                GM_ADDR workspace, uint64_t memSize,
                                const TCubeTiling &tiling, bool isTransA,
                                bool isTransB);
    __aicore__ inline void Process();

    __aicore__ inline void CalcOffset(int32_t blockIdx,
                                      const TCubeTiling &tiling,
                                      int32_t &offsetA, int32_t &offsetB,
                                      int32_t &offsetC);

    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, aType>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bType>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, cType>>
        matmulObj;

    int32_t tailM;
    int32_t tailN;

    bool isTransA;
    bool isTransB;

    AscendC::GlobalTensor<aType> aGlobal;
    AscendC::GlobalTensor<bType> bGlobal;
    AscendC::GlobalTensor<cType> cGlobal;
    TCubeTiling tiling;
    uint64_t localMemSize = 0;
};

template <typename aType, typename bType, typename cType>
__aicore__ inline void MmKernel<aType, bType, cType>::Init(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, uint64_t memSize,
    const TCubeTiling &tiling, bool isTransA, bool isTransB) {
    this->tiling = tiling;
    this->localMemSize = memSize;
    aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ aType *>(a),
                            tiling.M * tiling.Ka);
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bType *>(b),
                            tiling.Kb * tiling.N);
    cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ cType *>(c),
                            tiling.M * tiling.N);

    this->isTransA = isTransA;
    this->isTransB = isTransB;

    int32_t offsetA = 0;
    int32_t offsetB = 0;
    int32_t offsetC = 0;

    CalcOffset(GetBlockIdx(), tiling, offsetA, offsetB, offsetC);
    aGlobal = aGlobal[offsetA];
    bGlobal = bGlobal[offsetB];
    cGlobal = cGlobal[offsetC];
    if (GetSysWorkSpacePtr() == nullptr) {
        return;
    }
}

template <typename aType, typename bType, typename cType>
__aicore__ inline void MmKernel<aType, bType, cType>::Process() {
    if (GetBlockIdx() >= 1) {
        return;
    }

    matmulObj.SetTensorA(aGlobal, isTransA);
    matmulObj.SetTensorB(bGlobal, isTransB);
    matmulObj.SetTail(tailM, tailN);
    matmulObj.DisableBias();
    matmulObj.IterateAll(cGlobal);
    matmulObj.End();
}

template <typename aType, typename bType, typename cType>
__aicore__ inline void MmKernel<aType, bType, cType>::CalcOffset(
    int32_t blockIdx, const TCubeTiling &tiling, int32_t &offsetA,
    int32_t &offsetB, int32_t &offsetC) {
    uint32_t mSingleBlocks = Ceiling(tiling.M, tiling.singleCoreM);
    uint32_t mCoreIndx = blockIdx % mSingleBlocks;
    uint32_t nCoreIndx = blockIdx / mSingleBlocks;

    offsetA = mCoreIndx * tiling.Ka * tiling.singleCoreM;
    if (isTransA) {
        offsetA = mCoreIndx * tiling.singleCoreM;
    }
    offsetB = nCoreIndx * tiling.singleCoreN;
    if (isTransB) {
        offsetB = nCoreIndx * tiling.Kb * tiling.singleCoreN;
    }
    offsetC = mCoreIndx * tiling.N * tiling.singleCoreM +
              nCoreIndx * tiling.singleCoreN;

    tailM = tiling.M - mCoreIndx * tiling.singleCoreM;
    tailM = tailM < tiling.singleCoreM ? tailM : tiling.singleCoreM;

    tailN = tiling.N - nCoreIndx * tiling.singleCoreN;
    tailN = tailN < tiling.singleCoreN ? tailN : tiling.singleCoreN;
}

extern "C" __global__ __aicore__ void mm_custom(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                                GM_ADDR workspace,
                                                GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    MmKernel<half, half, float> mm_kernel;
    AscendC::TPipe pipe;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm_kernel.matmulObj,
                      &tilingData.cubeTilingData);
    mm_kernel.Init(a, b, c, workspace, tilingData.localMemSize,
                   tilingData.cubeTilingData, tilingData.isTransA,
                   tilingData.isTransB);
    mm_kernel.Process();
}

// INT8×INT8→INT32 native
extern "C" __global__ __aicore__ void mm_custom_int8(GM_ADDR a, GM_ADDR b,
                                                     GM_ADDR c,
                                                     GM_ADDR workspace,
                                                     GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    MmKernel<int8_t, int8_t, int32_t> mm_kernel;
    AscendC::TPipe pipe;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm_kernel.matmulObj,
                      &tilingData.cubeTilingData);
    mm_kernel.Init(a, b, c, workspace, tilingData.localMemSize,
                   tilingData.cubeTilingData, tilingData.isTransA,
                   tilingData.isTransB);
    mm_kernel.Process();
}
