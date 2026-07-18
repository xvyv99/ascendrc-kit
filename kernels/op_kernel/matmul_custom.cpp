#include <inttypes.h>

#include "../common/utils.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace matmul;

constexpr int32_t BUFFER_NUM = 2;

template <typename aType, typename bType, typename cType>
class MatmulKernel {
   public:
    __aicore__ inline MatmulKernel(){};
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                GM_ADDR workspace, uint64_t memSize,
                                uint64_t a_stride, uint64_t b_stride,
                                uint64_t c_stride, uint64_t batch,
                                const TCubeTiling &tiling, bool isTransA,
                                bool isTransB);
    template <bool setTmpSpace = false>
    __aicore__ inline void Process(AscendC::TPipe *pipe);

    __aicore__ inline void CalcOffset(int32_t blockIdx,
                                      const TCubeTiling &tiling,
                                      int32_t &offsetA, int32_t &offsetB,
                                      int32_t &offsetC);

    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>>
        matmulObj;

   private:
    AscendC::GlobalTensor<aType> aGlobal;
    AscendC::GlobalTensor<bType> bGlobal;
    AscendC::GlobalTensor<cType> cGlobal;

    TCubeTiling tiling;
    uint64_t localMemSize = 0;

    bool isTransA;
    bool isTransB;
    uint64_t a_stride;
    uint64_t b_stride;
    uint64_t c_stride;
    uint64_t batch;
};

/**
 * @brief  Set matmul input and output gm addr of current core.
 * @param  a: A matrix gm addr.
 * @param  b: B matrix gm addr.
 * @param  c: C matrix gm addr.
 * @param  workspace: Temporary gm space addr required by matmul calc.
 * @param  tiling: matmul tiling data.
 * @retval None
 */
template <typename aType, typename bType, typename cType>
__aicore__ inline void MatmulKernel<aType, bType, cType>::Init(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, uint64_t memSize,
    uint64_t a_stride, uint64_t b_stride, uint64_t c_stride, uint64_t batch,
    const TCubeTiling &tiling, bool isTransA, bool isTransB) {
    this->tiling = tiling;
    this->localMemSize = memSize;
    this->a_stride = a_stride;
    this->b_stride = b_stride;
    this->c_stride = c_stride;
    this->batch = batch;

    this->isTransA = isTransA;
    this->isTransB = isTransB;

    aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ aType *>(a),
                            this->batch * this->a_stride);
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bType *>(b),
                            this->batch * this->b_stride);
    cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ cType *>(c),
                            this->batch * this->c_stride);

    int32_t offsetA = 0;
    int32_t offsetB = 0;
    int32_t offsetC = 0;

    CalcOffset(GetBlockIdx(), tiling, offsetA, offsetB,
               offsetC);  // Calculate the gm offset based on the blockidx.
    aGlobal = aGlobal[offsetA];
    bGlobal = bGlobal[offsetB];
    cGlobal = cGlobal[offsetC];
    if (GetSysWorkSpacePtr() == nullptr) {
        return;
    }
}

/**
 * @brief  Main process of matmul calculation.
 * @param  pipe: Global memory and sync management TPipe object.
 * @retval None
 */
template <typename aType, typename bType, typename cType>
template <bool setTmpSpace>
__aicore__ inline void MatmulKernel<aType, bType, cType>::Process(
    AscendC::TPipe *pipe) {
    if (GetBlockIdx() >= 1) {
        return;
    }

    // Set temp UB space if the setTmpSpace is true.
    if constexpr (setTmpSpace) {
        AscendC::TBuf<> tmpMMFormatUb;
        AscendC::LocalTensor<uint8_t> mmformatUb;
        pipe->InitBuffer(tmpMMFormatUb, localMemSize);
        mmformatUb = tmpMMFormatUb.Get<uint8_t>(localMemSize);
        matmulObj.SetLocalWorkspace(mmformatUb);
    }

    for (int32_t i = 0; i < this->batch; i++) {
        matmulObj.SetTensorA(aGlobal, isTransA);
        matmulObj.SetTensorB(bGlobal, isTransB);
        matmulObj.DisableBias();
        matmulObj.IterateAll(cGlobal);
        matmulObj.End();

        aGlobal = aGlobal[this->a_stride];
        bGlobal = bGlobal[this->b_stride];
        cGlobal = cGlobal[this->c_stride];
    }
}

/**
 * @brief  Calculate the gm offset based on the blockidx.
 * @param  blockIdx: Current Core blockidx.
 * @param  tiling: Matmul tiling data.
 * @param  offsetA: Gm offset of A matrix.
 * @param  offsetB: Gm offset of B matrix.
 * @param  offsetC: Gm offset of C matrix.
 * @retval None
 */
template <typename aType, typename bType, typename cType>
__aicore__ inline void MatmulKernel<aType, bType, cType>::CalcOffset(
    int32_t blockIdx, const TCubeTiling &tiling, int32_t &offsetA,
    int32_t &offsetB, int32_t &offsetC) {
    auto mSingleBlocks = Ceiling(tiling.M, tiling.singleCoreM);
    auto mCoreIndx = blockIdx % mSingleBlocks;
    auto nCoreIndx = blockIdx / mSingleBlocks;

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

    // process with tail block
    int tailM = tiling.M - mCoreIndx * tiling.singleCoreM;
    tailM = tailM < tiling.singleCoreM ? tailM : tiling.singleCoreM;
    int tailN = tiling.N - nCoreIndx * tiling.singleCoreN;
    tailN = tailN < tiling.singleCoreN ? tailN : tiling.singleCoreN;
    if (tailM < tiling.singleCoreM || tailN < tiling.singleCoreN) {
        matmulObj.SetTail(tailM, tailN);
    }
}

/**
 * @brief  matmul kernel function entry.
 * @param  a: A matrix gm addr.
 * @param  b: B matrix gm addr.
 * @param  c: C matrix gm addr.
 * @param  workspace: Temporary gm space addr required by matmul calc.
 * @param  tiling: Tiling data addr.
 * @retval None
 */
extern "C" __global__ __aicore__ void matmul_custom(GM_ADDR a, GM_ADDR b,
                                                    GM_ADDR c,
                                                    GM_ADDR workspace,
                                                    GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    MatmulKernel<half, half, float> matmul_kernel;
    AscendC::TPipe pipe;

    REGIST_MATMUL_OBJ(
        &pipe, GetSysWorkSpacePtr(), matmul_kernel.matmulObj,
        &tilingData.cubeTilingData);  // Initialize the matmul object.
    matmul_kernel.Init(
        a, b, c, workspace, tilingData.localMemSize, tilingData.a_stride,
        tilingData.b_stride, tilingData.c_stride, tilingData.batch,
        tilingData.cubeTilingData, tilingData.isTransA, tilingData.isTransB);
    if (TILING_KEY_IS(1)) {
        matmul_kernel.Process(&pipe);
    } else if (TILING_KEY_IS(2)) {
        matmul_kernel.Process<true>(&pipe);
    }
}
