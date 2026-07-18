#include "kernel_operator.h"
constexpr int32_t BUFFER_NUM = 2;  // tensor num for each queue

class CastKernel {
   public:
    __aicore__ inline CastKernel() {}
    __aicore__ inline void Init(GM_ADDR src, GM_ADDR dst, uint32_t totalLength,
                                uint32_t tileNum) {
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        srcGm.SetGlobalBuffer((__gm__ DTYPE_SRC *)src +
                                  this->blockLength * AscendC::GetBlockIdx(),
                              this->blockLength);
        dstGm.SetGlobalBuffer((__gm__ DTYPE_DST *)dst +
                                  this->blockLength * AscendC::GetBlockIdx(),
                              this->blockLength);
        pipe.InitBuffer(inQueueSrc, BUFFER_NUM,
                        this->tileLength * sizeof(DTYPE_SRC));
        pipe.InitBuffer(outQueueDst, BUFFER_NUM,
                        this->tileLength * sizeof(DTYPE_DST));
    }
    __aicore__ inline void Process() {
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

   private:
    __aicore__ inline void CopyIn(int32_t progress) {
        AscendC::LocalTensor<DTYPE_SRC> srcLocal =
            inQueueSrc.AllocTensor<DTYPE_SRC>();
        AscendC::DataCopy(srcLocal, srcGm[progress * this->tileLength],
                          this->tileLength);
        inQueueSrc.EnQue(srcLocal);
    }
    __aicore__ inline void Compute(int32_t progress) {
        AscendC::LocalTensor<DTYPE_SRC> srcLocal =
            inQueueSrc.DeQue<DTYPE_SRC>();
        AscendC::LocalTensor<DTYPE_DST> dstLocal =
            outQueueDst.AllocTensor<DTYPE_DST>();
        AscendC::Cast(dstLocal, srcLocal, AscendC::RoundMode::CAST_CEIL,
                      this->tileLength);
        outQueueDst.EnQue<DTYPE_DST>(dstLocal);
        inQueueSrc.FreeTensor(srcLocal);
    }
    __aicore__ inline void CopyOut(int32_t progress) {
        AscendC::LocalTensor<DTYPE_DST> dstLocal =
            outQueueDst.DeQue<DTYPE_DST>();
        AscendC::DataCopy(dstGm[progress * this->tileLength], dstLocal,
                          this->tileLength);
        outQueueDst.FreeTensor(dstLocal);
    }

   private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueSrc;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueDst;
    AscendC::GlobalTensor<DTYPE_SRC> srcGm;
    AscendC::GlobalTensor<DTYPE_DST> dstGm;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
};

extern "C" __global__ __aicore__ void cast_i32_to_f32_custom(GM_ADDR src,
                                                             GM_ADDR dst,
                                                             GM_ADDR workspace,
                                                             GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    CastKernel op;
    op.Init(src, dst, tiling_data.totalLength, tiling_data.tileNum);
    op.Process();
}

extern "C" __global__ __aicore__ void cast_f16_to_i8_custom(GM_ADDR src,
                                                            GM_ADDR dst,
                                                            GM_ADDR workspace,
                                                            GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    CastKernel op;
    op.Init(src, dst, tiling_data.totalLength, tiling_data.tileNum);
    op.Process();
}

extern "C" __global__ __aicore__ void cast_custom(GM_ADDR src, GM_ADDR dst,
                                                  GM_ADDR workspace,
                                                  GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    CastKernel op;
    op.Init(src, dst, tiling_data.totalLength, tiling_data.tileNum);
    op.Process();
}
