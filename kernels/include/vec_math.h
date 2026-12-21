#pragma once

#include "kernel_operator.h"

namespace asckit::vec {

// Hardware Rsqrt on dav-m300 FP32 has ~2e-3 relative error.
// One Newton-Raphson iteration refines it to full FP32 accuracy:
//   y = y * (1.5 - 0.5 * x * y * y)
__aicore__ inline void rsqrt_nr_f32(const AscendC::LocalTensor<float>& dst,
                                    const AscendC::LocalTensor<float>& src,
                                    const AscendC::LocalTensor<float>& tmp1,
                                    const AscendC::LocalTensor<float>& tmp2,
                                    uint32_t count) {
    AscendC::Rsqrt(dst, src, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tmp1, dst, dst, count);      // y^2
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tmp2, src, tmp1, count);     // x * y^2
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tmp2, tmp2, -0.5f, count);  // -0.5 * x * y^2
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp2, tmp2, 1.5f, count);   // 1.5 - 0.5 * x * y^2
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(dst, dst, tmp2, count);      // refined y
}

// Hardware Reciprocal on dav-m300 FP32 has ~2e-3 relative error.
// One Newton-Raphson iteration: y = y * (2.0 - x * y).
__aicore__ inline void reciprocal_nr_f32(const AscendC::LocalTensor<float>& dst,
                                         const AscendC::LocalTensor<float>& src,
                                         const AscendC::LocalTensor<float>& tmp,
                                         uint32_t count) {
    AscendC::Reciprocal(dst, src, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tmp, src, dst, count);       // x * y
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tmp, tmp, -1.0f, count);    // -x * y
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp, tmp, 2.0f, count);     // 2 - x * y
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(dst, dst, tmp, count);       // refined y
}

}  // namespace asckit::vec
