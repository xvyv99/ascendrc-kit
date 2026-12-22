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

// ---------------------------------------------------------------------------
// Zero-mem_bar dav-m300 __VEC_SCOPE__ FP32 helpers!
// CANN 9.2.5's BinaryRepeatParams Level-0 Add/Sub/Mul put mem_bar(VST_VLD)
// inside every repeat loop iteration (5x-10x slowdown). These helpers eliminate
// both mem_bar(VST_VLD) AND Brcb(PAT_VL8) via direct BRC_B32 broadcast loads.
// ---------------------------------------------------------------------------

// dst[r, 0..63] = src[r, 0..63] - sc[r]  (no Brcb, no mem_bar)
__aicore__ inline void sub_row_brc_64_f32(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& sc,
    uint32_t rows) {
    __ubuf__ float* pD = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* pS = (__ubuf__ float*)src.GetPhyAddr();
    __ubuf__ float* pC = (__ubuf__ float*)sc.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 a0, a1, s0, s1, d0, d1;
        vector_bool preg = pset_b32(PAT_ALL);
        const uint16_t pairs = static_cast<uint16_t>(rows >> 1u);
        for (uint16_t j = 0; j < pairs; ++j) {
            const uint32_t r = static_cast<uint32_t>(j) * 2u;
            const uint32_t o = r * 64u;
            vlds(s0, pC, r,      BRC_B32);
            vlds(s1, pC, r + 1u, BRC_B32);
            vlds(a0, pS + o,       0, NORM);
            vlds(a1, pS + o + 64u, 0, NORM);
            vsub(d0, a0, s0, preg, MODE_ZEROING);
            vsub(d1, a1, s1, preg, MODE_ZEROING);
            vsts(d0, pD + o,       0, NORM_B32, preg);
            vsts(d1, pD + o + 64u, 0, NORM_B32, preg);
        }
        if ((rows & 1u) != 0u) {
            const uint32_t r = rows - 1u;
            const uint32_t o = r * 64u;
            vlds(s0, pC, r, BRC_B32);
            vlds(a0, pS + o, 0, NORM);
            vsub(d0, a0, s0, preg, MODE_ZEROING);
            vsts(d0, pD + o, 0, NORM_B32, preg);
        }
    }
}

// dst[r, 0..127] = src[r, 0..127] * sc[r]  (no Brcb, no mem_bar)
__aicore__ inline void mul_row_brc_128_f32(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& sc,
    uint32_t rows) {
    __ubuf__ float* pD = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* pS = (__ubuf__ float*)src.GetPhyAddr();
    __ubuf__ float* pC = (__ubuf__ float*)sc.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 a0, a1, b0, b1, s0, s1, d0, d1, e0, e1;
        vector_bool preg = pset_b32(PAT_ALL);
        const uint16_t pairs = static_cast<uint16_t>(rows >> 1u);
        for (uint16_t j = 0; j < pairs; ++j) {
            const uint32_t r = static_cast<uint32_t>(j) * 2u;
            const uint32_t o = r * 128u;
            vlds(s0, pC, r,      BRC_B32);
            vlds(s1, pC, r + 1u, BRC_B32);
            vlds(a0, pS + o,        0, NORM);
            vlds(a1, pS + o + 64u,  0, NORM);
            vlds(b0, pS + o + 128u, 0, NORM);
            vlds(b1, pS + o + 192u, 0, NORM);
            vmul(d0, a0, s0, preg, MODE_ZEROING);
            vmul(d1, a1, s0, preg, MODE_ZEROING);
            vmul(e0, b0, s1, preg, MODE_ZEROING);
            vmul(e1, b1, s1, preg, MODE_ZEROING);
            vsts(d0, pD + o,        0, NORM_B32, preg);
            vsts(d1, pD + o + 64u,  0, NORM_B32, preg);
            vsts(e0, pD + o + 128u, 0, NORM_B32, preg);
            vsts(e1, pD + o + 192u, 0, NORM_B32, preg);
        }
        if ((rows & 1u) != 0u) {
            const uint32_t r = rows - 1u;
            const uint32_t o = r * 128u;
            vlds(s0, pC, r, BRC_B32);
            vlds(a0, pS + o,       0, NORM);
            vlds(a1, pS + o + 64u, 0, NORM);
            vmul(d0, a0, s0, preg, MODE_ZEROING);
            vmul(d1, a1, s0, preg, MODE_ZEROING);
            vsts(d0, pD + o,       0, NORM_B32, preg);
            vsts(d1, pD + o + 64u, 0, NORM_B32, preg);
        }
    }
}

// dst[r, 0..cols-1] = src[r, 0..cols-1] - sc[r]  (cols multiple of 64, no Brcb, no mem_bar)
__aicore__ inline void sub_row_brc_pow2_f32(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& sc,
    uint32_t cols,
    uint32_t rows) {
    __ubuf__ float* pD = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* pS = (__ubuf__ float*)src.GetPhyAddr();
    __ubuf__ float* pC = (__ubuf__ float*)sc.GetPhyAddr();
    const uint16_t n_chunks = static_cast<uint16_t>(cols / 64u);
    const uint16_t n_rows   = static_cast<uint16_t>(rows);
    __VEC_SCOPE__ {
        vector_f32 a, s, d;
        vector_bool preg = pset_b32(PAT_ALL);
        for (uint16_t r = 0; r < n_rows; ++r) {
            const uint32_t ro = static_cast<uint32_t>(r) * cols;
            vlds(s, pC, r, BRC_B32);
            for (uint16_t c = 0; c < n_chunks; ++c) {
                const uint32_t o = ro + static_cast<uint32_t>(c) * 64u;
                vlds(a, pS + o, 0, NORM);
                vsub(d, a, s, preg, MODE_ZEROING);
                vsts(d, pD + o, 0, NORM_B32, preg);
            }
        }
    }
}

// dst[r, 0..cols-1] = src[r, 0..cols-1] * sc[r]  (cols multiple of 64, no Brcb, no mem_bar)
__aicore__ inline void mul_row_brc_pow2_f32(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& sc,
    uint32_t cols,
    uint32_t rows) {
    __ubuf__ float* pD = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* pS = (__ubuf__ float*)src.GetPhyAddr();
    __ubuf__ float* pC = (__ubuf__ float*)sc.GetPhyAddr();
    const uint16_t n_chunks = static_cast<uint16_t>(cols / 64u);
    const uint16_t n_rows   = static_cast<uint16_t>(rows);
    __VEC_SCOPE__ {
        vector_f32 a, s, d;
        vector_bool preg = pset_b32(PAT_ALL);
        for (uint16_t r = 0; r < n_rows; ++r) {
            const uint32_t ro = static_cast<uint32_t>(r) * cols;
            vlds(s, pC, r, BRC_B32);
            for (uint16_t c = 0; c < n_chunks; ++c) {
                const uint32_t o = ro + static_cast<uint32_t>(c) * 64u;
                vlds(a, pS + o, 0, NORM);
                vmul(d, a, s, preg, MODE_ZEROING);
                vsts(d, pD + o, 0, NORM_B32, preg);
            }
        }
    }
}

// dst[r, 0..cols-1] = src[r, 0..cols-1] * w[0..cols-1]  (cols multiple of 64, no mem_bar)
__aicore__ inline void mul_row_vec_pow2_f32(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& w,
    uint32_t cols,
    uint32_t rows) {
    __ubuf__ float* pD = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* pS = (__ubuf__ float*)src.GetPhyAddr();
    __ubuf__ float* pW = (__ubuf__ float*)w.GetPhyAddr();
    const uint16_t n_chunks = static_cast<uint16_t>(cols / 64u);
    const uint16_t n_rows   = static_cast<uint16_t>(rows);
    __VEC_SCOPE__ {
        vector_f32 a, wv, d;
        vector_bool preg = pset_b32(PAT_ALL);
        for (uint16_t c = 0; c < n_chunks; ++c) {
            const uint32_t co = static_cast<uint32_t>(c) * 64u;
            vlds(wv, pW + co, 0, NORM);
            for (uint16_t r = 0; r < n_rows; ++r) {
                const uint32_t o = static_cast<uint32_t>(r) * cols + co;
                vlds(a, pS + o, 0, NORM);
                vmul(d, a, wv, preg, MODE_ZEROING);
                vsts(d, pD + o, 0, NORM_B32, preg);
            }
        }
    }
}

// Fused 1-pass Q = RMSNorm(X) * W -> NeoX RoPE (head_dim=128).
// Eliminates Brcb, intermediate ubT0/ubT1 writes, ALL PipeBarriers, and ALL mem_bar(VST_VLD)!
__aicore__ inline void rms_norm_rope_d128_f32(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& rstd,
    const AscendC::LocalTensor<float>& w,
    const AscendC::LocalTensor<float>& cos64,
    const AscendC::LocalTensor<float>& sin64,
    uint32_t heads) {
    __ubuf__ float* pD = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* pX = (__ubuf__ float*)src.GetPhyAddr();
    __ubuf__ float* pR = (__ubuf__ float*)rstd.GetPhyAddr();
    __ubuf__ float* pW = (__ubuf__ float*)w.GetPhyAddr();
    __ubuf__ float* pC = (__ubuf__ float*)cos64.GetPhyAddr();
    __ubuf__ float* pS = (__ubuf__ float*)sin64.GetPhyAddr();
    const uint16_t n_h = static_cast<uint16_t>(heads);
    __VEC_SCOPE__ {
        vector_f32 w0, w1, vc, vs, rs, x0, x1, t0, t1, y0, y1;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(w0, pW,        0, NORM);
        vlds(w1, pW + 64u,  0, NORM);
        vlds(vc, pC,        0, NORM);
        vlds(vs, pS,        0, NORM);
        for (uint16_t h = 0; h < n_h; ++h) {
            const uint32_t o = static_cast<uint32_t>(h) * 128u;
            vlds(rs, pR, h, BRC_B32);
            vlds(x0, pX + o,       0, NORM);
            vlds(x1, pX + o + 64u, 0, NORM);
            vmul(x0, x0, rs, preg, MODE_ZEROING);
            vmul(x1, x1, rs, preg, MODE_ZEROING);
            vmul(x0, x0, w0, preg, MODE_ZEROING);
            vmul(x1, x1, w1, preg, MODE_ZEROING);
            vmul(t0, x0, vc, preg, MODE_ZEROING);
            vmul(t1, x1, vs, preg, MODE_ZEROING);
            vsub(y0, t0, t1, preg, MODE_ZEROING);
            vmul(t0, x0, vs, preg, MODE_ZEROING);
            vmul(t1, x1, vc, preg, MODE_ZEROING);
            vadd(y1, t0, t1, preg, MODE_ZEROING);
            vsts(y0, pD + o,       0, NORM_B32, preg);
            vsts(y1, pD + o + 64u, 0, NORM_B32, preg);
        }
    }
}

// Fused 1-pass NeoX RoPE (head_dim=128) for `heads` heads (no mem_bar, no ubT0/ubT1!).
__aicore__ inline void neox_rope_d128_f32(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& cos64,
    const AscendC::LocalTensor<float>& sin64,
    uint32_t heads) {
    __ubuf__ float* pD = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* pX = (__ubuf__ float*)src.GetPhyAddr();
    __ubuf__ float* pC = (__ubuf__ float*)cos64.GetPhyAddr();
    __ubuf__ float* pS = (__ubuf__ float*)sin64.GetPhyAddr();
    const uint16_t n_h = static_cast<uint16_t>(heads);
    __VEC_SCOPE__ {
        vector_f32 vc, vs, x0, x1, t0, t1, y0, y1;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(vc, pC, 0, NORM);
        vlds(vs, pS, 0, NORM);
        for (uint16_t h = 0; h < n_h; ++h) {
            const uint32_t o = static_cast<uint32_t>(h) * 128u;
            vlds(x0, pX + o,       0, NORM);
            vlds(x1, pX + o + 64u, 0, NORM);
            vmul(t0, x0, vc, preg, MODE_ZEROING);
            vmul(t1, x1, vs, preg, MODE_ZEROING);
            vsub(y0, t0, t1, preg, MODE_ZEROING);
            vmul(t0, x0, vs, preg, MODE_ZEROING);
            vmul(t1, x1, vc, preg, MODE_ZEROING);
            vadd(y1, t0, t1, preg, MODE_ZEROING);
            vsts(y0, pD + o,       0, NORM_B32, preg);
            vsts(y1, pD + o + 64u, 0, NORM_B32, preg);
        }
    }
}

// Compute sum_sq[r] = sum(x[r, 0..127]^2) for `rows` heads of dim 128 in 1 pass (no mem_bar!).
__aicore__ inline void sq_fold_d128_f32(
    const AscendC::LocalTensor<float>& dst64,
    const AscendC::LocalTensor<float>& src128,
    uint32_t rows) {
    __ubuf__ float* pD = (__ubuf__ float*)dst64.GetPhyAddr();
    __ubuf__ float* pX = (__ubuf__ float*)src128.GetPhyAddr();
    const uint16_t n_r = static_cast<uint16_t>(rows);
    __VEC_SCOPE__ {
        vector_f32 x0, x1;
        vector_bool preg = pset_b32(PAT_ALL);
        for (uint16_t r = 0; r < n_r; ++r) {
            const uint32_t ox = static_cast<uint32_t>(r) * 128u;
            const uint32_t od = static_cast<uint32_t>(r) * 64u;
            vlds(x0, pX + ox,       0, NORM);
            vlds(x1, pX + ox + 64u, 0, NORM);
            vmul(x0, x0, x0, preg, MODE_ZEROING);
            vmul(x1, x1, x1, preg, MODE_ZEROING);
            vadd(x0, x0, x1, preg, MODE_ZEROING);
            vsts(x0, pD + od, 0, NORM_B32, preg);
        }
    }
}

// Fast decode QK dot-product: prod[r, 0..127] = k[r, 0..127] * q[0..127] (no loop overhead!).
__aicore__ inline void mul_rows_q_128_f32(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& k,
    const AscendC::LocalTensor<float>& q,
    uint32_t rows) {
    __ubuf__ float* pD = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* pK = (__ubuf__ float*)k.GetPhyAddr();
    __ubuf__ float* pQ = (__ubuf__ float*)q.GetPhyAddr();
    const uint16_t n_r = static_cast<uint16_t>(rows);
    __VEC_SCOPE__ {
        vector_f32 q0, q1, k0, k1, d0, d1;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(q0, pQ,       0, NORM);
        vlds(q1, pQ + 64u, 0, NORM);
        for (uint16_t r = 0; r < n_r; ++r) {
            const uint32_t o = static_cast<uint32_t>(r) * 128u;
            vlds(k0, pK + o,       0, NORM);
            vlds(k1, pK + o + 64u, 0, NORM);
            vmul(d0, k0, q0, preg, MODE_ZEROING);
            vmul(d1, k1, q1, preg, MODE_ZEROING);
            vsts(d0, pD + o,       0, NORM_B32, preg);
            vsts(d1, pD + o + 64u, 0, NORM_B32, preg);
        }
    }
}

}  // namespace asckit::vec
