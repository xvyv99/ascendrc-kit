#include "asckit/llm.h"

#include "abi_params.h"
#include "llm/rope_lut.hpp"
#include "runtime/launch_helper.hpp"

namespace {
using asckit::ops::dev_addr;
using asckit::ops::fits_u32;
using asckit::ops::launch_bundle;
}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_llm_add_rms_norm_f32(asckit_ctx_t ctx,
                                                       int64_t      rows,
                                                       int64_t      cols,
                                                       const float* x,
                                                       const float* residual,
                                                       const float* w,
                                                       float*       out_norm,
                                                       float*       out_sum,
                                                       float        eps) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || residual == nullptr || out_norm == nullptr ||
        !fits_u32(rows) || !fits_u32(cols)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_add_rms_norm_f32: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;

    asckit_norm_params_t p{};
    p.x        = dev_addr(x);
    p.residual = dev_addr(residual);
    p.w        = dev_addr(w);
    p.out_norm = dev_addr(out_norm);
    p.out_sum  = dev_addr(out_sum);
    p.rows     = static_cast<uint32_t>(rows);
    p.cols     = static_cast<uint32_t>(cols);
    p.eps      = eps;
    p.flags    = ((w != nullptr) ? 1u : 0u) | (1u << 2) | ((out_sum != nullptr) ? (1u << 3) : 0u);
    return launch_bundle(ctx, "norm", "asckit_k_add_rms_norm_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_rope_f32(asckit_ctx_t   ctx,
                                               const float*   x,
                                               const int32_t* pos,
                                               const float*   freq_factors,
                                               float*         dst,
                                               int64_t        ne0,
                                               int64_t        ne1,
                                               int64_t        ne2,
                                               int32_t        n_dims,
                                               int32_t        mode,
                                               int32_t        n_ctx_orig,
                                               float          freq_base,
                                               float          freq_scale,
                                               float          ext_factor,
                                               float          attn_factor,
                                               float          beta_fast,
                                               float          beta_slow) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || pos == nullptr || dst == nullptr ||
        !fits_u32(ne0) || !fits_u32(ne1) || !fits_u32(ne2) || n_dims <= 0 || (n_dims & 1) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_rope_f32: invalid argument");
    }
    if (ne0 == 0 || ne1 == 0 || ne2 == 0) return ASCKIT_OK;
    if (ne0 > 1024) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_llm_rope_f32: head_dim > 1024 unsupported");
    }
    if (mode != ASCKIT_ROPE_NORMAL && mode != ASCKIT_ROPE_NEOX) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED,
                         "asckit_llm_rope_f32: only NORMAL(0) and NEOX(2) supported");
    }

    asckit_rope_params_t p{};
    p.x            = dev_addr(x);
    p.pos          = dev_addr(pos);
    p.freq_factors = dev_addr(freq_factors);
    p.dst          = dev_addr(dst);
    p.ne0          = static_cast<uint32_t>(ne0);
    p.ne1          = static_cast<uint32_t>(ne1);
    p.ne2          = static_cast<uint32_t>(ne2);
    p.n_dims       = static_cast<uint32_t>(n_dims);
    p.mode         = static_cast<uint32_t>(mode);
    p.n_ctx_orig   = static_cast<uint32_t>(n_ctx_orig > 0 ? n_ctx_orig : 1);
    p.freq_base    = freq_base;
    p.freq_scale   = freq_scale;
    p.ext_factor   = ext_factor;
    p.attn_factor  = attn_factor;
    p.beta_fast    = beta_fast;
    p.beta_slow    = beta_slow;

    if (freq_factors == nullptr && ext_factor == 0.0f && freq_scale == 1.0f &&
        attn_factor == 1.0f && mode == ASCKIT_ROPE_NEOX && n_dims == ne0 &&
        ne0 == 128 && ne1 <= 255 &&
        asckit::llm::ensure_rope_lut_d128(ctx, freq_base)) {
        p.cos_lut  = dev_addr(ctx->rope_cos_lut);
        p.sin_lut  = dev_addr(ctx->rope_sin_lut);
        p.lut_rows = ctx->rope_lut_rows;
    }

    return launch_bundle(ctx, "rope", "asckit_k_rope_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_rms_norm_rope_f32(asckit_ctx_t   ctx,
                                                        const float*   x,
                                                        const float*   w,
                                                        const int32_t* pos,
                                                        float*         dst,
                                                        int64_t        ne0,
                                                        int64_t        ne1,
                                                        int64_t        ne2,
                                                        float          eps,
                                                        float          freq_base) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || w == nullptr || pos == nullptr || dst == nullptr ||
        ne0 != 128 || !fits_u32(ne1) || !fits_u32(ne2) || ne1 > 255 || ne2 > 4096) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_llm_rms_norm_rope_f32: unsupported shape");
    }
    if (ne1 == 0 || ne2 == 0) return ASCKIT_OK;

    if (!asckit::llm::ensure_rope_lut_d128(ctx, freq_base)) {
        return ctx->fail(ASCKIT_ERR_OOM, "asckit_llm_rms_norm_rope_f32: failed to build LUT");
    }

    asckit_rms_rope_params_t p{};
    p.x        = dev_addr(x);
    p.w        = dev_addr(w);
    p.pos      = dev_addr(pos);
    p.dst      = dev_addr(dst);
    p.cos_lut  = dev_addr(ctx->rope_cos_lut);
    p.sin_lut  = dev_addr(ctx->rope_sin_lut);
    p.ne1      = static_cast<uint32_t>(ne1);
    p.ne2      = static_cast<uint32_t>(ne2);
    p.lut_rows = ctx->rope_lut_rows;
    p.eps      = eps;
    return launch_bundle(ctx, "rope", "asckit_k_rms_norm_rope_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_flash_attn_f16kv(asckit_ctx_t      ctx,
                                                       int64_t           D,
                                                       int64_t           N_q,
                                                       int64_t           N_kv,
                                                       int64_t           H_q,
                                                       int64_t           H_kv,
                                                       const float*      Q,
                                                       int64_t           q_nb1_elems,
                                                       int64_t           q_nb2_elems,
                                                       const aclFloat16* K,
                                                       int64_t           k_nb1_elems,
                                                       int64_t           k_nb2_elems,
                                                       const aclFloat16* V,
                                                       int64_t           v_nb1_elems,
                                                       int64_t           v_nb2_elems,
                                                       const aclFloat16* mask,
                                                       int64_t           m_nb1_elems,
                                                       float             scale,
                                                       int32_t           is_causal,
                                                       float*            O,
                                                       int64_t           o_nb1_elems,
                                                       int64_t           o_nb2_elems) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (D != 128 || N_q <= 0 || N_kv <= 0 || H_q <= 0 || H_kv <= 0 || (H_q % H_kv) != 0 ||
        (H_q / H_kv) > 8 || Q == nullptr || K == nullptr || V == nullptr || O == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_flash_attn_f16kv: invalid argument");
    }
    if ((k_nb1_elems % 16) != 0 || (v_nb1_elems % 16) != 0) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED,
                         "asckit_llm_flash_attn_f16kv: K/V row stride must be 16-elem aligned");
    }

    asckit_flash_attn_params_t p{};
    p.Q     = dev_addr(Q);
    p.K     = dev_addr(K);
    p.V     = dev_addr(V);
    p.mask  = dev_addr(mask);
    p.O     = dev_addr(O);
    p.D     = static_cast<uint32_t>(D);
    p.N_q   = static_cast<uint32_t>(N_q);
    p.N_kv  = static_cast<uint32_t>(N_kv);
    p.H_q   = static_cast<uint32_t>(H_q);
    p.H_kv  = static_cast<uint32_t>(H_kv);
    p.flags = (mask != nullptr ? 1u : 0u) | (is_causal != 0 ? 2u : 0u);
    p.scale = scale;
    p.q_nb1 = static_cast<uint64_t>(q_nb1_elems);
    p.q_nb2 = static_cast<uint64_t>(q_nb2_elems);
    p.k_nb1 = static_cast<uint64_t>(k_nb1_elems);
    p.k_nb2 = static_cast<uint64_t>(k_nb2_elems);
    p.v_nb1 = static_cast<uint64_t>(v_nb1_elems);
    p.v_nb2 = static_cast<uint64_t>(v_nb2_elems);
    p.m_nb1 = static_cast<uint64_t>(m_nb1_elems);
    p.o_nb1 = static_cast<uint64_t>(o_nb1_elems);
    p.o_nb2 = static_cast<uint64_t>(o_nb2_elems);
    return launch_bundle(ctx, "flash_attn", "asckit_k_flash_attn_f16kv", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_gemv_gqa_f16(asckit_ctx_t      ctx,
                                                   int64_t           n_heads,
                                                   int64_t           n_kv_heads,
                                                   int64_t           N,
                                                   int64_t           K,
                                                   const float*      A_f32,
                                                   int64_t           stride_a_elems,
                                                   const aclFloat16* B_f16,
                                                   int64_t           stride_b_elems,
                                                   float*            C_f32,
                                                   int64_t           stride_c_elems) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 || (n_heads / n_kv_heads) > 8 ||
        N <= 0 || (K != 64 && K != 128 && K != 256 && K != 512) ||
        A_f32 == nullptr || B_f16 == nullptr || C_f32 == nullptr) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_gemv_gqa_f16: invalid argument");
    }

    asckit_gqa_gemv_params_t p{};
    p.A          = dev_addr(A_f32);
    p.B          = dev_addr(B_f16);
    p.C          = dev_addr(C_f32);
    p.n_heads    = static_cast<uint32_t>(n_heads);
    p.n_kv_heads = static_cast<uint32_t>(n_kv_heads);
    p.N          = static_cast<uint32_t>(N);
    p.K          = static_cast<uint32_t>(K);
    p.stride_a   = static_cast<uint64_t>(stride_a_elems);
    p.stride_b   = static_cast<uint64_t>(stride_b_elems);
    p.stride_c   = static_cast<uint64_t>(stride_c_elems);
    return launch_bundle(ctx, "gemv_f16", "asckit_k_gemv_f16_f32_bhead", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_kv_scatter_t2d_f16(asckit_ctx_t      ctx,
                                                         const aclFloat16* src,
                                                         aclFloat16*       dst,
                                                         int64_t           T_len,
                                                         int64_t           S,
                                                         int64_t           pos0,
                                                         int64_t           row_stride) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || dst == nullptr || pos0 < 0 || row_stride <= 0 ||
        !fits_u32(T_len) || !fits_u32(S) || !fits_u32(row_stride)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_kv_scatter_t2d_f16: invalid argument");
    }
    if (T_len == 0 || S == 0) return ASCKIT_OK;

    asckit_rows_params_t p{};
    p.src      = dev_addr(src);
    p.idx      = static_cast<uint64_t>(pos0);
    p.dst      = dev_addr(dst);
    p.src_rows = static_cast<uint32_t>(T_len);
    p.cols     = static_cast<uint32_t>(S);
    p.dst_rows = static_cast<uint32_t>(row_stride);
    return launch_bundle(ctx, "indexing", "asckit_k_set_rows_f16_transpose_2d", &p, sizeof(p));
}

}  // extern "C"
