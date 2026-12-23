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

ASCKIT_API asckit_status_t asckit_llm_rope_multi_f32(asckit_ctx_t   ctx,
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
                                                     float          beta_slow,
                                                     const int32_t  sections[4]) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || pos == nullptr || dst == nullptr || sections == nullptr ||
        !fits_u32(ne0) || !fits_u32(ne1) || !fits_u32(ne2) || n_dims <= 0 || (n_dims & 1) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_rope_multi_f32: invalid argument");
    }
    if (ne0 == 0 || ne1 == 0 || ne2 == 0) return ASCKIT_OK;
    if (ne0 > 1024) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_llm_rope_multi_f32: head_dim > 1024 unsupported");
    }
    if (mode != 8 && mode != 40) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED,
                         "asckit_llm_rope_multi_f32: only MROPE(8) and IMROPE(40) supported");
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
    for (int i = 0; i < 4; ++i) p.sections[i] = sections[i];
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

ASCKIT_API asckit_status_t asckit_llm_ssm_conv_f32(asckit_ctx_t ctx,
                                                   int64_t      d_conv,
                                                   int64_t      d_inner,
                                                   int64_t      n_t,
                                                   int64_t      n_s,
                                                   const float* sx,
                                                   const float* c,
                                                   float*       dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (sx == nullptr || c == nullptr || dst == nullptr ||
        !fits_u32(d_conv) || !fits_u32(d_inner) || !fits_u32(n_t) || !fits_u32(n_s) ||
        d_conv <= 0 || d_inner <= 0 || n_t <= 0 || n_s <= 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_ssm_conv_f32: invalid argument");
    }

    asckit_ssm_conv_params_t p{};
    p.sx      = dev_addr(sx);
    p.c       = dev_addr(c);
    p.dst     = dev_addr(dst);
    p.d_conv  = static_cast<uint32_t>(d_conv);
    p.d_inner = static_cast<uint32_t>(d_inner);
    p.n_t     = static_cast<uint32_t>(n_t);
    p.n_s     = static_cast<uint32_t>(n_s);
    return launch_bundle(ctx, "ssm_conv", "asckit_k_ssm_conv_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_gated_delta_net_f32(asckit_ctx_t ctx,
                                                          int64_t      S_v,
                                                          int64_t      H_q,
                                                          int64_t      H_k,
                                                          int64_t      H_v,
                                                          int64_t      n_tokens,
                                                          int64_t      n_seqs,
                                                          int64_t      rq3,
                                                          int64_t      rk3,
                                                          int32_t      g_is_vec,
                                                          int64_t      K_snap,
                                                          float        scale,
                                                          const float* q, int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                                                          const float* k, int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                                                          const float* v, int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                                                          const float* g, int64_t g_nb1, int64_t g_nb2, int64_t g_nb3,
                                                          const float* beta, int64_t b_nb1, int64_t b_nb2, int64_t b_nb3,
                                                          const float* state, int64_t state_seq_stride,
                                                          float*       out_attn,
                                                          float*       out_state) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || beta == nullptr ||
        state == nullptr || out_attn == nullptr || out_state == nullptr ||
        S_v <= 0 || S_v > 128 || H_q <= 0 || H_k <= 0 || H_v <= 0 ||
        n_tokens <= 0 || n_seqs <= 0 || rq3 <= 0 || rk3 <= 0 || K_snap <= 0 ||
        (H_v % H_q) != 0 || (H_v % H_k) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_gated_delta_net_f32: invalid argument");
    }

    asckit_gdn_params_t p{};
    p.q                = dev_addr(q);
    p.k                = dev_addr(k);
    p.v                = dev_addr(v);
    p.g                = dev_addr(g);
    p.beta             = dev_addr(beta);
    p.state            = dev_addr(state);
    p.out_attn         = dev_addr(out_attn);
    p.out_state        = dev_addr(out_state);
    p.S_v              = static_cast<uint32_t>(S_v);
    p.H_q              = static_cast<uint32_t>(H_q);
    p.H_k              = static_cast<uint32_t>(H_k);
    p.H_v              = static_cast<uint32_t>(H_v);
    p.n_tokens         = static_cast<uint32_t>(n_tokens);
    p.n_seqs           = static_cast<uint32_t>(n_seqs);
    p.rq3              = static_cast<uint32_t>(rq3);
    p.rk3              = static_cast<uint32_t>(rk3);
    p.g_is_vec         = g_is_vec ? 1u : 0u;
    p.K_snap           = static_cast<uint32_t>(K_snap);
    p.scale            = scale;
    p.q_nb1            = static_cast<uint64_t>(q_nb1);
    p.q_nb2            = static_cast<uint64_t>(q_nb2);
    p.q_nb3            = static_cast<uint64_t>(q_nb3);
    p.k_nb1            = static_cast<uint64_t>(k_nb1);
    p.k_nb2            = static_cast<uint64_t>(k_nb2);
    p.k_nb3            = static_cast<uint64_t>(k_nb3);
    p.v_nb1            = static_cast<uint64_t>(v_nb1);
    p.v_nb2            = static_cast<uint64_t>(v_nb2);
    p.v_nb3            = static_cast<uint64_t>(v_nb3);
    p.g_nb1            = static_cast<uint64_t>(g_nb1);
    p.g_nb2            = static_cast<uint64_t>(g_nb2);
    p.g_nb3            = static_cast<uint64_t>(g_nb3);
    p.b_nb1            = static_cast<uint64_t>(b_nb1);
    p.b_nb2            = static_cast<uint64_t>(b_nb2);
    p.b_nb3            = static_cast<uint64_t>(b_nb3);
    p.state_seq_stride = static_cast<uint64_t>(state_seq_stride);
    return launch_bundle(ctx, "gated_delta_net", "asckit_k_gated_delta_net_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_gated_delta_net_replay_f32(asckit_ctx_t   ctx,
                                                                 int64_t        S_v,
                                                                 int64_t        H_q,
                                                                 int64_t        H_k,
                                                                 int64_t        H_v,
                                                                 int64_t        n_tokens,
                                                                 int64_t        n_seqs,
                                                                 int64_t        rq3,
                                                                 int64_t        rk3,
                                                                 int32_t        g_is_vec,
                                                                 int64_t        K_snap,
                                                                 int64_t        n_pend,
                                                                 int32_t        keep,
                                                                 float          scale,
                                                                 const float*   q, int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                                                                 const float*   k, int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                                                                 const float*   v, int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                                                                 const float*   g, int64_t g_nb1, int64_t g_nb2, int64_t g_nb3,
                                                                 const float*   beta, int64_t b_nb1, int64_t b_nb2, int64_t b_nb3,
                                                                 const float*   state, int64_t state_seq_stride,
                                                                 const float*   pend_k, int64_t pk_nb1, int64_t pk_nb2, int64_t pk_nb3,
                                                                 const float*   pend_v, int64_t pv_nb1, int64_t pv_nb2, int64_t pv_nb3,
                                                                 const float*   pend_gb, int64_t pgb_nb1, int64_t pgb_nb2, int64_t pgb_nb3,
                                                                 const int32_t* n_rep,
                                                                 float*         out_attn,
                                                                 float*         out_state) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || beta == nullptr ||
        state == nullptr || pend_k == nullptr || pend_v == nullptr || pend_gb == nullptr ||
        n_rep == nullptr || out_attn == nullptr || out_state == nullptr ||
        S_v <= 0 || S_v > 128 || H_q <= 0 || H_k <= 0 || H_v <= 0 ||
        n_tokens <= 0 || n_seqs <= 0 || rq3 <= 0 || rk3 <= 0 || K_snap <= 0 ||
        n_pend < 0 || (keep != 0 && K_snap != 1) ||
        (H_v % H_q) != 0 || (H_v % H_k) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_gated_delta_net_replay_f32: invalid argument");
    }

    asckit_gdn_replay_params_t rp{};
    auto& p            = rp.base;
    p.q                = dev_addr(q);
    p.k                = dev_addr(k);
    p.v                = dev_addr(v);
    p.g                = dev_addr(g);
    p.beta             = dev_addr(beta);
    p.state            = dev_addr(state);
    p.out_attn         = dev_addr(out_attn);
    p.out_state        = dev_addr(out_state);
    p.S_v              = static_cast<uint32_t>(S_v);
    p.H_q              = static_cast<uint32_t>(H_q);
    p.H_k              = static_cast<uint32_t>(H_k);
    p.H_v              = static_cast<uint32_t>(H_v);
    p.n_tokens         = static_cast<uint32_t>(n_tokens);
    p.n_seqs           = static_cast<uint32_t>(n_seqs);
    p.rq3              = static_cast<uint32_t>(rq3);
    p.rk3              = static_cast<uint32_t>(rk3);
    p.g_is_vec         = g_is_vec ? 1u : 0u;
    p.K_snap           = static_cast<uint32_t>(K_snap);
    p.scale            = scale;
    p.q_nb1            = static_cast<uint64_t>(q_nb1);
    p.q_nb2            = static_cast<uint64_t>(q_nb2);
    p.q_nb3            = static_cast<uint64_t>(q_nb3);
    p.k_nb1            = static_cast<uint64_t>(k_nb1);
    p.k_nb2            = static_cast<uint64_t>(k_nb2);
    p.k_nb3            = static_cast<uint64_t>(k_nb3);
    p.v_nb1            = static_cast<uint64_t>(v_nb1);
    p.v_nb2            = static_cast<uint64_t>(v_nb2);
    p.v_nb3            = static_cast<uint64_t>(v_nb3);
    p.g_nb1            = static_cast<uint64_t>(g_nb1);
    p.g_nb2            = static_cast<uint64_t>(g_nb2);
    p.g_nb3            = static_cast<uint64_t>(g_nb3);
    p.b_nb1            = static_cast<uint64_t>(b_nb1);
    p.b_nb2            = static_cast<uint64_t>(b_nb2);
    p.b_nb3            = static_cast<uint64_t>(b_nb3);
    p.state_seq_stride = static_cast<uint64_t>(state_seq_stride);
    rp.pend_k          = dev_addr(pend_k);
    rp.pend_v          = dev_addr(pend_v);
    rp.pend_gb         = dev_addr(pend_gb);
    rp.n_rep           = dev_addr(n_rep);
    rp.n_pend          = static_cast<uint32_t>(n_pend);
    rp.keep            = keep ? 1u : 0u;
    rp.pk_nb1          = static_cast<uint64_t>(pk_nb1);
    rp.pk_nb2          = static_cast<uint64_t>(pk_nb2);
    rp.pk_nb3          = static_cast<uint64_t>(pk_nb3);
    rp.pv_nb1          = static_cast<uint64_t>(pv_nb1);
    rp.pv_nb2          = static_cast<uint64_t>(pv_nb2);
    rp.pv_nb3          = static_cast<uint64_t>(pv_nb3);
    rp.pgb_nb1         = static_cast<uint64_t>(pgb_nb1);
    rp.pgb_nb2         = static_cast<uint64_t>(pgb_nb2);
    rp.pgb_nb3         = static_cast<uint64_t>(pgb_nb3);
    return launch_bundle(ctx, "gated_delta_net", "asckit_k_gated_delta_net_replay_f32", &rp, sizeof(rp));
}

ASCKIT_API asckit_status_t asckit_llm_dsv4_hc_pre_f32(asckit_ctx_t ctx,
                                                      int64_t      n_embd,
                                                      int64_t      hc,
                                                      int64_t      n_tokens,
                                                      float        scale,
                                                      int32_t      gated,
                                                      const float* x,
                                                      const float* weights,
                                                      float*       dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || weights == nullptr || dst == nullptr ||
        !fits_u32(n_embd) || !fits_u32(hc) || !fits_u32(n_tokens) ||
        n_embd <= 0 || hc <= 0 || n_tokens <= 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_dsv4_hc_pre_f32: invalid argument");
    }
    asckit_dsv4_hc_pre_params_t p{};
    p.x        = dev_addr(x);
    p.w        = dev_addr(weights);
    p.dst      = dev_addr(dst);
    p.n_embd   = static_cast<uint32_t>(n_embd);
    p.hc       = static_cast<uint32_t>(hc);
    p.n_tokens = static_cast<uint32_t>(n_tokens);
    p.gated    = gated ? 1u : 0u;
    p.scale    = scale;
    return launch_bundle(ctx, "qwen4_ops", "asckit_k_dsv4_hc_pre_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_dsv4_hc_post_f32(asckit_ctx_t ctx,
                                                       int64_t      n_embd,
                                                       int64_t      hc,
                                                       int64_t      n_tokens,
                                                       const float* x,
                                                       const float* residual,
                                                       const float* post,
                                                       const float* comb,
                                                       float*       dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || residual == nullptr || post == nullptr || dst == nullptr ||
        !fits_u32(n_embd) || !fits_u32(hc) || !fits_u32(n_tokens) ||
        n_embd <= 0 || hc <= 0 || n_tokens <= 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_dsv4_hc_post_f32: invalid argument");
    }
    asckit_dsv4_hc_post_params_t p{};
    p.x        = dev_addr(x);
    p.residual = dev_addr(residual);
    p.post     = dev_addr(post);
    p.comb     = comb ? dev_addr(comb) : 0ull;
    p.dst      = dev_addr(dst);
    p.n_embd   = static_cast<uint32_t>(n_embd);
    p.hc       = static_cast<uint32_t>(hc);
    p.n_tokens = static_cast<uint32_t>(n_tokens);
    p.flags    = comb ? 1u : 0u;
    p.post_scale = 1.0f;
    return launch_bundle(ctx, "qwen4_ops", "asckit_k_dsv4_hc_post_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_dsv4_hc_post_sig2_f32(asckit_ctx_t ctx,
                                                            int64_t      n_embd,
                                                            int64_t      hc,
                                                            int64_t      n_tokens,
                                                            float        post_scale,
                                                            const float* x,
                                                            const float* residual,
                                                            const float* raw_post,
                                                            float*       dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || residual == nullptr || raw_post == nullptr || dst == nullptr ||
        !fits_u32(n_embd) || !fits_u32(hc) || !fits_u32(n_tokens) ||
        n_embd <= 0 || hc <= 0 || n_tokens <= 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_dsv4_hc_post_sig2_f32: invalid argument");
    }
    asckit_dsv4_hc_post_params_t p{};
    p.x          = dev_addr(x);
    p.residual   = dev_addr(residual);
    p.post       = dev_addr(raw_post);
    p.comb       = 0ull;
    p.dst        = dev_addr(dst);
    p.n_embd     = static_cast<uint32_t>(n_embd);
    p.hc         = static_cast<uint32_t>(hc);
    p.n_tokens   = static_cast<uint32_t>(n_tokens);
    p.flags      = 2u;
    p.post_scale = post_scale;
    return launch_bundle(ctx, "qwen4_ops", "asckit_k_dsv4_hc_post_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_moe_weighted_sum_f32(asckit_ctx_t ctx,
                                                           int64_t      E,
                                                           int64_t      n_exp,
                                                           int64_t      n_tokens,
                                                           const float* experts,
                                                           const float* weights,
                                                           float*       dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (experts == nullptr || weights == nullptr || dst == nullptr ||
        !fits_u32(E) || !fits_u32(n_exp) || !fits_u32(n_tokens) ||
        E <= 0 || n_exp <= 0 || n_tokens <= 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_moe_weighted_sum_f32: invalid argument");
    }
    asckit_moe_wsum_params_t p{};
    p.experts = dev_addr(experts);
    p.weights = dev_addr(weights);
    p.dst     = dev_addr(dst);
    p.E       = static_cast<uint32_t>(E);
    p.n_exp   = static_cast<uint32_t>(n_exp);
    p.nt      = static_cast<uint32_t>(n_tokens);
    return launch_bundle(ctx, "qwen4_ops", "asckit_k_moe_weighted_sum_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_batched_dot_m_f32(asckit_ctx_t ctx,
                                                        int64_t      K,
                                                        int64_t      M,
                                                        int64_t      batch,
                                                        int32_t      is_f16,
                                                        const void*  w,
                                                        const float* x,
                                                        float*       dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (w == nullptr || x == nullptr || dst == nullptr ||
        K <= 0 || K > 64 || M <= 0 || (K == 4 ? (M > 4096) : (M > 64)) || !fits_u32(batch) || batch <= 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_batched_dot_m_f32: invalid argument");
    }
    asckit_batched_dot_params_t p{};
    p.x      = dev_addr(x);
    p.w      = dev_addr(w);
    p.dst    = dev_addr(dst);
    p.K      = static_cast<uint32_t>(K);
    p.M      = static_cast<uint32_t>(M);
    p.batch  = static_cast<uint32_t>(batch);
    p.is_f16 = is_f16 ? 1u : 0u;
    return launch_bundle(ctx, "qwen4_ops", "asckit_k_batched_dot_m_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_top_k_mask(asckit_ctx_t   ctx,
                                                 aclDataType    dtype,
                                                 int64_t        n_kv,
                                                 int64_t        ne1,
                                                 int64_t        ne2,
                                                 int64_t        ne3,
                                                 int64_t        m_ne1,
                                                 int64_t        m_ne2,
                                                 int64_t        m_ne3,
                                                 int64_t        n_top,
                                                 int64_t        n_blk,
                                                 int64_t        n_pick,
                                                 int64_t        n_extra,
                                                 const void*    mask,
                                                 const int32_t* top_k,
                                                 const float*   score,
                                                 const int32_t* blocks,
                                                 const int32_t* extra,
                                                 void*          dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (mask == nullptr || top_k == nullptr || dst == nullptr ||
        (dtype != ACL_FLOAT16 && dtype != ACL_FLOAT) ||
        !fits_u32(n_kv) || !fits_u32(ne1) || !fits_u32(ne2) || !fits_u32(ne3) ||
        n_kv <= 0 || ne1 <= 0 || ne2 <= 0 || ne3 <= 0 ||
        m_ne1 <= 0 || m_ne2 <= 0 || m_ne3 <= 0 || n_top < 0 || n_pick <= 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_top_k_mask: invalid argument");
    }
    asckit_top_k_mask_params_t p{};
    p.mask    = dev_addr(mask);
    p.top_k   = dev_addr(top_k);
    p.score   = score  ? dev_addr(score)  : 0ull;
    p.blocks  = blocks ? dev_addr(blocks) : 0ull;
    p.extra   = extra  ? dev_addr(extra)  : 0ull;
    p.dst     = dev_addr(dst);
    p.n_kv    = static_cast<uint32_t>(n_kv);
    p.ne1     = static_cast<uint32_t>(ne1);
    p.ne2     = static_cast<uint32_t>(ne2);
    p.ne3     = static_cast<uint32_t>(ne3);
    p.m_ne1   = static_cast<uint32_t>(m_ne1);
    p.m_ne2   = static_cast<uint32_t>(m_ne2);
    p.m_ne3   = static_cast<uint32_t>(m_ne3);
    p.n_top   = static_cast<uint32_t>(n_top);
    p.n_blk   = blocks ? static_cast<uint32_t>(n_blk) : 1u;
    p.n_pick  = static_cast<uint32_t>(n_pick);
    p.n_extra = extra  ? static_cast<uint32_t>(n_extra) : 0u;
    p.flags   = (score ? 1u : 0u) | (blocks ? 2u : 0u) | (extra ? 4u : 0u);
    const char* entry = (dtype == ACL_FLOAT16) ? "asckit_k_top_k_mask_f16" : "asckit_k_top_k_mask_f32";
    return launch_bundle(ctx, "qwen4_ops", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_lightning_indexer_f32(asckit_ctx_t      ctx,
                                                            int64_t           n_embd,
                                                            int64_t           n_head,
                                                            int64_t           n_tokens,
                                                            int64_t           n_stream,
                                                            int64_t           n_kv,
                                                            int64_t           nem3,
                                                            aclDataType       k_dtype,
                                                            const float*      q,
                                                            const void*       k,
                                                            const float*      w,
                                                            const aclFloat16* m,
                                                            float*            dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (q == nullptr || k == nullptr || w == nullptr || m == nullptr || dst == nullptr ||
        (k_dtype != ACL_FLOAT && k_dtype != ACL_FLOAT16) ||
        n_embd <= 0 || n_head <= 0 || n_tokens <= 0 || n_stream <= 0 || n_kv <= 0 || nem3 <= 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_lightning_indexer_f32: invalid argument");
    }
    asckit_lightning_idx_params_t p{};
    p.q        = dev_addr(q);
    p.k        = dev_addr(k);
    p.w        = dev_addr(w);
    p.m        = dev_addr(m);
    p.dst      = dev_addr(dst);
    p.n_embd   = static_cast<uint32_t>(n_embd);
    p.n_head   = static_cast<uint32_t>(n_head);
    p.n_tokens = static_cast<uint32_t>(n_tokens);
    p.n_stream = static_cast<uint32_t>(n_stream);
    p.n_kv     = static_cast<uint32_t>(n_kv);
    p.nem3     = static_cast<uint32_t>(nem3);
    p.k_is_f16 = (k_dtype == ACL_FLOAT16) ? 1u : 0u;
    return launch_bundle(ctx, "qwen4_ops", "asckit_k_lightning_indexer_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_gemv_f32_f32(asckit_ctx_t ctx,
                                                   int64_t      M,
                                                   int64_t      N,
                                                   int64_t      K,
                                                   const float* A_f32,
                                                   const float* B_f32,
                                                   float*       C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!A_f32 || !B_f32 || !C_f32 || M <= 0 || M > 16 || N <= 0 || K <= 0 || (K % 64) != 0 || K > 4096) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_gemv_f32_f32: invalid argument");
    }
    asckit_gemm_params_t p{};
    p.A = dev_addr(A_f32);
    p.B = dev_addr(B_f32);
    p.C = dev_addr(C_f32);
    p.M = static_cast<uint32_t>(M);
    p.N = static_cast<uint32_t>(N);
    p.K = static_cast<uint32_t>(K);
    return launch_bundle(ctx, "gemv_f16", "asckit_k_gemv_f32_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_argsort_f32(asckit_ctx_t ctx,
                                                  int64_t      rows,
                                                  int64_t      cols,
                                                  int32_t      descending,
                                                  const float* src_f32,
                                                  int32_t*     dst_i32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!src_f32 || !dst_i32 || rows <= 0 || cols <= 0 || cols > 1024) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_argsort_f32: invalid argument");
    }
    asckit_argsort_params_t p{};
    p.src        = dev_addr(src_f32);
    p.dst        = dev_addr(dst_i32);
    p.rows       = static_cast<uint64_t>(rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.descending = descending ? 1u : 0u;
    return launch_bundle(ctx, "qwen4_ops", "asckit_k_argsort_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_llm_argsort_topk_f32(asckit_ctx_t ctx,
                                                       int64_t      rows,
                                                       int64_t      cols,
                                                       int32_t      top_k,
                                                       int32_t      descending,
                                                       const float* src_f32,
                                                       int32_t*     dst_i32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!src_f32 || !dst_i32 || rows <= 0 || cols <= 0 || cols > 1024 || top_k <= 0 || top_k > cols) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_llm_argsort_topk_f32: invalid argument");
    }
    asckit_argsort_params_t p{};
    p.src        = dev_addr(src_f32);
    p.dst        = dev_addr(dst_i32);
    p.rows       = static_cast<uint64_t>(rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.descending = descending ? 1u : 0u;
    p.top_k      = static_cast<uint32_t>(top_k);
    return launch_bundle(ctx, "qwen4_ops", "asckit_k_argsort_f32", &p, sizeof(p));
}

}  // extern "C"
