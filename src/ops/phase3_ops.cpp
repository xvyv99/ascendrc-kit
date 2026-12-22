#include "asckit/ops.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "abi_params.h"
#include "acl/acl_rt.h"
#include "runtime/context.hpp"
#include "runtime/memory.hpp"

namespace {

inline uint64_t dev_addr(const void* p) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

inline asckit_status_t launch_bundle(asckit_ctx_t ctx,
                                     const char*  bundle,
                                     const char*  entry,
                                     void*        args,
                                     uint32_t     args_size) {
    asckit_status_t st = ctx->ensure_device();
    if (st != ASCKIT_OK) return st;

    void* stub = nullptr;
    std::string err;
    st = ctx->loader.get_entry(bundle, entry, &stub, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err);

    int32_t rt_err = 0;
    st = ctx->loader.launch(stub, 1, args, args_size, ctx->stream, &rt_err, &err);
    if (st != ASCKIT_OK) return ctx->fail(st, err, rt_err);
    return ASCKIT_OK;
}

inline bool fits_u32(int64_t v) {
    return v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
}

}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_ewise_binary(asckit_ctx_t      ctx,
                                               asckit_ewise_op_t op,
                                               aclDataType       dtype,
                                               const void*       a,
                                               const void*       b,
                                               void*             dst,
                                               int64_t           rows,
                                               int64_t           cols,
                                               int64_t           b_rows,
                                               int64_t           b_cols) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (a == nullptr || b == nullptr || dst == nullptr || rows < 0 || cols < 0 || b_rows < 0 || b_cols < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ewise_binary: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;
    if (static_cast<int>(op) < 0 || static_cast<int>(op) > 3) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ewise_binary: invalid op");
    }
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_ewise_binary: unsupported dtype");
    }

    uint32_t b_mode = 0;
    if (b_rows == rows && b_cols == cols) {
        b_mode = 0;
    } else if (b_rows == 1 && b_cols == cols) {
        b_mode = 1;
    } else if (b_rows == 1 && b_cols == 1) {
        b_mode = 2;
    } else {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_ewise_binary: unsupported broadcast shape");
    }

    asckit_ewise_params_t p{};
    p.a      = dev_addr(a);
    p.b      = dev_addr(b);
    p.dst    = dev_addr(dst);
    p.rows   = static_cast<uint64_t>(rows);
    p.cols   = static_cast<uint64_t>(cols);
    p.op     = static_cast<uint32_t>(op);
    p.b_mode = b_mode;

    const char* entry = (dtype == ACL_FLOAT) ? "asckit_k_ewise_f32" : "asckit_k_ewise_f16";
    return launch_bundle(ctx, "elementwise", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_scale_f32(asckit_ctx_t ctx,
                                            const float* src,
                                            float*       dst,
                                            int64_t      n,
                                            float        scale,
                                            float        bias) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || dst == nullptr || n < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_scale_f32: invalid argument");
    }
    if (n == 0) return ASCKIT_OK;

    asckit_ewise_params_t p{};
    p.a       = dev_addr(src);
    p.dst     = dev_addr(dst);
    p.rows    = 1;
    p.cols    = static_cast<uint64_t>(n);
    p.scalar0 = scale;
    p.scalar1 = bias;
    return launch_bundle(ctx, "elementwise", "asckit_k_scale_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_clamp_f32(asckit_ctx_t ctx,
                                            const float* src,
                                            float*       dst,
                                            int64_t      n,
                                            float        lo,
                                            float        hi) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || dst == nullptr || n < 0 || lo > hi) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_clamp_f32: invalid argument");
    }
    if (n == 0) return ASCKIT_OK;

    asckit_ewise_params_t p{};
    p.a       = dev_addr(src);
    p.dst     = dev_addr(dst);
    p.rows    = 1;
    p.cols    = static_cast<uint64_t>(n);
    p.scalar0 = lo;
    p.scalar1 = hi;
    return launch_bundle(ctx, "elementwise", "asckit_k_clamp_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_unary_math(asckit_ctx_t      ctx,
                                             asckit_unary_op_t op,
                                             aclDataType       dtype,
                                             const void*       src,
                                             void*             dst,
                                             int64_t           n) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || dst == nullptr || n < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_unary_math: invalid argument");
    }
    if (n == 0) return ASCKIT_OK;
    if (static_cast<int>(op) < 0 || static_cast<int>(op) > 10) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_unary_math: invalid op");
    }
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_unary_math: unsupported dtype");
    }

    asckit_act_params_t p{};
    p.src0 = dev_addr(src);
    p.dst  = dev_addr(dst);
    p.n    = static_cast<uint64_t>(n);
    p.op   = static_cast<uint32_t>(op);
    const char* entry = (dtype == ACL_FLOAT) ? "asckit_k_unary_f32" : "asckit_k_unary_f16";
    return launch_bundle(ctx, "activation", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_glu(asckit_ctx_t    ctx,
                                      asckit_glu_op_t op,
                                      aclDataType     dtype,
                                      const void*     gate,
                                      const void*     up,
                                      void*           dst,
                                      int64_t         n) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (gate == nullptr || up == nullptr || dst == nullptr || n < 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_glu: invalid argument");
    }
    if (n == 0) return ASCKIT_OK;
    if (static_cast<int>(op) < 0 || static_cast<int>(op) > 2) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_glu: invalid op");
    }
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_glu: unsupported dtype");
    }

    asckit_act_params_t p{};
    p.src0 = dev_addr(gate);
    p.src1 = dev_addr(up);
    p.dst  = dev_addr(dst);
    p.n    = static_cast<uint64_t>(n);
    p.op   = static_cast<uint32_t>(op);
    const char* entry = (dtype == ACL_FLOAT) ? "asckit_k_glu_f32" : "asckit_k_glu_f16";
    return launch_bundle(ctx, "activation", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_rms_norm_f32(asckit_ctx_t ctx,
                                               int64_t      rows,
                                               int64_t      cols,
                                               const float* x,
                                               const float* w,
                                               float*       dst,
                                               float        eps) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || dst == nullptr || !fits_u32(rows) || !fits_u32(cols)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_rms_norm_f32: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;

    asckit_norm_params_t p{};
    p.x        = dev_addr(x);
    p.w        = dev_addr(w);
    p.out_norm = dev_addr(dst);
    p.rows     = static_cast<uint32_t>(rows);
    p.cols     = static_cast<uint32_t>(cols);
    p.eps      = eps;
    p.flags    = (w != nullptr) ? 1u : 0u;
    return launch_bundle(ctx, "norm", "asckit_k_rms_norm_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_add_rms_norm_f32(asckit_ctx_t ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_add_rms_norm_f32: invalid argument");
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

ASCKIT_API asckit_status_t asckit_layer_norm_f32(asckit_ctx_t ctx,
                                                 int64_t      rows,
                                                 int64_t      cols,
                                                 const float* x,
                                                 const float* w,
                                                 const float* b,
                                                 float*       dst,
                                                 float        eps) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || dst == nullptr || !fits_u32(rows) || !fits_u32(cols)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_layer_norm_f32: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;

    asckit_norm_params_t p{};
    p.x        = dev_addr(x);
    p.w        = dev_addr(w);
    p.b        = dev_addr(b);
    p.out_norm = dev_addr(dst);
    p.rows     = static_cast<uint32_t>(rows);
    p.cols     = static_cast<uint32_t>(cols);
    p.eps      = eps;
    p.flags    = ((w != nullptr) ? 1u : 0u) | ((b != nullptr) ? 2u : 0u);
    return launch_bundle(ctx, "norm", "asckit_k_layer_norm_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_rope_f32(asckit_ctx_t   ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_rope_f32: invalid argument");
    }
    if (ne0 == 0 || ne1 == 0 || ne2 == 0) return ASCKIT_OK;
    if (ne0 > 1024) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_rope_f32: head_dim > 1024 unsupported");
    }
    if (mode != ASCKIT_ROPE_NORMAL && mode != ASCKIT_ROPE_NEOX) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_rope_f32: only NORMAL(0) and NEOX(2) supported");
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
    p.cos_lut      = 0;
    p.sin_lut      = 0;
    p.lut_rows     = 0;

    // Lazily build and cache a 2 MB [4096, 64] cos/sin LUT on ctx for standard NeoX head_dim=128.
    constexpr uint32_t kLutRows = 4096u;
    if (freq_factors == nullptr && ext_factor == 0.0f && freq_scale == 1.0f &&
        attn_factor == 1.0f && mode == ASCKIT_ROPE_NEOX && n_dims == ne0 &&
        ne0 == 128 && ne1 <= 255) {
        constexpr uint32_t kHalfD = 64u;
        if (ctx->rope_cos_lut == nullptr || ctx->rope_sin_lut == nullptr ||
            ctx->rope_lut_rows != kLutRows || ctx->rope_lut_hd != kHalfD ||
            ctx->rope_lut_base != freq_base) {
            if (ctx->rope_cos_lut != nullptr) {
                asckit::runtime::aligned_free(ctx->rope_cos_lut);
                ctx->rope_cos_lut = nullptr;
            }
            if (ctx->rope_sin_lut != nullptr) {
                asckit::runtime::aligned_free(ctx->rope_sin_lut);
                ctx->rope_sin_lut = nullptr;
            }
            const size_t n_el  = static_cast<size_t>(kLutRows) * kHalfD;
            const size_t bytes = n_el * sizeof(float);
            std::vector<float> h_cos(n_el), h_sin(n_el);
            std::vector<double> inv_f(kHalfD);
            const double theta_scale = std::pow(static_cast<double>(freq_base), -2.0 / static_cast<double>(ne0));
            double cur = 1.0;
            for (uint32_t i = 0; i < kHalfD; ++i) {
                inv_f[i] = cur;
                cur *= theta_scale;
            }
            for (uint32_t r = 0; r < kLutRows; ++r) {
                const double rd = static_cast<double>(r);
                float* cr = h_cos.data() + static_cast<size_t>(r) * kHalfD;
                float* sr = h_sin.data() + static_cast<size_t>(r) * kHalfD;
                for (uint32_t i = 0; i < kHalfD; ++i) {
                    const double ang = rd * inv_f[i];
                    cr[i] = static_cast<float>(std::cos(ang));
                    sr[i] = static_cast<float>(std::sin(ang));
                }
            }
            void* d_cos = nullptr;
            void* d_sin = nullptr;
            if (ctx->ensure_device() == ASCKIT_OK &&
                asckit::runtime::aligned_malloc(bytes, 512, &d_cos) == ASCKIT_OK &&
                asckit::runtime::aligned_malloc(bytes, 512, &d_sin) == ASCKIT_OK &&
                aclrtMemcpy(d_cos, bytes, h_cos.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
                aclrtMemcpy(d_sin, bytes, h_sin.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) {
                ctx->rope_cos_lut  = static_cast<float*>(d_cos);
                ctx->rope_sin_lut  = static_cast<float*>(d_sin);
                ctx->rope_lut_rows = kLutRows;
                ctx->rope_lut_hd   = kHalfD;
                ctx->rope_lut_base = freq_base;
            } else {
                if (d_cos != nullptr) asckit::runtime::aligned_free(d_cos);
                if (d_sin != nullptr) asckit::runtime::aligned_free(d_sin);
                ctx->rope_lut_rows = 0;
            }
        }
        if (ctx->rope_cos_lut != nullptr && ctx->rope_sin_lut != nullptr) {
            p.cos_lut  = dev_addr(ctx->rope_cos_lut);
            p.sin_lut  = dev_addr(ctx->rope_sin_lut);
            p.lut_rows = ctx->rope_lut_rows;
        }
    }

    return launch_bundle(ctx, "rope", "asckit_k_rope_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_rms_norm_rope_f32(asckit_ctx_t   ctx,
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
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_rms_norm_rope_f32: unsupported shape");
    }
    if (ne1 == 0 || ne2 == 0) return ASCKIT_OK;

    constexpr uint32_t kLutRows = 4096u;
    constexpr uint32_t kHalfD   = 64u;
    if (ctx->rope_cos_lut == nullptr || ctx->rope_sin_lut == nullptr ||
        ctx->rope_lut_rows != kLutRows || ctx->rope_lut_hd != kHalfD ||
        ctx->rope_lut_base != freq_base) {
        if (ctx->rope_cos_lut != nullptr) { asckit::runtime::aligned_free(ctx->rope_cos_lut); ctx->rope_cos_lut = nullptr; }
        if (ctx->rope_sin_lut != nullptr) { asckit::runtime::aligned_free(ctx->rope_sin_lut); ctx->rope_sin_lut = nullptr; }
        const size_t n_el  = static_cast<size_t>(kLutRows) * kHalfD;
        const size_t bytes = n_el * sizeof(float);
        std::vector<float> h_cos(n_el), h_sin(n_el);
        std::vector<double> inv_f(kHalfD);
        const double theta_scale = std::pow(static_cast<double>(freq_base), -2.0 / 128.0);
        double cur = 1.0;
        for (uint32_t i = 0; i < kHalfD; ++i) { inv_f[i] = cur; cur *= theta_scale; }
        for (uint32_t r = 0; r < kLutRows; ++r) {
            const double rd = static_cast<double>(r);
            float* cr = h_cos.data() + static_cast<size_t>(r) * kHalfD;
            float* sr = h_sin.data() + static_cast<size_t>(r) * kHalfD;
            for (uint32_t i = 0; i < kHalfD; ++i) {
                const double ang = rd * inv_f[i];
                cr[i] = static_cast<float>(std::cos(ang));
                sr[i] = static_cast<float>(std::sin(ang));
            }
        }
        void* d_cos = nullptr;
        void* d_sin = nullptr;
        if (ctx->ensure_device() == ASCKIT_OK &&
            asckit::runtime::aligned_malloc(bytes, 512, &d_cos) == ASCKIT_OK &&
            asckit::runtime::aligned_malloc(bytes, 512, &d_sin) == ASCKIT_OK &&
            aclrtMemcpy(d_cos, bytes, h_cos.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
            aclrtMemcpy(d_sin, bytes, h_sin.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) {
            ctx->rope_cos_lut  = static_cast<float*>(d_cos);
            ctx->rope_sin_lut  = static_cast<float*>(d_sin);
            ctx->rope_lut_rows = kLutRows;
            ctx->rope_lut_hd   = kHalfD;
            ctx->rope_lut_base = freq_base;
        } else {
            if (d_cos != nullptr) asckit::runtime::aligned_free(d_cos);
            if (d_sin != nullptr) asckit::runtime::aligned_free(d_sin);
            return ctx->fail(ASCKIT_ERR_OOM, "asckit_rms_norm_rope_f32: failed to build LUT");
        }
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

ASCKIT_API asckit_status_t asckit_softmax_f32(asckit_ctx_t ctx,
                                              int64_t      rows,
                                              int64_t      cols,
                                              const float* x,
                                              const void*  mask,
                                              aclDataType  mask_dtype,
                                              int64_t      mask_rows,
                                              float*       dst,
                                              float        scale) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (x == nullptr || dst == nullptr || !fits_u32(rows) || !fits_u32(cols)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_softmax_f32: invalid argument");
    }
    if (rows == 0 || cols == 0) return ASCKIT_OK;
    if (mask != nullptr) {
        if ((mask_dtype != ACL_FLOAT && mask_dtype != ACL_FLOAT16) || !fits_u32(mask_rows) || mask_rows <= 0) {
            return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_softmax_f32: unsupported mask dtype or mask_rows");
        }
    }

    asckit_softmax_params_t p{};
    p.x         = dev_addr(x);
    p.mask      = dev_addr(mask);
    p.dst       = dev_addr(dst);
    p.rows      = static_cast<uint32_t>(rows);
    p.cols      = static_cast<uint32_t>(cols);
    p.mask_rows = (mask != nullptr) ? static_cast<uint32_t>(mask_rows) : 0u;
    p.flags     = ((mask != nullptr) ? 1u : 0u) | ((mask_dtype == ACL_FLOAT16) ? 2u : 0u);
    p.scale     = scale;
    return launch_bundle(ctx, "softmax", "asckit_k_softmax_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_get_rows(asckit_ctx_t ctx,
                                           aclDataType  dtype,
                                           const void*  src,
                                           int64_t      src_rows,
                                           int64_t      cols,
                                           const void*  idx,
                                           aclDataType  idx_dtype,
                                           int64_t      n_idx,
                                           void*        dst) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || idx == nullptr || dst == nullptr ||
        !fits_u32(src_rows) || !fits_u32(cols) || !fits_u32(n_idx)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_get_rows: invalid argument");
    }
    if (n_idx == 0 || cols == 0) return ASCKIT_OK;
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_get_rows: unsupported dtype");
    }
    if (idx_dtype != ACL_INT32 && idx_dtype != ACL_INT64) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_get_rows: idx_dtype must be INT32 or INT64");
    }

    asckit_rows_params_t p{};
    p.src        = dev_addr(src);
    p.idx        = dev_addr(idx);
    p.dst        = dev_addr(dst);
    p.src_rows   = static_cast<uint32_t>(src_rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.n_idx      = static_cast<uint32_t>(n_idx);
    p.idx_is_i64 = (idx_dtype == ACL_INT64) ? 1u : 0u;
    const char* entry = (dtype == ACL_FLOAT) ? "asckit_k_get_rows_f32" : "asckit_k_get_rows_f16";
    return launch_bundle(ctx, "embedding_kv", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_get_rows_q8_0_planar(asckit_ctx_t      ctx,
                                                       const int8_t*     src_qs,
                                                       const aclFloat16* src_scales,
                                                       int64_t           src_rows,
                                                       int64_t           cols,
                                                       const void*       idx,
                                                       aclDataType       idx_dtype,
                                                       int64_t           n_idx,
                                                       float*            dst_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src_qs == nullptr || src_scales == nullptr || idx == nullptr || dst_f32 == nullptr ||
        !fits_u32(src_rows) || !fits_u32(cols) || !fits_u32(n_idx) || (cols % 32) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_get_rows_q8_0_planar: invalid argument (cols % 32 == 0 required)");
    }
    if (n_idx == 0 || cols == 0) return ASCKIT_OK;
    if (idx_dtype != ACL_INT32 && idx_dtype != ACL_INT64) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_get_rows_q8_0_planar: idx_dtype must be INT32 or INT64");
    }

    asckit_rows_params_t p{};
    p.src        = dev_addr(src_qs);
    p.src_scales = dev_addr(src_scales);
    p.idx        = dev_addr(idx);
    p.dst        = dev_addr(dst_f32);
    p.src_rows   = static_cast<uint32_t>(src_rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.n_idx      = static_cast<uint32_t>(n_idx);
    p.idx_is_i64 = (idx_dtype == ACL_INT64) ? 1u : 0u;
    return launch_bundle(ctx, "embedding_kv", "asckit_k_get_rows_q8_0_planar", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_get_rows_f16_nz128(asckit_ctx_t      ctx,
                                                     const aclFloat16* src_nz,
                                                     int64_t           src_rows,
                                                     int64_t           cols,
                                                     const void*       idx,
                                                     aclDataType       idx_dtype,
                                                     int64_t           n_idx,
                                                     float*            dst_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src_nz == nullptr || idx == nullptr || dst_f32 == nullptr ||
        !fits_u32(src_rows) || !fits_u32(cols) || !fits_u32(n_idx) ||
        (src_rows % 128) != 0 || (cols % 1024) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_get_rows_f16_nz128: invalid argument");
    }
    if (n_idx == 0 || cols == 0) return ASCKIT_OK;
    if (idx_dtype != ACL_INT32 && idx_dtype != ACL_INT64) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_get_rows_f16_nz128: idx_dtype must be INT32 or INT64");
    }

    asckit_rows_params_t p{};
    p.src        = dev_addr(src_nz);
    p.idx        = dev_addr(idx);
    p.dst        = dev_addr(dst_f32);
    p.src_rows   = static_cast<uint32_t>(src_rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.n_idx      = static_cast<uint32_t>(n_idx);
    p.idx_is_i64 = (idx_dtype == ACL_INT64) ? 1u : 0u;
    return launch_bundle(ctx, "embedding_kv", "asckit_k_get_rows_f16_nz128", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_set_rows(asckit_ctx_t ctx,
                                           aclDataType  dtype,
                                           const void*  src,
                                           const void*  idx,
                                           aclDataType  idx_dtype,
                                           int64_t      n_idx,
                                           void*        dst,
                                           int64_t      dst_rows,
                                           int64_t      cols) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || idx == nullptr || dst == nullptr ||
        !fits_u32(dst_rows) || !fits_u32(cols) || !fits_u32(n_idx)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_set_rows: invalid argument");
    }
    if (n_idx == 0 || cols == 0) return ASCKIT_OK;
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_set_rows: unsupported dtype");
    }
    if (idx_dtype != ACL_INT32 && idx_dtype != ACL_INT64) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_set_rows: idx_dtype must be INT32 or INT64");
    }

    asckit_rows_params_t p{};
    p.src        = dev_addr(src);
    p.idx        = dev_addr(idx);
    p.dst        = dev_addr(dst);
    p.dst_rows   = static_cast<uint32_t>(dst_rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.n_idx      = static_cast<uint32_t>(n_idx);
    p.idx_is_i64 = (idx_dtype == ACL_INT64) ? 1u : 0u;
    const char* entry = (dtype == ACL_FLOAT) ? "asckit_k_set_rows_f32" : "asckit_k_set_rows_f16";
    return launch_bundle(ctx, "embedding_kv", entry, &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_set_rows_f16_transpose_2d(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_set_rows_f16_transpose_2d: invalid argument");
    }
    if (T_len == 0 || S == 0) return ASCKIT_OK;

    asckit_rows_params_t p{};
    p.src      = dev_addr(src);
    p.idx      = static_cast<uint64_t>(pos0);
    p.dst      = dev_addr(dst);
    p.src_rows = static_cast<uint32_t>(T_len);
    p.cols     = static_cast<uint32_t>(S);
    p.dst_rows = static_cast<uint32_t>(row_stride);
    return launch_bundle(ctx, "embedding_kv", "asckit_k_set_rows_f16_transpose_2d", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_flash_attn_f16kv(asckit_ctx_t      ctx,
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
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_flash_attn_f16kv: invalid argument");
    }
    if ((k_nb1_elems % 16) != 0 || (v_nb1_elems % 16) != 0) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_flash_attn_f16kv: K/V row stride must be 16-elem aligned");
    }

    struct {
        uint64_t Q;
        uint64_t K;
        uint64_t V;
        uint64_t mask;
        uint64_t O;
        uint32_t D;
        uint32_t N_q;
        uint32_t N_kv;
        uint32_t H_q;
        uint32_t H_kv;
        uint32_t flags;
        float    scale;
        uint64_t q_nb1;
        uint64_t q_nb2;
        uint64_t k_nb1;
        uint64_t k_nb2;
        uint64_t v_nb1;
        uint64_t v_nb2;
        uint64_t m_nb1;
        uint64_t o_nb1;
        uint64_t o_nb2;
    } p{
        dev_addr(Q), dev_addr(K), dev_addr(V), dev_addr(mask), dev_addr(O),
        static_cast<uint32_t>(D),
        static_cast<uint32_t>(N_q),
        static_cast<uint32_t>(N_kv),
        static_cast<uint32_t>(H_q),
        static_cast<uint32_t>(H_kv),
        (mask != nullptr ? 1u : 0u) | (is_causal != 0 ? 2u : 0u),
        scale,
        static_cast<uint64_t>(q_nb1_elems),
        static_cast<uint64_t>(q_nb2_elems),
        static_cast<uint64_t>(k_nb1_elems),
        static_cast<uint64_t>(k_nb2_elems),
        static_cast<uint64_t>(v_nb1_elems),
        static_cast<uint64_t>(v_nb2_elems),
        static_cast<uint64_t>(m_nb1_elems),
        static_cast<uint64_t>(o_nb1_elems),
        static_cast<uint64_t>(o_nb2_elems),
    };
    return launch_bundle(ctx, "flash_attn", "asckit_k_flash_attn_f16kv", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_cont_4d(asckit_ctx_t           ctx,
                                          const asckit_tensor_t* src,
                                          void*                  dst,
                                          aclDataType            dst_dtype) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (src == nullptr || src->data == nullptr || dst == nullptr ||
        src->ndim < 1 || src->ndim > ASCKIT_MAX_DIMS) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_cont_4d: invalid argument");
    }
    if (src->dtype != dst_dtype || (src->dtype != ACL_FLOAT && src->dtype != ACL_FLOAT16)) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED, "asckit_cont_4d: only matching ACL_FLOAT/ACL_FLOAT16 supported");
    }

    const size_t esz = asckit_dtype_size(src->dtype);
    int64_t ne[4] = {1, 1, 1, 1};
    int64_t nb[4] = {static_cast<int64_t>(esz), 0, 0, 0};
    for (int i = 0; i < src->ndim; ++i) {
        if (!fits_u32(src->ne[i])) return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_cont_4d: dim overflow");
        ne[i] = src->ne[i];
        nb[i] = (src->nb[i] != 0) ? src->nb[i] : ((i == 0) ? static_cast<int64_t>(esz) : nb[i - 1] * ne[i - 1]);
    }
    for (int i = src->ndim; i < 4; ++i) {
        nb[i] = nb[i - 1] * ne[i - 1];
    }

    asckit_cont4d_params_t p{};
    p.src = dev_addr(src->data);
    p.dst = dev_addr(dst);
    p.ne0 = static_cast<uint32_t>(ne[0]);
    p.ne1 = static_cast<uint32_t>(ne[1]);
    p.ne2 = static_cast<uint32_t>(ne[2]);
    p.ne3 = static_cast<uint32_t>(ne[3]);
    p.nb0 = static_cast<uint64_t>(nb[0]);
    p.nb1 = static_cast<uint64_t>(nb[1]);
    p.nb2 = static_cast<uint64_t>(nb[2]);
    p.nb3 = static_cast<uint64_t>(nb[3]);

    const char* entry = (src->dtype == ACL_FLOAT) ? "asckit_k_cont_4d_f32" : "asckit_k_cont_4d_f16";
    return launch_bundle(ctx, "embedding_kv", entry, &p, sizeof(p));
}

}  // extern "C"
