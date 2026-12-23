#include "asckit/adapters/ggml.h"

#include "abi_params.h"
#include "runtime/launch_helper.hpp"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define ASCKIT_HAS_ARM_SDOT_FP16 1
#include <arm_neon.h>
#include <pthread.h>
#include <sched.h>
#endif

namespace {
using asckit::ops::dev_addr;
using asckit::ops::fits_u32;
using asckit::ops::launch_bundle;

bool valid_kquant_kind(asckit_kquant_kind_t kind) {
    return kind == ASCKIT_KQUANT_Q4_K ||
           kind == ASCKIT_KQUANT_Q5_K ||
           kind == ASCKIT_KQUANT_Q6_K;
}

#ifdef ASCKIT_HAS_ARM_SDOT_FP16
inline float h2f(aclFloat16 h) {
    __fp16 x;
    std::memcpy(&x, &h, sizeof(x));
    return static_cast<float>(x);
}

// Persistent worker pool (+ caller thread = up to 3 threads on 4-core Ascend 310B1 RC),
// pinned to cores 1..n_workers_ so the last core stays free for NPU driver/OS interrupts (+28% BW).
class HybridPool {
public:
    static HybridPool& instance() {
        static HybridPool p;
        return p;
    }

    static bool enabled() {
        static const bool en = (std::getenv("ASCKIT_DISABLE_HYBRID") == nullptr);
        return en;
    }

    static double env_frac(const char* name, double def) {
        const char* s = std::getenv(name);
        if (!s || !*s) return def;
        const double v = std::atof(s);
        return (v >= 0.0 && v <= 1.0) ? v : def;
    }

    int num_threads() const { return n_workers_ + 1; }

    void run(const std::function<void(int)>& fn) {
        if (n_workers_ == 0) {
            fn(0);
            return;
        }
        fn_ = &fn;
        done_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        fn(0);
        while (done_.load(std::memory_order_acquire) < n_workers_) {
            asm volatile("yield");
        }
        fn_ = nullptr;
    }

private:
    int n_workers_ = 0;
    std::vector<std::thread> th_;
    std::atomic<int> gen_{0};
    std::atomic<int> done_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    const std::function<void(int)>* fn_ = nullptr;

    HybridPool() {
        const unsigned int hw = std::thread::hardware_concurrency();
        // Reserve 1 core for NPU driver/OS IRQs; cap at 2 workers (3 total threads).
        const int target_workers = (hw > 2u) ? static_cast<int>(hw - 2u) : 0;
        n_workers_ = (target_workers > 2) ? 2 : target_workers;
        th_.resize(static_cast<size_t>(n_workers_));
        for (int w = 0; w < n_workers_; ++w) {
            th_[w] = std::thread([this, w]() {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(w + 1, &set);
                pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                int my_gen = 0;
                while (!stop_.load(std::memory_order_acquire)) {
                    int spins = 0;
                    while (gen_.load(std::memory_order_acquire) == my_gen) {
                        if (stop_.load(std::memory_order_acquire)) return;
                        if (++spins < 128) {
                            asm volatile("yield");
                        } else {
                            // Spin-then-sleep so idle workers never steal CPU cores from ggml-cpu MoE!
                            sleeping_.fetch_add(1, std::memory_order_seq_cst);
                            {
                                std::unique_lock<std::mutex> lk(mu_);
                                cv_.wait(lk, [this, my_gen]() {
                                    return gen_.load(std::memory_order_seq_cst) != my_gen ||
                                           stop_.load(std::memory_order_seq_cst);
                                });
                            }
                            sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                            spins = 0;
                        }
                    }
                    my_gen = gen_.load(std::memory_order_acquire);
                    (*fn_)(w + 1);
                    done_.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~HybridPool() {
        stop_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        for (int w = 0; w < n_workers_; ++w) {
            if (th_[w].joinable()) th_[w].join();
        }
    }
};

// Fast NEON Q8_32 activation quantizer (called AFTER async NPU launch so it hides behind NPU DMA!).
void quantize_x_q8_32(int64_t K, const float* __restrict__ x,
                      int8_t* __restrict__ xq, float* __restrict__ xs, int32_t* __restrict__ xsum) {
    const int64_t n32 = K / 32;
    for (int64_t b = 0; b < n32; ++b) {
        const float* xp = x + b * 32;
        float32x4_t amax_v = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) {
            amax_v = vmaxq_f32(amax_v, vabsq_f32(vld1q_f32(xp + i)));
        }
        const float amax = vmaxvq_f32(amax_v);
        const float d  = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        xs[b] = d;

        int8_t* qp = xq + b * 32;
        int32x4_t acc = vdupq_n_s32(0);
        for (int i = 0; i < 32; i += 8) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xp + i), id));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xp + i + 4), id));
            acc = vaddq_s32(acc, vaddq_s32(i0, i1));
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            vst1_s8(qp + i, vqmovn_s16(h0));
        }
        xsum[b] = vaddvq_s32(acc);
    }
}

void neon_q4k_planar_rows(
    int64_t n0, int64_t n1, int64_t K,
    const int8_t* __restrict__ xq, const float* __restrict__ xs, const int32_t* __restrict__ xsum,
    const uint8_t* __restrict__ qs, const int8_t* __restrict__ sc, const int8_t* __restrict__ mn,
    const aclFloat16* __restrict__ d_h, const aclFloat16* __restrict__ ndm_h,
    float* __restrict__ out) {
    const int64_t nb_k = K / 256;
    const uint8x16_t m0F = vdupq_n_u8(0x0F);
    for (int64_t n = n0; n < n1; ++n) {
        const int64_t b_row = n * nb_k;
        float row_sum = 0.0f;
        for (int64_t b = 0; b < nb_k; ++b) {
            const int64_t bo = b_row + b;
            const float d   = h2f(d_h[bo]);
            const float ndm = h2f(ndm_h[bo]);
            const uint8_t* qp = qs + bo * 128;
            __builtin_prefetch(qp + 128 * nb_k, 0, 0);
            const int8_t* scp = sc + bo * 8;
            const int8_t* mnp = mn + bo * 8;
            const int8_t* xp  = xq + b * 256;
            const float*  xsp = xs + b * 8;
            const int32_t* xsu = xsum + b * 8;

            float blk_q = 0.0f, blk_m = 0.0f;
            for (int g = 0; g < 4; ++g) {
                const uint8x16_t q0 = vld1q_u8(qp + g * 32);
                const uint8x16_t q1 = vld1q_u8(qp + g * 32 + 16);
                const int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(q0, m0F));
                const int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(q1, m0F));
                const int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                const int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                const int8_t* xl = xp + g * 64;
                const int8_t* xh = xl + 32;
                int32x4_t sl = vdotq_s32(vdupq_n_s32(0), l0, vld1q_s8(xl));
                sl = vdotq_s32(sl, l1, vld1q_s8(xl + 16));
                int32x4_t sh = vdotq_s32(vdupq_n_s32(0), h0, vld1q_s8(xh));
                sh = vdotq_s32(sh, h1, vld1q_s8(xh + 16));
                const int j0 = g * 2, j1 = g * 2 + 1;
                blk_q += xsp[j0] * static_cast<float>(scp[j0] * vaddvq_s32(sl))
                       + xsp[j1] * static_cast<float>(scp[j1] * vaddvq_s32(sh));
                blk_m += xsp[j0] * static_cast<float>(mnp[j0] * xsu[j0])
                       + xsp[j1] * static_cast<float>(mnp[j1] * xsu[j1]);
            }
            row_sum += d * blk_q + ndm * blk_m;
        }
        out[n] = row_sum;
    }
}

void neon_q5k_planar_rows(
    int64_t n0, int64_t n1, int64_t K,
    const int8_t* __restrict__ xq, const float* __restrict__ xs, const int32_t* __restrict__ xsum,
    const uint8_t* __restrict__ qs, const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ sc, const int8_t* __restrict__ mn,
    const aclFloat16* __restrict__ d_h, const aclFloat16* __restrict__ ndm_h,
    float* __restrict__ out) {
    const int64_t nb_k = K / 256;
    const uint8x16_t m0F = vdupq_n_u8(0x0F);
    const uint8x16_t m01 = vdupq_n_u8(0x01);
    for (int64_t n = n0; n < n1; ++n) {
        const int64_t b_row = n * nb_k;
        float row_sum = 0.0f;
        for (int64_t b = 0; b < nb_k; ++b) {
            const int64_t bo = b_row + b;
            const float d   = h2f(d_h[bo]);
            const float ndm = h2f(ndm_h[bo]);
            const uint8_t* qp  = qs + bo * 128;
            const uint8_t* qhp = qh + bo * 32;
            __builtin_prefetch(qp + 128 * nb_k, 0, 0);
            const uint8x16_t vh0 = vld1q_u8(qhp);
            const uint8x16_t vh1 = vld1q_u8(qhp + 16);
            const int8_t* scp = sc + bo * 8;
            const int8_t* mnp = mn + bo * 8;
            const int8_t* xp  = xq + b * 256;
            const float*  xsp = xs + b * 8;
            const int32_t* xsu = xsum + b * 8;

            float blk_q = 0.0f, blk_m = 0.0f;
            for (int g = 0; g < 4; ++g) {
                const uint8x16_t q0 = vld1q_u8(qp + g * 32);
                const uint8x16_t q1 = vld1q_u8(qp + g * 32 + 16);
                const uint8_t shl = static_cast<uint8_t>(2 * g);
                const uint8_t shh = static_cast<uint8_t>(2 * g + 1);
                const uint8x16_t bl0 = vshlq_n_u8(vandq_u8(vshrq_n_u8(vh0, shl), m01), 4);
                const uint8x16_t bl1 = vshlq_n_u8(vandq_u8(vshrq_n_u8(vh1, shl), m01), 4);
                const uint8x16_t bh0 = vshlq_n_u8(vandq_u8(vshrq_n_u8(vh0, shh), m01), 4);
                const uint8x16_t bh1 = vshlq_n_u8(vandq_u8(vshrq_n_u8(vh1, shh), m01), 4);
                const int8x16_t l0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, m0F), bl0));
                const int8x16_t l1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, m0F), bl1));
                const int8x16_t h0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4), bh0));
                const int8x16_t h1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4), bh1));
                const int8_t* xl = xp + g * 64;
                const int8_t* xh = xl + 32;
                int32x4_t sl = vdotq_s32(vdupq_n_s32(0), l0, vld1q_s8(xl));
                sl = vdotq_s32(sl, l1, vld1q_s8(xl + 16));
                int32x4_t sh = vdotq_s32(vdupq_n_s32(0), h0, vld1q_s8(xh));
                sh = vdotq_s32(sh, h1, vld1q_s8(xh + 16));
                const int j0 = g * 2, j1 = g * 2 + 1;
                blk_q += xsp[j0] * static_cast<float>(scp[j0] * vaddvq_s32(sl))
                       + xsp[j1] * static_cast<float>(scp[j1] * vaddvq_s32(sh));
                blk_m += xsp[j0] * static_cast<float>(mnp[j0] * xsu[j0])
                       + xsp[j1] * static_cast<float>(mnp[j1] * xsu[j1]);
            }
            row_sum += d * blk_q + ndm * blk_m;
        }
        out[n] = row_sum;
    }
}

void neon_q6k_planar_rows(
    int64_t n0, int64_t n1, int64_t K,
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const uint8_t* __restrict__ qs, const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ sc, const aclFloat16* __restrict__ d_h,
    float* __restrict__ out) {
    const int64_t nb_k = K / 256;
    const uint8x16_t m0F = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const int8x16_t  m32 = vdupq_n_s8(32);

    for (int64_t n = n0; n < n1; ++n) {
        const int64_t b_row = n * nb_k;
        float row_sum = 0.0f;
        for (int64_t b = 0; b < nb_k; ++b) {
            const int64_t bo = b_row + b;
            const float d = h2f(d_h[bo]);
            const uint8_t* ql  = qs + bo * 128;
            const uint8_t* qhp = qh + bo * 64;
            __builtin_prefetch(ql + 128 * nb_k, 0, 0);
            __builtin_prefetch(qhp + 64 * nb_k, 0, 0);
            const int8_t* scp = sc + bo * 16;
            const int8_t* xp  = xq + b * 256;
            const float*  xsp = xs + b * 8;

            float blk_sum = 0.0f;
            for (int h = 0; h < 2; ++h) {
                const uint8_t* l0 = ql + h * 64;
                const uint8_t* l1 = l0 + 32;
                const uint8_t* hp = qhp + h * 32;
                const int8_t*  xh = xp + h * 128;
                const int8_t*  sh = scp + h * 8;
                const float*   xsh = xsp + h * 4;
                for (int c = 0; c < 2; ++c) {
                    const uint8x16_t vql0 = vld1q_u8(l0 + c * 16);
                    const uint8x16_t vql1 = vld1q_u8(l1 + c * 16);
                    const uint8x16_t vqh  = vld1q_u8(hp + c * 16);
                    const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vql0, m0F), vshlq_n_u8(vandq_u8(vqh, m03), 4))), m32);
                    const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vql1, m0F), vshlq_n_u8(vandq_u8(vshrq_n_u8(vqh, 2), m03), 4))), m32);
                    const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(vqh, 4), m03), 4))), m32);
                    const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vql1, 4), vshlq_n_u8(vshrq_n_u8(vqh, 6), 4))), m32);

                    const int32_t s0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xh + c * 16)));
                    const int32_t s1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xh + 32 + c * 16)));
                    const int32_t s2 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(xh + 64 + c * 16)));
                    const int32_t s3 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(xh + 96 + c * 16)));

                    blk_sum += xsh[0] * static_cast<float>(sh[0 + c] * s0)
                             + xsh[1] * static_cast<float>(sh[2 + c] * s1)
                             + xsh[2] * static_cast<float>(sh[4 + c] * s2)
                             + xsh[3] * static_cast<float>(sh[6 + c] * s3);
                }
            }
            row_sum += d * blk_sum;
        }
        out[n] = row_sum;
    }
}

void run_hybrid_cpu_rows(asckit_kquant_kind_t kind, int64_t start, int64_t end, int64_t K,
                         const float* A_f32, const uint8_t* qs, const uint8_t* qh,
                         const int8_t* sc, const int8_t* mn,
                         const aclFloat16* d, const aclFloat16* ndm, float* C_f32) {
    thread_local std::vector<int8_t>  xq;
    thread_local std::vector<float>   xs;
    thread_local std::vector<int32_t> xsum;
    if (static_cast<int64_t>(xq.size()) < K) {
        xq.resize(static_cast<size_t>(K));
        xs.resize(static_cast<size_t>(K / 32));
        xsum.resize(static_cast<size_t>(K / 32));
    }
    quantize_x_q8_32(K, A_f32, xq.data(), xs.data(), xsum.data());

    const int8_t*  pXq   = xq.data();
    const float*   pXs   = xs.data();
    const int32_t* pXsum = xsum.data();
    const int64_t  tot       = end - start;
    const int64_t  n_threads = HybridPool::instance().num_threads();
    HybridPool::instance().run([=](int tid) {
        const int64_t a = start + (tot * tid) / n_threads;
        const int64_t b = start + (tot * (tid + 1)) / n_threads;
        if (b <= a) return;
        if (kind == ASCKIT_KQUANT_Q6_K) {
            neon_q6k_planar_rows(a, b, K, pXq, pXs, qs, qh, sc, d, C_f32);
        } else if (kind == ASCKIT_KQUANT_Q5_K) {
            neon_q5k_planar_rows(a, b, K, pXq, pXs, pXsum, qs, qh, sc, mn, d, ndm, C_f32);
        } else {
            neon_q4k_planar_rows(a, b, K, pXq, pXs, pXsum, qs, sc, mn, d, ndm, C_f32);
        }
    });
}
#endif  // ASCKIT_HAS_ARM_SDOT_FP16

}  // namespace

extern "C" {

ASCKIT_API asckit_status_t asckit_ggml_dequant_kquant_f16(asckit_ctx_t         ctx,
                                                          asckit_kquant_kind_t kind,
                                                          int64_t              N,
                                                          int64_t              K,
                                                          const void*          src_kquant,
                                                          aclFloat16*          dst_f16) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!valid_kquant_kind(kind) || src_kquant == nullptr || dst_f16 == nullptr ||
        !fits_u32(N) || !fits_u32(K) || (K % 256) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_ggml_dequant_kquant_f16: invalid argument (K % 256 == 0 required)");
    }
    if (N == 0 || K == 0) return ASCKIT_OK;

    asckit_kquant_params_t p{};
    p.B    = dev_addr(src_kquant);
    p.C    = dev_addr(dst_f16);
    p.N    = static_cast<uint32_t>(N);
    p.K    = static_cast<uint32_t>(K);
    p.kind = static_cast<uint32_t>(kind);
    return launch_bundle(ctx, "kquant_ggml", "asckit_k_dequant_kquant_f16", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_gemv_kquant_f32(asckit_ctx_t         ctx,
                                                       asckit_kquant_kind_t kind,
                                                       int64_t              M,
                                                       int64_t              N,
                                                       int64_t              K,
                                                       const float*         A_f32,
                                                       const void*          B_kquant,
                                                       float*               C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!valid_kquant_kind(kind) || A_f32 == nullptr || B_kquant == nullptr || C_f32 == nullptr ||
        !fits_u32(M) || !fits_u32(N) || !fits_u32(K) || (K % 256) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_ggml_gemv_kquant_f32: invalid argument (K % 256 == 0 required)");
    }
    if (M == 0 || N == 0 || K == 0) return ASCKIT_OK;

    asckit_kquant_params_t p{};
    p.A    = dev_addr(A_f32);
    p.B    = dev_addr(B_kquant);
    p.C    = dev_addr(C_f32);
    p.M    = static_cast<uint32_t>(M);
    p.N    = static_cast<uint32_t>(N);
    p.K    = static_cast<uint32_t>(K);
    p.kind = static_cast<uint32_t>(kind);
    return launch_bundle(ctx, "kquant_ggml", "asckit_k_gemv_kquant_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_mul_mat_id_kquant_f32(asckit_ctx_t         ctx,
                                                             asckit_kquant_kind_t kind,
                                                             int64_t              N,
                                                             int64_t              K,
                                                             int64_t              n_expert,
                                                             int64_t              n_used,
                                                             int64_t              n_b,
                                                             int64_t              n_tokens,
                                                             const float*         A_f32,
                                                             const void*          B_base,
                                                             uint64_t             b_stride_bytes,
                                                             const int32_t*       ids,
                                                             float*               C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!valid_kquant_kind(kind) || A_f32 == nullptr || B_base == nullptr || ids == nullptr ||
        C_f32 == nullptr || !fits_u32(N) || !fits_u32(K) || !fits_u32(n_expert) ||
        !fits_u32(n_used) || !fits_u32(n_b) || !fits_u32(n_tokens) || (K % 256) != 0 ||
        (n_b != 1 && n_b != n_used)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_ggml_mul_mat_id_kquant_f32: invalid argument");
    }
    if (N == 0 || K == 0 || n_used == 0 || n_tokens == 0) return ASCKIT_OK;

    asckit_kquant_id_params_t p{};
    p.A              = dev_addr(A_f32);
    p.B_base         = dev_addr(B_base);
    p.ids            = dev_addr(ids);
    p.C              = dev_addr(C_f32);
    p.b_stride_bytes = b_stride_bytes;
    p.N              = static_cast<uint32_t>(N);
    p.K              = static_cast<uint32_t>(K);
    p.kind           = static_cast<uint32_t>(kind);
    p.n_expert       = static_cast<uint32_t>(n_expert);
    p.n_used         = static_cast<uint32_t>(n_used);
    p.n_b            = static_cast<uint32_t>(n_b);
    p.n_tokens       = static_cast<uint32_t>(n_tokens);
    return launch_bundle(ctx, "kquant_ggml", "asckit_k_mul_mat_id_kquant_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_get_rows_kquant_f32(asckit_ctx_t         ctx,
                                                           asckit_kquant_kind_t kind,
                                                           const void*          src_kquant,
                                                           int64_t              src_rows,
                                                           int64_t              cols,
                                                           const void*          idx,
                                                           aclDataType          idx_dtype,
                                                           int64_t              n_idx,
                                                           float*               dst_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!valid_kquant_kind(kind) || src_kquant == nullptr || idx == nullptr || dst_f32 == nullptr ||
        !fits_u32(src_rows) || !fits_u32(cols) || !fits_u32(n_idx) || (cols % 256) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG,
                         "asckit_ggml_get_rows_kquant_f32: invalid argument (cols % 256 == 0 required)");
    }
    if (n_idx == 0 || cols == 0) return ASCKIT_OK;
    if (idx_dtype != ACL_INT32 && idx_dtype != ACL_INT64) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED,
                         "asckit_ggml_get_rows_kquant_f32: idx_dtype must be INT32 or INT64");
    }

    asckit_rows_params_t p{};
    p.src        = dev_addr(src_kquant);
    p.idx        = dev_addr(idx);
    p.dst        = dev_addr(dst_f32);
    p.src_rows   = static_cast<uint32_t>(src_rows);
    p.cols       = static_cast<uint32_t>(cols);
    p.n_idx      = static_cast<uint32_t>(n_idx);
    p.idx_is_i64 = (idx_dtype == ACL_INT64) ? 1u : 0u;
    p.reserved   = static_cast<uint32_t>(kind);
    return launch_bundle(ctx, "kquant_ggml", "asckit_k_get_rows_kquant_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_dequant_kquant_planar_f16(asckit_ctx_t         ctx,
                                                                 asckit_kquant_kind_t kind,
                                                                 int64_t              N,
                                                                 int64_t              K,
                                                                 const uint8_t*       qs,
                                                                 const uint8_t*       qh,
                                                                 const int8_t*        sc,
                                                                 const int8_t*        mn,
                                                                 const aclFloat16*    d,
                                                                 const aclFloat16*    ndm,
                                                                 aclFloat16*          dst_f16) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!valid_kquant_kind(kind) || qs == nullptr || sc == nullptr || d == nullptr ||
        dst_f16 == nullptr || !fits_u32(N) || !fits_u32(K) || (K % 256) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ggml_dequant_kquant_planar_f16: invalid argument");
    }
    if (N == 0 || K == 0) return ASCKIT_OK;

    asckit_kquant_planar_params_t p{};
    p.qs   = dev_addr(qs);
    p.qh   = dev_addr(qh);
    p.sc   = dev_addr(sc);
    p.mn   = dev_addr(mn);
    p.d    = dev_addr(d);
    p.ndm  = dev_addr(ndm);
    p.C    = dev_addr(dst_f16);
    p.N    = static_cast<uint32_t>(N);
    p.K    = static_cast<uint32_t>(K);
    p.kind = static_cast<uint32_t>(kind);
    return launch_bundle(ctx, "kquant_planar", "asckit_k_dequant_kquant_planar_f16", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_gemv_kquant_planar_f32(asckit_ctx_t         ctx,
                                                              asckit_kquant_kind_t kind,
                                                              int64_t              M,
                                                              int64_t              N,
                                                              int64_t              K,
                                                              const float*         A_f32,
                                                              const uint8_t*       qs,
                                                              const uint8_t*       qh,
                                                              const int8_t*        sc,
                                                              const int8_t*        mn,
                                                              const aclFloat16*    d,
                                                              const aclFloat16*    ndm,
                                                              float*               C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!valid_kquant_kind(kind) || A_f32 == nullptr || qs == nullptr || sc == nullptr ||
        d == nullptr || C_f32 == nullptr || !fits_u32(M) || !fits_u32(N) || !fits_u32(K) || (K % 256) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ggml_gemv_kquant_planar_f32: invalid argument");
    }
    if (M == 0 || N == 0 || K == 0) return ASCKIT_OK;

#ifdef ASCKIT_HAS_ARM_SDOT_FP16
    // Zero-copy heterogeneous CPU (3 pinned ARMv8.2 SDOT cores) + NPU co-execution for M=1..8!
    // Keeps core 3 free for NPU driver/OS interrupts; aligns split to 16 floats (64B cache line).
    if (M >= 1 && M <= 8 && N >= 512 && (N * K) >= (512LL * 1024LL) && HybridPool::enabled()) {
        double frac = 0.72;
        if (kind == ASCKIT_KQUANT_Q6_K) {
            frac = HybridPool::env_frac("ASCKIT_HYBRID_Q6_FRAC", (N > 16384) ? 0.60 : 0.65);
        } else if (kind == ASCKIT_KQUANT_Q5_K) {
            frac = HybridPool::env_frac("ASCKIT_HYBRID_Q5_FRAC", 0.72);
        } else {
            frac = HybridPool::env_frac("ASCKIT_HYBRID_Q4_FRAC", 0.72);
        }
        const int64_t n_npu = (static_cast<int64_t>(N * (1.0 - frac)) / 16) * 16;
        if (n_npu >= 16 && n_npu < N) {
            asckit_status_t st = asckit_ctx_sync(ctx);
            if (st != ASCKIT_OK) return st;

            for (int64_t m = 0; m < M; ++m) {
                const float* a_row = A_f32 + m * K;
                float*       c_row = C_f32 + m * N;
                asckit_kquant_planar_params_t p{};
                p.A    = dev_addr(a_row);
                p.qs   = dev_addr(qs);
                p.qh   = dev_addr(qh);
                p.sc   = dev_addr(sc);
                p.mn   = dev_addr(mn);
                p.d    = dev_addr(d);
                p.ndm  = dev_addr(ndm);
                p.C    = dev_addr(c_row);
                p.M    = 1u;
                p.N    = static_cast<uint32_t>(n_npu);
                p.K    = static_cast<uint32_t>(K);
                p.kind = static_cast<uint32_t>(kind);
                st = launch_bundle(ctx, "kquant_planar", "asckit_k_gemv_kquant_planar_f32", &p, sizeof(p));
                if (st != ASCKIT_OK) return st;

                run_hybrid_cpu_rows(kind, n_npu, N, K, a_row, qs, qh, sc, mn, d, ndm, c_row);
                st = asckit_ctx_sync(ctx);
                if (st != ASCKIT_OK) return st;
            }
            return ASCKIT_OK;
        }
    }
#endif

    asckit_kquant_planar_params_t p{};
    p.A    = dev_addr(A_f32);
    p.qs   = dev_addr(qs);
    p.qh   = dev_addr(qh);
    p.sc   = dev_addr(sc);
    p.mn   = dev_addr(mn);
    p.d    = dev_addr(d);
    p.ndm  = dev_addr(ndm);
    p.C    = dev_addr(C_f32);
    p.M    = static_cast<uint32_t>(M);
    p.N    = static_cast<uint32_t>(N);
    p.K    = static_cast<uint32_t>(K);
    p.kind = static_cast<uint32_t>(kind);
    return launch_bundle(ctx, "kquant_planar", "asckit_k_gemv_kquant_planar_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_mul_mat_id_kquant_planar_f32(asckit_ctx_t         ctx,
                                                                    asckit_kquant_kind_t kind,
                                                                    int64_t              N,
                                                                    int64_t              K,
                                                                    int64_t              n_expert,
                                                                    int64_t              n_used,
                                                                    int64_t              n_b,
                                                                    int64_t              n_tokens,
                                                                    const float*         A_f32,
                                                                    const uint8_t*       qs_base,
                                                                    uint64_t             qs_stride,
                                                                    const uint8_t*       qh_base,
                                                                    uint64_t             qh_stride,
                                                                    const int8_t*        sc_base,
                                                                    uint64_t             sc_stride,
                                                                    const int8_t*        mn_base,
                                                                    uint64_t             mn_stride,
                                                                    const aclFloat16*    d_base,
                                                                    uint64_t             d_stride_bytes,
                                                                    const aclFloat16*    ndm_base,
                                                                    uint64_t             ndm_stride_bytes,
                                                                    const int32_t*       ids,
                                                                    float*               C_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!valid_kquant_kind(kind) || A_f32 == nullptr || qs_base == nullptr || sc_base == nullptr ||
        d_base == nullptr || ids == nullptr || C_f32 == nullptr || !fits_u32(N) || !fits_u32(K) ||
        !fits_u32(n_expert) || !fits_u32(n_used) || !fits_u32(n_b) || !fits_u32(n_tokens) ||
        (K % 256) != 0 || (n_b != 1 && n_b != n_used)) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ggml_mul_mat_id_kquant_planar_f32: invalid argument");
    }
    if (N == 0 || K == 0 || n_used == 0 || n_tokens == 0) return ASCKIT_OK;

#ifdef ASCKIT_HAS_ARM_SDOT_FP16
    // Zero-copy hybrid MoE MUL_MAT_ID (Qwen4-35B-A3B!): accelerates every active expert row split
    // for decode (n_tokens=1), MTP verify (n_tokens=2..8), and short prefill (n_tokens<=64)!
    if (n_tokens >= 1 && n_tokens <= 64 && N >= 512 && (N * K) >= (512LL * 1024LL) && HybridPool::enabled()) {
        double frac = (kind == ASCKIT_KQUANT_Q6_K)
            ? HybridPool::env_frac("ASCKIT_HYBRID_Q6_FRAC", 0.65)
            : HybridPool::env_frac("ASCKIT_HYBRID_Q4_FRAC", 0.72);
        const int64_t n_npu = (static_cast<int64_t>(N * (1.0 - frac)) / 16) * 16;
        if (n_npu >= 16 && n_npu < N) {
            asckit_status_t st = asckit_ctx_sync(ctx);
            if (st != ASCKIT_OK) return st;

            const int64_t total_jobs = n_tokens * n_used;
            for (int64_t job = 0; job < total_jobs; ++job) {
                const int64_t t    = job / n_used;
                const int64_t slot = job % n_used;
                const int32_t eid  = ids[job];
                float* c_row = C_f32 + job * N;
                if (eid < 0 || eid >= n_expert) {
                    std::memset(c_row, 0, static_cast<size_t>(N) * sizeof(float));
                    continue;
                }
                const float* a_row = A_f32 + (t * n_b + ((n_b == 1) ? 0 : slot)) * K;
                const uint8_t*    qs  = qs_base + static_cast<uint64_t>(eid) * qs_stride;
                const uint8_t*    qh  = qh_base ? (qh_base + static_cast<uint64_t>(eid) * qh_stride) : nullptr;
                const int8_t*     sc  = sc_base + static_cast<uint64_t>(eid) * sc_stride;
                const int8_t*     mn  = mn_base ? (mn_base + static_cast<uint64_t>(eid) * mn_stride) : nullptr;
                const aclFloat16* d   = reinterpret_cast<const aclFloat16*>(reinterpret_cast<const uint8_t*>(d_base) + static_cast<uint64_t>(eid) * d_stride_bytes);
                const aclFloat16* ndm = ndm_base ? reinterpret_cast<const aclFloat16*>(reinterpret_cast<const uint8_t*>(ndm_base) + static_cast<uint64_t>(eid) * ndm_stride_bytes) : nullptr;

                asckit_kquant_planar_params_t p{};
                p.A    = dev_addr(a_row);
                p.qs   = dev_addr(qs);
                p.qh   = dev_addr(qh);
                p.sc   = dev_addr(sc);
                p.mn   = dev_addr(mn);
                p.d    = dev_addr(d);
                p.ndm  = dev_addr(ndm);
                p.C    = dev_addr(c_row);
                p.M    = 1u;
                p.N    = static_cast<uint32_t>(n_npu);
                p.K    = static_cast<uint32_t>(K);
                p.kind = static_cast<uint32_t>(kind);
                st = launch_bundle(ctx, "kquant_planar", "asckit_k_gemv_kquant_planar_f32", &p, sizeof(p));
                if (st != ASCKIT_OK) return st;

                run_hybrid_cpu_rows(kind, n_npu, N, K, a_row, qs, qh, sc, mn, d, ndm, c_row);
                st = asckit_ctx_sync(ctx);
                if (st != ASCKIT_OK) return st;
            }
            return ASCKIT_OK;
        }
    }
#endif

    asckit_kquant_planar_id_params_t p{};
    p.A          = dev_addr(A_f32);
    p.qs_base    = dev_addr(qs_base);
    p.qh_base    = dev_addr(qh_base);
    p.sc_base    = dev_addr(sc_base);
    p.mn_base    = dev_addr(mn_base);
    p.d_base     = dev_addr(d_base);
    p.ndm_base   = dev_addr(ndm_base);
    p.ids        = dev_addr(ids);
    p.C          = dev_addr(C_f32);
    p.qs_stride  = qs_stride;
    p.qh_stride  = qh_stride;
    p.sc_stride  = sc_stride;
    p.mn_stride  = mn_stride;
    p.d_stride   = d_stride_bytes;
    p.ndm_stride = ndm_stride_bytes;
    p.N          = static_cast<uint32_t>(N);
    p.K          = static_cast<uint32_t>(K);
    p.kind       = static_cast<uint32_t>(kind);
    p.n_expert   = static_cast<uint32_t>(n_expert);
    p.n_used     = static_cast<uint32_t>(n_used);
    p.n_b        = static_cast<uint32_t>(n_b);
    p.n_tokens   = static_cast<uint32_t>(n_tokens);
    return launch_bundle(ctx, "kquant_planar", "asckit_k_mul_mat_id_kquant_planar_f32", &p, sizeof(p));
}

ASCKIT_API asckit_status_t asckit_ggml_get_rows_kquant_planar_f32(asckit_ctx_t         ctx,
                                                                  asckit_kquant_kind_t kind,
                                                                  const uint8_t*       qs,
                                                                  const uint8_t*       qh,
                                                                  const int8_t*        sc,
                                                                  const int8_t*        mn,
                                                                  const aclFloat16*    d,
                                                                  const aclFloat16*    ndm,
                                                                  int64_t              src_rows,
                                                                  int64_t              cols,
                                                                  const void*          idx,
                                                                  aclDataType          idx_dtype,
                                                                  int64_t              n_idx,
                                                                  float*               dst_f32) {
    if (ctx == nullptr) return ASCKIT_ERR_INVALID_ARG;
    ctx->clear_error();
    if (!valid_kquant_kind(kind) || qs == nullptr || sc == nullptr || d == nullptr ||
        idx == nullptr || dst_f32 == nullptr || !fits_u32(src_rows) || !fits_u32(cols) ||
        !fits_u32(n_idx) || (cols % 256) != 0) {
        return ctx->fail(ASCKIT_ERR_INVALID_ARG, "asckit_ggml_get_rows_kquant_planar_f32: invalid argument");
    }
    if (n_idx == 0 || cols == 0) return ASCKIT_OK;
    if (idx_dtype != ACL_INT32 && idx_dtype != ACL_INT64) {
        return ctx->fail(ASCKIT_ERR_UNSUPPORTED,
                         "asckit_ggml_get_rows_kquant_planar_f32: idx_dtype must be INT32 or INT64");
    }

    asckit_kquant_planar_params_t p{};
    p.A          = dev_addr(idx);
    p.qs         = dev_addr(qs);
    p.qh         = dev_addr(qh);
    p.sc         = dev_addr(sc);
    p.mn         = dev_addr(mn);
    p.d          = dev_addr(d);
    p.ndm        = dev_addr(ndm);
    p.C          = dev_addr(dst_f32);
    p.M          = static_cast<uint32_t>(n_idx);
    p.N          = static_cast<uint32_t>(src_rows);
    p.K          = static_cast<uint32_t>(cols);
    p.kind       = static_cast<uint32_t>(kind);
    p.idx_is_i64 = (idx_dtype == ACL_INT64) ? 1u : 0u;
    return launch_bundle(ctx, "kquant_planar", "asckit_k_get_rows_kquant_planar_f32", &p, sizeof(p));
}

}  // extern "C"
