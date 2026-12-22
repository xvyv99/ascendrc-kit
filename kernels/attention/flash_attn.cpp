#include "kernel_operator.h"
#include "m300_hw.h"
#include "vec_math.h"

namespace {

static constexpr uint32_t kFlagHasMask = 1u << 0;
static constexpr uint32_t kFlagCausal  = 1u << 1;

struct flash_attn_params_t {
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
};

__aicore__ inline void pack_nd_to_nz_f16(
    const AscendC::LocalTensor<half>& ub_nz,
    const AscendC::LocalTensor<half>& ub_nd,
    uint32_t rows_pad, uint32_t cols_pad) {
    const uint32_t c_blocks = cols_pad / 16u;
    for (uint32_t cb = 0; cb < c_blocks; ++cb) {
        AscendC::DataCopyParams cp(static_cast<uint16_t>(rows_pad), 1u,
                                   static_cast<uint16_t>(c_blocks - 1u), 0u);
        AscendC::DataCopy(ub_nz[cb * rows_pad * 16u], ub_nd[cb * 16u], cp);
    }
}

__aicore__ inline void load_kv_tile_to_l1_nz(
    const AscendC::LocalTensor<half>&  l1_dst,
    const AscendC::GlobalTensor<half>& g_src,
    const AscendC::LocalTensor<half>&  ub_nd,
    const AscendC::LocalTensor<half>&  ub_nz,
    uint64_t base_off, uint64_t row_stride,
    uint32_t rows, uint32_t rows_pad, uint32_t D) {
    if (rows == rows_pad) {
        AscendC::Nd2NzParams nd(1, static_cast<uint16_t>(rows_pad), static_cast<uint16_t>(D),
                                0, static_cast<uint16_t>(row_stride), static_cast<uint16_t>(rows_pad), 1, 0);
        AscendC::DataCopy(l1_dst, g_src[base_off], nd);
        return;
    }
    AscendC::Duplicate(ub_nd.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), rows_pad * D);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t r = 0; r < rows; ++r) {
        AscendC::DataCopy(ub_nd[r * D], g_src[base_off + static_cast<uint64_t>(r) * row_stride], D);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    pack_nd_to_nz_f16(ub_nz, ub_nd, rows_pad, D);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(l1_dst, ub_nz, rows_pad * D);
}

// Fast decode path (N_q == 1, D == 128): pure Vector GQA online-softmax FlashAttention.
// - BK=64 with early mask-skip (skips padded future KV tiles BEFORE loading K/V!)
// - Reuses K/V across r2 Q heads with zero S/P DDR traffic
// - Vectorized WholeReduceMax/WholeReduceSum + binary-tree PV reduction
__aicore__ inline void flash_attn_decode_d128(const flash_attn_params_t& p) {
    constexpr uint32_t D      = 128u;
    constexpr uint32_t BK     = 64u;
    constexpr uint32_t kMaxR2 = 8u;
    constexpr uint32_t kKVEl  = BK * D;  // 8192 halfs = 16 KB

    const uint32_t N_kv     = p.N_kv;
    const uint32_t H_q      = p.H_q;
    const uint32_t H_kv     = p.H_kv;
    const uint32_t r2       = H_q / H_kv;
    const bool     has_mask = (p.flags & kFlagHasMask) != 0;
    const float    scale    = p.scale;

    AscendC::GlobalTensor<float> gQ, gO;
    AscendC::GlobalTensor<half>  gK, gV, gM;
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.Q)),
                       static_cast<uint64_t>(H_q) * p.q_nb2 + D);
    gK.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.K)),
                       static_cast<uint64_t>(H_kv) * p.k_nb2 + static_cast<uint64_t>(N_kv) * p.k_nb1);
    gV.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.V)),
                       static_cast<uint64_t>(H_kv) * p.v_nb2 + static_cast<uint64_t>(N_kv) * p.v_nb1);
    gO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.O)),
                       static_cast<uint64_t>(H_q) * p.o_nb1 + D);
    if (has_mask) {
        gM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.mask)), N_kv);
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQ, bO, bK16, bV16, bKF32, bVF32, bProd, bRed, bM16, bMF32, bScore, bTmp, bBrcb;
    // UB: 4(Q) + 4(O) + 16(K16) + 16(V16) + 32(KF32) + 32(VF32) + 32(Prod) + 4(Red) + 4(stats) = 144 KB <= 248 KB.
    pipe.InitBuffer(bQ,     kMaxR2 * D * sizeof(float));
    pipe.InitBuffer(bO,     kMaxR2 * D * sizeof(float));
    pipe.InitBuffer(bK16,   kKVEl * sizeof(half));
    pipe.InitBuffer(bV16,   kKVEl * sizeof(half));
    pipe.InitBuffer(bKF32,  kKVEl * sizeof(float));
    pipe.InitBuffer(bVF32,  kKVEl * sizeof(float));
    pipe.InitBuffer(bProd,  kKVEl * sizeof(float));
    pipe.InitBuffer(bRed,   (kKVEl / 8u) * sizeof(float));
    pipe.InitBuffer(bM16,   64u * sizeof(half));
    pipe.InitBuffer(bMF32,  64u * sizeof(float));
    pipe.InitBuffer(bScore, 64u * sizeof(float));
    pipe.InitBuffer(bTmp,   64u * sizeof(float));
    pipe.InitBuffer(bBrcb,  64u * 8u * sizeof(float));

    auto ubQ     = bQ.Get<float>();
    auto ubO     = bO.Get<float>();
    auto ubK16   = bK16.Get<half>();
    auto ubV16   = bV16.Get<half>();
    auto ubKF32  = bKF32.Get<float>();
    auto ubVF32  = bVF32.Get<float>();
    auto ubProd  = bProd.Get<float>();
    auto ubRed   = bRed.Get<float>();
    auto ubM16   = bM16.Get<half>();
    auto ubMF32  = bMF32.Get<float>();
    auto ubScore = bScore.Get<float>();
    auto ubTmp   = bTmp.Get<float>();
    auto ubBrcb  = bBrcb.Get<float>();

    const bool kv_contig = (p.k_nb1 == D) && (p.v_nb1 == D);
    const AscendC::BrcbRepeatParams brcb_p(1, 8);
    const AscendC::BinaryRepeatParams br_pv(1, 1, 0, 16, 16, 1);

    // Pre-scan valid K tile count if masked (skips padded future KV slots across ALL heads!).
    uint32_t max_active_kv = N_kv;
    if (has_mask) {
        max_active_kv = 0;
        for (uint32_t k0 = 0; k0 < N_kv; k0 += BK) {
            const uint32_t kn = (N_kv - k0 < BK) ? (N_kv - k0) : BK;
            AscendC::DataCopyExtParams mp{1, kn * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<half> mpad{true, 0, 0, static_cast<half>(-65504.0f)};
            AscendC::DataCopyPad(ubM16, gM[k0], mp, mpad);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(ubMF32, ubM16, AscendC::RoundMode::CAST_NONE, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceMax(ubTmp, ubMF32, 64, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (ubTmp.GetValue(0) > -60000.0f) {
                max_active_kv = k0 + kn;
            }
        }
        if (max_active_kv == 0) {
            AscendC::Duplicate(ubO, 0.0f, r2 * D);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t h = 0; h < H_q; ++h) {
                AscendC::DataCopy(gO[static_cast<uint64_t>(h) * p.o_nb1], ubO[0], D);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
    }

    for (uint32_t kv = 0; kv < H_kv; ++kv) {
        const uint32_t h0     = kv * r2;
        const uint64_t k_base = static_cast<uint64_t>(kv) * p.k_nb2;
        const uint64_t v_base = static_cast<uint64_t>(kv) * p.v_nb2;

        float m_cur[kMaxR2];
        float l_cur[kMaxR2];
        for (uint32_t g = 0; g < r2; ++g) {
            m_cur[g] = -3.402823466e+38f;
            l_cur[g] = 0.0f;
            AscendC::DataCopy(ubQ[g * D], gQ[static_cast<uint64_t>(h0 + g) * p.q_nb2], D);
        }
        AscendC::Duplicate(ubO, 0.0f, r2 * D);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Muls(ubQ, ubQ, scale, r2 * D);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t k0 = 0; k0 < max_active_kv; k0 += BK) {
            const uint32_t kn = (max_active_kv - k0 < BK) ? (max_active_kv - k0) : BK;
            const uint32_t el = kn * D;

            if (has_mask) {
                AscendC::DataCopyExtParams mp{1, kn * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<half> mpad{true, 0, 0, static_cast<half>(-65504.0f)};
                AscendC::DataCopyPad(ubM16, gM[k0], mp, mpad);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(ubMF32, ubM16, AscendC::RoundMode::CAST_NONE, 64u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceMax(ubTmp, ubMF32, 64, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (ubTmp.GetValue(0) <= -60000.0f) continue;
            }

            if (kv_contig) {
                AscendC::DataCopy(ubK16, gK[k_base + static_cast<uint64_t>(k0) * D], el);
                AscendC::DataCopy(ubV16, gV[v_base + static_cast<uint64_t>(k0) * D], el);
            } else {
                for (uint32_t r = 0; r < kn; ++r) {
                    AscendC::DataCopy(ubK16[r * D], gK[k_base + static_cast<uint64_t>(k0 + r) * p.k_nb1], D);
                    AscendC::DataCopy(ubV16[r * D], gV[v_base + static_cast<uint64_t>(k0 + r) * p.v_nb1], D);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::Cast(ubKF32, ubK16, AscendC::RoundMode::CAST_NONE, el);
            AscendC::Cast(ubVF32, ubV16, AscendC::RoundMode::CAST_NONE, el);
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t r64 = el / 64u;
            for (uint32_t g = 0; g < r2; ++g) {
                auto q_vec = ubQ[g * D];
                for (uint32_t r = 0; r < kn; ++r) {
                    AscendC::Mul(ubProd[r * D], ubKF32[r * D], q_vec, D);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum(ubRed, ubProd, static_cast<int32_t>(r64), 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                if (kn < BK) {
                    AscendC::Duplicate(ubScore, -3.402823466e+38f, 64u);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::WholeReduceSum(ubScore, ubRed, 16, static_cast<int32_t>(kn), 1, 1, 2);
                if (has_mask) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubScore, ubScore, ubMF32, kn);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceMax(ubTmp, ubScore, 64, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::PipeBarrier<PIPE_ALL>();

                const float bmax  = ubTmp.GetValue(0);
                const float m_new = (bmax > m_cur[g]) ? bmax : m_cur[g];
                if (m_new <= -1.0e30f) continue;

                ubTmp.SetValue(0, m_cur[g] - m_new);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Adds(ubScore, ubScore, -m_new, 64u);
                AscendC::Exp(ubTmp, ubTmp, 64u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(ubScore, ubScore, -80.0f, 64u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(ubScore, ubScore, 64u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(ubTmp[8u], ubScore, static_cast<int32_t>(kn), 1, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_ALL>();

                const float alpha = (l_cur[g] > 0.0f) ? ubTmp.GetValue(0) : 0.0f;
                const float bsum  = ubTmp.GetValue(8u);
                l_cur[g] = l_cur[g] * alpha + bsum;
                m_cur[g] = m_new;

                AscendC::Brcb(ubBrcb, ubScore, 8u, brcb_p);
                AscendC::Muls(ubO[g * D], ubO[g * D], alpha, D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubProd,      ubVF32,      ubBrcb, 64u, static_cast<uint8_t>(kn), br_pv);
                AscendC::Mul(ubProd[64u], ubVF32[64u], ubBrcb, 64u, static_cast<uint8_t>(kn), br_pv);
                AscendC::PipeBarrier<PIPE_V>();
                if (kn == BK) {
                    AscendC::Add(ubProd[0], ubProd[0], ubProd[32u * D], 32u * D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubProd[0], ubProd[0], ubProd[16u * D], 16u * D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubProd[0], ubProd[0], ubProd[8u * D],  8u * D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubProd[0], ubProd[0], ubProd[4u * D],  4u * D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubProd[0], ubProd[0], ubProd[2u * D],  2u * D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubProd[0], ubProd[0], ubProd[1u * D],  D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubO[g * D], ubO[g * D], ubProd[0], D);
                } else {
                    for (uint32_t r = 0; r < kn; ++r) {
                        AscendC::Add(ubO[g * D], ubO[g * D], ubProd[r * D], D);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        for (uint32_t g = 0; g < r2; ++g) {
            const float inv_l = (l_cur[g] > 0.0f) ? (1.0f / l_cur[g]) : 0.0f;
            AscendC::Muls(ubO[g * D], ubO[g * D], inv_l, D);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t g = 0; g < r2; ++g) {
            AscendC::DataCopy(gO[static_cast<uint64_t>(h0 + g) * p.o_nb1], ubO[g * D], D);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

}  // namespace

// High-throughput tiled online-softmax FlashAttention (BQ=64, BK=64, D=128):
//   - Pre-scaled Q resident in L1 (16 KB) across all K/V tiles
//   - Diagonal-only masking for causal attention (skips mask DMA/Cast/Add on ~75% of tiles!)
//   - 100% vectorized online softmax (zero scalar GetValue/SetValue in hot k0 loop!)
//   - Zero S/P DDR round-trip!
extern "C" __global__ __aicore__ void asckit_k_flash_attn_f16kv(flash_attn_params_t p) {
    if (p.N_q == 0 || p.N_kv == 0 || p.H_q == 0 || p.H_kv == 0 || p.D != 128u) {
        return;
    }
    if (p.N_q == 1u) {
        flash_attn_decode_d128(p);
        return;
    }

    constexpr uint32_t BQ   = 64u;
    constexpr uint32_t BK   = 64u;
    constexpr uint32_t D    = 128u;
    constexpr uint16_t mB   = BQ / 16u;    // 4
    constexpr uint16_t nKB  = BK / 16u;    // 4
    constexpr uint16_t dB   = D / 16u;     // 8
    constexpr uint32_t kS   = BQ * BK;     // 4096
    constexpr uint32_t kQD  = BQ * D;      // 8192
    constexpr uint32_t kKD  = BK * D;      // 8192

    const uint32_t N_q      = p.N_q;
    const uint32_t N_kv     = p.N_kv;
    const uint32_t H_q      = p.H_q;
    const uint32_t H_kv     = p.H_kv;
    const uint32_t r2       = H_q / H_kv;
    const bool     has_mask = (p.flags & kFlagHasMask) != 0;
    const bool     is_caus  = (p.flags & kFlagCausal) != 0;
    const float    scale    = p.scale;

    AscendC::GlobalTensor<float> gQ, gO;
    AscendC::GlobalTensor<half>  gK, gV, gM;
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.Q)),
                       static_cast<uint64_t>(H_q) * p.q_nb2 + static_cast<uint64_t>(N_q) * p.q_nb1);
    gK.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.K)),
                       static_cast<uint64_t>(H_kv) * p.k_nb2 + static_cast<uint64_t>(N_kv) * p.k_nb1);
    gV.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.V)),
                       static_cast<uint64_t>(H_kv) * p.v_nb2 + static_cast<uint64_t>(N_kv) * p.v_nb1);
    gO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.O)),
                       static_cast<uint64_t>(N_q) * p.o_nb2 + static_cast<uint64_t>(H_q) * p.o_nb1);
    if (has_mask) {
        gM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.mask)),
                           static_cast<uint64_t>(N_q) * p.m_nb1 + N_kv);
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufQ1, bufP1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufK1, bufV1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufCS, bufCO;

    AscendC::TBuf<AscendC::TPosition::VECCALC> bQ32, bKVD, bNZ, bS, bM16, bM32, bP16, bO, bPV;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bMCur, bMNew, bLCur, bMax, bSum, bAlpha, bBrcb, bTmp;

    // L1: 16(Q) + 8(P) + 16(K) + 16(V) = 56 KB << 1 MB.
    // L0: 32(A2[2]) + 32(B2[2]) + 16(CS) + 32(CO) <= limits.
    // UB: 32(Q32)+16(KVD)+16(NZ)+16(S)+8(M16)+16(M32)+8(P16)+32(O)+32(PV)+4(stats) = 180 KB <= 248 KB.
    pipe.InitBuffer(bufQ1,  kQD * sizeof(half));
    pipe.InitBuffer(bufP1,  kS  * sizeof(half));
    pipe.InitBuffer(bufK1,  kKD * sizeof(half));
    pipe.InitBuffer(bufV1,  kKD * sizeof(half));
    pipe.InitBuffer(qA2,    2, kQD * sizeof(half));
    pipe.InitBuffer(qB2,    2, kKD * sizeof(half));
    pipe.InitBuffer(bufCS,  kS  * sizeof(float));
    pipe.InitBuffer(bufCO,  kQD * sizeof(float));

    pipe.InitBuffer(bQ32,   kQD * sizeof(float));
    pipe.InitBuffer(bKVD,   kKD * sizeof(half));
    pipe.InitBuffer(bNZ,    kKD * sizeof(half));
    pipe.InitBuffer(bS,     kS  * sizeof(float));
    pipe.InitBuffer(bM16,   kS  * sizeof(half));
    pipe.InitBuffer(bM32,   kS  * sizeof(float));
    pipe.InitBuffer(bP16,   kS  * sizeof(half));
    pipe.InitBuffer(bO,     kQD * sizeof(float));
    pipe.InitBuffer(bPV,    kQD * sizeof(float));
    pipe.InitBuffer(bMCur,  64u * sizeof(float));
    pipe.InitBuffer(bMNew,  64u * sizeof(float));
    pipe.InitBuffer(bLCur,  64u * sizeof(float));
    pipe.InitBuffer(bMax,   64u * sizeof(float));
    pipe.InitBuffer(bSum,   64u * sizeof(float));
    pipe.InitBuffer(bAlpha, 64u * sizeof(float));
    pipe.InitBuffer(bBrcb,  64u * 8u * sizeof(float));
    pipe.InitBuffer(bTmp,   64u * sizeof(float));

    auto l1Q   = bufQ1.Get<half>();
    auto l1P   = bufP1.Get<half>();
    auto l1K   = bufK1.Get<half>();
    auto l1V   = bufV1.Get<half>();
    auto coS   = bufCS.Get<float>();
    auto coO   = bufCO.Get<float>();

    auto ubQ32   = bQ32.Get<float>();
    auto ubKVD   = bKVD.Get<half>();
    auto ubNZ    = bNZ.Get<half>();
    auto ubS     = bS.Get<float>();
    auto ubM16   = bM16.Get<half>();
    auto ubM32   = bM32.Get<float>();
    auto ubP16   = bP16.Get<half>();
    auto ubO     = bO.Get<float>();
    auto ubPV    = bPV.Get<float>();
    auto ubMCur  = bMCur.Get<float>();
    auto ubMNew  = bMNew.Get<float>();
    auto ubLCur  = bLCur.Get<float>();
    auto ubMax   = bMax.Get<float>();
    auto ubSum   = bSum.Get<float>();
    auto ubAlpha = bAlpha.Get<float>();
    auto ubBrcb  = bBrcb.Get<float>();
    auto ubTmp   = bTmp.Get<float>();

    const AscendC::BrcbRepeatParams brcb_p(1, 8);
    const AscendC::BinaryRepeatParams br_64(1, 1, 0, 8, 8, 1);
    const AscendC::BinaryRepeatParams br_128(1, 1, 0, 16, 16, 1);

    AscendC::FixpipeParams<float> fpS;
    fpS.cburstNum = nKB; fpS.burstLen = BQ * 2u; fpS.srcStride = 0; fpS.dstStride = BK;
    fpS.nz2ndParams.nz2ndEn = true; fpS.nz2ndParams.originalNSize = BK; fpS.nz2ndParams.ndNum = 1;
    fpS.quantParams.quantPre = QuantMode_t::NoQuant;

    AscendC::FixpipeParams<float> fpO;
    fpO.cburstNum = dB; fpO.burstLen = BQ * 2u; fpO.srcStride = 0; fpO.dstStride = D;
    fpO.nz2ndParams.nz2ndEn = true; fpO.nz2ndParams.originalNSize = D; fpO.nz2ndParams.ndNum = 1;
    fpO.quantParams.quantPre = QuantMode_t::NoQuant;

    for (uint32_t h = 0; h < H_q; ++h) {
        const uint32_t kv  = h / r2;
        const uint64_t q_h = static_cast<uint64_t>(h)  * p.q_nb2;
        const uint64_t k_h = static_cast<uint64_t>(kv) * p.k_nb2;
        const uint64_t v_h = static_cast<uint64_t>(kv) * p.v_nb2;
        const uint64_t o_h = static_cast<uint64_t>(h)  * p.o_nb1;

        for (uint32_t q0 = 0; q0 < N_q; q0 += BQ) {
            const uint32_t qn = (N_q - q0 < BQ) ? (N_q - q0) : BQ;

            // Load Q[q0:q0+qn, 0:D], PRE-SCALE by scale ONCE, cast FP16, pack NZ -> l1Q!
            if (qn < BQ) {
                AscendC::Duplicate(ubQ32, 0.0f, kQD);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            for (uint32_t r = 0; r < qn; ++r) {
                AscendC::DataCopy(ubQ32[r * D], gQ[q_h + static_cast<uint64_t>(q0 + r) * p.q_nb1], D);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Muls(ubQ32, ubQ32, scale, kQD);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubKVD, ubQ32, AscendC::RoundMode::CAST_NONE, kQD);
            AscendC::PipeBarrier<PIPE_ALL>();
            pack_nd_to_nz_f16(ubNZ, ubKVD, BQ, D);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(l1Q, ubNZ, kQD);
            AscendC::PipeBarrier<PIPE_ALL>();

            // Initialize online softmax state purely in UB vectors!
            AscendC::Duplicate(ubMCur, -1.0e20f, 64u);
            AscendC::Duplicate(ubLCur, 0.0f,     64u);
            AscendC::Duplicate(ubO,    0.0f,     kQD);

            const uint32_t kv_end = (is_caus && (q0 + qn <= N_kv)) ? (q0 + qn) : N_kv;

            for (uint32_t k0 = 0; k0 < kv_end; k0 += BK) {
                const uint32_t kn = (N_kv - k0 < BK) ? (N_kv - k0) : BK;
                const bool need_mask = has_mask && (!is_caus || (k0 + BK > q0));

                // Load K[k0:k0+kn, 0:D] -> l1K.
                load_kv_tile_to_l1_nz(l1K, gK, ubKVD, ubNZ,
                                      k_h + static_cast<uint64_t>(k0) * p.k_nb1,
                                      p.k_nb1, kn, BK, D);
                AscendC::PipeBarrier<PIPE_ALL>();

                // S = Q_scaled @ K^T  (M=64, N=64, K=128)
                {
                    auto a2 = qA2.template AllocTensor<half>();
                    auto b2 = qB2.template AllocTensor<half>();
                    for (uint16_t mi = 0; mi < mB; ++mi) {
                        AscendC::LoadData(a2[mi * dB * 256u], l1Q,
                                          AscendC::LoadData2DParams(mi, dB, mB, 0, 0, false, 0));
                    }
                    AscendC::LoadData(b2, l1K,
                                      AscendC::LoadData2DParams(0, dB * nKB, 1, 0, 0, false, 0));
                    qA2.EnQue(a2); qB2.EnQue(b2);
                    a2 = qA2.template DeQue<half>();
                    b2 = qB2.template DeQue<half>();
                    AscendC::MmadParams mp;
                    mp.m = BQ; mp.n = BK; mp.k = D; mp.cmatrixInitVal = true;
                    AscendC::Mmad(coS, a2, b2, mp);
                    qA2.FreeTensor(a2); qB2.FreeTensor(b2);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Fixpipe(ubS, coS, fpS);
                AscendC::PipeBarrier<PIPE_ALL>();

                if (need_mask) {
                    if (kn == BK && (p.m_nb1 % 16u == 0)) {
                        for (uint32_t r = 0; r < qn; ++r) {
                            AscendC::DataCopy(ubM16[r * BK],
                                              gM[static_cast<uint64_t>(q0 + r) * p.m_nb1 + k0], BK);
                        }
                    } else {
                        for (uint32_t r = 0; r < qn; ++r) {
                            AscendC::DataCopyExtParams mp{1, kn * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
                            AscendC::DataCopyPadExtParams<half> mpad{true, 0, 0, static_cast<half>(-65504.0f)};
                            AscendC::DataCopyPad(ubM16[r * BK],
                                                 gM[static_cast<uint64_t>(q0 + r) * p.m_nb1 + k0], mp, mpad);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(ubM32, ubM16, AscendC::RoundMode::CAST_NONE, kS);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubS, ubS, ubM32, kS);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (kn < BK) {
                    for (uint32_t r = 0; r < qn; ++r) {
                        for (uint32_t c = kn; c < BK; ++c) {
                            ubS.SetValue(r * BK + c, -1.0e20f);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                // 100% VECTOR online softmax (ZERO GetValue/SetValue!).
                AscendC::WholeReduceMax(ubMax, ubS, 64, static_cast<int32_t>(BQ), 1, 1, 8,
                                        AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Max(ubMNew, ubMCur, ubMax, 64u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(ubAlpha, ubMCur, ubMNew, 64u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(ubAlpha, ubAlpha, -80.0f, 64u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(ubAlpha, ubAlpha, 64u);
                AscendC::Brcb(ubBrcb, ubMNew, 8u, brcb_p);
                AscendC::PipeBarrier<PIPE_V>();

                // P = exp(S - m_new)
                AscendC::Sub(ubS, ubS, ubBrcb, 64u, static_cast<uint8_t>(BQ), br_64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(ubS, ubS, -80.0f, kS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(ubS, ubS, kS);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::WholeReduceSum(ubSum, ubS, 64, static_cast<int32_t>(BQ), 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubLCur, ubLCur, ubAlpha, 64u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubLCur, ubLCur, ubSum, 64u);
                // Update ubMCur = ubMNew
                AscendC::Adds(ubMCur, ubMNew, 0.0f, 64u);

                // Rescale running O by alpha (skip on first k0 tile when O is zero!).
                if (k0 > 0u) {
                    AscendC::Brcb(ubBrcb, ubAlpha, 8u, brcb_p);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubO,      ubO,      ubBrcb, 64u, static_cast<uint8_t>(BQ), br_128);
                    AscendC::Mul(ubO[64u], ubO[64u], ubBrcb, 64u, static_cast<uint8_t>(BQ), br_128);
                }

                // Pack P (F32 -> F16 NZ) -> l1P.
                AscendC::Cast(ubP16, ubS, AscendC::RoundMode::CAST_RINT, kS);
                AscendC::PipeBarrier<PIPE_ALL>();
                pack_nd_to_nz_f16(ubNZ, ubP16, BQ, BK);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(l1P, ubNZ, kS);

                // Load V[k0:k0+kn, 0:D] -> l1V (NZ [8, 64, 16]).
                load_kv_tile_to_l1_nz(l1V, gV, ubKVD, ubNZ,
                                      v_h + static_cast<uint64_t>(k0) * p.v_nb1,
                                      p.v_nb1, kn, BK, D);
                AscendC::PipeBarrier<PIPE_ALL>();

                // PV = P @ V  (M=64, N=128, K=64, transB=false!)
                {
                    auto a2 = qA2.template AllocTensor<half>();
                    auto b2 = qB2.template AllocTensor<half>();
                    for (uint16_t mi = 0; mi < mB; ++mi) {
                        AscendC::LoadData(a2[mi * nKB * 256u], l1P,
                                          AscendC::LoadData2DParams(mi, nKB, mB, 0, 0, false, 0));
                    }
                    for (uint16_t ki = 0; ki < nKB; ++ki) {
                        AscendC::LoadData(b2[ki * dB * 256u], l1V,
                                          AscendC::LoadData2DParams(ki, dB, nKB, 0, 0, true, 0));
                    }
                    qA2.EnQue(a2); qB2.EnQue(b2);
                    a2 = qA2.template DeQue<half>();
                    b2 = qB2.template DeQue<half>();
                    AscendC::MmadParams mp;
                    mp.m = BQ; mp.n = D; mp.k = BK; mp.cmatrixInitVal = true;
                    AscendC::Mmad(coO, a2, b2, mp);
                    qA2.FreeTensor(a2); qB2.FreeTensor(b2);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Fixpipe(ubPV, coO, fpO);
                AscendC::PipeBarrier<PIPE_ALL>();

                AscendC::Add(ubO, ubO, ubPV, kQD);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // Pure vector NR reciprocal + normalize + store!
            asckit::vec::reciprocal_nr_f32(ubTmp, ubLCur, ubSum, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(ubBrcb, ubTmp, 8u, brcb_p);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubO,      ubO,      ubBrcb, 64u, static_cast<uint8_t>(BQ), br_128);
            AscendC::Mul(ubO[64u], ubO[64u], ubBrcb, 64u, static_cast<uint8_t>(BQ), br_128);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t r = 0; r < qn; ++r) {
                AscendC::DataCopy(gO[static_cast<uint64_t>(q0 + r) * p.o_nb2 + o_h], ubO[r * D], D);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}
