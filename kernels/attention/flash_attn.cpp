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

// Pure PIPE_V ND [rows_pad, cols_pad] -> NZ [cols_pad/16, rows_pad, 16] packer for half.
// ZERO PIPE_ALL, ZERO UB->UB DataCopy stall!
__aicore__ inline void pack_nd_to_nz_vec_f16(
    const AscendC::LocalTensor<half>& ub_nz,
    const AscendC::LocalTensor<half>& ub_nd,
    uint32_t rows_pad, uint32_t cols_pad) {
    const uint32_t c_blocks = cols_pad / 16u;
    const AscendC::UnaryRepeatParams rp(1, 1, 1, static_cast<uint8_t>(c_blocks));
    for (uint32_t cb = 0; cb < c_blocks; ++cb) {
        AscendC::Adds(ub_nz[cb * rows_pad * 16u], ub_nd[cb * 16u],
                      static_cast<half>(0), 16u, static_cast<uint8_t>(rows_pad), rp);
    }
}

// Direct strided UB->L1 ND [rows, cols] -> NZ [cols/16, rows, 16] copy for half.
// Skips PIPE_V Adds(mask=16) packing completely (runs on MTE3)!
__aicore__ inline void copy_nd_ub_to_nz_l1_f16(
    const AscendC::LocalTensor<half>& l1_nz,
    const AscendC::LocalTensor<half>& ub_nd,
    uint32_t rows, uint32_t cols) {
    const uint32_t c_blocks = cols / 16u;
    const AscendC::DataCopyParams cp{static_cast<uint16_t>(rows), 1u, static_cast<uint16_t>(c_blocks - 1u), 0u};
    for (uint32_t cb = 0u; cb < c_blocks; ++cb) {
        AscendC::DataCopy(l1_nz[cb * rows * 16u], ub_nd[cb * 16u], cp);
    }
}

// Online softmax + optional O rescale + cast P->FP16 + direct MTE3 ND->NZ copy into l1P.
__aicore__ inline void fa_softmax_and_pack_p(
    const AscendC::LocalTensor<float>& ubS,
    const AscendC::LocalTensor<float>& ubM32,
    const AscendC::LocalTensor<float>& ubO,
    const AscendC::LocalTensor<float>& ubMC,
    const AscendC::LocalTensor<float>& ubLC,
    const AscendC::LocalTensor<float>& ubMNew,
    const AscendC::LocalTensor<float>& ubMax,
    const AscendC::LocalTensor<float>& ubSum,
    const AscendC::LocalTensor<float>& ubAlpha,
    const AscendC::LocalTensor<float>& ubBrcb,
    const AscendC::LocalTensor<half>&  ubP16,
    const AscendC::LocalTensor<half>&  l1P,
    const AscendC::BrcbRepeatParams&   brcb_p,
    const AscendC::BinaryRepeatParams& br_64,
    const AscendC::BinaryRepeatParams& br_128,
    uint32_t qn, uint32_t kn, uint32_t kt,
    bool need_mask,
    event_t s_ev, event_t p_ev) {
    constexpr uint32_t BQ = 64u;
    constexpr uint32_t BK = 64u;
    constexpr uint32_t kS = BQ * BK;

    if (need_mask) {
        AscendC::Add(ubS, ubS, ubM32, kS);
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (kn < BK) {
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0u; r < qn; ++r) {
            for (uint32_t c = kn; c < BK; ++c) {
                ubS.SetValue(r * BK + c, -1.0e20f);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::WholeReduceMax(ubMax, ubS, 64, static_cast<int32_t>(BQ), 1, 1, 8,
                            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(ubMNew, ubMC, ubMax, 64u);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(ubAlpha, ubMC, ubMNew, 64u);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(ubAlpha, ubAlpha, -80.0f, 64u);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(ubAlpha, ubAlpha, 64u);
    AscendC::Brcb(ubBrcb, ubMNew, 8u, brcb_p);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Sub(ubS, ubS, ubBrcb, 64u, static_cast<uint8_t>(BQ), br_64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(ubS, ubS, kS);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::WholeReduceSum(ubSum, ubS, 64, static_cast<int32_t>(BQ), 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(ubLC, ubLC, ubAlpha, 64u);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(ubLC, ubLC, ubSum, 64u);
    AscendC::Adds(ubMC, ubMNew, 0.0f, 64u);

    if (kt > 0u) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(ubBrcb, ubAlpha, 8u, brcb_p);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ubO,      ubO,      ubBrcb, 64u, static_cast<uint8_t>(BQ), br_128);
        AscendC::Mul(ubO[64u], ubO[64u], ubBrcb, 64u, static_cast<uint8_t>(BQ), br_128);
    }

    // Cast P->FP16 into ubP16 (wait until previous MTE3 copy from ubP16 has completed).
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::Cast(ubP16, ubS, AscendC::RoundMode::CAST_RINT, kS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(s_ev);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(p_ev);
    copy_nd_ub_to_nz_l1_f16(l1P, ubP16, BQ, BK);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(p_ev);
}

// Async MTE2 load for full tiles (Nd2NzParams GM->L1 directly); safe padded path for tail rows.
__aicore__ inline void load_kv_tile_async(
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
    pack_nd_to_nz_vec_f16(ub_nz, ub_nd, rows_pad, D);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(l1_dst, ub_nz, rows_pad * D);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void issue_kv_tile(
    const AscendC::LocalTensor<half>&  dk,
    const AscendC::LocalTensor<half>&  dv,
    const AscendC::GlobalTensor<half>& gK,
    const AscendC::GlobalTensor<half>& gV,
    uint32_t kv, uint32_t t, uint32_t max_active_kv,
    uint64_t k_nb1, uint64_t k_nb2,
    uint64_t v_nb1, uint64_t v_nb2,
    bool kv_contig) {
    constexpr uint32_t D  = 128u;
    constexpr uint32_t BK = 64u;
    const uint32_t k0     = t * BK;
    const uint32_t kn     = (max_active_kv - k0 < BK) ? (max_active_kv - k0) : BK;
    const uint64_t k_base = static_cast<uint64_t>(kv) * k_nb2;
    const uint64_t v_base = static_cast<uint64_t>(kv) * v_nb2;
    if (kv_contig) {
        AscendC::DataCopy(dk, gK[k_base + static_cast<uint64_t>(k0) * D], asckit::hw::align_up_u32(kn * D, 16u));
        AscendC::DataCopy(dv, gV[v_base + static_cast<uint64_t>(k0) * D], asckit::hw::align_up_u32(kn * D, 16u));
    } else {
        for (uint32_t r = 0; r < kn; ++r) {
            AscendC::DataCopy(dk[r * D], gK[k_base + static_cast<uint64_t>(k0 + r) * k_nb1], D);
            AscendC::DataCopy(dv[r * D], gV[v_base + static_cast<uint64_t>(k0 + r) * v_nb1], D);
        }
    }
}

// Fast decode path (N_q == 1, D == 128):
//   - Scans mask ONCE into UB (zero redundant 9x rescan of future padded KV slots!)
//   - Double-buffered K/V GM->UB DMA overlapped with Vector compute (NO_AUTO_SYNC)
//   - Reuses K/V across all r2 Q heads with zero S/P DDR traffic
//   - Fast single-tile path when max_active_kv <= 64 (covers tg1..tg64 with zero online rescale!)
__aicore__ inline void flash_attn_decode_d128(const flash_attn_params_t& p) {
    constexpr uint32_t D      = 128u;
    constexpr uint32_t BK     = 64u;
    constexpr uint32_t kMaxR2 = 8u;
    constexpr uint32_t kKVEl  = BK * D;      // 8192 halfs = 16 KB
    constexpr uint32_t kMaxM  = 4096u;       // cache up to 4096 mask halfs (8 KB) ONCE!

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
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQ, bO, bK16, bV16, bKF32, bVF32, bProd, bRed;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bMaskAll, bMF32, bScore, bTmp, bBrcb;
    // UB: 4(Q) + 4(O) + 32(K16[2]) + 32(V16[2]) + 32(KF32) + 32(VF32) + 32(Prod) + 4(Red) + 8(MaskAll) + 4(stats) = 184 KB <= 248 KB.
    pipe.InitBuffer(bQ,       kMaxR2 * D * sizeof(float));
    pipe.InitBuffer(bO,       kMaxR2 * D * sizeof(float));
    pipe.InitBuffer(bK16,     2 * kKVEl * sizeof(half));
    pipe.InitBuffer(bV16,     2 * kKVEl * sizeof(half));
    pipe.InitBuffer(bKF32,    kKVEl * sizeof(float));
    pipe.InitBuffer(bVF32,    kKVEl * sizeof(float));
    pipe.InitBuffer(bProd,    kKVEl * sizeof(float));
    pipe.InitBuffer(bRed,     (kKVEl / 8u) * sizeof(float));
    pipe.InitBuffer(bMaskAll, kMaxM * sizeof(half));
    pipe.InitBuffer(bMF32,    64u * sizeof(float));
    pipe.InitBuffer(bScore,   64u * sizeof(float));
    pipe.InitBuffer(bTmp,     64u * sizeof(float));
    pipe.InitBuffer(bBrcb,    64u * 8u * sizeof(float));

    auto ubQ     = bQ.Get<float>();
    auto ubO     = bO.Get<float>();
    auto ubK16_0 = bK16.Get<half>()[0];
    auto ubK16_1 = bK16.Get<half>()[kKVEl];
    auto ubV16_0 = bV16.Get<half>()[0];
    auto ubV16_1 = bV16.Get<half>()[kKVEl];
    auto ubKF32  = bKF32.Get<float>();
    auto ubVF32  = bVF32.Get<float>();
    auto ubProd  = bProd.Get<float>();
    auto ubRed   = bRed.Get<float>();
    auto ubMAll  = bMaskAll.Get<half>();
    auto ubMF32  = bMF32.Get<float>();
    auto ubScore = bScore.Get<float>();
    auto ubTmp   = bTmp.Get<float>();
    auto ubBrcb  = bBrcb.Get<float>();

    const bool kv_contig  = (p.k_nb1 == D) && (p.v_nb1 == D);
    const bool mask_cache = has_mask && (N_kv <= kMaxM);
    const AscendC::BrcbRepeatParams brcb_p(1, 8);
    const AscendC::BinaryRepeatParams br_pv(1, 1, 0, 16, 16, 1);

    // Load mask ONCE and find max_active_kv on scalar in < 0.5 us (no 9x rescan!).
    uint32_t max_active_kv = N_kv;
    if (mask_cache) {
        const uint32_t n_pad = asckit::hw::align_up_u32(N_kv, 16u);
        if (N_kv == n_pad) {
            AscendC::DataCopy(ubMAll, gM[0], N_kv);
        } else {
            AscendC::DataCopyExtParams mp{1, N_kv * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<half> mpad{true, 0, 0, static_cast<half>(-65504.0f)};
            AscendC::DataCopyPad(ubMAll, gM[0], mp, mpad);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        max_active_kv = 0;
        for (uint32_t i = N_kv; i > 0; --i) {
            if (static_cast<float>(ubMAll.GetValue(i - 1u)) > -60000.0f) {
                max_active_kv = i;
                break;
            }
        }
        if (max_active_kv == 0) {
            AscendC::Duplicate(ubO, 0.0f, D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t h = 0; h < H_q; ++h) {
                AscendC::DataCopy(gO[static_cast<uint64_t>(h) * p.o_nb1], ubO[0], D);
            }
            AscendC::PipeBarrier<PIPE_MTE3>();
            return;
        }
    }

    const uint32_t n_tiles = (max_active_kv + BK - 1u) / BK;

    // Total (kv, t) work items across all KV heads -> uninterrupted double-buffered MTE2 stream!
    const uint32_t total_steps = H_kv * n_tiles;

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

    // Prefetch step 0.
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    issue_kv_tile(ubK16_0, ubV16_0, gK, gV, 0u, 0u, max_active_kv,
                  p.k_nb1, p.k_nb2, p.v_nb1, p.v_nb2, kv_contig);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    float m_cur[kMaxR2];
    float l_cur[kMaxR2];

    for (uint32_t step = 0; step < total_steps; ++step) {
        const uint32_t kv  = step / n_tiles;
        const uint32_t t   = step % n_tiles;
        const uint32_t cur = step & 1u;
        const event_t  cev = cur ? EVENT_ID1 : EVENT_ID0;

        if (step + 1u < total_steps) {
            const uint32_t nstep = step + 1u;
            const uint32_t nsl   = nstep & 1u;
            const event_t  nev   = nsl ? EVENT_ID1 : EVENT_ID0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
            issue_kv_tile(nsl ? ubK16_1 : ubK16_0, nsl ? ubV16_1 : ubV16_0, gK, gV,
                          nstep / n_tiles, nstep % n_tiles, max_active_kv,
                          p.k_nb1, p.k_nb2, p.v_nb1, p.v_nb2, kv_contig);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
        }

        const uint32_t k0 = t * BK;
        const uint32_t kn = (max_active_kv - k0 < BK) ? (max_active_kv - k0) : BK;
        const uint32_t el = kn * D;

        // At start of each KV head, load all r2 Q heads and reset running O.
        if (t == 0u) {
            const uint32_t h0 = kv * r2;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            for (uint32_t g = 0; g < r2; ++g) {
                m_cur[g] = -3.402823466e+38f;
                l_cur[g] = 0.0f;
                AscendC::DataCopy(ubQ[g * D], gQ[static_cast<uint64_t>(h0 + g) * p.q_nb2], D);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::Muls(ubQ, ubQ, scale, r2 * D);
            AscendC::Duplicate(ubO, 0.0f, r2 * D);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Convert cached mask slice for this tile (if any) without hitting GM.
        if (mask_cache) {
            AscendC::Cast(ubMF32, ubMAll[k0], AscendC::RoundMode::CAST_NONE, 64u);
        } else if (has_mask) {
            AscendC::DataCopyExtParams mp{1, kn * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<half> mpad{true, 0, 0, static_cast<half>(-65504.0f)};
            AscendC::DataCopyPad(ubMAll, gM[k0], mp, mpad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::Cast(ubMF32, ubMAll, AscendC::RoundMode::CAST_NONE, 64u);
        }

        // Cast K and V from double-buffer slot into FP32, then immediately free DMA slot!
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cev);
        AscendC::Cast(ubKF32, cur ? ubK16_1 : ubK16_0, AscendC::RoundMode::CAST_NONE, el);
        AscendC::Cast(ubVF32, cur ? ubV16_1 : ubV16_0, AscendC::RoundMode::CAST_NONE, el);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cev);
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
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            const float bmax  = ubTmp.GetValue(0);
            const float m_new = (bmax > m_cur[g]) ? bmax : m_cur[g];
            if (m_new <= -1.0e30f) continue;

            const bool first_valid = (l_cur[g] == 0.0f);
            ubTmp.SetValue(0, first_valid ? -100.0f : (m_cur[g] - m_new));
            AscendC::Adds(ubScore, ubScore, -m_new, 64u);
            if (!first_valid) {
                AscendC::Exp(ubTmp, ubTmp, 64u);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(ubScore, ubScore, -80.0f, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(ubScore, ubScore, 64u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(ubTmp[8u], ubScore, static_cast<int32_t>(kn), 1, 1, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            const float alpha = first_valid ? 0.0f : ubTmp.GetValue(0);
            const float bsum  = ubTmp.GetValue(8u);
            l_cur[g] = l_cur[g] * alpha + bsum;
            m_cur[g] = m_new;

            AscendC::Brcb(ubBrcb, ubScore, 8u, brcb_p);
            if (!first_valid) {
                AscendC::Muls(ubO[g * D], ubO[g * D], alpha, D);
            }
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
                    if (r + 1u < kn) AscendC::PipeBarrier<PIPE_V>();
                }
            }
            if (g + 1u < r2) AscendC::PipeBarrier<PIPE_V>();
        }

        if (t + 1u == n_tiles) {
            const uint32_t h0 = kv * r2;
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t g = 0; g < r2; ++g) {
                const float inv_l = (l_cur[g] > 0.0f) ? (1.0f / l_cur[g]) : 0.0f;
                AscendC::Muls(ubO[g * D], ubO[g * D], inv_l, D);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t g = 0; g < r2; ++g) {
                AscendC::DataCopy(gO[static_cast<uint64_t>(h0 + g) * p.o_nb1], ubO[g * D], D);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
}

}  // namespace

// High-throughput NO_AUTO_SYNC tiled FlashAttention (BQ=64, BK=64, D=128):
//   - GQA K/V reuse across pairs of Q heads (r2_grp = 2 -> cuts K/V DMA 2x on Qwen3!)
//   - Double-buffered l1K[2] & l1V[2] (async MTE2 prefetches next K/V behind Cube & Vector!)
//   - TQue<A2,2>/B2,2 (zero manual MTE1_M/M_MTE1 conflict!)
//   - Pure PIPE_V Adds ND->NZ packing (zero UB->UB DataCopy / PIPE_ALL!)
//   - Explicit M_FIX / FIX_M / FIX_S / V_S / V_MTE3 / MTE3_MTE1 (ZERO PIPE_ALL in hot k0 loop!)
//   - Diagonal-only causal masking + pre-scaled Q resident in L1!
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
    const uint32_t r2_grp   = ((r2 & 1u) == 0u) ? 2u : 1u;  // share K/V across 2 Q heads!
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

    AscendC::TBuf<AscendC::TPosition::VECCALC> bO, bPV, bKVD, bNZ, bS, bM16, bM32, bP16;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bMCur, bMNew, bLCur, bMax, bSum, bAlpha, bBrcb, bTmp;

    // L1: 32(Q[2]) + 16(P[2]) + 32(K[2]) + 32(V[2]) = 112 KB << 1 MB.
    // L0: 32(A2[2]) + 32(B2[2]) + 32(CS[2]) + 64(CO[2]) = 96 KB L0C <= 128 KB.
    // UB: 64(O[2]) + 32(PV/Q32) + 16(KVD) + 16(NZ) + 32(S[2]) + 8(M16) + 16(M32) + 8(P16) + 4(stats) = 196 KB <= 248 KB.
    pipe.InitBuffer(bufQ1,  2 * kQD * sizeof(half));
    pipe.InitBuffer(bufP1,  2 * kS  * sizeof(half));
    pipe.InitBuffer(bufK1,  2 * kKD * sizeof(half));
    pipe.InitBuffer(bufV1,  2 * kKD * sizeof(half));
    pipe.InitBuffer(qA2,    2, kQD * sizeof(half));
    pipe.InitBuffer(qB2,    2, kKD * sizeof(half));
    pipe.InitBuffer(bufCS,  2 * kS  * sizeof(float));
    pipe.InitBuffer(bufCO,  2 * kQD * sizeof(float));

    pipe.InitBuffer(bO,     2 * kQD * sizeof(float));
    pipe.InitBuffer(bPV,    kQD * sizeof(float));
    pipe.InitBuffer(bKVD,   kKD * sizeof(half));
    pipe.InitBuffer(bNZ,    kKD * sizeof(half));
    pipe.InitBuffer(bS,     2 * kS  * sizeof(float));
    pipe.InitBuffer(bM16,   kS  * sizeof(half));
    pipe.InitBuffer(bM32,   kS  * sizeof(float));
    pipe.InitBuffer(bP16,   kS  * sizeof(half));
    pipe.InitBuffer(bMCur,  2 * 64u * sizeof(float));
    pipe.InitBuffer(bMNew,  64u * sizeof(float));
    pipe.InitBuffer(bLCur,  2 * 64u * sizeof(float));
    pipe.InitBuffer(bMax,   64u * sizeof(float));
    pipe.InitBuffer(bSum,   64u * sizeof(float));
    pipe.InitBuffer(bAlpha, 64u * sizeof(float));
    pipe.InitBuffer(bBrcb,  64u * 8u * sizeof(float));
    pipe.InitBuffer(bTmp,   64u * sizeof(float));

    auto l1Q_0 = bufQ1.Get<half>()[0];
    auto l1Q_1 = bufQ1.Get<half>()[kQD];
    auto l1P_0 = bufP1.Get<half>()[0];
    auto l1P_1 = bufP1.Get<half>()[kS];
    auto l1K_0 = bufK1.Get<half>()[0];
    auto l1K_1 = bufK1.Get<half>()[kKD];
    auto l1V_0 = bufV1.Get<half>()[0];
    auto l1V_1 = bufV1.Get<half>()[kKD];
    auto coS_0 = bufCS.Get<float>()[0];
    auto coS_1 = bufCS.Get<float>()[kS];
    auto coO_0 = bufCO.Get<float>()[0];
    auto coO_1 = bufCO.Get<float>()[kQD];

    auto ubO_0   = bO.Get<float>()[0];
    auto ubO_1   = bO.Get<float>()[kQD];
    auto ubPV    = bPV.Get<float>();
    auto ubQ32   = bPV.Get<float>();  // aliased during prologue (zero overlap!)
    auto ubKVD   = bKVD.Get<half>();
    auto ubNZ    = bNZ.Get<half>();
    auto ubS_0   = bS.Get<float>()[0];
    auto ubS_1   = bS.Get<float>()[kS];
    auto ubM16   = bM16.Get<half>();
    auto ubM32   = bM32.Get<float>();
    auto ubP16   = bP16.Get<half>();
    auto ubMC_0  = bMCur.Get<float>()[0];
    auto ubMC_1  = bMCur.Get<float>()[64u];
    auto ubMNew  = bMNew.Get<float>();
    auto ubLC_0  = bLCur.Get<float>()[0];
    auto ubLC_1  = bLCur.Get<float>()[64u];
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

    const bool full_mask_fast = (p.m_nb1 % 16u == 0);

    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

    for (uint32_t kv = 0; kv < H_kv; ++kv) {
        const uint64_t k_h = static_cast<uint64_t>(kv) * p.k_nb2;
        const uint64_t v_h = static_cast<uint64_t>(kv) * p.v_nb2;

        for (uint32_t q0 = 0; q0 < N_q; q0 += BQ) {
            const uint32_t qn = (N_q - q0 < BQ) ? (N_q - q0) : BQ;
            const uint32_t kv_end = (is_caus && (q0 + qn <= N_kv)) ? (q0 + qn) : N_kv;
            const uint32_t n_kt   = (kv_end + BK - 1u) / BK;

            for (uint32_t hb = 0; hb < r2; hb += r2_grp) {
                const uint32_t h_base = kv * r2 + hb;

                // Load r2_grp Q tiles (pre-scaled by scale) into l1Q_0 / l1Q_1 once!
                for (uint32_t g = 0; g < r2_grp; ++g) {
                    const uint64_t q_h = static_cast<uint64_t>(h_base + g) * p.q_nb2;
                    if (qn < BQ) {
                        AscendC::Duplicate(ubQ32, 0.0f, kQD);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t r = 0; r < qn; ++r) {
                        AscendC::DataCopy(ubQ32[r * D], gQ[q_h + static_cast<uint64_t>(q0 + r) * p.q_nb1], D);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::Muls(ubQ32, ubQ32, scale, kQD);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubKVD, ubQ32, AscendC::RoundMode::CAST_NONE, kQD);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    pack_nd_to_nz_vec_f16(ubNZ, ubKVD, BQ, D);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(g ? l1Q_1 : l1Q_0, ubNZ, kQD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

                    AscendC::Duplicate(g ? ubMC_1 : ubMC_0, -1.0e20f, 64u);
                    AscendC::Duplicate(g ? ubLC_1 : ubLC_0, 0.0f,     64u);
                    AscendC::Duplicate(g ? ubO_1  : ubO_0,  0.0f,     kQD);
                }
                AscendC::PipeBarrier<PIPE_V>();

                // Prefetch K[0] and V[0] into slot 0!
                if (n_kt > 0u) {
                    const uint32_t kn0 = (N_kv < BK) ? N_kv : BK;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                    load_kv_tile_async(l1K_0, gK, ubKVD, ubNZ, k_h, p.k_nb1, kn0, BK, D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
                    load_kv_tile_async(l1V_0, gV, ubKVD, ubNZ, v_h, p.v_nb1, kn0, BK, D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
                }

                for (uint32_t kt = 0; kt < n_kt; ++kt) {
                    const uint32_t k0  = kt * BK;
                    const uint32_t kn  = (N_kv - k0 < BK) ? (N_kv - k0) : BK;
                    const uint32_t cur = kt & 1u;
                    const event_t  kev = cur ? EVENT_ID1 : EVENT_ID0;
                    const event_t  vev = cur ? EVENT_ID3 : EVENT_ID2;
                    auto l1K = cur ? l1K_1 : l1K_0;
                    auto l1V = cur ? l1V_1 : l1V_0;

                    // Prefetch next K[kt+1] and V[kt+1] while computing kt!
                    if (kt + 1u < n_kt) {
                        const uint32_t nk0 = (kt + 1u) * BK;
                        const uint32_t nkn = (N_kv - nk0 < BK) ? (N_kv - nk0) : BK;
                        const uint32_t nxt = (kt + 1u) & 1u;
                        const event_t  nkev = nxt ? EVENT_ID1 : EVENT_ID0;
                        const event_t  nvev = nxt ? EVENT_ID3 : EVENT_ID2;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nkev);
                        load_kv_tile_async(nxt ? l1K_1 : l1K_0, gK, ubKVD, ubNZ,
                                           k_h + static_cast<uint64_t>(nk0) * p.k_nb1, p.k_nb1, nkn, BK, D);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nkev);

                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nvev);
                        load_kv_tile_async(nxt ? l1V_1 : l1V_0, gV, ubKVD, ubNZ,
                                           v_h + static_cast<uint64_t>(nk0) * p.v_nb1, p.v_nb1, nkn, BK, D);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nvev);
                    }

                    // Diagonal-only mask prefetch (shared across ALL r2_grp Q heads!).
                    const bool need_mask = has_mask && (!is_caus || (k0 + BK > q0));
                    if (need_mask) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        if (kn == BK && full_mask_fast) {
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
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                        AscendC::Cast(ubM32, ubM16, AscendC::RoundMode::CAST_NONE, kS);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(kev);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(vev);

                    // Split-phase overlapped GQA pair: overlaps S_1 Cube w/ S_0 Fixpipe,
                    // softmax(S_1) Vector w/ PV_0 Cube+Fixpipe, and Add(O_0) w/ PV_1 Cube+Fixpipe!
                    if (r2_grp == 2u) {
                        // Phase 1: Issue S_0 = Q_0 @ K^T -> coS_0
                        {
                            auto a2 = qA2.template AllocTensor<half>();
                            auto b2 = qB2.template AllocTensor<half>();
                            for (uint16_t mi = 0; mi < mB; ++mi) {
                                AscendC::LoadData(a2[mi * dB * 256u], l1Q_0,
                                                  AscendC::LoadData2DParams(mi, dB, mB, 0, 0, false, 0));
                            }
                            AscendC::LoadData(b2, l1K,
                                              AscendC::LoadData2DParams(0, dB * nKB, 1, 0, 0, false, 0));
                            qA2.EnQue(a2); qB2.EnQue(b2);
                            a2 = qA2.template DeQue<half>();
                            b2 = qB2.template DeQue<half>();
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                            AscendC::MmadParams mp;
                            mp.m = BQ; mp.n = BK; mp.k = D; mp.cmatrixInitVal = true;
                            AscendC::Mmad(coS_0, a2, b2, mp);
                            qA2.FreeTensor(a2); qB2.FreeTensor(b2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

                        // Phase 2: Issue S_1 = Q_1 @ K^T -> coS_1 (overlaps with coS_0 drain!)
                        {
                            auto a2 = qA2.template AllocTensor<half>();
                            auto b2 = qB2.template AllocTensor<half>();
                            for (uint16_t mi = 0; mi < mB; ++mi) {
                                AscendC::LoadData(a2[mi * dB * 256u], l1Q_1,
                                                  AscendC::LoadData2DParams(mi, dB, mB, 0, 0, false, 0));
                            }
                            AscendC::LoadData(b2, l1K,
                                              AscendC::LoadData2DParams(0, dB * nKB, 1, 0, 0, false, 0));
                            qA2.EnQue(a2); qB2.EnQue(b2);
                            a2 = qA2.template DeQue<half>();
                            b2 = qB2.template DeQue<half>();
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                            AscendC::MmadParams mp;
                            mp.m = BQ; mp.n = BK; mp.k = D; mp.cmatrixInitVal = true;
                            AscendC::Mmad(coS_1, a2, b2, mp);
                            qA2.FreeTensor(a2); qB2.FreeTensor(b2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kev);

                        // Drain S_0 -> ubS_0 and S_1 -> ubS_1
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        AscendC::Fixpipe(ubS_0, coS_0, fpS);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);

                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        AscendC::Fixpipe(ubS_1, coS_1, fpS);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID1);

                        // Phase 3: Softmax(S_0) -> l1P_0 (direct MTE3 ND->NZ!)
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                        fa_softmax_and_pack_p(
                            ubS_0, ubM32, ubO_0, ubMC_0, ubLC_0,
                            ubMNew, ubMax, ubSum, ubAlpha, ubBrcb,
                            ubP16, l1P_0, brcb_p, br_64, br_128,
                            qn, kn, kt, need_mask, EVENT_ID0, EVENT_ID0);

                        // Phase 4: Issue PV_0 = P_0 @ V -> coO_0 & queue Fixpipe to ubPV
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
                        {
                            auto a2 = qA2.template AllocTensor<half>();
                            auto b2 = qB2.template AllocTensor<half>();
                            for (uint16_t mi = 0; mi < mB; ++mi) {
                                AscendC::LoadData(a2[mi * nKB * 256u], l1P_0,
                                                  AscendC::LoadData2DParams(mi, nKB, mB, 0, 0, false, 0));
                            }
                            for (uint16_t ki = 0; ki < nKB; ++ki) {
                                AscendC::LoadData(b2[ki * dB * 256u], l1V,
                                                  AscendC::LoadData2DParams(ki, dB, nKB, 0, 0, true, 0));
                            }
                            qA2.EnQue(a2); qB2.EnQue(b2);
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
                            a2 = qA2.template DeQue<half>();
                            b2 = qB2.template DeQue<half>();
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                            AscendC::MmadParams mp;
                            mp.m = BQ; mp.n = D; mp.k = BK; mp.cmatrixInitVal = true;
                            AscendC::Mmad(coO_0, a2, b2, mp);
                            qA2.FreeTensor(a2); qB2.FreeTensor(b2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID2);

                        // Phase 5: Softmax(S_1) -> l1P_1 (overlaps with PV_0 Cube!)
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID1);
                        fa_softmax_and_pack_p(
                            ubS_1, ubM32, ubO_1, ubMC_1, ubLC_1,
                            ubMNew, ubMax, ubSum, ubAlpha, ubBrcb,
                            ubP16, l1P_1, brcb_p, br_64, br_128,
                            qn, kn, kt, need_mask, EVENT_ID1, EVENT_ID1);

                        // Drain PV_0 -> ubPV while l1P_1 transfers via MTE3!
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::Fixpipe(ubPV, coO_0, fpO);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID2);

                        // Phase 6: Issue PV_1 = P_1 @ V -> coO_1 (overlaps with Add(O_0, PV_0)!)
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID1);
                        {
                            auto a2 = qA2.template AllocTensor<half>();
                            auto b2 = qB2.template AllocTensor<half>();
                            for (uint16_t mi = 0; mi < mB; ++mi) {
                                AscendC::LoadData(a2[mi * nKB * 256u], l1P_1,
                                                  AscendC::LoadData2DParams(mi, nKB, mB, 0, 0, false, 0));
                            }
                            for (uint16_t ki = 0; ki < nKB; ++ki) {
                                AscendC::LoadData(b2[ki * dB * 256u], l1V,
                                                  AscendC::LoadData2DParams(ki, dB, nKB, 0, 0, true, 0));
                            }
                            qA2.EnQue(a2); qB2.EnQue(b2);
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
                            a2 = qA2.template DeQue<half>();
                            b2 = qB2.template DeQue<half>();
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
                            AscendC::MmadParams mp;
                            mp.m = BQ; mp.n = D; mp.k = BK; mp.cmatrixInitVal = true;
                            AscendC::Mmad(coO_1, a2, b2, mp);
                            qA2.FreeTensor(a2); qB2.FreeTensor(b2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID3);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(vev);

                        // Accumulate O_0 += PV_0 while PV_1 runs in Cube!
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID2);
                        AscendC::Add(ubO_0, ubO_0, ubPV, kQD);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

                        // Drain PV_1 -> ubPV and accumulate O_1 += PV_1
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::Fixpipe(ubPV, coO_1, fpO);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID2);
                        AscendC::Add(ubO_1, ubO_1, ubPV, kQD);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    } else {
                        // Single-head fallback (odd r2)
                        {
                            auto a2 = qA2.template AllocTensor<half>();
                            auto b2 = qB2.template AllocTensor<half>();
                            for (uint16_t mi = 0; mi < mB; ++mi) {
                                AscendC::LoadData(a2[mi * dB * 256u], l1Q_0,
                                                  AscendC::LoadData2DParams(mi, dB, mB, 0, 0, false, 0));
                            }
                            AscendC::LoadData(b2, l1K,
                                              AscendC::LoadData2DParams(0, dB * nKB, 1, 0, 0, false, 0));
                            qA2.EnQue(a2); qB2.EnQue(b2);
                            a2 = qA2.template DeQue<half>();
                            b2 = qB2.template DeQue<half>();
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                            AscendC::MmadParams mp;
                            mp.m = BQ; mp.n = BK; mp.k = D; mp.cmatrixInitVal = true;
                            AscendC::Mmad(coS_0, a2, b2, mp);
                            qA2.FreeTensor(a2); qB2.FreeTensor(b2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        AscendC::Fixpipe(ubS_0, coS_0, fpS);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);

                        fa_softmax_and_pack_p(
                            ubS_0, ubM32, ubO_0, ubMC_0, ubLC_0,
                            ubMNew, ubMax, ubSum, ubAlpha, ubBrcb,
                            ubP16, l1P_0, brcb_p, br_64, br_128,
                            qn, kn, kt, need_mask, EVENT_ID0, EVENT_ID0);

                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
                        {
                            auto a2 = qA2.template AllocTensor<half>();
                            auto b2 = qB2.template AllocTensor<half>();
                            for (uint16_t mi = 0; mi < mB; ++mi) {
                                AscendC::LoadData(a2[mi * nKB * 256u], l1P_0,
                                                  AscendC::LoadData2DParams(mi, nKB, mB, 0, 0, false, 0));
                            }
                            for (uint16_t ki = 0; ki < nKB; ++ki) {
                                AscendC::LoadData(b2[ki * dB * 256u], l1V,
                                                  AscendC::LoadData2DParams(ki, dB, nKB, 0, 0, true, 0));
                            }
                            qA2.EnQue(a2); qB2.EnQue(b2);
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
                            a2 = qA2.template DeQue<half>();
                            b2 = qB2.template DeQue<half>();
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                            AscendC::MmadParams mp;
                            mp.m = BQ; mp.n = D; mp.k = BK; mp.cmatrixInitVal = true;
                            AscendC::Mmad(coO_0, a2, b2, mp);
                            qA2.FreeTensor(a2); qB2.FreeTensor(b2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::Fixpipe(ubPV, coO_0, fpO);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID2);
                        AscendC::Add(ubO_0, ubO_0, ubPV, kQD);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kev);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(vev);
                    }
                }

                // Normalize & store all r2_grp heads!
                for (uint32_t g = 0; g < r2_grp; ++g) {
                    auto ubO  = g ? ubO_1  : ubO_0;
                    auto ubLC = g ? ubLC_1 : ubLC_0;
                    const uint64_t o_h = static_cast<uint64_t>(h_base + g) * p.o_nb1;
                    AscendC::PipeBarrier<PIPE_V>();
                    asckit::vec::reciprocal_nr_f32(ubTmp, ubLC, ubSum, 64u);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(ubBrcb, ubTmp, 8u, brcb_p);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubO,      ubO,      ubBrcb, 64u, static_cast<uint8_t>(BQ), br_128);
                    AscendC::Mul(ubO[64u], ubO[64u], ubBrcb, 64u, static_cast<uint8_t>(BQ), br_128);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    for (uint32_t r = 0; r < qn; ++r) {
                        AscendC::DataCopy(gO[static_cast<uint64_t>(q0 + r) * p.o_nb2 + o_h], ubO[r * D], D);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                }
            }
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
}
