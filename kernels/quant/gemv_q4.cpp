#include "kernel_operator.h"
#include "abi_params.h"
#include "quant_vec.h"

namespace {

// Quantize one FP32 activation row A[0..K-1] into L1 in exact (kh, [even8, odd8]) order.
template <bool kOdd = false>
__aicore__ inline void quantize_a_q4_to_l1(
    const AscendC::GlobalTensor<float>& gA_row,
    const AscendC::LocalTensor<int8_t>& a1,
    const AscendC::LocalTensor<float>&  ubScF_0,
    const AscendC::LocalTensor<int8_t>& ubUnp_i8,
    const AscendC::LocalTensor<float>&  ubASc,
    uint32_t nHalves,
    float* a_sc_eo,
    float* a_zp_eo) {
    constexpr uint32_t BM        = 16u;
    constexpr uint32_t kHalfK    = 512u;
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kHalfBlks = 16u;

    auto ubAF32 = ubScF_0[0];
    auto ubAbs  = ubScF_0[512u];
    auto ubAQ32 = ubScF_0[1024u];
    auto ubAF16 = ubUnp_i8.template ReinterpretCast<half>();
    auto ubAI8  = ubUnp_i8[kHalfK * sizeof(half)];
    auto ubANz  = ubUnp_i8[4096u];
    auto ubAmax = ubASc;
    auto ubASum = ubASc[64u];

    for (uint32_t kh = 0u; kh < nHalves; ++kh) {
        AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                           (kHalfBlks * BM * 32u) / 2u);
        AscendC::DataCopy(ubAF32, gA_row[kh * kHalfK], kHalfK);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Abs(ubAbs, ubAF32, kHalfK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kHalfBlks), 1, 1, 4,
                                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t b = 0u; b < kHalfBlks; ++b) {
            const float amax = ubAmax.GetValue(b);
            const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const uint32_t eo  = b & 1u;
            const uint32_t idx = b >> 1u;
            a_sc_eo[kh * kHalfBlks + eo * kBG + idx] = sc;
            AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kHalfK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kHalfK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubAF16, ubAI8, AscendC::RoundMode::CAST_NONE, kHalfK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubAQ32, ubAF16, AscendC::RoundMode::CAST_NONE, kHalfK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(ubASum, ubAQ32, 32, static_cast<int32_t>(kHalfBlks), 1, 1, 4);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t b = 0u; b < kHalfBlks; ++b) {
            const uint32_t eo  = b & 1u;
            const uint32_t idx = b >> 1u;
            a_zp_eo[kh * kHalfBlks + eo * kBG + idx] = (kOdd ? 7.5f : 8.0f) * ubASum.GetValue(b);
            AscendC::DataCopy(ubANz[(eo * kBG + idx) * BM * 32u], ubAI8[b * 32u], 32u);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(a1[kh * kHalfBlks * BM * 32u], ubANz, kHalfBlks * BM * 32u);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void set_q4_stream_flags() {
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
}

__aicore__ inline void wait_q4_stream_flags() {
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

// Unified 4-engine overlapped Q4_0 i4nz-slab1024 -> int8 C0=32 GEMV worker.
// Supports either multi-matrix mode (multi != nullptr) or indexed MoE mode (id_p != nullptr).
__aicore__ inline void q4_epilogue_mc_g4(
    const AscendC::LocalTensor<float>& ubCF32,
    const AscendC::LocalTensor<float>& scf,
    const AscendC::LocalTensor<float>& ubASc,
    const AscendC::LocalTensor<float>& ubAZp,
    const AscendC::LocalTensor<float>& ubAcc,
    uint32_t mc, uint32_t m0, uint32_t nt_cnt, uint32_t ni,
    uint32_t a_stride, uint32_t s_off) {
    __ubuf__ float* pC  = (__ubuf__ float*)ubCF32.GetPhyAddr();
    __ubuf__ float* pS  = (__ubuf__ float*)scf.GetPhyAddr();
    __ubuf__ float* pAS = (__ubuf__ float*)ubASc.GetPhyAddr();
    __ubuf__ float* pAZ = (__ubuf__ float*)ubAZp.GetPhyAddr();
    __ubuf__ float* pA  = (__ubuf__ float*)ubAcc.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_f32 acc0, acc1, c0, c1, s0, s1, asc, azp;
        vector_bool preg = pset_b32(PAT_ALL);
        for (uint16_t m = 0u; m < static_cast<uint16_t>(mc); ++m) {
            const uint32_t gm = m0 + static_cast<uint32_t>(m);
            const uint32_t ao = (gm * nt_cnt + ni) * 128u;
            const uint32_t sb = gm * a_stride + s_off;
            vlds(acc0, pA + ao,       0, NORM);
            vlds(acc1, pA + ao + 64u, 0, NORM);
            for (uint16_t i = 0u; i < 4u; ++i) {
                const uint32_t io = static_cast<uint32_t>(i) * 128u;
                const uint32_t cm = (static_cast<uint32_t>(i) * mc + static_cast<uint32_t>(m)) * 128u;
                vlds(asc, pAS, sb + i, BRC_B32);
                vlds(azp, pAZ, sb + i, BRC_B32);
                vlds(c0,  pC + cm,       0, NORM);
                vlds(c1,  pC + cm + 64u, 0, NORM);
                vlds(s0,  pS + io,       0, NORM);
                vlds(s1,  pS + io + 64u, 0, NORM);
                vsub(c0, c0, azp, preg, MODE_ZEROING);
                vsub(c1, c1, azp, preg, MODE_ZEROING);
                vmul(c0, c0, s0,  preg, MODE_ZEROING);
                vmul(c1, c1, s1,  preg, MODE_ZEROING);
                vmul(c0, c0, asc, preg, MODE_ZEROING);
                vmul(c1, c1, asc, preg, MODE_ZEROING);
                vadd(acc0, acc0, c0, preg, MODE_ZEROING);
                vadd(acc1, acc1, c1, preg, MODE_ZEROING);
            }
            vsts(acc0, pA + ao,       0, NORM_B32, preg);
            vsts(acc1, pA + ao + 64u, 0, NORM_B32, preg);
        }
    }
}

__aicore__ inline void q4_epilogue_1row(
    const AscendC::LocalTensor<float>& ubCF32,
    const AscendC::LocalTensor<float>& scf_cur,
    const AscendC::LocalTensor<float>& ubASc,
    const AscendC::LocalTensor<float>& ubAZp,
    uint32_t sbase,
    const AscendC::LocalTensor<float>& ubAcc,
    uint32_t acc_off) {
    __ubuf__ float* pC  = (__ubuf__ float*)ubCF32.GetPhyAddr();
    __ubuf__ float* pS  = (__ubuf__ float*)scf_cur.GetPhyAddr();
    __ubuf__ float* pAS = (__ubuf__ float*)ubASc.GetPhyAddr();
    __ubuf__ float* pAZ = (__ubuf__ float*)ubAZp.GetPhyAddr();
    __ubuf__ float* pA  = (__ubuf__ float*)ubAcc.GetPhyAddr() + acc_off;
    __VEC_SCOPE__ {
        vector_f32 acc0, acc1, c0, c1, s0, s1, asc, azp;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(acc0, pA,       0, NORM);
        vlds(acc1, pA + 64u, 0, NORM);
        for (uint16_t i = 0u; i < 16u; ++i) {
            const uint32_t io = static_cast<uint32_t>(i) * 128u;
            vlds(asc, pAS, sbase + i, BRC_B32);
            vlds(azp, pAZ, sbase + i, BRC_B32);
            vlds(c0,  pC + io,       0, NORM);
            vlds(c1,  pC + io + 64u, 0, NORM);
            vlds(s0,  pS + io,       0, NORM);
            vlds(s1,  pS + io + 64u, 0, NORM);
            vsub(c0, c0, azp, preg, MODE_ZEROING);
            vsub(c1, c1, azp, preg, MODE_ZEROING);
            vmul(c0, c0, s0,  preg, MODE_ZEROING);
            vmul(c1, c1, s1,  preg, MODE_ZEROING);
            vmul(c0, c0, asc, preg, MODE_ZEROING);
            vmul(c1, c1, asc, preg, MODE_ZEROING);
            vadd(acc0, acc0, c0, preg, MODE_ZEROING);
            vadd(acc1, acc1, c1, preg, MODE_ZEROING);
        }
        vsts(acc0, pA,       0, NORM_B32, preg);
        vsts(acc1, pA + 64u, 0, NORM_B32, preg);
    }
}

template <bool kOdd = false>
__aicore__ inline void gemv_q4_i4nz_dispatch_impl(
    const asckit_q4_multi_params_t* mp_in,
    const asckit_q4_id_params_t*    id_p) {
    const uint32_t K = mp_in ? mp_in->K : id_p->K;
    if (K == 0u || (K % 512u) != 0u || K > 8192u) {
        return;
    }
    if (mp_in && (mp_in->n_mats == 0u || mp_in->n_mats > 4u)) {
        return;
    }
    if (id_p && (id_p->N == 0u || (id_p->N % 128u) != 0u ||
                 id_p->n_used == 0u || id_p->n_tokens == 0u ||
                 (id_p->n_b != 1u && id_p->n_b != id_p->n_used))) {
        return;
    }

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlab     = 1024u;
    constexpr uint32_t kHalfK    = 512u;
    constexpr uint32_t kHalfPair = 8u;
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kHalfBlks = 16u;
    constexpr uint32_t kHalfU16  = (kHalfPair * BN * 32u) / 2u;  // 16384 uint16 = 32 KB packed
    constexpr uint32_t kHalfI8   = kBG * BN * 32u;               // 32768 int8 = 32 KB per parity
    constexpr uint32_t kHalfSc   = kHalfBlks * BN;               // 2048 halfs = 4 KB
    constexpr uint32_t kTileC    = BM * BN;                      // 2048 int32
    constexpr uint32_t kRow      = kBG * BN;                     // 1024 floats = 4 KB
    constexpr uint32_t kNTB      = 32u;
    constexpr uint16_t nB        = BN / 16u;                     // 8

    const uint32_t nHalves = K / 512u;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;

    AscendC::TBuf<AscendC::TPosition::VECCALC> bP, bUnp, bScH, bScF;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bCI32, bCF32, bAcc, bASc, bAZp, bMask;

    pipe.InitBuffer(bufA1,    BM * 32768u * sizeof(int8_t));
    pipe.InitBuffer(bufB1,    2 * 2 * kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(qA2,      2, kHalfBlks * BM * 32u * sizeof(int8_t));
    pipe.InitBuffer(qB2,      2, kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(bufC,     2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bP,       2 * kHalfU16 * sizeof(uint16_t));
    pipe.InitBuffer(bUnp,     2 * kHalfU16 * sizeof(uint16_t));
    pipe.InitBuffer(bScH,     2 * kHalfSc * sizeof(half));
    pipe.InitBuffer(bScF,     2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bCI32,    kHalfSc * sizeof(int32_t));
    pipe.InitBuffer(bCF32,    kHalfSc * sizeof(float));
    pipe.InitBuffer(bAcc,     kNTB * BN * sizeof(float));
    pipe.InitBuffer(bASc,     1024u * sizeof(float));
    pipe.InitBuffer(bAZp,     1024u * sizeof(float));
    pipe.InitBuffer(bMask,    128u * sizeof(uint16_t));

    auto a1        = bufA1.Get<int8_t>();
    auto b1_0      = bufB1.Get<int8_t>()[0];
    auto b1_1      = bufB1.Get<int8_t>()[2 * kHalfI8];
    auto c_0       = bufC.Get<int32_t>()[0];
    auto c_1       = bufC.Get<int32_t>()[kBG * kTileC];

    auto ubP_0       = bP.Get<uint16_t>()[0];
    auto ubP_1       = bP.Get<uint16_t>()[kHalfU16];
    auto ubLo_u16    = bUnp.Get<uint16_t>()[0];
    auto ubHi_u16    = bUnp.Get<uint16_t>()[kHalfU16];
    auto ubUnp_i8    = bUnp.Get<int8_t>();
    auto ubScH_0     = bScH.Get<half>()[0];
    auto ubScH_1     = bScH.Get<half>()[kHalfSc];
    auto ubScF_0     = bScF.Get<float>()[0];
    auto ubScF_1     = bScF.Get<float>()[kHalfSc];
    auto ubCI32    = bCI32.Get<int32_t>();
    auto ubCF32    = bCF32.Get<float>();
    auto ubAcc     = bAcc.Get<float>();
    auto ubASc     = bASc.Get<float>();
    auto ubAZp     = bAZp.Get<float>();
    auto ubMask    = bMask.Get<uint16_t>();

    float a_sc_eo[1024];
    float a_zp_eo[1024];

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB;
    fp1.burstLen  = 2u;   // row 0 only (16 i32 * 4B = 64B)
    fp1.srcStride = 0u;
    fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    const uint32_t total_jobs = mp_in ? mp_in->n_mats : (id_p->n_tokens * id_p->n_used);
    bool a_loaded = false;
    uint32_t prev_a_row = 0u;
    bool flags_live = false;

    AscendC::GlobalTensor<int32_t> gIds;
    if (id_p) {
        gIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(id_p->ids)),
                             total_jobs);
    }

    // Pre-quantize ALL n_b rows of A into L1 once when they all fit in bufA1 (16 halves = 128 KB)
    // and a_sc_eo/a_zp_eo (256 floats each). Eliminates 7x wait_q4_stream_flags() pipeline drains
    // on Qwen4 IQ3_S down_exps (n_b=8, K=512 -> 8 halves = 64 KB)!
    const uint32_t total_a_rows = (id_p != nullptr) ? (id_p->n_tokens * id_p->n_b) : 0u;
    const bool prequant_all = (id_p != nullptr) &&
                              (total_a_rows > 1u) &&
                              (total_a_rows * nHalves <= 64u);
    const uint32_t a_row_l1_elems = nHalves * kHalfBlks * BM * 32u;
    const uint32_t a_row_sc_elems = nHalves * kHalfBlks;
    if (prequant_all) {
        for (uint32_t r = 0u; r < total_a_rows; ++r) {
            const uint64_t a_base = id_p->A_f32 + static_cast<uint64_t>(r) * K * sizeof(float);
            AscendC::GlobalTensor<float> gA;
            gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(a_base)), K);
            quantize_a_q4_to_l1<kOdd>(gA, a1[r * a_row_l1_elems], ubScF_0, ubUnp_i8, ubASc,
                                      nHalves, a_sc_eo + r * a_row_sc_elems, a_zp_eo + r * a_row_sc_elems);
        }
        const uint32_t n_sc_tot = total_a_rows * a_row_sc_elems;
        for (uint32_t i = 0u; i < n_sc_tot; ++i) {
            ubASc.SetValue(i, a_sc_eo[i]);
            ubAZp.SetValue(i, a_zp_eo[i]);
        }
        AscendC::Duplicate(ubMask, static_cast<uint16_t>(0x0F0Fu), 128u);
        AscendC::PipeBarrier<PIPE_ALL>();
        a_loaded = true;
    }

    // Cache expert IDs up front for indexed MoE so we can deduplicate shared experts
    // across M>=2 tokens (zero extra DDR/unpack/MTE3!) AND prefetch run+1 tile-0!
    int32_t eids_cache[256];
    uint8_t job_order[256];
    uint8_t run_s[256];
    uint8_t run_l[256];
    uint32_t n_runs = total_jobs;
    const bool has_eids_cache = (id_p != nullptr) && (total_jobs <= 256u);
    const bool do_dedup = prequant_all && has_eids_cache && ((id_p->N / BN) <= kNTB);
    if (has_eids_cache) {
        for (uint32_t j = 0u; j < total_jobs; ++j) {
            eids_cache[j] = gIds.GetValue(j);
            job_order[j]  = static_cast<uint8_t>(j);
            run_s[j]      = static_cast<uint8_t>(j);
            run_l[j]      = 1u;
        }
        if (do_dedup) {
            uint32_t max_b = kNTB / (id_p->N / BN);
            if (max_b > 8u) max_b = 8u;
            uint8_t used[256];
            for (uint32_t j = 0u; j < total_jobs; ++j) used[j] = 0u;
            uint32_t pos = 0u;
            n_runs = 0u;
            for (uint32_t j = 0u; j < total_jobs; ++j) {
                if (used[j]) continue;
                const int32_t eid = eids_cache[j];
                used[j] = 1u;
                run_s[n_runs] = static_cast<uint8_t>(pos);
                job_order[pos++] = static_cast<uint8_t>(j);
                uint32_t cnt = 1u;
                if (eid >= 0 && static_cast<uint32_t>(eid) < id_p->n_expert && max_b > 1u) {
                    for (uint32_t k = j + 1u; k < total_jobs && cnt < max_b; ++k) {
                        if (!used[k] && eids_cache[k] == eid) {
                            used[k] = 1u;
                            job_order[pos++] = static_cast<uint8_t>(k);
                            ++cnt;
                        }
                    }
                }
                run_l[n_runs] = static_cast<uint8_t>(cnt);
                ++n_runs;
            }
        }
    }
    bool prefetched_slot0 = false;

    for (uint32_t r_idx = 0u; r_idx < n_runs; ++r_idx) {
        const uint32_t b_cnt = has_eids_cache ? static_cast<uint32_t>(run_l[r_idx]) : 1u;
        const uint32_t rs    = has_eids_cache ? static_cast<uint32_t>(run_s[r_idx]) : r_idx;
        const uint32_t job   = has_eids_cache ? static_cast<uint32_t>(job_order[rs]) : r_idx;
        uint32_t N = 0u;
        uint64_t qs_addr = 0u, sc_addr = 0u, c_addr = 0u;
        uint32_t a_row = 0u;
        uint32_t b_a_row[8];
        uint64_t b_c_addr[8];

        if (mp_in) {
            N       = mp_in->N[job];
            qs_addr = mp_in->B_qs[job];
            sc_addr = mp_in->B_sc[job];
            c_addr  = mp_in->C_f32[job];
            a_row   = 0u;
            if (N == 0u || (N % 128u) != 0u) continue;
        } else {
            const uint32_t t    = job / id_p->n_used;
            const uint32_t slot = job % id_p->n_used;
            const int32_t  eid  = has_eids_cache ? eids_cache[job] : gIds.GetValue(job);
            N      = id_p->N;
            c_addr = id_p->C_f32 + static_cast<uint64_t>(job) * N * sizeof(float);
            if (eid < 0 || static_cast<uint32_t>(eid) >= id_p->n_expert) {
                prefetched_slot0 = false;
                if (flags_live) {
                    wait_q4_stream_flags();
                    flags_live = false;
                }
                AscendC::GlobalTensor<float> gZero;
                gZero.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(c_addr)), N);
                AscendC::Duplicate(ubAcc, 0.0f, (N < kNTB * BN) ? N : (kNTB * BN));
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t off = 0u; off < N; off += kNTB * BN) {
                    const uint32_t cnt = (N - off < kNTB * BN) ? (N - off) : (kNTB * BN);
                    AscendC::DataCopy(gZero[off], ubAcc, cnt);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                continue;
            }
            const uint32_t b_idx = (id_p->n_b == 1u) ? 0u : slot;
            a_row   = t * id_p->n_b + b_idx;
            qs_addr = id_p->B_qs_base + static_cast<uint64_t>(eid) * id_p->b_qs_stride;
            sc_addr = id_p->B_sc_base + static_cast<uint64_t>(eid) * id_p->b_sc_stride * sizeof(half);
            if (b_cnt > 1u) {
                for (uint32_t mi = 0u; mi < b_cnt; ++mi) {
                    const uint32_t mj    = static_cast<uint32_t>(job_order[rs + mi]);
                    const uint32_t mt    = mj / id_p->n_used;
                    const uint32_t mslot = mj % id_p->n_used;
                    const uint32_t mb_i  = (id_p->n_b == 1u) ? 0u : mslot;
                    b_a_row[mi]  = mt * id_p->n_b + mb_i;
                    b_c_addr[mi] = id_p->C_f32 + static_cast<uint64_t>(mj) * N * sizeof(float);
                }
            }
        }

        if (!prequant_all && (!a_loaded || a_row != prev_a_row)) {
            if (flags_live) {
                wait_q4_stream_flags();
                flags_live = false;
            }
            prefetched_slot0 = false;
            const uint64_t a_base = mp_in ? mp_in->A_f32 : (id_p->A_f32 + static_cast<uint64_t>(a_row) * K * sizeof(float));
            AscendC::GlobalTensor<float> gA;
            gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(a_base)), K);
            quantize_a_q4_to_l1<kOdd>(gA, a1, ubScF_0, ubUnp_i8, ubASc, nHalves, a_sc_eo, a_zp_eo);
            for (uint32_t i = 0u; i < a_row_sc_elems; ++i) {
                ubASc.SetValue(i, a_sc_eo[i]);
                ubAZp.SetValue(i, a_zp_eo[i]);
            }
            AscendC::Duplicate(ubMask, static_cast<uint16_t>(0x0F0Fu), 128u);
            AscendC::PipeBarrier<PIPE_ALL>();
            a_loaded = true;
            prev_a_row = a_row;
        }
        const uint32_t a_l1_base = prequant_all ? (a_row * a_row_l1_elems) : 0u;
        const uint32_t a_sc_base = prequant_all ? (a_row * a_row_sc_elems) : 0u;

        // Check whether next run can have its tile-0 GM->UB prefetched during this run's tail.
        bool can_prefetch_next = false;
        uint64_t next_qs_addr = 0u, next_sc_addr = 0u;
        if (has_eids_cache && (r_idx + 1u < n_runs) && (id_p->N / BN) <= kNTB && (nHalves * (id_p->N / BN)) >= 2u && ((nHalves * (id_p->N / BN)) & 1u) == 0u) {
            const uint32_t nj      = static_cast<uint32_t>(job_order[run_s[r_idx + 1u]]);
            const uint32_t nt_next = nj / id_p->n_used;
            const uint32_t ns_next = nj % id_p->n_used;
            const uint32_t nb_next = (id_p->n_b == 1u) ? 0u : ns_next;
            const uint32_t na_row  = nt_next * id_p->n_b + nb_next;
            const int32_t  neid    = eids_cache[nj];
            if (neid >= 0 && static_cast<uint32_t>(neid) < id_p->n_expert && (prequant_all || na_row == a_row)) {
                can_prefetch_next = true;
                next_qs_addr = id_p->B_qs_base + static_cast<uint64_t>(neid) * id_p->b_qs_stride;
                next_sc_addr = id_p->B_sc_base + static_cast<uint64_t>(neid) * id_p->b_sc_stride * sizeof(half);
            }
        }

        if (!flags_live) {
            set_q4_stream_flags();
            flags_live = true;
        }

        const uint32_t nTiles       = N / BN;
        const uint64_t total_halves = static_cast<uint64_t>(nTiles) * nHalves;
        AscendC::GlobalTensor<uint16_t> gQs;
        AscendC::GlobalTensor<half>     gSc;
        AscendC::GlobalTensor<float>    gC;
        gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(qs_addr)),
                            total_halves * kHalfU16);
        gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(sc_addr)),
                            total_halves * kHalfSc);
        gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(c_addr)), N);

    for (uint32_t nb = 0u; nb < nTiles; nb += kNTB) {
        const uint32_t nt_cnt = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
        const uint32_t batch_steps = nHalves * nt_cnt;

        AscendC::Duplicate(ubAcc, 0.0f, b_cnt * nt_cnt * BN);
        AscendC::PipeBarrier<PIPE_V>();

        // Prologue: prefetch step 0 & unpack step 0 into b1_0 + load a2_cur via qA2 for kh=0!
        AscendC::LocalTensor<int8_t> a2_cur;
        if (b_cnt == 1u) {
            a2_cur = qA2.template AllocTensor<int8_t>();
            AscendC::LoadData(a2_cur, a1[a_l1_base],
                              AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
            qA2.EnQue(a2_cur);
        }

        {
            const uint64_t h0_idx = static_cast<uint64_t>(nb) * nHalves;
            if (!prefetched_slot0) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(ubP_0,   gQs[h0_idx * kHalfU16], kHalfU16);
                AscendC::DataCopy(ubScH_0, gSc[h0_idx * kHalfSc],  kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
            prefetched_slot0 = false;
            if (batch_steps > 1u) {
                const uint32_t nkh    = 1u / nt_cnt;
                const uint32_t nni    = 1u % nt_cnt;
                const uint64_t nh_idx = static_cast<uint64_t>(nb + nni) * nHalves + nkh;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::DataCopy(ubP_1,   gQs[nh_idx * kHalfU16], kHalfU16);
                AscendC::DataCopy(ubScH_1, gSc[nh_idx * kHalfSc],  kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            asckit::quant_vec::unpack_q4_u16_fused4<32u>(ubLo_u16, ubHi_u16, ubP_0, ubMask);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
            AscendC::DataCopy(b1_0, ubUnp_i8, 2u * kHalfI8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
            AscendC::Cast(ubScF_0, ubScH_0, AscendC::RoundMode::CAST_NONE, kHalfSc);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
        }

        uint32_t loaded_kh = 0u;
        if (b_cnt == 1u) {
            a2_cur = qA2.template DeQue<int8_t>();
        }

        for (uint32_t step = 0u; step < batch_steps; ++step) {
            const uint32_t kh  = step / nt_cnt;
            const uint32_t ni  = step % nt_cnt;
            const uint32_t cur = step & 1u;
            const event_t  ev  = cur ? EVENT_ID1 : EVENT_ID0;
            auto b1_cur  = cur ? b1_1    : b1_0;
            auto scf_cur = cur ? ubScF_1 : ubScF_0;

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ev);

            if (b_cnt > 1u) {
                for (uint32_t mi = 0u; mi < b_cnt; ++mi) {
                    const uint32_t ma_row = b_a_row[mi];
                    auto a2_m = qA2.template AllocTensor<int8_t>();
                    AscendC::LoadData(a2_m, a1[ma_row * a_row_l1_elems + kh * kHalfBlks * BM * 32u],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
                    qA2.EnQue(a2_m);
                    a2_m = qA2.template DeQue<int8_t>();
                    {
                        auto b2_0 = qB2.template AllocTensor<int8_t>();
                        AscendC::LoadData(b2_0, b1_cur[0],
                                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                        qB2.EnQue(b2_0);
                        b2_0 = qB2.template DeQue<int8_t>();
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::MmadParams mp;
                        mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                        for (uint32_t i = 0u; i < kBG; ++i) {
                            AscendC::Mmad(c_0[i * kTileC], a2_m[i * BM * 32u], b2_0[i * BN * 32u], mp);
                        }
                        qB2.FreeTensor(b2_0);
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    }
                    {
                        auto b2_1 = qB2.template AllocTensor<int8_t>();
                        AscendC::LoadData(b2_1, b1_cur[kHalfI8],
                                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                        qB2.EnQue(b2_1);
                        b2_1 = qB2.template DeQue<int8_t>();
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                        AscendC::MmadParams mp;
                        mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                        for (uint32_t i = 0u; i < kBG; ++i) {
                            AscendC::Mmad(c_1[i * kTileC], a2_m[(kBG + i) * BM * 32u], b2_1[i * BN * 32u], mp);
                        }
                        qB2.FreeTensor(b2_1);
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                    }
                    qA2.FreeTensor(a2_m);
                    if (mi + 1u == b_cnt) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev);
                    }
                    if (mi == 0u) {
                        const bool has_next = (step + 1u < batch_steps);
                        if (has_next) {
                            const uint32_t nstep = step + 1u;
                            const uint32_t nxt   = nstep & 1u;
                            const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
                            auto p_nxt   = nxt ? ubP_1   : ubP_0;
                            auto sch_nxt = nxt ? ubScH_1 : ubScH_0;
                            auto scf_nxt = nxt ? ubScF_1 : ubScF_0;
                            auto b1_nxt  = nxt ? b1_1    : b1_0;
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(nev);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                            asckit::quant_vec::unpack_q4_u16_fused4<32u>(ubLo_u16, ubHi_u16, p_nxt, ubMask);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(nev);
                            AscendC::DataCopy(b1_nxt, ubUnp_i8, 2u * kHalfI8);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(nev);
                            AscendC::Cast(scf_nxt, sch_nxt, AscendC::RoundMode::CAST_NONE, kHalfSc);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(nev);
                            if (step + 2u < batch_steps) {
                                const uint32_t nnstep  = step + 2u;
                                const uint32_t nnkh    = nnstep / nt_cnt;
                                const uint32_t nnni    = nnstep % nt_cnt;
                                const uint64_t nnh_idx = static_cast<uint64_t>(nb + nnni) * nHalves + nnkh;
                                const uint32_t nnsl    = nnstep & 1u;
                                const event_t  nnev    = nnsl ? EVENT_ID1 : EVENT_ID0;
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nnev);
                                AscendC::DataCopy(nnsl ? ubP_1 : ubP_0,     gQs[nnh_idx * kHalfU16], kHalfU16);
                                AscendC::DataCopy(nnsl ? ubScH_1 : ubScH_0, gSc[nnh_idx * kHalfSc],  kHalfSc);
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nnev);
                            }
                        } else if (can_prefetch_next) {
                            AscendC::GlobalTensor<uint16_t> gNextQs;
                            AscendC::GlobalTensor<half>     gNextSc;
                            gNextQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(next_qs_addr)), kHalfU16);
                            gNextSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(next_sc_addr)), kHalfSc);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                            AscendC::DataCopy(ubP_0,   gNextQs[0], kHalfU16);
                            AscendC::DataCopy(ubScH_0, gNextSc[0], kHalfSc);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                            prefetched_slot0 = true;
                        }
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    for (uint32_t i = 0u; i < kBG; ++i) {
                        AscendC::Fixpipe(ubCI32[i * BN], c_0[i * kTileC], fp1);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                    for (uint32_t i = 0u; i < kBG; ++i) {
                        AscendC::Fixpipe(ubCI32[kRow + i * BN], c_1[i * kTileC], fp1);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                    AscendC::Cast(ubCF32, ubCI32, AscendC::RoundMode::CAST_NONE, kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::PipeBarrier<PIPE_V>();
                    q4_epilogue_1row(ubCF32, scf_cur, ubASc, ubAZp,
                                     ma_row * a_row_sc_elems + kh * kHalfBlks,
                                     ubAcc, (mi * nt_cnt + ni) * BN);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                continue;
            }

            // 1. Issue BOTH eo=0 AND eo=1 Cube MMADs (16x Mmad -> 64 KB compute) immediately!
            {
                auto b2_0 = qB2.template AllocTensor<int8_t>();
                AscendC::LoadData(b2_0, b1_cur[0],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                qB2.EnQue(b2_0);
                b2_0 = qB2.template DeQue<int8_t>();
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                for (uint32_t i = 0u; i < kBG; ++i) {
                    AscendC::Mmad(c_0[i * kTileC], a2_cur[i * BM * 32u], b2_0[i * BN * 32u], mp);
                }
                qB2.FreeTensor(b2_0);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            }
            {
                auto b2_1 = qB2.template AllocTensor<int8_t>();
                AscendC::LoadData(b2_1, b1_cur[kHalfI8],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                qB2.EnQue(b2_1);
                b2_1 = qB2.template DeQue<int8_t>();
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                for (uint32_t i = 0u; i < kBG; ++i) {
                    AscendC::Mmad(c_1[i * kTileC], a2_cur[(kBG + i) * BM * 32u], b2_1[i * BN * 32u], mp);
                }
                qB2.FreeTensor(b2_1);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev);

            // 2. OVERLAP: While 16x Mmad runs on Cube, unpack step+1 (PIPE_V) + copy UB->L1 (MTE3)
            //    + prefetch step+2 (MTE2) + double-buffered qA2 load (ZERO PIPE_ALL, ZERO event conflict!).
            const bool has_next = (step + 1u < batch_steps);
            const uint32_t nstep = step + 1u;
            const uint32_t nkh   = has_next ? (nstep / nt_cnt) : kh;
            const uint32_t nxt   = nstep & 1u;
            const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
            const bool kh_switch = has_next && (nkh != loaded_kh);

            if (kh_switch) {
                qA2.FreeTensor(a2_cur);
                auto a2_nxt = qA2.template AllocTensor<int8_t>();
                AscendC::LoadData(a2_nxt, a1[a_l1_base + nkh * kHalfBlks * BM * 32u],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
                qA2.EnQue(a2_nxt);
            }

            if (has_next) {
                auto p_nxt   = nxt ? ubP_1   : ubP_0;
                auto sch_nxt = nxt ? ubScH_1 : ubScH_0;
                auto scf_nxt = nxt ? ubScF_1 : ubScF_0;
                auto b1_nxt  = nxt ? b1_1    : b1_0;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(nev);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                asckit::quant_vec::unpack_q4_u16_fused4<32u>(ubLo_u16, ubHi_u16, p_nxt, ubMask);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(nev);
                AscendC::DataCopy(b1_nxt, ubUnp_i8, 2u * kHalfI8);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(nev);

                AscendC::Cast(scf_nxt, sch_nxt, AscendC::RoundMode::CAST_NONE, kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(nev);

                // Queue step+2 GM->UB prefetch asynchronously!
                if (step + 2u < batch_steps) {
                    const uint32_t nnstep  = step + 2u;
                    const uint32_t nnkh    = nnstep / nt_cnt;
                    const uint32_t nnni    = nnstep % nt_cnt;
                    const uint64_t nnh_idx = static_cast<uint64_t>(nb + nnni) * nHalves + nnkh;
                    const uint32_t nnsl    = nnstep & 1u;
                    const event_t  nnev    = nnsl ? EVENT_ID1 : EVENT_ID0;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nnev);
                    AscendC::DataCopy(nnsl ? ubP_1 : ubP_0,     gQs[nnh_idx * kHalfU16], kHalfU16);
                    AscendC::DataCopy(nnsl ? ubScH_1 : ubScH_0, gSc[nnh_idx * kHalfSc],  kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nnev);
                }
            } else if (can_prefetch_next) {
                // Overlap job+1 tile-0 GM->UB DMA into slot 0 across job's final Cube+Fixpipe+epilogue!
                AscendC::GlobalTensor<uint16_t> gNextQs;
                AscendC::GlobalTensor<half>     gNextSc;
                gNextQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(next_qs_addr)), kHalfU16);
                gNextSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(next_sc_addr)), kHalfSc);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(ubP_0,   gNextQs[0], kHalfU16);
                AscendC::DataCopy(ubScH_0, gNextSc[0], kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                prefetched_slot0 = true;
            }

            // 3. Drain ALL 16 Fixpipes (1 KB contiguous) and run 1-shot 2048-elem epilogue!
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0u; i < kBG; ++i) {
                AscendC::Fixpipe(ubCI32[i * BN], c_0[i * kTileC], fp1);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);

            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            for (uint32_t i = 0u; i < kBG; ++i) {
                AscendC::Fixpipe(ubCI32[kRow + i * BN], c_1[i * kTileC], fp1);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);

            AscendC::Cast(ubCF32, ubCI32, AscendC::RoundMode::CAST_NONE, kHalfSc);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            q4_epilogue_1row(ubCF32, scf_cur, ubASc, ubAZp, a_sc_base + kh * kHalfBlks, ubAcc, ni * BN);
            AscendC::PipeBarrier<PIPE_V>();

            if (kh_switch) {
                a2_cur = qA2.template DeQue<int8_t>();
                loaded_kh = nkh;
            }
        }
        if (b_cnt == 1u) {
            qA2.FreeTensor(a2_cur);
        }

        // Single contiguous burst write (up to 16 KB) per nb batch (or per matched job in dedup)!
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        if (b_cnt == 1u) {
            AscendC::DataCopy(gC[nb * BN], ubAcc, nt_cnt * BN);
        } else {
            for (uint32_t mi = 0u; mi < b_cnt; ++mi) {
                AscendC::GlobalTensor<float> gCm;
                gCm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(b_c_addr[mi])), N);
                AscendC::DataCopy(gCm[nb * BN], ubAcc[mi * nt_cnt * BN], nt_cnt * BN);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    }
    }  // for (r_idx)

    if (flags_live) {
        wait_q4_stream_flags();
    }
}

__aicore__ inline void gemm_q4_0_i4nz_m16_impl(const asckit_quant_gemm_params_t& p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M == 0u || M > 16u || N == 0u || (N % 128u) != 0u || K == 0u || (K % 1024u) != 0u || K > 4096u) return;

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kHalfK    = 512u;
    constexpr uint32_t kHalfBlks = 16u;
    constexpr uint32_t kHalfU16  = (kBG * BN * 32u) / 2u;    // 16384 uint16 = 32 KB packed
    constexpr uint32_t kHalfI8   = kBG * BN * 32u;           // 32768 int8 = 32 KB per parity
    constexpr uint32_t kHalfSc   = kHalfBlks * BN;           // 2048 halfs = 4 KB
    constexpr uint32_t kTileC    = BM * BN;                  // 2048 int32
    constexpr uint32_t kRow      = kBG * BN;                 // 1024 floats
    constexpr uint32_t kNTB      = 8u;
    constexpr uint32_t kAScCap   = 1024u;                    // 16*64 (K<=2048) or 8*128 (K=4096)
    constexpr uint16_t nB        = BN / 16u;

    const uint32_t nTiles   = N / BN;
    const uint32_t nHalves  = K / 512u;
    const uint32_t a_stride = nHalves * kHalfBlks;
    const uint32_t kMaxMC_e = (nHalves <= 4u) ? 16u : 8u;
    const uint32_t kNTB_eff = (M <= 4u) ? kNTB : 2u;

    AscendC::GlobalTensor<float>    gA, gC;
    AscendC::GlobalTensor<uint16_t> gQs;
    AscendC::GlobalTensor<half>     gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), static_cast<uint64_t>(M) * K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(nTiles) * nHalves * kHalfU16);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(nTiles) * nHalves * kHalfSc);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), static_cast<uint64_t>(M) * N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    // UB: P(64)+Unp(64)+ScH(8)+ScF(16)+CI32(16)+CF32(8)+Acc(16)+ASc(4)+AZp(4)+Mask(0.25) = 200.25 KB <= 248 KB!
    AscendC::TBuf<AscendC::TPosition::VECCALC> bP, bUnp, bScH, bScF, bCI32, bCF32, bAcc, bASc, bAZp, bMask;

    pipe.InitBuffer(bufA1, BM * 4096u);
    pipe.InitBuffer(bufB1, 2 * 2 * kHalfI8);
    pipe.InitBuffer(qA2,   2, kHalfBlks * BM * 32u);
    pipe.InitBuffer(qB2,   2, kHalfI8);
    pipe.InitBuffer(bufC,  2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bP,    2 * kHalfU16 * sizeof(uint16_t));
    pipe.InitBuffer(bUnp,  2 * kHalfU16 * sizeof(uint16_t));
    pipe.InitBuffer(bScH,  2 * kHalfSc * sizeof(half));
    pipe.InitBuffer(bScF,  2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bCI32, 2 * kHalfSc * sizeof(int32_t));
    pipe.InitBuffer(bCF32, kHalfSc * sizeof(float));
    pipe.InitBuffer(bAcc,  kNTB * 4u * BN * sizeof(float));
    pipe.InitBuffer(bASc,  kAScCap * sizeof(float));
    pipe.InitBuffer(bAZp,  kAScCap * sizeof(float));
    pipe.InitBuffer(bMask, 128u * sizeof(uint16_t));

    auto a1       = bufA1.Get<int8_t>();
    auto b1_0     = bufB1.Get<int8_t>()[0];
    auto b1_1     = bufB1.Get<int8_t>()[2 * kHalfI8];
    auto c_0      = bufC.Get<int32_t>()[0];
    auto c_1      = bufC.Get<int32_t>()[kBG * kTileC];
    auto ubP_0    = bP.Get<uint16_t>()[0];
    auto ubP_1    = bP.Get<uint16_t>()[kHalfU16];
    auto ubLo_u16 = bUnp.Get<uint16_t>()[0];
    auto ubHi_u16 = bUnp.Get<uint16_t>()[kHalfU16];
    auto ubUnp_i8 = bUnp.Get<int8_t>();
    auto ubScH_0  = bScH.Get<half>()[0];
    auto ubScH_1  = bScH.Get<half>()[kHalfSc];
    auto ubScF_0  = bScF.Get<float>()[0];
    auto ubScF_1  = bScF.Get<float>()[kHalfSc];
    auto ubCI32_0 = bCI32.Get<int32_t>()[0];
    auto ubCI32_1 = bCI32.Get<int32_t>()[kHalfSc];
    auto ubCF32   = bCF32.Get<float>();
    auto ubAcc    = bAcc.Get<float>();
    auto ubASc    = bASc.Get<float>();
    auto ubAZp    = bAZp.Get<float>();
    auto ubMask   = bMask.Get<uint16_t>();

    AscendC::Duplicate(ubMask, static_cast<uint16_t>(0x0F0Fu), 128u);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB; fp1.burstLen = 2u; fp1.srcStride = 0u; fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    float a_sc_eo[kAScCap];
    float a_zp_eo[kAScCap];

    for (uint32_t m0 = 0u; m0 < M; m0 += kMaxMC_e) {
        const uint32_t mc = (M - m0 < kMaxMC_e) ? (M - m0) : kMaxMC_e;
        {
            auto ubAF32 = ubScF_0[0];
            auto ubAbs  = ubScF_0[512u];
            auto ubAQ32 = ubScF_0[1024u];
            auto ubAF16 = ubUnp_i8.template ReinterpretCast<half>();
            auto ubAI8  = ubUnp_i8[1024u];
            auto ubANz  = ubUnp_i8[4096u];
            auto ubAmax = ubASc[0];
            auto ubASum = ubASc[64u];
            for (uint32_t kh = 0u; kh < nHalves; ++kh) {
                AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0), (kHalfBlks * BM * 32u) / 2u);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t m = 0u; m < mc; ++m) {
                    AscendC::DataCopy(ubAF32, gA[static_cast<uint64_t>(m0 + m) * K + kh * kHalfK], kHalfK);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Abs(ubAbs, ubAF32, kHalfK);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kHalfBlks), 1, 1, 4,
                                            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t b = 0u; b < kHalfBlks; ++b) {
                        const float amax = ubAmax.GetValue(b);
                        const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        const uint32_t eo = b & 1u, idx = b >> 1u;
                        a_sc_eo[m * a_stride + kh * kHalfBlks + eo * kBG + idx] = sc;
                        AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kHalfK);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kHalfK);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubAF16, ubAI8, AscendC::RoundMode::CAST_NONE, kHalfK);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubAQ32, ubAF16, AscendC::RoundMode::CAST_NONE, kHalfK);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(ubASum, ubAQ32, 32, static_cast<int32_t>(kHalfBlks), 1, 1, 4);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t b = 0u; b < kHalfBlks; ++b) {
                        const uint32_t eo = b & 1u, idx = b >> 1u;
                        a_zp_eo[m * a_stride + kh * kHalfBlks + eo * kBG + idx] = 8.0f * ubASum.GetValue(b);
                        AscendC::DataCopy(ubANz[(eo * kBG + idx) * BM * 32u + m * 32u], ubAI8[b * 32u], 32u);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopy(a1[kh * kHalfBlks * BM * 32u], ubANz, kHalfBlks * BM * 32u);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        const uint32_t n_sc_tot = mc * a_stride;
        for (uint32_t i = 0u; i < n_sc_tot; ++i) {
            ubASc.SetValue(i, a_sc_eo[i]);
            ubAZp.SetValue(i, a_zp_eo[i]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        set_q4_stream_flags();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        for (uint32_t nb = 0u; nb < nTiles; nb += kNTB_eff) {
            const uint32_t nt_cnt = (nTiles - nb < kNTB_eff) ? (nTiles - nb) : kNTB_eff;
            const uint32_t batch_steps = nHalves * nt_cnt;
            AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * mc * BN);
            AscendC::PipeBarrier<PIPE_V>();

            auto a2_cur = qA2.template AllocTensor<int8_t>();
            AscendC::LoadData(a2_cur, a1[0],
                              AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
            qA2.EnQue(a2_cur);

            {
                const uint64_t h0_idx = static_cast<uint64_t>(nb) * nHalves;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(ubP_0,   gQs[h0_idx * kHalfU16], kHalfU16);
                AscendC::DataCopy(ubScH_0, gSc[h0_idx * kHalfSc],  kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                if (batch_steps > 1u) {
                    const uint32_t nkh = 1u / nt_cnt, nni = 1u % nt_cnt;
                    const uint64_t nh_idx = static_cast<uint64_t>(nb + nni) * nHalves + nkh;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::DataCopy(ubP_1,   gQs[nh_idx * kHalfU16], kHalfU16);
                    AscendC::DataCopy(ubScH_1, gSc[nh_idx * kHalfSc],  kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                asckit::quant_vec::unpack_q4_u16_fused4<32u>(ubLo_u16, ubHi_u16, ubP_0, ubMask);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
                AscendC::DataCopy(b1_0, ubUnp_i8, 2u * kHalfI8);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
                AscendC::Cast(ubScF_0, ubScH_0, AscendC::RoundMode::CAST_NONE, kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }

            uint32_t loaded_kh = 0u;
            a2_cur = qA2.template DeQue<int8_t>();

            for (uint32_t step = 0u; step < batch_steps; ++step) {
                const uint32_t kh = step / nt_cnt, ni = step % nt_cnt, cur = step & 1u;
                const event_t  ev = cur ? EVENT_ID1 : EVENT_ID0;
                auto b1_cur  = cur ? b1_1    : b1_0;
                auto scf_cur = cur ? ubScF_1 : ubScF_0;

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ev);
                {
                    auto b2_0 = qB2.template AllocTensor<int8_t>();
                    AscendC::LoadData(b2_0, b1_cur[0],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                    qB2.EnQue(b2_0);
                    b2_0 = qB2.template DeQue<int8_t>();
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                    AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                    for (uint32_t i = 0u; i < kBG; ++i)
                        AscendC::Mmad(c_0[i * kTileC], a2_cur[i * BM * 32u], b2_0[i * BN * 32u], mp);
                    qB2.FreeTensor(b2_0);
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                }
                {
                    auto b2_1 = qB2.template AllocTensor<int8_t>();
                    AscendC::LoadData(b2_1, b1_cur[kHalfI8],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                    qB2.EnQue(b2_1);
                    b2_1 = qB2.template DeQue<int8_t>();
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                    AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                    for (uint32_t i = 0u; i < kBG; ++i)
                        AscendC::Mmad(c_1[i * kTileC], a2_cur[(kBG + i) * BM * 32u], b2_1[i * BN * 32u], mp);
                    qB2.FreeTensor(b2_1);
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev);

                const bool has_next  = (step + 1u < batch_steps);
                const uint32_t nstep = step + 1u;
                const uint32_t nkh   = has_next ? (nstep / nt_cnt) : kh;
                const uint32_t nxt   = nstep & 1u;
                const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
                const bool kh_switch = has_next && (nkh != loaded_kh);
                if (kh_switch) {
                    qA2.FreeTensor(a2_cur);
                    auto a2_nxt = qA2.template AllocTensor<int8_t>();
                    AscendC::LoadData(a2_nxt, a1[nkh * kHalfBlks * BM * 32u],
                                      AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
                    qA2.EnQue(a2_nxt);
                }
                if (has_next) {
                    auto p_nxt   = nxt ? ubP_1   : ubP_0;
                    auto sch_nxt = nxt ? ubScH_1 : ubScH_0;
                    auto scf_nxt = nxt ? ubScF_1 : ubScF_0;
                    auto b1_nxt  = nxt ? b1_1    : b1_0;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(nev);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    asckit::quant_vec::unpack_q4_u16_fused4<32u>(ubLo_u16, ubHi_u16, p_nxt, ubMask);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(nev);
                    AscendC::DataCopy(b1_nxt, ubUnp_i8, 2u * kHalfI8);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(nev);
                    AscendC::Cast(scf_nxt, sch_nxt, AscendC::RoundMode::CAST_NONE, kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(nev);
                    if (step + 2u < batch_steps) {
                        const uint32_t nnstep  = step + 2u;
                        const uint32_t nnkh    = nnstep / nt_cnt, nnni = nnstep % nt_cnt;
                        const uint64_t nnh_idx = static_cast<uint64_t>(nb + nnni) * nHalves + nnkh;
                        const uint32_t nnsl    = nnstep & 1u;
                        const event_t  nnev    = nnsl ? EVENT_ID1 : EVENT_ID0;
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nnev);
                        AscendC::DataCopy(nnsl ? ubP_1 : ubP_0,     gQs[nnh_idx * kHalfU16], kHalfU16);
                        AscendC::DataCopy(nnsl ? ubScH_1 : ubScH_0, gSc[nnh_idx * kHalfSc],  kHalfSc);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nnev);
                    }
                }

                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                if (mc >= 4u) {
                    const uint32_t n_mblk = (mc + 3u) / 4u;
                    const uint32_t n_sub  = n_mblk * 4u;
                    uint32_t prev_buf = 0u, prev_m0 = 0u, prev_mc = 0u, prev_half = 0u, prev_g = 0u;
                    bool has_p = false;
                    for (uint32_t sb = 0u; sb < n_sub; ++sb) {
                        const uint32_t cur_b = sb & 1u;
                        const event_t  bev   = cur_b ? EVENT_ID1 : EVENT_ID0;
                        auto ci_b = cur_b ? ubCI32_1 : ubCI32_0;
                        const uint32_t m_idx  = sb / 4u;
                        const uint32_t rem    = sb % 4u;
                        const uint32_t h_idx  = rem / 2u;
                        const uint32_t g_idx  = rem % 2u;
                        const uint32_t ms0    = m_idx * 4u;
                        const uint32_t msc    = (mc - ms0 < 4u) ? (mc - ms0) : 4u;
                        auto lCs = (h_idx == 0u) ? c_0 : c_1;
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(bev);
                        AscendC::FixpipeParams<int32_t> fpmc;
                        fpmc.cburstNum = nB; fpmc.burstLen = static_cast<uint16_t>(msc * 2u);
                        fpmc.srcStride = 0u; fpmc.dstStride = BN;
                        fpmc.nz2ndParams.nz2ndEn = true; fpmc.nz2ndParams.originalNSize = BN; fpmc.nz2ndParams.ndNum = 1u;
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            AscendC::Fixpipe(ci_b[i * msc * BN], lCs[(g_idx * 4u + i) * kTileC + ms0 * 16u], fpmc);
                        }
                        if (sb + 1u == n_sub) {
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(bev);

                        if (has_p) {
                            const event_t pev = prev_buf ? EVENT_ID1 : EVENT_ID0;
                            auto ci_p = prev_buf ? ubCI32_1 : ubCI32_0;
                            const uint32_t off_p = prev_half * kRow + prev_g * 512u;
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);
                            AscendC::Cast(ubCF32, ci_p, AscendC::RoundMode::CAST_NONE, prev_mc * 512u);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                            AscendC::PipeBarrier<PIPE_V>();
                            q4_epilogue_mc_g4(ubCF32, scf_cur[off_p], ubASc, ubAZp, ubAcc,
                                              prev_mc, prev_m0, nt_cnt, ni,
                                              a_stride, kh * kHalfBlks + prev_half * kBG + prev_g * 4u);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        has_p = true; prev_buf = cur_b; prev_m0 = ms0; prev_mc = msc; prev_half = h_idx; prev_g = g_idx;
                    }
                    if (has_p) {
                        const event_t pev = prev_buf ? EVENT_ID1 : EVENT_ID0;
                        auto ci_p = prev_buf ? ubCI32_1 : ubCI32_0;
                        const uint32_t off_p = prev_half * kRow + prev_g * 512u;
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);
                        AscendC::Cast(ubCF32, ci_p, AscendC::RoundMode::CAST_NONE, prev_mc * 512u);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                        AscendC::PipeBarrier<PIPE_V>();
                        q4_epilogue_mc_g4(ubCF32, scf_cur[off_p], ubASc, ubAZp, ubAcc,
                                          prev_mc, prev_m0, nt_cnt, ni,
                                          a_stride, kh * kHalfBlks + prev_half * kBG + prev_g * 4u);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                } else {
                {
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    for (uint32_t i = 0u; i < kBG; ++i) {
                        AscendC::Fixpipe(ubCI32_0[i * BN],        c_0[i * kTileC], fp1);
                        AscendC::Fixpipe(ubCI32_0[kRow + i * BN], c_1[i * kTileC], fp1);
                    }
                    if (mc == 1u) {
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                }
                for (uint32_t m = 0u; m < mc; ++m) {
                    const uint32_t cur_m = m & 1u;
                    const event_t  mev   = cur_m ? EVENT_ID1 : EVENT_ID0;
                    auto ci_m = cur_m ? ubCI32_1 : ubCI32_0;
                    if (m + 1u < mc) {
                        const uint32_t nxt_m = (m + 1u) & 1u;
                        const event_t  nmev  = nxt_m ? EVENT_ID1 : EVENT_ID0;
                        auto ci_nm = nxt_m ? ubCI32_1 : ubCI32_0;
                        const uint32_t moff = (m + 1u) * 16u;
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(nmev);
                        for (uint32_t i = 0u; i < kBG; ++i) {
                            AscendC::Fixpipe(ci_nm[i * BN],        c_0[i * kTileC + moff], fp1);
                            AscendC::Fixpipe(ci_nm[kRow + i * BN], c_1[i * kTileC + moff], fp1);
                        }
                        if (m + 2u == mc) {
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(nmev);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(mev);
                    AscendC::Cast(ubCF32, ci_m, AscendC::RoundMode::CAST_NONE, kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(mev);
                    AscendC::PipeBarrier<PIPE_V>();
                    q4_epilogue_1row(ubCF32, scf_cur, ubASc, ubAZp,
                                     m * a_stride + kh * kHalfBlks,
                                     ubAcc, (m * nt_cnt + ni) * BN);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                }
                if (kh_switch) {
                    a2_cur = qA2.template DeQue<int8_t>();
                    loaded_kh = nkh;
                }
            }
            qA2.FreeTensor(a2_cur);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            for (uint32_t m = 0u; m < mc; ++m)
                AscendC::DataCopy(gC[static_cast<uint64_t>(m0 + m) * N + nb * BN], ubAcc[m * nt_cnt * BN], nt_cnt * BN);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        wait_q4_stream_flags();
    }
}

// Expert-grouped multi-row MoE Q4_0 / q4_odd i4nz-slab512 worker (zero host sync!).
// Buckets up to 4096 jobs across <= 256 experts in UB linked lists, then processes each active
// expert in batches of mc <= 16 rows (K=512: mc<=16 direct-write, 1.00x DDR!; K>512: mc<=8).
template <bool kOdd = false>
__aicore__ inline void gemv_q4_i4nz_id_grp_impl(const asckit_q4_id_params_t* id_p) {
    const uint32_t N          = id_p->N;
    const uint32_t K          = id_p->K;
    const uint32_t n_expert   = id_p->n_expert;
    const uint32_t n_used     = id_p->n_used;
    const uint32_t n_b        = id_p->n_b;
    const uint32_t total_jobs = id_p->n_tokens * n_used;
    if (N == 0u || (N % 128u) != 0u || K == 0u || (K % 512u) != 0u || K > 4096u ||
        n_expert == 0u || n_expert > 256u || total_jobs == 0u || total_jobs > 4096u) {
        return;
    }

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kHalfK    = 512u;
    constexpr uint32_t kHalfBlks = 16u;
    constexpr uint32_t kHalfU16  = (kBG * BN * 32u) / 2u;    // 16384 uint16 = 32 KB packed
    constexpr uint32_t kHalfI8   = kBG * BN * 32u;           // 32768 int8 = 32 KB per parity
    constexpr uint32_t kHalfSc   = kHalfBlks * BN;           // 2048 halfs = 4 KB
    constexpr uint32_t kTileC    = BM * BN;                  // 2048 int32
    constexpr uint32_t kRow      = kBG * BN;                 // 1024 floats
    constexpr uint32_t kAScCap   = 1024u;
    constexpr uint32_t kAccElems = 4096u;                    // 16 KB
    constexpr uint16_t nB        = BN / 16u;

    const uint32_t nTiles   = N / BN;
    const uint32_t nHalves  = K / 512u;
    const uint32_t a_stride = nHalves * kHalfBlks;
    const uint32_t mc_max   = (nHalves == 1u) ? 16u : ((nHalves <= 4u) ? 8u : 4u);
    const uint32_t kNTB_grp = (nHalves == 1u) ? nTiles : (kAccElems / (mc_max * BN));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    // UB: P(64)+Unp(64)+ScH(8)+ScF(16)+CI32(8)+CF32(8)+Acc(16)+ASc(4)+AZp(4)+Mask(0.25)+Head(0.5)+Next(8) = 200.75 KB!
    AscendC::TBuf<AscendC::TPosition::VECCALC> bP, bUnp, bScH, bScF, bCI32, bCF32, bAcc, bASc, bAZp, bMask, bHead, bNext;

    pipe.InitBuffer(bufA1, BM * 4096u);
    pipe.InitBuffer(bufB1, 2 * 2 * kHalfI8);
    pipe.InitBuffer(qA2,   2, kHalfBlks * BM * 32u);
    pipe.InitBuffer(qB2,   2, kHalfI8);
    pipe.InitBuffer(bufC,  2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bP,    2 * kHalfU16 * sizeof(uint16_t));
    pipe.InitBuffer(bUnp,  2 * kHalfU16 * sizeof(uint16_t));
    pipe.InitBuffer(bScH,  2 * kHalfSc * sizeof(half));
    pipe.InitBuffer(bScF,  2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bCI32, kHalfSc * sizeof(int32_t));
    pipe.InitBuffer(bCF32, kHalfSc * sizeof(float));
    pipe.InitBuffer(bAcc,  kAccElems * sizeof(float));
    pipe.InitBuffer(bASc,  kAScCap * sizeof(float));
    pipe.InitBuffer(bAZp,  kAScCap * sizeof(float));
    pipe.InitBuffer(bMask, 128u * sizeof(uint16_t));
    pipe.InitBuffer(bHead, 256u * sizeof(int16_t));
    pipe.InitBuffer(bNext, 4096u * sizeof(uint16_t));

    auto a1       = bufA1.Get<int8_t>();
    auto b1_0     = bufB1.Get<int8_t>()[0];
    auto b1_1     = bufB1.Get<int8_t>()[2 * kHalfI8];
    auto c_0      = bufC.Get<int32_t>()[0];
    auto c_1      = bufC.Get<int32_t>()[kBG * kTileC];
    auto ubP_0    = bP.Get<uint16_t>()[0];
    auto ubP_1    = bP.Get<uint16_t>()[kHalfU16];
    auto ubLo_u16 = bUnp.Get<uint16_t>()[0];
    auto ubHi_u16 = bUnp.Get<uint16_t>()[kHalfU16];
    auto ubUnp_i8 = bUnp.Get<int8_t>();
    auto ubScH_0  = bScH.Get<half>()[0];
    auto ubScH_1  = bScH.Get<half>()[kHalfSc];
    auto ubScF_0  = bScF.Get<float>()[0];
    auto ubScF_1  = bScF.Get<float>()[kHalfSc];
    auto ubCI32   = bCI32.Get<int32_t>();
    auto ubCF32   = bCF32.Get<float>();
    auto ubAcc    = bAcc.Get<float>();
    auto ubASc    = bASc.Get<float>();
    auto ubAZp    = bAZp.Get<float>();
    auto ubMask   = bMask.Get<uint16_t>();
    auto ubHead   = bHead.Get<int16_t>();
    auto ubNext   = bNext.Get<uint16_t>();

    // Step 1: Build linked-list buckets by expert id (burst read ids via ubCF32!).
    __ubuf__ int16_t*  pHead = (__ubuf__ int16_t*)ubHead.GetPhyAddr();
    __ubuf__ uint16_t* pNext = (__ubuf__ uint16_t*)ubNext.GetPhyAddr();
    for (uint32_t e = 0u; e < n_expert; ++e) pHead[e] = static_cast<int16_t>(-1);
    AscendC::GlobalTensor<int32_t> gIds;
    gIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(id_p->ids)), total_jobs);
    auto ubIds = ubCF32.ReinterpretCast<int32_t>();
    AscendC::Duplicate(ubAcc, 0.0f, (N < kAccElems) ? N : kAccElems);
    AscendC::PipeBarrier<PIPE_ALL>();
    const AscendC::DataCopyPadExtParams<int32_t> npi{false, 0u, 0u, 0};
    for (uint32_t j0 = 0u; j0 < total_jobs; j0 += 2048u) {
        const uint32_t jn = (total_jobs - j0 < 2048u) ? (total_jobs - j0) : 2048u;
        AscendC::DataCopyPad(ubIds, gIds[j0], AscendC::DataCopyExtParams{1u, jn * 4u, 0u, 0u, 0u}, npi);
        AscendC::PipeBarrier<PIPE_ALL>();
        __ubuf__ int32_t* pIds = (__ubuf__ int32_t*)ubIds.GetPhyAddr();
        for (uint32_t i = 0u; i < jn; ++i) {
            const uint32_t j = j0 + i;
            const int32_t eid = pIds[i];
            if (eid < 0 || static_cast<uint32_t>(eid) >= n_expert) {
                AscendC::GlobalTensor<float> gZ;
                gZ.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                    static_cast<uintptr_t>(id_p->C_f32 + static_cast<uint64_t>(j) * N * sizeof(float))), N);
                for (uint32_t off = 0u; off < N; off += kAccElems) {
                    const uint32_t cnt = (N - off < kAccElems) ? (N - off) : kAccElems;
                    AscendC::DataCopy(gZ[off], ubAcc, cnt);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                continue;
            }
            const int16_t prev = pHead[eid];
            pNext[j] = static_cast<uint16_t>(prev);
            pHead[eid] = static_cast<int16_t>(j);
        }
    }
    AscendC::Duplicate(ubMask, static_cast<uint16_t>(0x0F0Fu), 128u);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB; fp1.burstLen = 2u; fp1.srcStride = 0u; fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    float a_sc_eo[kAScCap];
    float a_zp_eo[kAScCap];
    uint16_t job_list[16];
    constexpr float kZpMul = kOdd ? 7.5f : 8.0f;

    AscendC::GlobalTensor<float> gA_all;
    gA_all.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(id_p->A_f32)),
                           static_cast<uint64_t>(id_p->n_tokens) * n_b * K);

    for (uint32_t eid = 0u; eid < n_expert; ++eid) {
        int32_t cur_j = static_cast<int32_t>(pHead[eid]);
        if (cur_j < 0) continue;

        const uint64_t qs_addr = id_p->B_qs_base + static_cast<uint64_t>(eid) * id_p->b_qs_stride;
        const uint64_t sc_addr = id_p->B_sc_base + static_cast<uint64_t>(eid) * id_p->b_sc_stride * sizeof(half);
        AscendC::GlobalTensor<uint16_t> gQs;
        AscendC::GlobalTensor<half>     gSc;
        gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(qs_addr)),
                            static_cast<uint64_t>(nTiles) * nHalves * kHalfU16);
        gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(sc_addr)),
                            static_cast<uint64_t>(nTiles) * nHalves * kHalfSc);

        while (cur_j >= 0) {
            uint32_t mc = 0u;
            while (cur_j >= 0 && mc < mc_max) {
                job_list[mc++] = static_cast<uint16_t>(cur_j);
                const uint16_t nj = pNext[cur_j];
                cur_j = (nj == 0xFFFFu) ? -1 : static_cast<int32_t>(nj);
            }
            {
                auto ubAF32 = ubScF_0[0];         // [512]
                auto ubAbs  = ubScF_0[512u];      // [512]
                auto ubAQ32 = ubScF_0[1024u];     // [512]
                auto ubIBrc = ubScF_0[1536u];     // [512]
                auto ubBrc  = ubScF_1[0];         // [128]
                auto ubInv  = ubScF_1[128u];      // [64]
                auto ubSc16 = ubScF_1[192u];      // [64]
                auto ubAF16 = ubUnp_i8.template ReinterpretCast<half>();
                auto ubAI8  = ubUnp_i8[1024u];
                auto ubANz  = ubUnp_i8[4096u];
                auto ubAmax = ubASc[0];
                auto ubASum = ubASc[64u];
                const AscendC::BrcbRepeatParams brp(1, 8);
                const AscendC::DataCopyParams dcp_brc(16, 1, 0, 3);
                const AscendC::DataCopyParams dcp_eo(8, 1, 1, 15);
                for (uint32_t kh = 0u; kh < nHalves; ++kh) {
                    AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                                       (kHalfBlks * BM * 32u) / 2u);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t m = 0u; m < mc; ++m) {
                        const uint32_t j    = job_list[m];
                        const uint32_t t    = j / n_used;
                        const uint32_t slot = j % n_used;
                        const uint32_t a_r  = t * n_b + ((n_b == 1u) ? 0u : slot);
                        AscendC::DataCopy(ubAF32, gA_all[static_cast<uint64_t>(a_r) * K + kh * kHalfK], kHalfK);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Abs(ubAbs, ubAF32, kHalfK);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kHalfBlks), 1, 1, 4,
                                                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(ubSc16, ubAmax, 1.0f / 127.0f, 64u);
                        AscendC::Maxs(ubInv, ubAmax, 1e-30f, 64u);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Duplicate(ubBrc, 127.0f, 64u);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Div(ubInv, ubBrc, ubInv, 64u);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Brcb(ubBrc, ubInv, 2, brp);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopy(ubIBrc[0],  ubBrc[0], dcp_brc);
                        AscendC::DataCopy(ubIBrc[8],  ubBrc[0], dcp_brc);
                        AscendC::DataCopy(ubIBrc[16], ubBrc[0], dcp_brc);
                        AscendC::DataCopy(ubIBrc[24], ubBrc[0], dcp_brc);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Mul(ubAF32, ubAF32, ubIBrc, kHalfK);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kHalfK);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kHalfK);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(ubAF16, ubAI8, AscendC::RoundMode::CAST_NONE, kHalfK);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(ubAQ32, ubAF16, AscendC::RoundMode::CAST_NONE, kHalfK);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::WholeReduceSum(ubASum, ubAQ32, 32, static_cast<int32_t>(kHalfBlks), 1, 1, 4);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(ubASum, ubASum, kZpMul, 64u);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopy(ubANz[m * 32u],                  ubAI8[0],   dcp_eo);
                        AscendC::DataCopy(ubANz[kBG * BM * 32u + m * 32u], ubAI8[32u], dcp_eo);
                        for (uint32_t b = 0u; b < kHalfBlks; ++b) {
                            const uint32_t eo = b & 1u, idx = b >> 1u;
                            a_sc_eo[m * a_stride + kh * kHalfBlks + eo * kBG + idx] = ubSc16.GetValue(b);
                            a_zp_eo[m * a_stride + kh * kHalfBlks + eo * kBG + idx] = ubASum.GetValue(b);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    AscendC::DataCopy(a1[kh * kHalfBlks * BM * 32u], ubANz, kHalfBlks * BM * 32u);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            const uint32_t n_sc_tot = mc * a_stride;
            for (uint32_t i = 0u; i < n_sc_tot; ++i) {
                ubASc.SetValue(i, a_sc_eo[i]);
                ubAZp.SetValue(i, a_zp_eo[i]);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            set_q4_stream_flags();
            for (uint32_t nb = 0u; nb < nTiles; nb += kNTB_grp) {
                const uint32_t nt_cnt = (nTiles - nb < kNTB_grp) ? (nTiles - nb) : kNTB_grp;
                const uint32_t batch_steps = nHalves * nt_cnt;
                if (nHalves > 1u) {
                    AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * mc * BN);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                auto a2_cur = qA2.template AllocTensor<int8_t>();
                AscendC::LoadData(a2_cur, a1[0],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
                qA2.EnQue(a2_cur);

                {
                    const uint64_t h0_idx = static_cast<uint64_t>(nb) * nHalves;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::DataCopy(ubP_0,   gQs[h0_idx * kHalfU16], kHalfU16);
                    AscendC::DataCopy(ubScH_0, gSc[h0_idx * kHalfSc],  kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    if (batch_steps > 1u) {
                        const uint32_t nkh = 1u / nt_cnt, nni = 1u % nt_cnt;
                        const uint64_t nh_idx = static_cast<uint64_t>(nb + nni) * nHalves + nkh;
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                        AscendC::DataCopy(ubP_1,   gQs[nh_idx * kHalfU16], kHalfU16);
                        AscendC::DataCopy(ubScH_1, gSc[nh_idx * kHalfSc],  kHalfSc);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    asckit::quant_vec::unpack_q4_u16_fused4<32u>(ubLo_u16, ubHi_u16, ubP_0, ubMask);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(b1_0, ubUnp_i8, 2u * kHalfI8);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
                    AscendC::Cast(ubScF_0, ubScH_0, AscendC::RoundMode::CAST_NONE, kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }

                uint32_t loaded_kh = 0u;
                a2_cur = qA2.template DeQue<int8_t>();

                for (uint32_t step = 0u; step < batch_steps; ++step) {
                    const uint32_t kh = step / nt_cnt, ni = step % nt_cnt, cur = step & 1u;
                    const event_t  ev = cur ? EVENT_ID1 : EVENT_ID0;
                    auto b1_cur  = cur ? b1_1    : b1_0;
                    auto scf_cur = cur ? ubScF_1 : ubScF_0;

                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ev);
                    {
                        auto b2_0 = qB2.template AllocTensor<int8_t>();
                        AscendC::LoadData(b2_0, b1_cur[0],
                                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                        qB2.EnQue(b2_0);
                        b2_0 = qB2.template DeQue<int8_t>();
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                        for (uint32_t i = 0u; i < kBG; ++i)
                            AscendC::Mmad(c_0[i * kTileC], a2_cur[i * BM * 32u], b2_0[i * BN * 32u], mp);
                        qB2.FreeTensor(b2_0);
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    }
                    {
                        auto b2_1 = qB2.template AllocTensor<int8_t>();
                        AscendC::LoadData(b2_1, b1_cur[kHalfI8],
                                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                        qB2.EnQue(b2_1);
                        b2_1 = qB2.template DeQue<int8_t>();
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                        AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                        for (uint32_t i = 0u; i < kBG; ++i)
                            AscendC::Mmad(c_1[i * kTileC], a2_cur[(kBG + i) * BM * 32u], b2_1[i * BN * 32u], mp);
                        qB2.FreeTensor(b2_1);
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev);

                    const bool has_next  = (step + 1u < batch_steps);
                    const uint32_t nstep = step + 1u;
                    const uint32_t nkh   = has_next ? (nstep / nt_cnt) : kh;
                    const uint32_t nxt   = nstep & 1u;
                    const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
                    const bool kh_switch = has_next && (nkh != loaded_kh);
                    if (kh_switch) {
                        qA2.FreeTensor(a2_cur);
                        auto a2_nxt = qA2.template AllocTensor<int8_t>();
                        AscendC::LoadData(a2_nxt, a1[nkh * kHalfBlks * BM * 32u],
                                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
                        qA2.EnQue(a2_nxt);
                    }
                    if (has_next) {
                        auto p_nxt   = nxt ? ubP_1   : ubP_0;
                        auto sch_nxt = nxt ? ubScH_1 : ubScH_0;
                        auto scf_nxt = nxt ? ubScF_1 : ubScF_0;
                        auto b1_nxt  = nxt ? b1_1    : b1_0;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(nev);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        asckit::quant_vec::unpack_q4_u16_fused4<32u>(ubLo_u16, ubHi_u16, p_nxt, ubMask);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(nev);
                        AscendC::DataCopy(b1_nxt, ubUnp_i8, 2u * kHalfI8);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(nev);
                        AscendC::Cast(scf_nxt, sch_nxt, AscendC::RoundMode::CAST_NONE, kHalfSc);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(nev);
                        if (step + 2u < batch_steps) {
                            const uint32_t nnstep  = step + 2u;
                            const uint32_t nnkh    = nnstep / nt_cnt, nnni = nnstep % nt_cnt;
                            const uint64_t nnh_idx = static_cast<uint64_t>(nb + nnni) * nHalves + nnkh;
                            const uint32_t nnsl    = nnstep & 1u;
                            const event_t  nnev    = nnsl ? EVENT_ID1 : EVENT_ID0;
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nnev);
                            AscendC::DataCopy(nnsl ? ubP_1 : ubP_0,     gQs[nnh_idx * kHalfU16], kHalfU16);
                            AscendC::DataCopy(nnsl ? ubScH_1 : ubScH_0, gSc[nnh_idx * kHalfSc],  kHalfSc);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nnev);
                        }
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                    if (nHalves == 1u) {
                        AscendC::Duplicate(ubAcc, 0.0f, mc * BN);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (mc >= 2u) {
                        const uint32_t nt_eff = (nHalves == 1u) ? 1u : nt_cnt;
                        const uint32_t ni_eff = (nHalves == 1u) ? 0u : ni;
                        const uint32_t n_mblk = (mc + 3u) / 4u;
                        const uint32_t n_sub  = n_mblk * 4u;
                        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
                            const uint32_t m_idx = sb / 4u;
                            const uint32_t rem   = sb % 4u;
                            const uint32_t h_idx = rem / 2u;
                            const uint32_t g_idx = rem % 2u;
                            const uint32_t ms0   = m_idx * 4u;
                            const uint32_t msc   = (mc - ms0 < 4u) ? (mc - ms0) : 4u;
                            auto lCs = (h_idx == 0u) ? c_0 : c_1;
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            AscendC::FixpipeParams<int32_t> fpmc;
                            fpmc.cburstNum = nB; fpmc.burstLen = static_cast<uint16_t>(msc * 2u);
                            fpmc.srcStride = 0u; fpmc.dstStride = BN;
                            fpmc.nz2ndParams.nz2ndEn = true; fpmc.nz2ndParams.originalNSize = BN; fpmc.nz2ndParams.ndNum = 1u;
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                AscendC::Fixpipe(ubCI32[i * msc * BN], lCs[(g_idx * 4u + i) * kTileC + ms0 * 16u], fpmc);
                            }
                            if (sb + 1u == n_sub) {
                                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                            AscendC::Cast(ubCF32, ubCI32, AscendC::RoundMode::CAST_NONE, msc * 512u);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            AscendC::PipeBarrier<PIPE_V>();
                            q4_epilogue_mc_g4(ubCF32, scf_cur[h_idx * kRow + g_idx * 512u], ubASc, ubAZp, ubAcc,
                                              msc, ms0, nt_eff, ni_eff,
                                              a_stride, kh * kHalfBlks + h_idx * kBG + g_idx * 4u);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    } else {
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        for (uint32_t i = 0u; i < kBG; ++i) {
                            AscendC::Fixpipe(ubCI32[i * BN],        c_0[i * kTileC], fp1);
                            AscendC::Fixpipe(ubCI32[kRow + i * BN], c_1[i * kTileC], fp1);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                        AscendC::Cast(ubCF32, ubCI32, AscendC::RoundMode::CAST_NONE, kHalfSc);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        AscendC::PipeBarrier<PIPE_V>();
                        const uint32_t ao = (nHalves == 1u) ? 0u : (ni * BN);
                        q4_epilogue_1row(ubCF32, scf_cur, ubASc, ubAZp, kh * kHalfBlks, ubAcc, ao);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (nHalves == 1u) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                        for (uint32_t m = 0u; m < mc; ++m) {
                            const uint64_t ca = id_p->C_f32 + static_cast<uint64_t>(job_list[m]) * N * sizeof(float);
                            AscendC::GlobalTensor<float> gCr;
                            gCr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(ca)), N);
                            AscendC::DataCopy(gCr[(nb + ni) * BN], ubAcc[m * BN], BN);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    }
                    if (kh_switch) {
                        a2_cur = qA2.template DeQue<int8_t>();
                        loaded_kh = nkh;
                    }
                }
                qA2.FreeTensor(a2_cur);
                if (nHalves > 1u) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    for (uint32_t m = 0u; m < mc; ++m) {
                        const uint64_t ca = id_p->C_f32 + static_cast<uint64_t>(job_list[m]) * N * sizeof(float);
                        AscendC::GlobalTensor<float> gCr;
                        gCr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(ca)), N);
                        AscendC::DataCopy(gCr[nb * BN], ubAcc[m * nt_cnt * BN], nt_cnt * BN);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                }
            }
            wait_q4_stream_flags();
        }
    }
}

extern "C" __global__ __aicore__ void asckit_k_gemv_q4_0_i4nz(asckit_quant_gemm_params_t p) {
    if (p.M == 0u || p.M > 16u) return;
    if (p.M > 1u) {
        gemm_q4_0_i4nz_m16_impl(p);
        return;
    }
    asckit_q4_multi_params_t mp{};
    mp.A_f32    = p.A;
    mp.B_qs[0]  = p.B_qs;
    mp.B_sc[0]  = p.B_scales;
    mp.C_f32[0] = p.C;
    mp.N[0]     = p.N;
    mp.K        = p.K;
    mp.n_mats   = 1u;
    gemv_q4_i4nz_dispatch_impl(&mp, nullptr);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_q4_0_i4nz_multi(asckit_q4_multi_params_t p) {
    gemv_q4_i4nz_dispatch_impl(&p, nullptr);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_q4_0_i4nz_id(asckit_q4_id_params_t p) {
    const uint32_t tj = p.n_tokens * p.n_used;
    if (tj > 256u && tj <= 4096u && p.n_expert > 0u && p.n_expert <= 256u && p.K <= 4096u) {
        gemv_q4_i4nz_id_grp_impl<false>(&p);
        return;
    }
    gemv_q4_i4nz_dispatch_impl<false>(nullptr, &p);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_q4_odd_i4nz_id(asckit_q4_id_params_t p) {
    const uint32_t tj = p.n_tokens * p.n_used;
    if (tj > 256u && tj <= 4096u && p.n_expert > 0u && p.n_expert <= 256u && p.K <= 4096u) {
        gemv_q4_i4nz_id_grp_impl<true>(&p);
        return;
    }
    gemv_q4_i4nz_dispatch_impl<true>(nullptr, &p);
}

// Triple-buffered (MTE2 || V || MTE3) pure-vector dequant: Q4_0 i4nz-slab1024 -> FP16 NZ128-slab1024!
extern "C" __global__ __aicore__ void asckit_k_dequant_q4_0_i4nz_to_f16(
    GM_ADDR qs_i4nz, GM_ADDR scales_nz, GM_ADDR dst_f16_nz, uint64_t n_blocks) {
    if (n_blocks == 0u) return;

    constexpr uint32_t kPairs     = 2u;
    constexpr uint32_t kHalfBlks  = 8u;
    constexpr uint32_t kTileU16   = (kPairs * 128u * 32u) / 2u;  // 4096 uint16 = 8 KB packed
    constexpr uint32_t kParityEl  = kPairs * 128u * 32u;         // 8192 elems (2 blocks)
    constexpr uint32_t kOutElems  = 2u * kParityEl;              // 16384 halfs = 32 KB
    constexpr uint32_t kScPerHalf = kPairs * 128u;               // 256 halfs

    const uint64_t n_halves = n_blocks / (kHalfBlks * 2u * 128u);

    AscendC::GlobalTensor<uint16_t> gQs;
    AscendC::GlobalTensor<half>     gSc, gDst;
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(qs_i4nz), n_blocks * 8u);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scales_nz), n_blocks);
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dst_f16_nz), n_blocks * 32u);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2>  qQs, qSc;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qDst;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bUnp, bSc32, bTmp, bMask;

    // UB: 2*8(qQs) + 2*1(qSc) + 2*32(qDst) + 16(unp) + 16(sc32) + 16(tmp) + 0.25 = 130.25 KB <= 248 KB!
    // Uses 4x-unrolled vsldb(blkStride=2) full-width 256B split -> 32 KB contiguous GM burst!
    pipe.InitBuffer(qQs,   2, kTileU16 * sizeof(uint16_t));
    pipe.InitBuffer(qSc,   2, 2u * kScPerHalf * sizeof(half));
    pipe.InitBuffer(qDst,  2, kOutElems * sizeof(half));
    pipe.InitBuffer(bUnp,  2u * kTileU16 * sizeof(uint16_t));
    pipe.InitBuffer(bSc32, kParityEl * sizeof(half));
    pipe.InitBuffer(bTmp,  kParityEl * sizeof(half));
    pipe.InitBuffer(bMask, 128u * sizeof(uint16_t));

    auto ubLo_u16 = bUnp.Get<uint16_t>()[0];
    auto ubHi_u16 = bUnp.Get<uint16_t>()[kTileU16];
    auto ubLo_i8  = bUnp.Get<int8_t>()[0];
    auto ubHi_i8  = bUnp.Get<int8_t>()[kParityEl];
    auto ubSc32   = bSc32.Get<half>();
    auto ubTmp    = bTmp.Get<half>();
    auto ubTmp_u16 = bTmp.Get<uint16_t>();
    auto ubMask   = bMask.Get<uint16_t>();

    AscendC::Duplicate(ubMask, static_cast<uint16_t>(0x0F0Fu), 128u);
    AscendC::PipeBarrier<PIPE_V>();

    const AscendC::BrcbRepeatParams brcb_p(2, 16);

    for (uint64_t h = 0u; h < n_halves; ++h) {
        const uint64_t h_qs_base  = h * (4u * kTileU16);
        const uint64_t h_sc_base  = h * (2u * 1024u);
        const uint64_t h_dst_base = h * (4u * kOutElems);

        for (uint32_t c = 0u; c < 4u; ++c) {
            auto lQs = qQs.AllocTensor<uint16_t>();
            auto lSc = qSc.AllocTensor<half>();
            AscendC::DataCopy(lQs, gQs[h_qs_base + c * kTileU16], kTileU16);
            AscendC::DataCopy(lSc[0],          gSc[h_sc_base + c * kScPerHalf],         kScPerHalf);
            AscendC::DataCopy(lSc[kScPerHalf], gSc[h_sc_base + 1024u + c * kScPerHalf], kScPerHalf);
            qQs.EnQue(lQs);
            qSc.EnQue(lSc);

            lQs = qQs.DeQue<uint16_t>();
            lSc = qSc.DeQue<half>();
            auto lDst = qDst.AllocTensor<half>();
            auto lDst_u16 = lDst.template ReinterpretCast<uint16_t>();

            asckit::quant_vec::unpack_q4_u16_fused4<8u>(ubLo_u16, ubHi_u16, lQs, ubMask);
            qQs.FreeTensor(lQs);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(ubTmp, ubLo_i8, AscendC::RoundMode::CAST_NONE, kParityEl);
            AscendC::Brcb(ubSc32[0],  lSc[0], static_cast<uint8_t>(kScPerHalf / 8u), brcb_p);
            AscendC::Brcb(ubSc32[16], lSc[0], static_cast<uint8_t>(kScPerHalf / 8u), brcb_p);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(ubTmp, ubTmp, static_cast<half>(-8.0f), kParityEl);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubTmp, ubTmp, ubSc32, kParityEl);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t bp = 0u; bp < kPairs; ++bp) {
                const uint32_t dst_o = (2u * bp) * 4096u;
                asckit::quant_vec::split_128x32_to_2x128x16_u16(lDst_u16[dst_o], lDst_u16[dst_o + 2048u], ubTmp_u16[bp * 4096u]);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(ubTmp, ubHi_i8, AscendC::RoundMode::CAST_NONE, kParityEl);
            AscendC::Brcb(ubSc32[0],  lSc[kScPerHalf], static_cast<uint8_t>(kScPerHalf / 8u), brcb_p);
            AscendC::Brcb(ubSc32[16], lSc[kScPerHalf], static_cast<uint8_t>(kScPerHalf / 8u), brcb_p);
            qSc.FreeTensor(lSc);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(ubTmp, ubTmp, static_cast<half>(-8.0f), kParityEl);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubTmp, ubTmp, ubSc32, kParityEl);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t bp = 0u; bp < kPairs; ++bp) {
                const uint32_t dst_o = (2u * bp + 1u) * 4096u;
                asckit::quant_vec::split_128x32_to_2x128x16_u16(lDst_u16[dst_o], lDst_u16[dst_o + 2048u], ubTmp_u16[bp * 4096u]);
            }

            qDst.EnQue(lDst);
            lDst = qDst.DeQue<half>();
            AscendC::DataCopy(gDst[h_dst_base + c * kOutElems], lDst, kOutElems);
            qDst.FreeTensor(lDst);
        }
    }
}

}  // namespace
