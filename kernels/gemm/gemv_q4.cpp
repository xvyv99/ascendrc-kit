#include "kernel_operator.h"
#include "abi_params.h"

namespace {

// 4x-unrolled single-pass fused Q4 nibble unpack via dav-m300 vector intrinsics:
//   Reads packed pS ONCE, hoists 0x0F0F mask in a vector register, writes lo (even) and hi (odd)
//   uint16 streams with ZERO mem_bar, ZERO PipeBarrier, and ZERO 32 KB mask tensor!
template <uint16_t NUM_GROUPS_OF_4>
__aicore__ inline void unpack_q4_u16_fused4(
    const AscendC::LocalTensor<uint16_t>& ubLo,
    const AscendC::LocalTensor<uint16_t>& ubHi,
    const AscendC::LocalTensor<uint16_t>& ubSrc,
    const AscendC::LocalTensor<uint16_t>& ubMask128) {
    __ubuf__ uint16_t* pLo = (__ubuf__ uint16_t*)ubLo.GetPhyAddr();
    __ubuf__ uint16_t* pHi = (__ubuf__ uint16_t*)ubHi.GetPhyAddr();
    __ubuf__ uint16_t* pS  = (__ubuf__ uint16_t*)ubSrc.GetPhyAddr();
    __ubuf__ uint16_t* pM  = (__ubuf__ uint16_t*)ubMask128.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u16 vM, s0, s1, s2, s3, l0, l1, l2, l3, h0, h1, h2, h3;
        uint32_t sreg = 128u;
        vector_bool preg = plt_b16(sreg, POST_UPDATE);
        vlds(vM, pM, 0, NORM);
        for (uint16_t j = 0; j < NUM_GROUPS_OF_4; ++j) {
            const uint32_t r = static_cast<uint32_t>(j) * 512u;
            vlds(s0, pS, r,         NORM);
            vlds(s1, pS, r + 128u,  NORM);
            vlds(s2, pS, r + 256u,  NORM);
            vlds(s3, pS, r + 384u,  NORM);
            vand(l0, s0, vM, preg, MODE_ZEROING);
            vand(l1, s1, vM, preg, MODE_ZEROING);
            vand(l2, s2, vM, preg, MODE_ZEROING);
            vand(l3, s3, vM, preg, MODE_ZEROING);
            vshrs(h0, s0, (int16_t)4, preg, MODE_ZEROING);
            vshrs(h1, s1, (int16_t)4, preg, MODE_ZEROING);
            vshrs(h2, s2, (int16_t)4, preg, MODE_ZEROING);
            vshrs(h3, s3, (int16_t)4, preg, MODE_ZEROING);
            vand(h0, h0, vM, preg, MODE_ZEROING);
            vand(h1, h1, vM, preg, MODE_ZEROING);
            vand(h2, h2, vM, preg, MODE_ZEROING);
            vand(h3, h3, vM, preg, MODE_ZEROING);
            vsts(l0, pLo, r,        NORM_B16, preg);
            vsts(l1, pLo, r + 128u, NORM_B16, preg);
            vsts(l2, pLo, r + 256u, NORM_B16, preg);
            vsts(l3, pLo, r + 384u, NORM_B16, preg);
            vsts(h0, pHi, r,        NORM_B16, preg);
            vsts(h1, pHi, r + 128u, NORM_B16, preg);
            vsts(h2, pHi, r + 256u, NORM_B16, preg);
            vsts(h3, pHi, r + 384u, NORM_B16, preg);
        }
    }
}

// Shared 4-engine overlapped Q4_0 i4nz-slab1024 -> int8 C0=32 GEMV for 1..4 matrices sharing A[0..K-1].
// Quantizes A into L1 ONCE and streams all weight matrices back-to-back in ONE kernel launch!
__aicore__ inline void gemv_q4_i4nz_multi_impl(const asckit_q4_multi_params_t& mp_in) {
    const uint32_t K = mp_in.K;
    const uint32_t n_mats = mp_in.n_mats;
    if (n_mats == 0u || n_mats > 4u || K == 0u || (K % 1024u) != 0u || K > 8192u) {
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

    const uint32_t nSlabs  = K / kSlab;
    const uint32_t nHalves = nSlabs * 2u;

    AscendC::GlobalTensor<float> gA;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(mp_in.A_f32)), K);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;

    AscendC::TBuf<AscendC::TPosition::VECCALC> bP, bUnp, bScH, bScF, bAScBrcb, bZpBrcb;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bCI32, bCF32, bAcc, bASc, bMask;

    // L1: 128(A1) + 128(B1[2]) = 256 KB << 1 MB.
    // L0: 16(A2[2]) + 64(B2[2]) + 128(CO1[2]).
    // UB: 64(P[2]) + 64(Unp) + 8(ScH[2]) + 16(ScF[2]) + 16(ASc[2]) + 16(Zp[2]) + 8(CI32) + 8(CF32) + 16(Acc[32]) + 1 = 217 KB <= 248 KB.
    pipe.InitBuffer(bufA1,    BM * 8192u * sizeof(int8_t));
    pipe.InitBuffer(bufB1,    2 * 2 * kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(qA2,      2, kHalfBlks * BM * 32u * sizeof(int8_t));
    pipe.InitBuffer(qB2,      2, kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(bufC,     2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bP,       2 * kHalfU16 * sizeof(uint16_t));
    pipe.InitBuffer(bUnp,     2 * kHalfU16 * sizeof(uint16_t));
    pipe.InitBuffer(bScH,     2 * kHalfSc * sizeof(half));
    pipe.InitBuffer(bScF,     2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bAScBrcb, 2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bZpBrcb,  2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bCI32,    kHalfSc * sizeof(int32_t));
    pipe.InitBuffer(bCF32,    kHalfSc * sizeof(float));
    pipe.InitBuffer(bAcc,     kNTB * BN * sizeof(float));
    pipe.InitBuffer(bASc,     128u * sizeof(float));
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
    auto ubAScBrcb_0 = bAScBrcb.Get<float>()[0];
    auto ubAScBrcb_1 = bAScBrcb.Get<float>()[kHalfSc];
    auto ubZpBrcb_0  = bZpBrcb.Get<float>()[0];
    auto ubZpBrcb_1  = bZpBrcb.Get<float>()[kHalfSc];
    auto ubCI32    = bCI32.Get<int32_t>();
    auto ubCF32    = bCF32.Get<float>();
    auto ubAcc     = bAcc.Get<float>();
    auto ubASc     = bASc.Get<float>();
    auto ubMask    = bMask.Get<uint16_t>();

    float a_sc_eo[256];
    float a_zp_eo[256];

    // Prologue: quantize A[0..K-1] into L1 in exact (kh, [even8, odd8]) order!
    {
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
            AscendC::DataCopy(ubAF32, gA[kh * kHalfK], kHalfK);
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
                a_zp_eo[kh * kHalfBlks + eo * kBG + idx] = 8.0f * ubASum.GetValue(b);
                AscendC::DataCopy(ubANz[(eo * kBG + idx) * BM * 32u], ubAI8[b * 32u], 32u);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(a1[kh * kHalfBlks * BM * 32u], ubANz, kHalfBlks * BM * 32u);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    AscendC::Duplicate(ubMask, static_cast<uint16_t>(0x0F0Fu), 128u);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB;
    fp1.burstLen  = 2u;   // row 0 only (16 i32 * 4B = 64B)
    fp1.srcStride = 0u;
    fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    for (uint32_t mat = 0u; mat < n_mats; ++mat) {
        const uint32_t N = mp_in.N[mat];
        if (N == 0u || (N % 128u) != 0u) continue;
        const uint32_t nTiles       = N / BN;
        const uint64_t total_halves = static_cast<uint64_t>(nTiles) * nHalves;
        AscendC::GlobalTensor<uint16_t> gQs;
        AscendC::GlobalTensor<half>     gSc;
        AscendC::GlobalTensor<float>    gC;
        gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(mp_in.B_qs[mat])),
                            total_halves * kHalfU16);
        gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(mp_in.B_sc[mat])),
                            total_halves * kHalfSc);
        gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(mp_in.C_f32[mat])), N);

    for (uint32_t nb = 0u; nb < nTiles; nb += kNTB) {
        const uint32_t nt_cnt = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
        const uint32_t batch_steps = nHalves * nt_cnt;

        AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * BN);
        AscendC::PipeBarrier<PIPE_V>();

        // Prologue: prefetch step 0 & unpack step 0 into b1_0 + load a2_cur via qA2 for kh=0!
        auto a2_cur = qA2.template AllocTensor<int8_t>();
        AscendC::LoadData(a2_cur, a1[0],
                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
        qA2.EnQue(a2_cur);
        for (uint32_t i = 0u; i < kHalfBlks; ++i) {
            AscendC::Duplicate(ubAScBrcb_0[i * BN], a_sc_eo[i], BN);
            AscendC::Duplicate(ubZpBrcb_0[i * BN],  a_zp_eo[i], BN);
        }
        AscendC::PipeBarrier<PIPE_V>();

        {
            const uint64_t h0_idx = static_cast<uint64_t>(nb) * nHalves;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(ubP_0,   gQs[h0_idx * kHalfU16], kHalfU16);
            AscendC::DataCopy(ubScH_0, gSc[h0_idx * kHalfSc],  kHalfSc);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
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
            unpack_q4_u16_fused4<32u>(ubLo_u16, ubHi_u16, ubP_0, ubMask);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
            AscendC::DataCopy(b1_0, ubUnp_i8, 2u * kHalfI8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
            AscendC::Cast(ubScF_0, ubScH_0, AscendC::RoundMode::CAST_NONE, kHalfSc);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubScF_0, ubScF_0, ubAScBrcb_0, kHalfSc);
            AscendC::PipeBarrier<PIPE_V>();
        }

        uint32_t loaded_kh = 0u;
        a2_cur = qA2.template DeQue<int8_t>();

        for (uint32_t step = 0u; step < batch_steps; ++step) {
            const uint32_t kh  = step / nt_cnt;
            const uint32_t ni  = step % nt_cnt;
            const uint32_t cur = step & 1u;
            const uint32_t aslot = kh & 1u;
            const event_t  ev  = cur ? EVENT_ID1 : EVENT_ID0;
            auto b1_cur  = cur ? b1_1    : b1_0;
            auto scf_cur = cur ? ubScF_1 : ubScF_0;
            auto zp_cur  = aslot ? ubZpBrcb_1 : ubZpBrcb_0;
            auto acc_t   = ubAcc[ni * BN];

            // 1. Issue BOTH eo=0 AND eo=1 Cube MMADs (16x Mmad -> 64 KB compute) immediately!
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ev);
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
            const uint32_t naslot = nkh & 1u;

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
                auto asc_nxt = naslot ? ubAScBrcb_1 : ubAScBrcb_0;
                auto zp_nxt  = naslot ? ubZpBrcb_1  : ubZpBrcb_0;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(nev);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                unpack_q4_u16_fused4<32u>(ubLo_u16, ubHi_u16, p_nxt, ubMask);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(nev);
                AscendC::DataCopy(b1_nxt, ubUnp_i8, 2u * kHalfI8);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(nev);

                AscendC::Cast(scf_nxt, sch_nxt, AscendC::RoundMode::CAST_NONE, kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(nev);
                if (kh_switch) {
                    for (uint32_t i = 0u; i < kHalfBlks; ++i) {
                        AscendC::Duplicate(asc_nxt[i * BN], a_sc_eo[nkh * kHalfBlks + i], BN);
                        AscendC::Duplicate(zp_nxt[i * BN],  a_zp_eo[nkh * kHalfBlks + i], BN);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(scf_nxt, scf_nxt, asc_nxt, kHalfSc);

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
            AscendC::Sub(ubCF32, ubCF32, zp_cur, kHalfSc);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubCF32, ubCF32, scf_cur, kHalfSc);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[1024u], 1024u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u],  512u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u],  256u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[128u],  128u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(acc_t,     acc_t,     ubCF32[0],     128u);

            if (kh_switch) {
                a2_cur = qA2.template DeQue<int8_t>();
                loaded_kh = nkh;
            }
        }
        qA2.FreeTensor(a2_cur);

        // Single contiguous burst write (up to 16 KB) per nb batch!
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopy(gC[nb * BN], ubAcc, nt_cnt * BN);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    }
    }  // for (mat)

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_q4_0_i4nz(asckit_q8_gemm_params_t p) {
    if (p.M != 1u) return;
    asckit_q4_multi_params_t mp{};
    mp.A_f32   = p.A_f32;
    mp.B_qs[0] = p.B_qs_i8;
    mp.B_sc[0] = p.B_scales_f16;
    mp.C_f32[0]= p.C_f32;
    mp.N[0]    = p.N;
    mp.K       = p.K;
    mp.n_mats  = 1u;
    gemv_q4_i4nz_multi_impl(mp);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_q4_0_i4nz_multi(asckit_q4_multi_params_t p) {
    gemv_q4_i4nz_multi_impl(p);
}

// 4x-unrolled full-width 256B split: [128, 32] -> [2, 128, 16] half/uint16 via dav-m300 vsldb(blkStride=2)!
// 8x fewer instructions than Adds(mask=16), ZERO PipeBarrier, writes 4 KB contiguous for full-speed MTE3!
__aicore__ inline void split_128x32_to_2x128x16_u16(
    const AscendC::LocalTensor<uint16_t>& ubDstLo,
    const AscendC::LocalTensor<uint16_t>& ubDstHi,
    const AscendC::LocalTensor<uint16_t>& ubSrc) {
    __ubuf__ uint16_t* pLo = (__ubuf__ uint16_t*)ubDstLo.GetPhyAddr();
    __ubuf__ uint16_t* pHi = (__ubuf__ uint16_t*)ubDstHi.GetPhyAddr();
    __ubuf__ uint16_t* pS  = (__ubuf__ uint16_t*)ubSrc.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u16 l0, l1, l2, l3, h0, h1, h2, h3;
        vector_bool preg = pset_b16(PAT_ALL);
        uint32_t sc = (2u << 16);
        for (uint16_t j = 0; j < 4u; ++j) {
            const uint32_t os = static_cast<uint32_t>(j) * 1024u;
            const uint32_t od = static_cast<uint32_t>(j) * 512u;
            vsldb(l0, pS + os,         sc, preg);
            vsldb(l1, pS + os + 256u,  sc, preg);
            vsldb(l2, pS + os + 512u,  sc, preg);
            vsldb(l3, pS + os + 768u,  sc, preg);
            vsldb(h0, pS + os + 16u,   sc, preg);
            vsldb(h1, pS + os + 272u,  sc, preg);
            vsldb(h2, pS + os + 528u,  sc, preg);
            vsldb(h3, pS + os + 784u,  sc, preg);
            vsts(l0, pLo, od,         NORM_B16, preg);
            vsts(l1, pLo, od + 128u,  NORM_B16, preg);
            vsts(l2, pLo, od + 256u,  NORM_B16, preg);
            vsts(l3, pLo, od + 384u,  NORM_B16, preg);
            vsts(h0, pHi, od,         NORM_B16, preg);
            vsts(h1, pHi, od + 128u,  NORM_B16, preg);
            vsts(h2, pHi, od + 256u,  NORM_B16, preg);
            vsts(h3, pHi, od + 384u,  NORM_B16, preg);
        }
    }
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

            unpack_q4_u16_fused4<8u>(ubLo_u16, ubHi_u16, lQs, ubMask);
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
                split_128x32_to_2x128x16_u16(lDst_u16[dst_o], lDst_u16[dst_o + 2048u], ubTmp_u16[bp * 4096u]);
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
                split_128x32_to_2x128x16_u16(lDst_u16[dst_o], lDst_u16[dst_o + 2048u], ubTmp_u16[bp * 4096u]);
            }

            qDst.EnQue(lDst);
            lDst = qDst.DeQue<half>();
            AscendC::DataCopy(gDst[h_dst_base + c * kOutElems], lDst, kOutElems);
            qDst.FreeTensor(lDst);
        }
    }
}

}  // namespace
