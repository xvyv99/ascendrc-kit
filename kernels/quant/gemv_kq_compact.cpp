#include "kernel_operator.h"
#include "abi_params.h"
#include "quant_vec.h"

namespace {

// Single-pass Q5_K compact unpack using 64 B 16-entry u32 LUT (0.88 us / 64KB half, fastest on dav-m300!).
__aicore__ inline void unpack_q5k_compact_slab512(
    const AscendC::LocalTensor<uint16_t>& ubP_q4,
    const AscendC::LocalTensor<uint32_t>& ubP_qh,
    const AscendC::LocalTensor<uint16_t>& ubLo_u16,
    const AscendC::LocalTensor<uint16_t>& ubHi_u16,
    const AscendC::LocalTensor<uint32_t>& ubLut) {
    __ubuf__ uint32_t* pQ4 = (__ubuf__ uint32_t*)ubP_q4.GetPhyAddr();
    __ubuf__ uint32_t* pQh = (__ubuf__ uint32_t*)ubP_qh.GetPhyAddr();
    __ubuf__ uint32_t* pLo = (__ubuf__ uint32_t*)ubLo_u16.GetPhyAddr();
    __ubuf__ uint32_t* pHi = (__ubuf__ uint32_t*)ubHi_u16.GetPhyAddr();
    __ubuf__ uint32_t* pL  = (__ubuf__ uint32_t*)ubLut.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u32 vqh, vq4, vlo, vhi, vm0f, vm0f4;
        vector_bool p32 = pset_b32(PAT_ALL);
        vdup(vm0f,  0x0Fu,       p32, MODE_ZEROING);
        vdup(vm0f4, 0x0F0F0F0Fu, p32, MODE_ZEROING);
        for (uint16_t c = 0u; c < 2048u; c += 64u) {
            vlds(vqh, pQh, c, NORM);
            #pragma unroll
            for (uint16_t l = 0u; l < 4u; ++l) {
                vector_u32 ne, no, be, bo;
                if (l == 0u) {
                    vand(ne, vqh, vm0f, p32);
                    vshrs(no, vqh, static_cast<int16_t>(4), p32, MODE_ZEROING);
                    vand(no, no, vm0f, p32);
                } else {
                    vshrs(ne, vqh, static_cast<int16_t>(l * 8u), p32, MODE_ZEROING);
                    vand(ne, ne, vm0f, p32);
                    vshrs(no, vqh, static_cast<int16_t>(l * 8u + 4u), p32, MODE_ZEROING);
                    vand(no, no, vm0f, p32);
                }
                const uint16_t wo = c * 4u + l * 64u;
                vlds(vq4, pQ4, wo, NORM);
                vand(vlo, vq4, vm0f4, p32);
                vshrs(vhi, vq4, static_cast<int16_t>(4), p32, MODE_ZEROING);
                vand(vhi, vhi, vm0f4, p32);
                vgather2(be, pL, ne, p32);
                vgather2(bo, pL, no, p32);
                vor(vlo, vlo, be, p32);
                vor(vhi, vhi, bo, p32);
                vsts(vlo, pLo, wo, NORM_B32, p32);
                vsts(vhi, pHi, wo, NORM_B32, p32);
            }
        }
    }
}

// Split-parity Q6_K compact unpack (32 KB half at a time -> overlaps MTE3(ubLo->b1) with unpack(ubHi)!).
// 1 KB 256-entry u32 LUT + 2-op carry-free ((q6 + 0x60) ^ 0x80 -> exact [-32..+31]).
__aicore__ inline void unpack_q6k_compact_half_even(
    const AscendC::LocalTensor<uint16_t>& ubP_q4,
    const AscendC::LocalTensor<uint32_t>& ubP_qh,
    const AscendC::LocalTensor<uint16_t>& ubDst_u16,
    const AscendC::LocalTensor<uint32_t>& ubLut) {
    __ubuf__ uint32_t* pQ4  = (__ubuf__ uint32_t*)ubP_q4.GetPhyAddr();
    __ubuf__ uint32_t* pQh  = (__ubuf__ uint32_t*)ubP_qh.GetPhyAddr();
    __ubuf__ uint32_t* pDst = (__ubuf__ uint32_t*)ubDst_u16.GetPhyAddr();
    __ubuf__ uint32_t* pL   = (__ubuf__ uint32_t*)ubLut.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u32 vqh, vq4, v, vmff, vm0f4, v60, v80;
        vector_bool p32 = pset_b32(PAT_ALL);
        vdup(vmff,  0xFFu,       p32, MODE_ZEROING);
        vdup(vm0f4, 0x0F0F0F0Fu, p32, MODE_ZEROING);
        vdup(v60,   0x60606060u, p32, MODE_ZEROING);
        vdup(v80,   0x80808080u, p32, MODE_ZEROING);
        for (uint16_t c = 0u; c < 2048u; c += 64u) {
            vlds(vqh, pQh, c, NORM);
            #pragma unroll
            for (uint16_t l = 0u; l < 4u; ++l) {
                vector_u32 h, hb;
                if (l == 0u) {
                    vand(h, vqh, vmff, p32);
                } else {
                    vshrs(h, vqh, static_cast<int16_t>(l * 8u), p32, MODE_ZEROING);
                    vand(h, h, vmff, p32);
                }
                const uint16_t wo = c * 4u + l * 64u;
                vlds(vq4, pQ4, wo, NORM);
                vand(v, vq4, vm0f4, p32);
                vgather2(hb, pL, h, p32);
                vor(v, v, hb, p32);
                vadd(v, v, v60, p32);
                vxor(v, v, v80, p32);
                vsts(v, pDst, wo, NORM_B32, p32);
            }
        }
    }
}

__aicore__ inline void unpack_q6k_compact_half_odd(
    const AscendC::LocalTensor<uint16_t>& ubP_q4,
    const AscendC::LocalTensor<uint32_t>& ubP_qh,
    const AscendC::LocalTensor<uint16_t>& ubDst_u16,
    const AscendC::LocalTensor<uint32_t>& ubLut) {
    __ubuf__ uint32_t* pQ4  = (__ubuf__ uint32_t*)ubP_q4.GetPhyAddr();
    __ubuf__ uint32_t* pQh  = (__ubuf__ uint32_t*)ubP_qh.GetPhyAddr();
    __ubuf__ uint32_t* pDst = (__ubuf__ uint32_t*)ubDst_u16.GetPhyAddr();
    __ubuf__ uint32_t* pL   = (__ubuf__ uint32_t*)ubLut.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u32 vqh, vq4, v, vmff, vm0f4, v60, v80;
        vector_bool p32 = pset_b32(PAT_ALL);
        vdup(vmff,  0xFFu,       p32, MODE_ZEROING);
        vdup(vm0f4, 0x0F0F0F0Fu, p32, MODE_ZEROING);
        vdup(v60,   0x60606060u, p32, MODE_ZEROING);
        vdup(v80,   0x80808080u, p32, MODE_ZEROING);
        for (uint16_t c = 0u; c < 2048u; c += 64u) {
            vlds(vqh, pQh, c, NORM);
            #pragma unroll
            for (uint16_t l = 0u; l < 4u; ++l) {
                vector_u32 h, hb;
                if (l == 0u) {
                    vand(h, vqh, vmff, p32);
                } else {
                    vshrs(h, vqh, static_cast<int16_t>(l * 8u), p32, MODE_ZEROING);
                    vand(h, h, vmff, p32);
                }
                const uint16_t wo = c * 4u + l * 64u;
                vlds(vq4, pQ4, wo, NORM);
                vshrs(v, vq4, static_cast<int16_t>(4), p32, MODE_ZEROING);
                vand(v, v, vm0f4, p32);
                vgather2(hb, pL, h, p32);
                vor(v, v, hb, p32);
                vadd(v, v, v60, p32);
                vxor(v, v, v80, p32);
                vsts(v, pDst, wo, NORM_B32, p32);
            }
        }
    }
}

__aicore__ inline void set_kq_stream_flags() {
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
}

__aicore__ inline void wait_kq_stream_flags() {
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

// ============================================================================
// 1. Lossless Q5_K compact GEMV (48 KB/half = 0.75 B/w, -33.3% DDR & RAM vs i8nz!)
//    4-engine overlapped pipeline (same engine model as gemv_q4.cpp), batched ubAcc!
// ============================================================================
__aicore__ inline void gemv_q5k_compact_impl(const asckit_quant_affine_params_t& p) {
    const uint32_t N = p.N, K = p.K;
    if (N == 0u || (N % 128u) != 0u || K == 0u || (K % 512u) != 0u || K > 4096u) return;

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kHalfK    = 512u;
    constexpr uint32_t kHalfBlks = 16u;
    constexpr uint32_t kHalfQsB  = 40960u;                 // 32 KB q4 + 8 KB qh
    constexpr uint32_t kHalfU16  = kHalfQsB / 2u;          // 20480 u16
    constexpr uint32_t kHalfI8   = kBG * BN * 32u;         // 32768 int8
    constexpr uint32_t kHalfSc   = kHalfBlks * BN;         // 2048 halfs (4 KB)
    constexpr uint32_t kTileC    = BM * BN;                // 2048 int32
    constexpr uint32_t kRow      = kBG * BN;               // 1024 floats
    constexpr uint32_t kNTB      = 16u;                    // 8 KB ubAcc
    constexpr uint16_t nB        = BN / 16u;

    const uint32_t nTiles  = N / BN;
    const uint32_t nHalves = K / 512u;

    AscendC::GlobalTensor<float>    gA, gC;
    AscendC::GlobalTensor<uint16_t> gQs;
    AscendC::GlobalTensor<half>     gSc, gMn;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(p.B_qs)),
                        static_cast<uint64_t>(nTiles) * nHalves * kHalfU16);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)),
                        static_cast<uint64_t>(nTiles) * nHalves * kHalfSc);
    gMn.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_mins)),
                        static_cast<uint64_t>(nTiles) * nHalves * kHalfSc);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    // UB: P(80) + Unp(64) + ScH(8) + MnH(8) + ScF(16) + MnF(16) + AScB(8) + ASumB(8) + CI32(8) + CF32(8) + Acc(8) + ASc(1) + Mask(0.25) = 233.25 KB!
    AscendC::TBuf<AscendC::TPosition::VECCALC> bP, bUnp, bScH, bMnH, bScF, bMnF, bAScB, bASumB, bCI32, bCF32, bAcc, bASc, bMask;

    pipe.InitBuffer(bufA1,  BM * 4096u * sizeof(int8_t));
    pipe.InitBuffer(bufB1,  2 * 2 * kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(qA2,    2, kHalfBlks * BM * 32u * sizeof(int8_t));
    pipe.InitBuffer(qB2,    2, kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(bufC,   2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bP,     2 * kHalfU16 * sizeof(uint16_t));
    pipe.InitBuffer(bUnp,   2 * kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(bScH,   2 * kHalfSc * sizeof(half));
    pipe.InitBuffer(bMnH,   2 * kHalfSc * sizeof(half));
    pipe.InitBuffer(bScF,   2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bMnF,   2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bAScB,  kHalfSc * sizeof(float));
    pipe.InitBuffer(bASumB, kHalfSc * sizeof(float));
    pipe.InitBuffer(bCI32,  kHalfSc * sizeof(int32_t));
    pipe.InitBuffer(bCF32,  kHalfSc * sizeof(float));
    pipe.InitBuffer(bAcc,   kNTB * BN * sizeof(float));
    pipe.InitBuffer(bASc,   256u * sizeof(float));
    pipe.InitBuffer(bMask,  128u * sizeof(uint16_t));

    auto a1       = bufA1.Get<int8_t>();
    auto b1_0     = bufB1.Get<int8_t>()[0];
    auto b1_1     = bufB1.Get<int8_t>()[2 * kHalfI8];
    auto c_0      = bufC.Get<int32_t>()[0];
    auto c_1      = bufC.Get<int32_t>()[kBG * kTileC];
    auto ubP_0    = bP.Get<uint16_t>()[0];
    auto ubP_1    = bP.Get<uint16_t>()[kHalfU16];
    auto ubUnp_i8 = bUnp.Get<int8_t>();
    auto ubLo_u16 = bUnp.Get<uint16_t>()[0];
    auto ubHi_u16 = bUnp.Get<uint16_t>()[16384u];
    auto ubScH_0  = bScH.Get<half>()[0];
    auto ubScH_1  = bScH.Get<half>()[kHalfSc];
    auto ubMnH_0  = bMnH.Get<half>()[0];
    auto ubMnH_1  = bMnH.Get<half>()[kHalfSc];
    auto ubScF_0  = bScF.Get<float>()[0];
    auto ubScF_1  = bScF.Get<float>()[kHalfSc];
    auto ubMnF_0  = bMnF.Get<float>()[0];
    auto ubMnF_1  = bMnF.Get<float>()[kHalfSc];
    auto ubAScB   = bAScB.Get<float>();
    auto ubASumB  = bASumB.Get<float>();
    auto ubCI32   = bCI32.Get<int32_t>();
    auto ubCF32   = bCF32.Get<float>();
    auto ubAcc    = bAcc.Get<float>();
    auto ubASc    = bASc.Get<float>();
    auto ubMask   = bMask.Get<uint32_t>();

    float a_sc_eo[128];
    float a_sum_eo[128];
    // Quantize A into L1 in (kh, [even8, odd8]) order and compute exact fp32 block-32 sum(A).
    {
        auto ubAF32 = ubScF_0[0];
        auto ubAbs  = ubScF_0[512u];
        auto ubAF16 = ubUnp_i8.template ReinterpretCast<half>();
        auto ubAI8  = ubUnp_i8[1024u];
        auto ubANz  = ubUnp_i8[4096u];
        auto ubAmax = ubASc[0];
        auto ubAsum = ubASc[64u];
        for (uint32_t kh = 0u; kh < nHalves; ++kh) {
            AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                               (kHalfBlks * BM * 32u) / 2u);
            AscendC::DataCopy(ubAF32, gA[kh * kHalfK], kHalfK);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::WholeReduceSum(ubAsum, ubAF32, 32, static_cast<int32_t>(kHalfBlks), 1, 1, 4);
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
                a_sc_eo[kh * kHalfBlks + eo * kBG + idx]  = sc;
                a_sum_eo[kh * kHalfBlks + eo * kBG + idx] = ubAsum.GetValue(b);
                AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kHalfK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kHalfK);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t b = 0u; b < kHalfBlks; ++b) {
                const uint32_t eo = b & 1u, idx = b >> 1u;
                AscendC::DataCopy(ubANz[(eo * kBG + idx) * BM * 32u], ubAI8[b * 32u], 32u);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(a1[kh * kHalfBlks * BM * 32u], ubANz, kHalfBlks * BM * 32u);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t n = 0u; n < 16u; ++n) {
            uint32_t v = 0u;
            if (n & 1u) v |= 0x00000010u;
            if (n & 2u) v |= 0x00001000u;
            if (n & 4u) v |= 0x00100000u;
            if (n & 8u) v |= 0x10000000u;
            ubMask.SetValue(n, v);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB; fp1.burstLen = 2u; fp1.srcStride = 0u; fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    set_kq_stream_flags();

    for (uint32_t nb = 0u; nb < nTiles; nb += kNTB) {
        const uint32_t nt_cnt      = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
        const uint32_t batch_steps = nHalves * nt_cnt;
        AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * BN);
        AscendC::PipeBarrier<PIPE_V>();

        auto a2_cur = qA2.template AllocTensor<int8_t>();
        AscendC::LoadData(a2_cur, a1[0],
                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
        qA2.EnQue(a2_cur);
        for (uint32_t i = 0u; i < kHalfBlks; ++i) {
            AscendC::Duplicate(ubAScB[i * BN],  a_sc_eo[i],  BN);
            AscendC::Duplicate(ubASumB[i * BN], a_sum_eo[i], BN);
        }
        AscendC::PipeBarrier<PIPE_V>();

        {
            const uint64_t h0_idx = static_cast<uint64_t>(nb) * nHalves;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(ubP_0,   gQs[h0_idx * kHalfU16], kHalfU16);
            AscendC::DataCopy(ubScH_0, gSc[h0_idx * kHalfSc],  kHalfSc);
            AscendC::DataCopy(ubMnH_0, gMn[h0_idx * kHalfSc],  kHalfSc);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            if (batch_steps > 1u) {
                const uint32_t nkh = 1u / nt_cnt, nni = 1u % nt_cnt;
                const uint64_t nh_idx = static_cast<uint64_t>(nb + nni) * nHalves + nkh;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::DataCopy(ubP_1,   gQs[nh_idx * kHalfU16], kHalfU16);
                AscendC::DataCopy(ubScH_1, gSc[nh_idx * kHalfSc],  kHalfSc);
                AscendC::DataCopy(ubMnH_1, gMn[nh_idx * kHalfSc],  kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            unpack_q5k_compact_slab512(ubP_0[0], ubP_0[16384u].template ReinterpretCast<uint32_t>(),
                                       ubLo_u16, ubHi_u16, ubMask);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
            AscendC::DataCopy(b1_0, ubUnp_i8, 2u * kHalfI8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
            AscendC::Cast(ubScF_0, ubScH_0, AscendC::RoundMode::CAST_NONE, kHalfSc);
            AscendC::Cast(ubMnF_0, ubMnH_0, AscendC::RoundMode::CAST_NONE, kHalfSc);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubScF_0, ubScF_0, ubAScB,  kHalfSc);
            AscendC::Mul(ubMnF_0, ubMnF_0, ubASumB, kHalfSc);
            AscendC::PipeBarrier<PIPE_V>();
        }

        uint32_t loaded_kh = 0u;
        a2_cur = qA2.template DeQue<int8_t>();

        for (uint32_t step = 0u; step < batch_steps; ++step) {
            const uint32_t kh  = step / nt_cnt, ni = step % nt_cnt, cur = step & 1u;
            const event_t  ev  = cur ? EVENT_ID1 : EVENT_ID0;
            auto b1_cur  = cur ? b1_1    : b1_0;
            auto scf_cur = cur ? ubScF_1 : ubScF_0;
            auto mnf_cur = cur ? ubMnF_1 : ubMnF_0;
            auto acc_t   = ubAcc[ni * BN];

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
                auto mnh_nxt = nxt ? ubMnH_1 : ubMnH_0;
                auto scf_nxt = nxt ? ubScF_1 : ubScF_0;
                auto mnf_nxt = nxt ? ubMnF_1 : ubMnF_0;
                auto b1_nxt  = nxt ? b1_1    : b1_0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(nev);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                unpack_q5k_compact_slab512(p_nxt[0], p_nxt[16384u].template ReinterpretCast<uint32_t>(),
                                           ubLo_u16, ubHi_u16, ubMask);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(nev);
                AscendC::DataCopy(b1_nxt, ubUnp_i8, 2u * kHalfI8);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(nev);

                AscendC::Cast(scf_nxt, sch_nxt, AscendC::RoundMode::CAST_NONE, kHalfSc);
                AscendC::Cast(mnf_nxt, mnh_nxt, AscendC::RoundMode::CAST_NONE, kHalfSc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(nev);
                if (kh_switch) {
                    for (uint32_t i = 0u; i < kHalfBlks; ++i) {
                        AscendC::Duplicate(ubAScB[i * BN],  a_sc_eo[nkh * kHalfBlks + i],  BN);
                        AscendC::Duplicate(ubASumB[i * BN], a_sum_eo[nkh * kHalfBlks + i], BN);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(scf_nxt, scf_nxt, ubAScB,  kHalfSc);
                AscendC::Mul(mnf_nxt, mnf_nxt, ubASumB, kHalfSc);

                if (step + 2u < batch_steps) {
                    const uint32_t nnstep = step + 2u;
                    const uint32_t nnkh = nnstep / nt_cnt, nnni = nnstep % nt_cnt;
                    const uint64_t nnh_idx = static_cast<uint64_t>(nb + nnni) * nHalves + nnkh;
                    const uint32_t nnsl = nnstep & 1u;
                    const event_t  nnev = nnsl ? EVENT_ID1 : EVENT_ID0;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nnev);
                    AscendC::DataCopy(nnsl ? ubP_1 : ubP_0,     gQs[nnh_idx * kHalfU16], kHalfU16);
                    AscendC::DataCopy(nnsl ? ubScH_1 : ubScH_0, gSc[nnh_idx * kHalfSc],  kHalfSc);
                    AscendC::DataCopy(nnsl ? ubMnH_1 : ubMnH_0, gMn[nnh_idx * kHalfSc],  kHalfSc);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nnev);
                }
            }

            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0u; i < kBG; ++i) AscendC::Fixpipe(ubCI32[i * BN], c_0[i * kTileC], fp1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            for (uint32_t i = 0u; i < kBG; ++i) AscendC::Fixpipe(ubCI32[kRow + i * BN], c_1[i * kTileC], fp1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);

            AscendC::Cast(ubCF32, ubCI32, AscendC::RoundMode::CAST_NONE, kHalfSc);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubCF32, ubCF32, scf_cur, kHalfSc);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32, ubCF32, mnf_cur, kHalfSc);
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
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::DataCopy(gC[nb * BN], ubAcc, nt_cnt * BN);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    }

    wait_kq_stream_flags();
}

// ============================================================================
// 2. Lossless Q6_K compact GEMV (56 KB/half = 0.875 B/w, -17.6% DDR & RAM vs i8nz!)
//    Layout per (nt, kh):
//      B_qs: [32 KB q4 | 8 KB qh_even | 8 KB qh_odd] = 48 KB
//      B_sc: [2_eo, 2_hl, 8_bp, 128_r] fp16 = 8 KB (4096 halfs, sub-block-16 exact!)
//    Even16/odd16 A split in L1 -> zero accuracy loss!
// ============================================================================
__aicore__ inline void gemv_q6k_compact_impl(const asckit_quant_gemm_params_t& p) {
    const uint32_t N = p.N, K = p.K;
    if (N == 0u || (N % 128u) != 0u || K == 0u || (K % 512u) != 0u || K > 4096u) return;

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kBG       = 4u;                     // 4 pairs = 8 Mmad per cbuf (even16/odd16 x lo16/hi16!)
    constexpr uint32_t kHalfK    = 512u;
    constexpr uint32_t kHalfBlks = 16u;                    // 16 x 32-blocks per 512
    constexpr uint32_t kHalfQsB  = 49152u;                 // 32 KB q4 + 16 KB qh
    constexpr uint32_t kHalfU16  = kHalfQsB / 2u;          // 24576 u16
    constexpr uint32_t kHalfI8   = 8u * BN * 32u;          // 32768 int8 per parity
    constexpr uint32_t kHalfSc16 = kHalfBlks * 2u * BN;    // 4096 halfs (8 KB)
    constexpr uint32_t kTileC    = BM * BN;                // 2048 int32
    constexpr uint32_t kNTB      = 16u;                    // 8 KB ubAcc
    constexpr uint16_t nB        = BN / 16u;

    const uint32_t nTiles  = N / BN;
    const uint32_t nHalves = K / 512u;

    AscendC::GlobalTensor<float>    gA, gC;
    AscendC::GlobalTensor<uint16_t> gQs;
    AscendC::GlobalTensor<half>     gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(p.B_qs)),
                        static_cast<uint64_t>(nTiles) * nHalves * kHalfU16);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)),
                        static_cast<uint64_t>(nTiles) * nHalves * kHalfSc16);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1L, bufA1H;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    // UB: P(96) + Unp(64) + ScH(16) + ScF(16) + AScB(8) + CI32(16) + CF32(16) + Acc(8) + ASc(0.5) + Mask(0.25) = 240.75 KB!
    // Use 1-slot ScH(8) or kHalfSc16 single-buf? Better: single ScF(16) + double ScH(16) = 240.75 KB -> reuse!
    // Wait: kBG=4 means each epilogue only needs 2048 i32 (8 KB) + 2048 f32 (8 KB) -> 224.75 KB!
    AscendC::TBuf<AscendC::TPosition::VECCALC> bP, bUnp, bScH, bScF, bAScB, bCI32, bCF32, bAcc, bASc, bMask;

    pipe.InitBuffer(bufA1L, BM * 4096u * sizeof(int8_t));
    pipe.InitBuffer(bufA1H, BM * 4096u * sizeof(int8_t));
    pipe.InitBuffer(bufB1,  2 * 2 * kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(qA2,    2, 2 * kHalfBlks * BM * 32u * sizeof(int8_t));  // 2 x 16 KB = 32 KB (L0A=64KB)
    pipe.InitBuffer(qB2,    2, kHalfI8 * sizeof(int8_t));                     // 2 x 32 KB = 64 KB (L0B=64KB)
    pipe.InitBuffer(bufC,   2 * 8u * kTileC * sizeof(int32_t));               // 2 x 64 KB = 128 KB (L0C=128KB)

    pipe.InitBuffer(bP,    2 * kHalfU16 * sizeof(uint16_t));   // 96 KB
    pipe.InitBuffer(bUnp,  2 * kHalfI8 * sizeof(int8_t));      // 64 KB
    pipe.InitBuffer(bScH,  2 * kHalfSc16 * sizeof(half));      // 16 KB
    pipe.InitBuffer(bScF,  kHalfSc16 * sizeof(float));         // 16 KB
    pipe.InitBuffer(bAScB, (kHalfBlks * BN) * sizeof(float));  // 8 KB
    pipe.InitBuffer(bCI32, 2048u * sizeof(int32_t));           // 8 KB (8 * 128 * 2?) Wait: 16 * 128 = 2048!
    pipe.InitBuffer(bCF32, 2048u * sizeof(float));             // 8 KB
    pipe.InitBuffer(bAcc,  kNTB * BN * sizeof(float));         // 8 KB
    pipe.InitBuffer(bASc,  128u * sizeof(float));              // 0.5 KB
    pipe.InitBuffer(bMask, 1024u);                          // 1 KB 256-entry u32 qh LUT
    // Total UB = 96+64+16+16+8+8+8+8+0.75 = 224.75 KB <= 248 KB!

    auto a1_l     = bufA1L.Get<int8_t>();
    auto a1_h     = bufA1H.Get<int8_t>();
    auto b1_0     = bufB1.Get<int8_t>()[0];
    auto b1_1     = bufB1.Get<int8_t>()[2 * kHalfI8];
    auto c_0      = bufC.Get<int32_t>()[0];
    auto c_1      = bufC.Get<int32_t>()[8u * kTileC];
    auto ubP_0    = bP.Get<uint16_t>()[0];
    auto ubP_1    = bP.Get<uint16_t>()[kHalfU16];
    auto ubUnp_i8 = bUnp.Get<int8_t>();
    auto ubLo_u16 = bUnp.Get<uint16_t>()[0];
    auto ubHi_u16 = bUnp.Get<uint16_t>()[16384u];
    auto ubScH_0  = bScH.Get<half>()[0];
    auto ubScH_1  = bScH.Get<half>()[kHalfSc16];
    auto ubScF    = bScF.Get<float>();
    auto ubAScB   = bAScB.Get<float>();
    auto ubCI32   = bCI32.Get<int32_t>();
    auto ubCF32   = bCF32.Get<float>();
    auto ubAcc    = bAcc.Get<float>();
    auto ubASc    = bASc.Get<float>();
    auto ubMask   = bMask.Get<uint32_t>();

    float a_sc_eo[128];
    // Quantize A per block-32, split bytes 0..15 -> a1_l and bytes 16..31 -> a1_h in (kh, [even8, odd8]) order.
    {
        auto ubAF32 = ubScF[0];
        auto ubAbs  = ubScF[512u];
        auto ubAF16 = ubUnp_i8.template ReinterpretCast<half>();
        auto ubAI8  = ubUnp_i8[1024u];
        auto ubANzL = ubUnp_i8[4096u];
        auto ubANzH = ubUnp_i8[4096u + 8192u];
        auto ubAmax = ubASc;
        for (uint32_t kh = 0u; kh < nHalves; ++kh) {
            AscendC::Duplicate(ubANzL.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                               (kHalfBlks * BM * 32u) / 2u);
            AscendC::Duplicate(ubANzH.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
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
                const uint32_t eo = b & 1u, idx = b >> 1u;
                a_sc_eo[kh * kHalfBlks + eo * 8u + idx] = sc;
                AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kHalfK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kHalfK);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t b = 0u; b < kHalfBlks; ++b) {
                const uint32_t eo = b & 1u, idx = b >> 1u;
                const uint32_t dst_b = (eo * 8u + idx) * BM * 32u;
                for (uint32_t l = 0u; l < 16u; ++l) {
                    ubANzL.SetValue(dst_b + l,       ubAI8.GetValue(b * 32u + l));
                    ubANzH.SetValue(dst_b + 16u + l, ubAI8.GetValue(b * 32u + 16u + l));
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(a1_l[kh * kHalfBlks * BM * 32u], ubANzL, kHalfBlks * BM * 32u);
            AscendC::DataCopy(a1_h[kh * kHalfBlks * BM * 32u], ubANzH, kHalfBlks * BM * 32u);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t h = 0u; h < 256u; ++h) {
            const uint32_t v = ((h & 0x03u) << 4)
                             | (((h >> 2) & 0x03u) << 12)
                             | (((h >> 4) & 0x03u) << 20)
                             | (((h >> 6) & 0x03u) << 28);
            ubMask.SetValue(h, v);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB; fp1.burstLen = 2u; fp1.srcStride = 0u; fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    set_kq_stream_flags();

    for (uint32_t nb = 0u; nb < nTiles; nb += kNTB) {
        const uint32_t nt_cnt      = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
        const uint32_t batch_steps = nHalves * nt_cnt;
        AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * BN);
        AscendC::PipeBarrier<PIPE_V>();

        auto a2_cur = qA2.template AllocTensor<int8_t>();
        AscendC::LoadData(a2_cur[0],                     a1_l[0],
                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
        AscendC::LoadData(a2_cur[kHalfBlks * BM * 32u],  a1_h[0],
                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
        qA2.EnQue(a2_cur);
        for (uint32_t i = 0u; i < kHalfBlks; ++i) AscendC::Duplicate(ubAScB[i * BN], a_sc_eo[i], BN);
        AscendC::PipeBarrier<PIPE_V>();

        // Prologue: load step 0 & 1
        {
            const uint64_t h0_idx = static_cast<uint64_t>(nb) * nHalves;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(ubP_0,   gQs[h0_idx * kHalfU16], kHalfU16);
            AscendC::DataCopy(ubScH_0, gSc[h0_idx * kHalfSc16], kHalfSc16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            if (batch_steps > 1u) {
                const uint32_t nkh = 1u / nt_cnt, nni = 1u % nt_cnt;
                const uint64_t nh_idx = static_cast<uint64_t>(nb + nni) * nHalves + nkh;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::DataCopy(ubP_1,   gQs[nh_idx * kHalfU16], kHalfU16);
                AscendC::DataCopy(ubScH_1, gSc[nh_idx * kHalfSc16], kHalfSc16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            unpack_q6k_compact_half_even(ubP_0[0], ubP_0[16384u].template ReinterpretCast<uint32_t>(), ubLo_u16, ubMask);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
            AscendC::DataCopy(b1_0[0], ubUnp_i8[0], kHalfI8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            unpack_q6k_compact_half_odd(ubP_0[0], ubP_0[20480u].template ReinterpretCast<uint32_t>(), ubHi_u16, ubMask);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(b1_0[kHalfI8], ubUnp_i8[kHalfI8], kHalfI8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(EVENT_ID0);
        }

        uint32_t loaded_kh = 0u;
        a2_cur = qA2.template DeQue<int8_t>();

        for (uint32_t step = 0u; step < batch_steps; ++step) {
            const uint32_t kh  = step / nt_cnt, ni = step % nt_cnt, cur = step & 1u;
            const event_t  ev  = cur ? EVENT_ID1 : EVENT_ID0;
            auto b1_cur  = cur ? b1_1    : b1_0;
            auto sch_cur = cur ? ubScH_1 : ubScH_0;
            auto acc_t   = ubAcc[ni * BN];

            // Cast step's scales (4096 half -> 4096 float) + mul by ubAScB (lo16 & hi16 share block-32 scale!)
            AscendC::Cast(ubScF, sch_cur, AscendC::RoundMode::CAST_NONE, kHalfSc16);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
            AscendC::PipeBarrier<PIPE_V>();
            // Sc16 layout: [eo=0 (lo16: 1024, hi16: 1024), eo=1 (lo16: 1024, hi16: 1024)]
            AscendC::Mul(ubScF[0],     ubScF[0],     ubAScB[0],     1024u);
            AscendC::Mul(ubScF[1024u], ubScF[1024u], ubAScB[0],     1024u);
            AscendC::Mul(ubScF[2048u], ubScF[2048u], ubAScB[1024u], 1024u);
            AscendC::Mul(ubScF[3072u], ubScF[3072u], ubAScB[1024u], 1024u);
            AscendC::PipeBarrier<PIPE_V>();

            // Issue eo=0 -> drain eo=0 -> issue eo=1 -> unpack(step+1)+DataCopy(b1_nxt) OVERLAPPED with Mmad(eo=1) -> drain eo=1!
            const bool has_next  = (step + 1u < batch_steps);
            const uint32_t nstep = step + 1u;
            const uint32_t nkh   = has_next ? (nstep / nt_cnt) : kh;
            const uint32_t nxt   = nstep & 1u;
            const event_t  nev   = nxt ? EVENT_ID1 : EVENT_ID0;
            const bool kh_switch = has_next && (nkh != loaded_kh);

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ev);
            AscendC::MmadParams mp; mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
            for (uint32_t eo = 0u; eo < 2u; ++eo) {
                auto b2 = qB2.template AllocTensor<int8_t>();
                AscendC::LoadData(b2, b1_cur[eo * kHalfI8],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(8u * nB), 1, 0, 0, false, 0));
                qB2.EnQue(b2);
                b2 = qB2.template DeQue<int8_t>();
                const uint32_t a_base = eo * 8u;
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                for (uint32_t i = 0u; i < 8u; ++i)
                    AscendC::Mmad(c_0[i * kTileC], a2_cur[(a_base + i) * BM * 32u], b2[i * BN * 32u], mp);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                for (uint32_t i = 0u; i < 8u; ++i)
                    AscendC::Mmad(c_1[i * kTileC], a2_cur[(kHalfBlks + a_base + i) * BM * 32u], b2[i * BN * 32u], mp);
                qB2.FreeTensor(b2);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);

                if (eo == 1u) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev);
                    if (kh_switch) {
                        qA2.FreeTensor(a2_cur);
                        auto a2_nxt = qA2.template AllocTensor<int8_t>();
                        AscendC::LoadData(a2_nxt[0],                    a1_l[nkh * kHalfBlks * BM * 32u],
                                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
                        AscendC::LoadData(a2_nxt[kHalfBlks * BM * 32u], a1_h[nkh * kHalfBlks * BM * 32u],
                                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
                        qA2.EnQue(a2_nxt);
                    }
                    if (has_next) {
                        auto p_nxt  = nxt ? ubP_1 : ubP_0;
                        auto b1_nxt = nxt ? b1_1  : b1_0;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(nev);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        unpack_q6k_compact_half_even(p_nxt[0], p_nxt[16384u].template ReinterpretCast<uint32_t>(), ubLo_u16, ubMask);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(nev);
                        AscendC::DataCopy(b1_nxt[0], ubUnp_i8[0], kHalfI8);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                        unpack_q6k_compact_half_odd(p_nxt[0], p_nxt[20480u].template ReinterpretCast<uint32_t>(), ubHi_u16, ubMask);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                        AscendC::DataCopy(b1_nxt[kHalfI8], ubUnp_i8[kHalfI8], kHalfI8);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(nev);
                        if (step + 2u < batch_steps) {
                            const uint32_t nnstep = step + 2u;
                            const uint32_t nnkh = nnstep / nt_cnt, nnni = nnstep % nt_cnt;
                            const uint64_t nnh_idx = static_cast<uint64_t>(nb + nnni) * nHalves + nnkh;
                            const uint32_t nnsl = nnstep & 1u;
                            const event_t  nnev = nnsl ? EVENT_ID1 : EVENT_ID0;
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nnev);
                            AscendC::DataCopy(nnsl ? ubP_1 : ubP_0,     gQs[nnh_idx * kHalfU16],  kHalfU16);
                            AscendC::DataCopy(nnsl ? ubScH_1 : ubScH_0, gSc[nnh_idx * kHalfSc16], kHalfSc16);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nnev);
                        }
                    }
                }

                // Drain all 16 Fixpipes (1024 lo16 + 1024 hi16 = 2048 i32) into ubCI32
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (uint32_t i = 0u; i < 8u; ++i) AscendC::Fixpipe(ubCI32[i * BN], c_0[i * kTileC], fp1);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                for (uint32_t i = 0u; i < 8u; ++i) AscendC::Fixpipe(ubCI32[1024u + i * BN], c_1[i * kTileC], fp1);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);

                AscendC::Cast(ubCF32, ubCI32, AscendC::RoundMode::CAST_NONE, 2048u);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubCF32, ubCF32, ubScF[eo * 2048u], 2048u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[1024u], 1024u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u],  512u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u],  256u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[128u],  128u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(acc_t, acc_t, ubCF32[0], 128u);
            }
            if (kh_switch) {
                for (uint32_t i = 0u; i < kHalfBlks; ++i)
                    AscendC::Duplicate(ubAScB[i * BN], a_sc_eo[nkh * kHalfBlks + i], BN);
                AscendC::PipeBarrier<PIPE_V>();
                a2_cur = qA2.template DeQue<int8_t>();
                loaded_kh = nkh;
            }
        }
        qA2.FreeTensor(a2_cur);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::DataCopy(gC[nb * BN], ubAcc, nt_cnt * BN);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    }

    wait_kq_stream_flags();
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_gemv_q5k_compact(asckit_quant_affine_params_t p) {
    gemv_q5k_compact_impl(p);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_q6k_compact(asckit_quant_gemm_params_t p) {
    gemv_q6k_compact_impl(p);
}
