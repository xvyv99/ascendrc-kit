#include "kernel_operator.h"
#include "abi_params.h"

namespace {

// Quantize one FP32 activation row A[0..K-1] into L1 in exact (kh, [even8, odd8]) order.
// Signed INT8 path: no zero-point sum (a_zp_eo) needed!
__aicore__ inline void quantize_a_signed_to_l1(
    const AscendC::GlobalTensor<float>& gA_row,
    const AscendC::LocalTensor<int8_t>& a1,
    const AscendC::LocalTensor<float>&  ubScF_0,
    const AscendC::LocalTensor<int8_t>& ubUnp_i8,
    const AscendC::LocalTensor<float>&  ubASc,
    uint32_t nHalves,
    float* a_sc_eo) {
    constexpr uint32_t BM        = 16u;
    constexpr uint32_t kHalfK    = 512u;
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kHalfBlks = 16u;

    auto ubAF32 = ubScF_0[0];
    auto ubAbs  = ubScF_0[512u];
    auto ubAF16 = ubUnp_i8.template ReinterpretCast<half>();
    auto ubAI8  = ubUnp_i8[kHalfK * sizeof(half)];
    auto ubANz  = ubUnp_i8[4096u];
    auto ubAmax = ubASc;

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
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t b = 0u; b < kHalfBlks; ++b) {
            const uint32_t eo  = b & 1u;
            const uint32_t idx = b >> 1u;
            AscendC::DataCopy(ubANz[(eo * kBG + idx) * BM * 32u], ubAI8[b * 32u], 32u);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(a1[kh * kHalfBlks * BM * 32u], ubANz, kHalfBlks * BM * 32u);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void set_iq_stream_flags() {
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
}

__aicore__ inline void wait_iq_stream_flags() {
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

// Fast IQ4_XS unpack: 256-entry paired uint16 LUT via vgather2(u16) + NORM_B16 vsts.
// 2x fewer gathers, 2x fewer stores, zero PK_B16 packs, 32x fewer UB bank conflicts!
// Packer stores adjacent (col 2*c, col 2*c+1) in each uint16 byte pair.
// Output: ubLo (32KB even parity) + ubHi (32KB odd parity) in exact Fractal NZ [2, 8, 128, 32] int8.
__aicore__ inline void unpack_iq4_xs_slab512(
    const AscendC::LocalTensor<uint16_t>& ubLut,
    const AscendC::LocalTensor<uint16_t>& ubP,
    const AscendC::LocalTensor<uint16_t>& ubLo,
    const AscendC::LocalTensor<uint16_t>& ubHi) {
    __ubuf__ uint16_t* pL  = (__ubuf__ uint16_t*)ubLut.GetPhyAddr();
    __ubuf__ uint16_t* pQ  = (__ubuf__ uint16_t*)ubP.GetPhyAddr();
    __ubuf__ uint16_t* pLo = (__ubuf__ uint16_t*)ubLo.GetPhyAddr();
    __ubuf__ uint16_t* pHi = (__ubuf__ uint16_t*)ubHi.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u16 vq0, vq1, t0, t1, il0, il1, ih0, ih1, dl0, dl1, dh0, dh1, m0f, mf0;
        vector_bool p16 = pset_b16(PAT_ALL);
        vdup(m0f, static_cast<uint16_t>(0x000Fu), p16, MODE_ZEROING);
        vdup(mf0, static_cast<uint16_t>(0x00F0u), p16, MODE_ZEROING);
        for (uint16_t i = 0u; i < 16384u; i += 256u) {
            vlds(vq0, pQ, i,        NORM);
            vlds(vq1, pQ, i + 128u, NORM);
            vand(il0, vq0, m0f, p16);
            vshrs(t0, vq0, static_cast<int16_t>(4), p16, MODE_ZEROING);
            vand(ih0, t0,  m0f, p16);
            vand(t0,  t0,  mf0, p16);
            vor(il0,  il0, t0,  p16);
            vshrs(t0, vq0, static_cast<int16_t>(8), p16, MODE_ZEROING);
            vand(t0,  t0,  mf0, p16);
            vor(ih0,  ih0, t0,  p16);

            vand(il1, vq1, m0f, p16);
            vshrs(t1, vq1, static_cast<int16_t>(4), p16, MODE_ZEROING);
            vand(ih1, t1,  m0f, p16);
            vand(t1,  t1,  mf0, p16);
            vor(il1,  il1, t1,  p16);
            vshrs(t1, vq1, static_cast<int16_t>(8), p16, MODE_ZEROING);
            vand(t1,  t1,  mf0, p16);
            vor(ih1,  ih1, t1,  p16);

            vgather2(dl0, pL, il0, p16);
            vgather2(dh0, pL, ih0, p16);
            vgather2(dl1, pL, il1, p16);
            vgather2(dh1, pL, ih1, p16);
            vsts(dl0, pLo, i,        NORM_B16, p16);
            vsts(dh0, pHi, i,        NORM_B16, p16);
            vsts(dl1, pLo, i + 128u, NORM_B16, p16);
            vsts(dh1, pHi, i + 128u, NORM_B16, p16);
        }
    }
}

// Lossless compact IQ3_XXS unpack: 24 KB -> 64 KB exact Fractal NZ [2, 8, 128, 32] int8.
// Input layout per (nt, kh): [qe(8KB), qo(8KB), si(8KB)] each [16_grp, 2_eo, 64_r] uint32.
// Branchless 0x00204081 sign-negate (zero sign LUT) + 1-call TransDataTo5HD<uint32_t>.
__aicore__ inline void unpack_iq3_xxs_slab512(
    const AscendC::LocalTensor<uint32_t>& ubLut,
    const AscendC::LocalTensor<uint32_t>& ubP,
    const AscendC::LocalTensor<uint32_t>& ubT,
    const AscendC::LocalTensor<uint32_t>& ubD,
    uint64_t* srcList,
    uint64_t* dstList,
    const AscendC::TransDataTo5HDParams&  tp) {
    __ubuf__ uint32_t* pG  = (__ubuf__ uint32_t*)ubLut.GetPhyAddr();
    __ubuf__ uint32_t* pQe = (__ubuf__ uint32_t*)ubP[0].GetPhyAddr();
    __ubuf__ uint32_t* pQo = (__ubuf__ uint32_t*)ubP[2048u].GetPhyAddr();
    __ubuf__ uint32_t* pSi = (__ubuf__ uint32_t*)ubP[4096u].GetPhyAddr();
    __ubuf__ uint32_t* pT  = (__ubuf__ uint32_t*)ubT.GetPhyAddr();
    __VEC_SCOPE__ {
        vector_u32 vqe, vqo, vsi, vmaskff, vmask0f, v0101, vcst, vff;
        vector_bool p32 = pset_b32(PAT_ALL);
        vdup(vmaskff, 0xFFu,       p32, MODE_ZEROING);
        vdup(vmask0f, 0x0Fu,       p32, MODE_ZEROING);
        vdup(v0101,   0x01010101u, p32, MODE_ZEROING);
        vdup(vcst,    0x00204081u, p32, MODE_ZEROING);
        vdup(vff,     0xFFu,       p32, MODE_ZEROING);
        for (uint16_t grp = 0u; grp < 16u; ++grp) {
            #pragma unroll
            for (uint16_t eo = 0u; eo < 2u; ++eo) {
                const uint16_t c = (grp * 2u + eo) * 64u;
                vlds(vqe, pQe, c, NORM);
                vlds(vqo, pQo, c, NORM);
                vlds(vsi, pSi, c, NORM);
                #pragma unroll
                for (uint16_t l = 0u; l < 4u; ++l) {
                    vector_u32 qe, qo, sie, sio, me, mo, se, so, mk, we, wo;
                    if (l == 0u) {
                        vand(qe, vqe, vmaskff, p32);
                        vand(qo, vqo, vmaskff, p32);
                        vand(sie, vsi, vmask0f, p32);
                        vshrs(sio, vsi, static_cast<int16_t>(4), p32, MODE_ZEROING);
                        vand(sio, sio, vmask0f, p32);
                    } else {
                        vshrs(qe, vqe, static_cast<int16_t>(l * 8u), p32, MODE_ZEROING);
                        vand(qe, qe, vmaskff, p32);
                        vshrs(qo, vqo, static_cast<int16_t>(l * 8u), p32, MODE_ZEROING);
                        vand(qo, qo, vmaskff, p32);
                        vshrs(sie, vsi, static_cast<int16_t>(l * 8u), p32, MODE_ZEROING);
                        vand(sie, sie, vmask0f, p32);
                        vshrs(sio, vsi, static_cast<int16_t>(l * 8u + 4u), p32, MODE_ZEROING);
                        vand(sio, sio, vmask0f, p32);
                    }
                    vgather2(me, pG, qe, p32);
                    vgather2(mo, pG, qo, p32);
                    vmul(se, sie, vcst, p32); vand(se, se, v0101, p32); vmul(mk, se, vff, p32);
                    vxor(we, me, mk, p32); vadd(we, we, se, p32);
                    vmul(so, sio, vcst, p32); vand(so, so, v0101, p32); vmul(mk, so, vff, p32);
                    vxor(wo, mo, mk, p32); vadd(wo, wo, so, p32);
                    vsts(we, pT, (eo * 8u + 2u * l + 0u) * 1032u + grp * 64u, NORM_B32, p32);
                    vsts(wo, pT, (eo * 8u + 2u * l + 1u) * 1032u + grp * 64u, NORM_B32, p32);
                }
            }
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::TransDataTo5HD<uint32_t>(dstList, srcList, tp);
    (void)ubD;
}

__aicore__ inline void iq_epilogue_1row(
    const AscendC::LocalTensor<float>& ubCF32,
    const AscendC::LocalTensor<float>& scf_cur,
    const AscendC::LocalTensor<float>& ubASc,
    uint32_t sbase,
    const AscendC::LocalTensor<float>& ubAcc,
    uint32_t acc_off) {
    __ubuf__ float* pC  = (__ubuf__ float*)ubCF32.GetPhyAddr();
    __ubuf__ float* pS  = (__ubuf__ float*)scf_cur.GetPhyAddr();
    __ubuf__ float* pAS = (__ubuf__ float*)ubASc.GetPhyAddr();
    __ubuf__ float* pA  = (__ubuf__ float*)ubAcc.GetPhyAddr() + acc_off;
    __VEC_SCOPE__ {
        vector_f32 acc0, acc1, c0, c1, s0, s1, asc;
        vector_bool preg = pset_b32(PAT_ALL);
        vlds(acc0, pA,       0, NORM);
        vlds(acc1, pA + 64u, 0, NORM);
        for (uint16_t i = 0u; i < 16u; ++i) {
            const uint32_t io = static_cast<uint32_t>(i) * 128u;
            vlds(asc, pAS, sbase + i, BRC_B32);
            vlds(c0,  pC + io,       0, NORM);
            vlds(c1,  pC + io + 64u, 0, NORM);
            vlds(s0,  pS + io,       0, NORM);
            vlds(s1,  pS + io + 64u, 0, NORM);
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

// Unified 4-engine overlapped signed-INT8 Cube MoE GEMV worker.
// kIsIq3 = false: IQ4_XS (32 KB qs + 4 KB fp16 scales = 36 KB/half, UB ~200.5 KB)
// kIsIq3 = true:  IQ3_XXS (24 KB qs+si + 4 KB fp16 scales = 28 KB/half, UB ~229.5 KB)
template <bool kIsIq3>
__aicore__ inline void gemv_iq_id_impl(const asckit_iq_id_params_t* id_p) {
    const uint32_t K = id_p->K;
    if (K == 0u || (K % 512u) != 0u || K > 8192u ||
        id_p->N == 0u || (id_p->N % 128u) != 0u ||
        id_p->n_used == 0u || id_p->n_tokens == 0u ||
        (id_p->n_b != 1u && id_p->n_b != id_p->n_used)) {
        return;
    }

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kHalfBlks = 16u;
    constexpr uint32_t kHalfI8   = kBG * BN * 32u;                          // 32768 int8 = 32 KB per parity
    constexpr uint32_t kHalfU16  = kIsIq3 ? (24576u / 2u) : (32768u / 2u);  // 12288 or 16384 uint16
    constexpr uint32_t kHalfSc   = kHalfBlks * BN;                          // 2048 halfs = 4 KB
    constexpr uint32_t kTileC    = BM * BN;                                 // 2048 int32
    constexpr uint32_t kRow      = kBG * BN;                                // 1024 floats = 4 KB
    constexpr uint32_t kNTB      = kIsIq3 ? 16u : 32u;
    constexpr uint32_t kLutBytes = kIsIq3 ? 1024u : 512u;
    constexpr uint16_t nB        = BN / 16u;                                // 8

    const uint32_t nHalves = K / 512u;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> bufA1;
    AscendC::TBuf<AscendC::TPosition::B1> bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;

    AscendC::TBuf<AscendC::TPosition::VECCALC> bP, bT, bUnp, bScH, bScF;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bCI32, bCF32, bAcc, bASc, bLut;

    pipe.InitBuffer(bufA1,    BM * 16384u * sizeof(int8_t));
    pipe.InitBuffer(bufB1,    2 * 2 * kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(qA2,      2, kHalfBlks * BM * 32u * sizeof(int8_t));
    pipe.InitBuffer(qB2,      2, kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(bufC,     2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bP,       2 * kHalfU16 * sizeof(uint16_t));
    if constexpr (kIsIq3) {
        pipe.InitBuffer(bT,   65536u + 16u * 32u);
    }
    pipe.InitBuffer(bUnp,     2 * kHalfI8 * sizeof(int8_t));
    pipe.InitBuffer(bScH,     2 * kHalfSc * sizeof(half));
    pipe.InitBuffer(bScF,     2 * kHalfSc * sizeof(float));
    pipe.InitBuffer(bCI32,    kHalfSc * sizeof(int32_t));
    pipe.InitBuffer(bCF32,    kHalfSc * sizeof(float));
    pipe.InitBuffer(bAcc,     kNTB * BN * sizeof(float));
    pipe.InitBuffer(bASc,     512u * sizeof(float));
    pipe.InitBuffer(bLut,     kLutBytes);

    auto a1          = bufA1.Get<int8_t>();
    auto b1_0        = bufB1.Get<int8_t>()[0];
    auto b1_1        = bufB1.Get<int8_t>()[2 * kHalfI8];
    auto c_0         = bufC.Get<int32_t>()[0];
    auto c_1         = bufC.Get<int32_t>()[kBG * kTileC];

    auto ubP_0       = bP.Get<uint16_t>()[0];
    auto ubP_1       = bP.Get<uint16_t>()[kHalfU16];
    auto ubUnp_i8    = bUnp.Get<int8_t>();
    auto ubLo_u16    = bUnp.Get<uint16_t>()[0];
    auto ubHi_u16    = bUnp.Get<uint16_t>()[kHalfI8 / 2u];
    auto ubUnp_u32   = bUnp.Get<uint32_t>();
    auto ubScH_0     = bScH.Get<half>()[0];
    auto ubScH_1     = bScH.Get<half>()[kHalfSc];
    auto ubScF_0     = bScF.Get<float>()[0];
    auto ubScF_1     = bScF.Get<float>()[kHalfSc];
    auto ubCI32      = bCI32.Get<int32_t>();
    auto ubCF32      = bCF32.Get<float>();
    auto ubAcc       = bAcc.Get<float>();
    auto ubASc       = bASc.Get<float>();
    auto ubLut_u16   = bLut.Get<uint16_t>();
    auto ubLut_u32   = bLut.Get<uint32_t>();

    uint64_t srcList[16], dstList[16];
    AscendC::TransDataTo5HDParams tp;
    tp.dstHighHalf  = false;
    tp.srcHighHalf  = false;
    tp.repeatTimes  = 128u;
    tp.srcRepStride = 1u;
    tp.dstRepStride = 8u;

    // Load LUT once into UB (resident for the entire kernel call!).
    AscendC::LocalTensor<uint32_t> ubT_u32;
    if constexpr (kIsIq3) {
        AscendC::GlobalTensor<uint32_t> gLut;
        gLut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(id_p->lut)), 256u);
        AscendC::DataCopy(ubLut_u32, gLut, 256u);
        ubT_u32 = bT.Get<uint32_t>();
        for (uint32_t i = 0u; i < 16u; ++i) {
            srcList[i] = (uint64_t)ubT_u32[i * 1032u].GetPhyAddr();
            dstList[i] = ((i & 1u) == 0u)
                ? (uint64_t)ubUnp_u32[(i >> 1u) * 8u].GetPhyAddr()
                : (uint64_t)ubUnp_u32[8192u + (i >> 1u) * 8u].GetPhyAddr();
        }
    } else {
        AscendC::GlobalTensor<uint16_t> gLut;
        gLut.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(static_cast<uintptr_t>(id_p->lut)), 256u);
        AscendC::DataCopy(ubLut_u16, gLut, 256u);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    float a_sc_eo[512];

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB;
    fp1.burstLen  = 2u;
    fp1.srcStride = 0u;
    fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    const uint32_t total_jobs = id_p->n_tokens * id_p->n_used;
    bool a_loaded = false;
    uint32_t prev_a_row = 0u;
    bool flags_live = false;

    AscendC::GlobalTensor<int32_t> gIds;
    gIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(static_cast<uintptr_t>(id_p->ids)), total_jobs);

    const uint32_t total_a_rows   = id_p->n_tokens * id_p->n_b;
    const bool prequant_all       = (total_a_rows > 1u) && (total_a_rows * nHalves <= 32u);
    const uint32_t a_row_l1_elems = nHalves * kHalfBlks * BM * 32u;
    const uint32_t a_row_sc_elems = nHalves * kHalfBlks;
    if (prequant_all) {
        for (uint32_t r = 0u; r < total_a_rows; ++r) {
            const uint64_t a_base = id_p->A_f32 + static_cast<uint64_t>(r) * K * sizeof(float);
            AscendC::GlobalTensor<float> gA;
            gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(a_base)), K);
            quantize_a_signed_to_l1(gA, a1[r * a_row_l1_elems], ubScF_0, ubUnp_i8, ubASc,
                                    nHalves, a_sc_eo + r * a_row_sc_elems);
        }
        const uint32_t n_sc_tot = total_a_rows * a_row_sc_elems;
        for (uint32_t i = 0u; i < n_sc_tot; ++i) {
            ubASc.SetValue(i, a_sc_eo[i]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        a_loaded = true;
    }

    int32_t eids_cache[256];
    const bool has_eids_cache = (total_jobs <= 256u);
    if (has_eids_cache) {
        for (uint32_t j = 0u; j < total_jobs; ++j) {
            eids_cache[j] = gIds.GetValue(j);
        }
    }
    bool prefetched_slot0 = false;

    for (uint32_t job = 0u; job < total_jobs; ++job) {
        const uint32_t t    = job / id_p->n_used;
        const uint32_t slot = job % id_p->n_used;
        const int32_t  eid  = has_eids_cache ? eids_cache[job] : gIds.GetValue(job);
        const uint32_t N    = id_p->N;
        const uint64_t c_addr = id_p->C_f32 + static_cast<uint64_t>(job) * N * sizeof(float);

        if (eid < 0 || static_cast<uint32_t>(eid) >= id_p->n_expert) {
            prefetched_slot0 = false;
            if (flags_live) {
                wait_iq_stream_flags();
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

        const uint32_t b_idx   = (id_p->n_b == 1u) ? 0u : slot;
        const uint32_t a_row   = t * id_p->n_b + b_idx;
        const uint64_t qs_addr = id_p->B_qs_base + static_cast<uint64_t>(eid) * id_p->b_qs_stride;
        const uint64_t sc_addr = id_p->B_sc_base + static_cast<uint64_t>(eid) * id_p->b_sc_stride * sizeof(half);

        if (!prequant_all && (!a_loaded || a_row != prev_a_row)) {
            if (flags_live) {
                wait_iq_stream_flags();
                flags_live = false;
            }
            prefetched_slot0 = false;
            const uint64_t a_base = id_p->A_f32 + static_cast<uint64_t>(a_row) * K * sizeof(float);
            AscendC::GlobalTensor<float> gA;
            gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(a_base)), K);
            quantize_a_signed_to_l1(gA, a1, ubScF_0, ubUnp_i8, ubASc, nHalves, a_sc_eo);
            for (uint32_t i = 0u; i < a_row_sc_elems; ++i) {
                ubASc.SetValue(i, a_sc_eo[i]);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            a_loaded = true;
            prev_a_row = a_row;
        }

        const uint32_t a_l1_base = prequant_all ? (a_row * a_row_l1_elems) : 0u;
        const uint32_t a_sc_base = prequant_all ? (a_row * a_row_sc_elems) : 0u;

        bool can_prefetch_next = false;
        uint64_t next_qs_addr = 0u, next_sc_addr = 0u;
        if (has_eids_cache && (job + 1u < total_jobs) && (N / BN) <= kNTB &&
            (nHalves * (N / BN)) >= 2u && ((nHalves * (N / BN)) & 1u) == 0u) {
            const uint32_t nt_next = (job + 1u) / id_p->n_used;
            const uint32_t ns_next = (job + 1u) % id_p->n_used;
            const uint32_t nb_next = (id_p->n_b == 1u) ? 0u : ns_next;
            const uint32_t na_row  = nt_next * id_p->n_b + nb_next;
            const int32_t  neid    = eids_cache[job + 1u];
            if (neid >= 0 && static_cast<uint32_t>(neid) < id_p->n_expert && (prequant_all || na_row == a_row)) {
                can_prefetch_next = true;
                next_qs_addr = id_p->B_qs_base + static_cast<uint64_t>(neid) * id_p->b_qs_stride;
                next_sc_addr = id_p->B_sc_base + static_cast<uint64_t>(neid) * id_p->b_sc_stride * sizeof(half);
            }
        }

        if (!flags_live) {
            set_iq_stream_flags();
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

            AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * BN);
            AscendC::PipeBarrier<PIPE_V>();

            auto a2_cur = qA2.template AllocTensor<int8_t>();
            AscendC::LoadData(a2_cur, a1[a_l1_base],
                              AscendC::LoadData2DParams(0, static_cast<uint16_t>(kHalfBlks), 1, 0, 0, false, 0));
            qA2.EnQue(a2_cur);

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
                if constexpr (kIsIq3) {
                    unpack_iq3_xxs_slab512(ubLut_u32, ubP_0.template ReinterpretCast<uint32_t>(),
                                           ubT_u32, ubUnp_u32, srcList, dstList, tp);
                } else {
                    unpack_iq4_xs_slab512(ubLut_u16, ubP_0, ubLo_u16, ubHi_u16);
                }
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
            a2_cur = qA2.template DeQue<int8_t>();

            for (uint32_t step = 0u; step < batch_steps; ++step) {
                const uint32_t kh  = step / nt_cnt;
                const uint32_t ni  = step % nt_cnt;
                const uint32_t cur = step & 1u;
                const event_t  ev  = cur ? EVENT_ID1 : EVENT_ID0;
                auto b1_cur  = cur ? b1_1    : b1_0;
                auto scf_cur = cur ? ubScF_1 : ubScF_0;
                auto acc_t   = ubAcc[ni * BN];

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
                    if constexpr (kIsIq3) {
                        unpack_iq3_xxs_slab512(ubLut_u32, p_nxt.template ReinterpretCast<uint32_t>(),
                                               ubT_u32, ubUnp_u32, srcList, dstList, tp);
                    } else {
                        unpack_iq4_xs_slab512(ubLut_u16, p_nxt, ubLo_u16, ubHi_u16);
                    }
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

                // Drain ALL 16 Fixpipes and run signed-INT8 epilogue (NO ubZpBrcb subtraction!).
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
                iq_epilogue_1row(ubCF32, scf_cur, ubASc, a_sc_base + kh * kHalfBlks, ubAcc, ni * BN);
                AscendC::PipeBarrier<PIPE_V>();

                if (kh_switch) {
                    a2_cur = qA2.template DeQue<int8_t>();
                    loaded_kh = nkh;
                }
            }
            qA2.FreeTensor(a2_cur);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gC[nb * BN], ubAcc, nt_cnt * BN);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

    if (flags_live) {
        wait_iq_stream_flags();
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_gemv_iq3_xxs_id(asckit_iq_id_params_t p) {
    gemv_iq_id_impl<true>(&p);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_iq4_xs_id(asckit_iq_id_params_t p) {
    gemv_iq_id_impl<false>(&p);
}
