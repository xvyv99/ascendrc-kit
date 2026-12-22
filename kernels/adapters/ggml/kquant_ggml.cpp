#include "kernel_operator.h"
#include "abi_params.h"

namespace {

static constexpr uint32_t kQkK      = 256u;
static constexpr uint32_t kKindQ4K  = 0u;
static constexpr uint32_t kKindQ5K  = 1u;
static constexpr uint32_t kKindQ6K  = 2u;

static constexpr uint32_t kBytesQ4K = 144u;
static constexpr uint32_t kBytesQ5K = 176u;
static constexpr uint32_t kBytesQ6K = 210u;

__aicore__ inline uint32_t kquant_block_bytes(uint32_t kind) {
    if (kind == kKindQ4K) return kBytesQ4K;
    if (kind == kKindQ5K) return kBytesQ5K;
    return kBytesQ6K;
}

__aicore__ inline uint32_t pack_even_bytes(uint32_t lo4, uint32_t hi4) {
    return (lo4 & 0xFFu) | (((lo4 >> 16) & 0xFFu) << 8) |
           ((hi4 & 0xFFu) << 16) | (((hi4 >> 16) & 0xFFu) << 24);
}

__aicore__ inline uint32_t pack_odd_bytes(uint32_t lo4, uint32_t hi4) {
    return ((lo4 >> 8) & 0xFFu) | ((lo4 >> 24) << 8) |
           (((hi4 >> 8) & 0xFFu) << 16) | ((hi4 >> 24) << 24);
}

__aicore__ inline void init_kquant_masks(const AscendC::LocalTensor<uint16_t>& ubConst) {
    AscendC::Duplicate(ubConst[0],   static_cast<uint16_t>(0x0F0Fu), 128);
    AscendC::Duplicate(ubConst[128], static_cast<uint16_t>(0x0101u), 128);
    AscendC::Duplicate(ubConst[256], static_cast<uint16_t>(0x0303u), 128);
    AscendC::Duplicate(ubConst[384], static_cast<uint16_t>(0x0010u), 128);
}

// Broadcast `n_sc` (multiple of 8) half scalars -> `n_sc * 32` halfs (32x each).
__aicore__ inline void brcb_repeat_32(const AscendC::LocalTensor<half>& ubDst,
                                      const AscendC::LocalTensor<half>& ubSrc,
                                      uint32_t n_sc_pad8) {
    const uint8_t rep = static_cast<uint8_t>(n_sc_pad8 / 8u);
    const AscendC::BrcbRepeatParams p(2, 16);
    AscendC::Brcb(ubDst[0],  ubSrc, rep, p);
    AscendC::Brcb(ubDst[16], ubSrc, rep, p);
}

// Broadcast `cb` (multiple of 8) float scalars -> `cb * 4` floats (4x each).
__aicore__ inline void brcb_f32_repeat_4(const AscendC::LocalTensor<float>& ubDst,
                                         const AscendC::LocalTensor<float>& ubSrc,
                                         uint32_t cb_pad8) {
    // Brcb<float> broadcasts 8 floats -> 8 datablocks of 8 floats each.
    // To repeat each scalar 4x, we use 4 scalars? Simpler: repeat 8x into ubTmp and take first 4,
    // or use stride=1 with dstOffset 0..3? Actually for Q4_K/Q5_K we just multiply by d/ndm in fp32!
    (void)ubDst; (void)ubSrc; (void)cb_pad8;
}

__aicore__ inline void unpack_q4k_q5k_to_i8(
    uint32_t kind,
    uint32_t cb,
    const AscendC::LocalTensor<uint8_t>&  ubQs,
    const AscendC::LocalTensor<uint8_t>&  ubQh,
    const AscendC::LocalTensor<uint16_t>& ubConst,
    const AscendC::LocalTensor<int8_t>&   ubLo_i8,
    const AscendC::LocalTensor<int8_t>&   ubHi_i8) {
    __ubuf__ uint16_t* pS  = (__ubuf__ uint16_t*)ubQs.GetPhyAddr();
    __ubuf__ uint16_t* pH  = (__ubuf__ uint16_t*)ubQh.GetPhyAddr();
    __ubuf__ uint16_t* pLo = (__ubuf__ uint16_t*)ubLo_i8.GetPhyAddr();
    __ubuf__ uint16_t* pHi = (__ubuf__ uint16_t*)ubHi_i8.GetPhyAddr();
    __ubuf__ uint16_t* pC  = (__ubuf__ uint16_t*)ubConst.GetPhyAddr();

    const uint32_t n_u16 = cb * 64u;
    const uint16_t n_vec = static_cast<uint16_t>(n_u16 / 128u);
    const uint32_t tail  = n_u16 & 127u;

    __VEC_SCOPE__ {
        vector_u16 v0F, s, l, h;
        vlds(v0F, pC, 0, NORM);
        vector_bool preg_all = pset_b16(PAT_ALL);
        for (uint16_t v = 0; v < n_vec; ++v) {
            const uint32_t off = static_cast<uint32_t>(v) * 128u;
            vlds(s, pS, off, NORM);
            vand(l, s, v0F, preg_all, MODE_ZEROING);
            vshrs(h, s, (int16_t)4, preg_all, MODE_ZEROING);
            vand(h, h, v0F, preg_all, MODE_ZEROING);
            vsts(l, pLo, off, NORM_B16, preg_all);
            vsts(h, pHi, off, NORM_B16, preg_all);
        }
        if (tail > 0u) {
            uint32_t sreg = tail;
            vector_bool preg_t = plt_b16(sreg, POST_UPDATE);
            const uint32_t off = static_cast<uint32_t>(n_vec) * 128u;
            vlds(s, pS, off, NORM);
            vand(l, s, v0F, preg_t, MODE_ZEROING);
            vshrs(h, s, (int16_t)4, preg_t, MODE_ZEROING);
            vand(h, h, v0F, preg_t, MODE_ZEROING);
            vsts(l, pLo, off, NORM_B16, preg_t);
            vsts(h, pHi, off, NORM_B16, preg_t);
        }
    }

    if (kind == kKindQ5K) {
        AscendC::PipeBarrier<PIPE_V>();
        __VEC_SCOPE__ {
            vector_u16 v01, v16, qh_v, l_v, h_v, t_v;
            vlds(v01, pC + 128u, 0, NORM);
            vlds(v16, pC + 384u, 0, NORM);
            uint32_t s16 = 16u;
            vector_bool preg16 = plt_b16(s16, POST_UPDATE);
            const uint16_t cb16 = static_cast<uint16_t>(cb);
            for (uint16_t b = 0; b < cb16; ++b) {
                const uint32_t ho = static_cast<uint32_t>(b) * 16u;
                vlds(qh_v, pH, ho, NORM);
                for (uint16_t g = 0; g < 4u; ++g) {
                    const uint32_t go = static_cast<uint32_t>(b) * 64u + static_cast<uint32_t>(g) * 16u;
                    const int16_t sh_lo = static_cast<int16_t>(2u * g);
                    const int16_t sh_hi = static_cast<int16_t>(2u * g + 1u);

                    vlds(l_v, pLo, go, NORM);
                    vshrs(t_v, qh_v, sh_lo, preg16, MODE_ZEROING);
                    vand(t_v, t_v, v01, preg16, MODE_ZEROING);
                    vmul(t_v, t_v, v16, preg16, MODE_ZEROING);
                    vor(l_v, l_v, t_v, preg16, MODE_ZEROING);
                    vsts(l_v, pLo, go, NORM_B16, preg16);

                    vlds(h_v, pHi, go, NORM);
                    vshrs(t_v, qh_v, sh_hi, preg16, MODE_ZEROING);
                    vand(t_v, t_v, v01, preg16, MODE_ZEROING);
                    vmul(t_v, t_v, v16, preg16, MODE_ZEROING);
                    vor(h_v, h_v, t_v, preg16, MODE_ZEROING);
                    vsts(h_v, pHi, go, NORM_B16, preg16);
                }
            }
        }
    }
}

__aicore__ inline void unpack_q6k_to_i8_u6(
    uint32_t cb,
    const AscendC::LocalTensor<uint8_t>&  ubQl,
    const AscendC::LocalTensor<uint8_t>&  ubQh,
    const AscendC::LocalTensor<uint16_t>& ubConst,
    const AscendC::LocalTensor<int8_t>&   ubOut_i8) {
    __ubuf__ uint16_t* pL = (__ubuf__ uint16_t*)ubQl.GetPhyAddr();
    __ubuf__ uint16_t* pH = (__ubuf__ uint16_t*)ubQh.GetPhyAddr();
    __ubuf__ uint16_t* pO = (__ubuf__ uint16_t*)ubOut_i8.GetPhyAddr();
    __ubuf__ uint16_t* pC = (__ubuf__ uint16_t*)ubConst.GetPhyAddr();

    const uint16_t n_halves = static_cast<uint16_t>(cb * 2u);
    __VEC_SCOPE__ {
        vector_u16 v0F, v03, v16, ql0, ql1, qh, q, t;
        vlds(v0F, pC,        0, NORM);
        vlds(v03, pC + 256u, 0, NORM);
        vlds(v16, pC + 384u, 0, NORM);
        uint32_t s16 = 16u;
        vector_bool preg16 = plt_b16(s16, POST_UPDATE);

        for (uint16_t h = 0; h < n_halves; ++h) {
            const uint32_t lo = static_cast<uint32_t>(h) * 32u;
            const uint32_t ho = static_cast<uint32_t>(h) * 16u;
            const uint32_t oo = static_cast<uint32_t>(h) * 64u;

            vlds(ql0, pL, lo,       NORM);
            vlds(ql1, pL, lo + 16u, NORM);
            vlds(qh,  pH, ho,       NORM);

            vand(q, ql0, v0F, preg16, MODE_ZEROING);
            vand(t, qh,  v03, preg16, MODE_ZEROING);
            vmul(t, t,   v16, preg16, MODE_ZEROING);
            vor(q, q, t, preg16, MODE_ZEROING);
            vsts(q, pO, oo, NORM_B16, preg16);

            vand(q, ql1, v0F, preg16, MODE_ZEROING);
            vshrs(t, qh, (int16_t)2, preg16, MODE_ZEROING);
            vand(t, t, v03, preg16, MODE_ZEROING);
            vmul(t, t, v16, preg16, MODE_ZEROING);
            vor(q, q, t, preg16, MODE_ZEROING);
            vsts(q, pO, oo + 16u, NORM_B16, preg16);

            vshrs(q, ql0, (int16_t)4, preg16, MODE_ZEROING);
            vand(q, q, v0F, preg16, MODE_ZEROING);
            vshrs(t, qh, (int16_t)4, preg16, MODE_ZEROING);
            vand(t, t, v03, preg16, MODE_ZEROING);
            vmul(t, t, v16, preg16, MODE_ZEROING);
            vor(q, q, t, preg16, MODE_ZEROING);
            vsts(q, pO, oo + 32u, NORM_B16, preg16);

            vshrs(q, ql1, (int16_t)4, preg16, MODE_ZEROING);
            vand(q, q, v0F, preg16, MODE_ZEROING);
            vshrs(t, qh, (int16_t)6, preg16, MODE_ZEROING);
            vand(t, t, v03, preg16, MODE_ZEROING);
            vmul(t, t, v16, preg16, MODE_ZEROING);
            vor(q, q, t, preg16, MODE_ZEROING);
            vsts(q, pO, oo + 48u, NORM_B16, preg16);
        }
    }
}

__aicore__ inline void load_kquant_blocks(
    uint32_t kind,
    const AscendC::GlobalTensor<uint8_t>& gB,
    uint64_t byte_off,
    uint32_t cb,
    const AscendC::LocalTensor<uint8_t>& ubQs,
    const AscendC::LocalTensor<uint8_t>& ubQh,
    const AscendC::LocalTensor<uint8_t>& ubHdr) {
    const AscendC::DataCopyPadExtParams<uint8_t> no_pad{false, 0, 0, 0};
    const uint16_t cnt = static_cast<uint16_t>(cb);

    if (kind == kKindQ4K) {
        AscendC::DataCopyPad(ubHdr, gB[byte_off],
                             AscendC::DataCopyExtParams{cnt, 16u, 128u, 0u, 0u}, no_pad);
        AscendC::DataCopyPad(ubQs,  gB[byte_off + 16u],
                             AscendC::DataCopyExtParams{cnt, 128u, 16u, 0u, 0u}, no_pad);
    } else if (kind == kKindQ5K) {
        AscendC::DataCopyPad(ubHdr, gB[byte_off],
                             AscendC::DataCopyExtParams{cnt, 16u, 160u, 0u, 0u}, no_pad);
        AscendC::DataCopyPad(ubQh,  gB[byte_off + 16u],
                             AscendC::DataCopyExtParams{cnt, 32u, 144u, 0u, 0u}, no_pad);
        AscendC::DataCopyPad(ubQs,  gB[byte_off + 48u],
                             AscendC::DataCopyExtParams{cnt, 128u, 48u, 0u, 0u}, no_pad);
    } else {
        AscendC::DataCopyPad(ubQs,  gB[byte_off],
                             AscendC::DataCopyExtParams{cnt, 128u, 82u, 0u, 0u}, no_pad);
        AscendC::DataCopyPad(ubQh,  gB[byte_off + 128u],
                             AscendC::DataCopyExtParams{cnt, 64u, 146u, 0u, 0u}, no_pad);
        AscendC::DataCopyPad(ubHdr, gB[byte_off + 192u],
                             AscendC::DataCopyExtParams{cnt, 18u, 192u, 0u, 0u}, no_pad);
    }
}

// Fast FP32-scale Q4_K / Q5_K split dequant for `cb` (<= 32) superblocks:
//   ubLoH[cb*128], ubHiH[cb*128] hold exact FP16 dequantized weights!
// Pre-multiplies d*sc and -dmin*m in FP32 (tiny 128-elem vectors) so ONLY 2 Brcb(32) calls
// and 1 Mul + 1 Add per half are executed on the big 4096-elem vectors!
__aicore__ inline void dequant_q4k_q5k_split_f16(
    uint32_t kind,
    uint32_t cb,
    const AscendC::LocalTensor<uint8_t>&  ubQs,
    const AscendC::LocalTensor<uint8_t>&  ubQh,
    const AscendC::LocalTensor<uint8_t>&  ubHdr,
    const AscendC::LocalTensor<uint16_t>& ubConst,
    const AscendC::LocalTensor<int8_t>&   ubLoI8,
    const AscendC::LocalTensor<int8_t>&   ubHiI8,
    const AscendC::LocalTensor<half>&     ubLoH,
    const AscendC::LocalTensor<half>&     ubHiH,
    const AscendC::LocalTensor<half>&     ubTmp1,
    const AscendC::LocalTensor<half>&     ubTmp2,
    const AscendC::LocalTensor<int8_t>&   ubScI8,
    const AscendC::LocalTensor<half>&     ubScH,
    const AscendC::LocalTensor<half>&     ubDH,
    const AscendC::LocalTensor<half>&     ubNdmH) {
    const uint32_t cb_half   = cb * 128u;
    const uint32_t n_sub4    = cb * 4u;
    const uint32_t n_sub4_p8 = (n_sub4 + 7u) & ~7u;

    unpack_q4k_q5k_to_i8(kind, cb, ubQs, ubQh, ubConst, ubLoI8, ubHiI8);

    const __ubuf__ uint8_t* hdr_ptr = (__ubuf__ uint8_t*)ubHdr.GetPhyAddr();
    __ubuf__ uint32_t* pSc = (__ubuf__ uint32_t*)ubScI8.GetPhyAddr();
    __ubuf__ half*     pD  = (__ubuf__ half*)ubDH.GetPhyAddr();
    __ubuf__ half*     pM  = (__ubuf__ half*)ubNdmH.GetPhyAddr();
    for (uint32_t i = 0; i < cb; ++i) {
        const __ubuf__ uint8_t*  h  = hdr_ptr + i * 32u;
        const __ubuf__ uint32_t* hw = reinterpret_cast<const __ubuf__ uint32_t*>(h + 4u);
        const uint32_t q0 = hw[0];
        const uint32_t q1 = hw[1];
        const uint32_t q2 = hw[2];
        const uint32_t sc_lo4 = q0 & 0x3F3F3F3Fu;
        const uint32_t m_lo4  = q1 & 0x3F3F3F3Fu;
        const uint32_t sc_hi4 = (q2 & 0x0F0F0F0Fu) | ((q0 & 0xC0C0C0C0u) >> 2);
        const uint32_t m_hi4  = ((q2 >> 4) & 0x0F0F0F0Fu) | ((q1 & 0xC0C0C0C0u) >> 2);
        pSc[0u  + i] = pack_even_bytes(sc_lo4, sc_hi4);
        pSc[32u + i] = pack_odd_bytes(sc_lo4, sc_hi4);
        pSc[64u + i] = pack_even_bytes(m_lo4, m_hi4);
        pSc[96u + i] = pack_odd_bytes(m_lo4, m_hi4);
        pD[i] = *reinterpret_cast<const __ubuf__ half*>(h + 0u);
        uint16_t dm_bits = *reinterpret_cast<const __ubuf__ uint16_t*>(h + 2u);
        dm_bits ^= 0x8000u;
        *reinterpret_cast<__ubuf__ uint16_t*>(pM + i) = dm_bits;
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    // Cast all 4 scale/min segments (512 int8 -> 512 half) and q (int8 -> half)
    AscendC::Cast(ubScH, ubScI8, AscendC::RoundMode::CAST_NONE, 512u);
    AscendC::Cast(ubLoH, ubLoI8, AscendC::RoundMode::CAST_NONE, cb_half);
    AscendC::Cast(ubHiH, ubHiI8, AscendC::RoundMode::CAST_NONE, cb_half);
    AscendC::PipeBarrier<PIPE_V>();

    // Pre-scale ubScH[0..511] by d (segments 0,1) and -dmin (segments 2,3) in FP32!
    // Use 32B-aligned scalar multiply (avoids Muls 16B alignment fault on dav-m300).
    auto ubScF  = ubTmp1.ReinterpretCast<float>();
    auto ubDF   = ubTmp2.ReinterpretCast<float>();
    auto ubNdmF = ubDF[256u];
    AscendC::Cast(ubScF,  ubScH,  AscendC::RoundMode::CAST_NONE, 512u);
    AscendC::Cast(ubDF,   ubDH,   AscendC::RoundMode::CAST_NONE, 32u);
    AscendC::Cast(ubNdmF, ubNdmH, AscendC::RoundMode::CAST_NONE, 32u);
    AscendC::PipeBarrier<PIPE_ALL>();
    __ubuf__ float* pScF = (__ubuf__ float*)ubScF.GetPhyAddr();
    for (uint32_t i = 0; i < cb; ++i) {
        const float d   = ubDF.GetValue(i);
        const float ndm = ubNdmF.GetValue(i);
        const uint32_t o = i * 4u;
        pScF[0u   + o + 0u] *= d;   pScF[0u   + o + 1u] *= d;   pScF[0u   + o + 2u] *= d;   pScF[0u   + o + 3u] *= d;
        pScF[128u + o + 0u] *= d;   pScF[128u + o + 1u] *= d;   pScF[128u + o + 2u] *= d;   pScF[128u + o + 3u] *= d;
        pScF[256u + o + 0u] *= ndm; pScF[256u + o + 1u] *= ndm; pScF[256u + o + 2u] *= ndm; pScF[256u + o + 3u] *= ndm;
        pScF[384u + o + 0u] *= ndm; pScF[384u + o + 1u] *= ndm; pScF[384u + o + 2u] *= ndm; pScF[384u + o + 3u] *= ndm;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Cast(ubScH, ubScF, AscendC::RoundMode::CAST_RINT, 512u);
    AscendC::PipeBarrier<PIPE_V>();

    // LO half: only 2 Brcb(32) + 1 Mul + 1 Add!
    brcb_repeat_32(ubTmp1, ubScH[0u],   n_sub4_p8);
    brcb_repeat_32(ubTmp2, ubScH[256u], n_sub4_p8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(ubLoH, ubLoH, ubTmp1, cb_half);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(ubLoH, ubLoH, ubTmp2, cb_half);

    // HI half: only 2 Brcb(32) + 1 Mul + 1 Add!
    brcb_repeat_32(ubTmp1, ubScH[128u], n_sub4_p8);
    brcb_repeat_32(ubTmp2, ubScH[384u], n_sub4_p8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(ubHiH, ubHiH, ubTmp1, cb_half);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(ubHiH, ubHiH, ubTmp2, cb_half);
    AscendC::PipeBarrier<PIPE_V>();
}

// Ultra-fast ZERO-scalar-scale-copy Q6_K linear dequant for `cb` (<= 32) superblocks!
// Scales are extracted from ubHdr_i8 via ONE Cast(half, int8_t) + ONE Adds(mask=16)!
// Pre-multiplies sc * d in FP32 (512 floats) -> ONE Brcb(16) + ONE Mul(8192)!
__aicore__ inline void dequant_q6k_linear_f16(
    uint32_t cb,
    const AscendC::LocalTensor<uint8_t>&  ubQs,
    const AscendC::LocalTensor<uint8_t>&  ubQh,
    const AscendC::LocalTensor<uint8_t>&  ubHdr,
    const AscendC::LocalTensor<uint16_t>& ubConst,
    const AscendC::LocalTensor<int8_t>&   ubQ6I8,
    const AscendC::LocalTensor<half>&     ubOutH,
    const AscendC::LocalTensor<half>&     ubTmp1,
    const AscendC::LocalTensor<half>&     ubTmp2,
    const AscendC::LocalTensor<int8_t>&   ubScI8,
    const AscendC::LocalTensor<half>&     ubScH,
    const AscendC::LocalTensor<half>&     ubDH) {
    (void)ubScI8;
    const uint32_t cb_elems = cb * kQkK;
    const uint32_t sc_cnt   = cb * 16u;
    const uint32_t sc_pad8  = (sc_cnt + 7u) & ~7u;

    // 1. Vector unpack q -> [0..63] int8
    unpack_q6k_to_i8_u6(cb, ubQs, ubQh, ubConst, ubQ6I8);

    // 2. Vector extract ALL cb*16 int8 scales from ubHdr (stride 32B) — ZERO scalar loop!
    auto ubHdrI8 = ubHdr.ReinterpretCast<int8_t>();
    auto ubHdrH  = ubHdr.ReinterpretCast<half>();
    auto ubHdrPadH = ubTmp2;  // 16 KB scratch (cb * 32 halfs <= 2 KB)
    AscendC::Cast(ubHdrPadH, ubHdrI8, AscendC::RoundMode::CAST_NONE, cb * 32u);
    AscendC::PipeBarrier<PIPE_V>();
    // Compact [16 valid scale halfs, 16 pad halfs] -> contiguous cb*16 halfs!
    AscendC::Adds(ubScH, ubHdrPadH, static_cast<half>(0.0f), 16u, static_cast<uint8_t>(cb),
                  AscendC::UnaryRepeatParams{1, 1, 1, 2});

    // 3. Copy just 1 half `d` per block (16x fewer scalar ops than before!)
    __ubuf__ half* pD = (__ubuf__ half*)ubDH.GetPhyAddr();
    const __ubuf__ half* hp_h = (__ubuf__ half*)ubHdrH.GetPhyAddr();
    for (uint32_t i = 0; i < cb; ++i) {
        pD[i] = hp_h[i * 16u + 8u];
    }

    // 4. Cast q -> half, subtract 32.0h
    AscendC::Cast(ubOutH, ubQ6I8, AscendC::RoundMode::CAST_NONE, cb_elems);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Adds(ubOutH, ubOutH, static_cast<half>(-32.0f), cb_elems);

    // 5. Multiply sc[0..15] * d in FP32 (512 floats) -> zero underflow, NO 16x Brcb!
    auto ubScF = ubTmp1.ReinterpretCast<float>();
    auto ubDF  = ubTmp2.ReinterpretCast<float>();
    AscendC::Cast(ubScF, ubScH, AscendC::RoundMode::CAST_NONE, sc_cnt);
    AscendC::Cast(ubDF,  ubDH,  AscendC::RoundMode::CAST_NONE, cb);
    AscendC::PipeBarrier<PIPE_V>();
    const AscendC::BrcbRepeatParams bp_f16(2, 16);
    const uint32_t cb_p8 = (cb + 7u) & ~7u;
    const uint8_t d_rep = static_cast<uint8_t>(cb_p8 / 8u);
    auto ubDF16 = ubDF[64u];
    AscendC::Brcb(ubDF16[0], ubDF, d_rep, bp_f16);
    AscendC::Brcb(ubDF16[8], ubDF, d_rep, bp_f16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(ubScF, ubScF, ubDF16, sc_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ubScH, ubScF, AscendC::RoundMode::CAST_RINT, sc_cnt);
    AscendC::PipeBarrier<PIPE_V>();

    // 6. ONE single Brcb(16) + ONE single Mul(cb_elems)!
    AscendC::Brcb(ubTmp1, ubScH, static_cast<uint8_t>(sc_pad8 / 8u), AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(ubOutH, ubOutH, ubTmp1, cb_elems);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void interleave_32h_to_linear(const AscendC::LocalTensor<half>& ubOut,
                                                const AscendC::LocalTensor<half>& ubLoH,
                                                const AscendC::LocalTensor<half>& ubHiH,
                                                uint32_t cb) {
    const uint32_t n_sub4 = cb * 4u;
    const AscendC::UnaryRepeatParams up{1, 1, 4, 2};
    AscendC::Adds(ubOut[0],  ubLoH, static_cast<half>(0.0f), 32, static_cast<uint8_t>(n_sub4), up);
    AscendC::Adds(ubOut[32], ubHiH, static_cast<half>(0.0f), 32, static_cast<uint8_t>(n_sub4), up);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void gemv_kquant_batched(
    const AscendC::GlobalTensor<float>&   gA,
    const AscendC::GlobalTensor<uint8_t>& gB,
    const AscendC::GlobalTensor<float>&   gC,
    uint32_t kind,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t a_row_stride,
    uint64_t b_base_bytes,
    uint64_t c_base_elem,
    uint32_t c_row_stride,
    const AscendC::LocalTensor<uint8_t>&  ubQs,
    const AscendC::LocalTensor<uint8_t>&  ubQh,
    const AscendC::LocalTensor<uint8_t>&  ubHdr,
    const AscendC::LocalTensor<uint16_t>& ubConst,
    const AscendC::LocalTensor<int8_t>&   ubLoI8,
    const AscendC::LocalTensor<int8_t>&   ubHiI8,
    const AscendC::LocalTensor<half>&     ubLoH,
    const AscendC::LocalTensor<half>&     ubHiH,
    const AscendC::LocalTensor<half>&     ubTmp1,
    const AscendC::LocalTensor<half>&     ubTmp2,
    const AscendC::LocalTensor<int8_t>&   ubScI8,
    const AscendC::LocalTensor<half>&     ubScH,
    const AscendC::LocalTensor<half>&     ubDH,
    const AscendC::LocalTensor<half>&     ubNdmH,
    const AscendC::LocalTensor<float>&    ubWF32,
    const AscendC::LocalTensor<float>&    ubA0,
    const AscendC::LocalTensor<float>&    ubA1,
    const AscendC::LocalTensor<float>&    ubDots,
    const AscendC::LocalTensor<float>&    ubOut) {
    constexpr uint32_t kMaxTileBlks = 32u;
    const uint32_t nb_k      = K / kQkK;
    const uint32_t blk_bytes = kquant_block_bytes(kind);
    const uint64_t row_bytes = static_cast<uint64_t>(nb_k) * blk_bytes;

    if (nb_k <= kMaxTileBlks) {
        const uint32_t R_max = kMaxTileBlks / nb_k;
        const uint32_t R_cap = (R_max > 32u) ? 32u : R_max;

        for (uint32_t m = 0; m < M; ++m) {
            const uint64_t a_off = static_cast<uint64_t>(m) * a_row_stride;
            if (kind == kKindQ6K) {
                AscendC::DataCopy(ubA0, gA[a_off], K);
            } else {
                const AscendC::DataCopyParams gather_p{static_cast<uint16_t>(nb_k * 4u), 4u, 4u, 0u};
                AscendC::DataCopy(ubA0, gA[a_off],       gather_p);
                AscendC::DataCopy(ubA1, gA[a_off + 32u], gather_p);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            const uint32_t k_half     = nb_k * 128u;
            const uint32_t n_sub_k64  = K / 64u;
            const uint32_t n_sub_kh64 = k_half / 64u;

            for (uint32_t n0 = 0; n0 < N; n0 += R_cap) {
                const uint32_t nr = (N - n0 < R_cap) ? (N - n0) : R_cap;
                const uint32_t cb = nr * nb_k;
                const uint64_t b_off = b_base_bytes + static_cast<uint64_t>(n0) * row_bytes;

                load_kquant_blocks(kind, gB, b_off, cb, ubQs, ubQh, ubHdr);
                AscendC::PipeBarrier<PIPE_ALL>();

                if (kind == kKindQ6K) {
                    dequant_q6k_linear_f16(cb, ubQs, ubQh, ubHdr, ubConst, ubLoI8,
                                           ubLoH, ubTmp1, ubTmp2, ubScI8, ubScH, ubDH);
                    AscendC::Cast(ubWF32, ubLoH, AscendC::RoundMode::CAST_NONE, cb * kQkK);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0; r < nr; ++r) {
                        AscendC::Mul(ubWF32[r * K], ubWF32[r * K], ubA0, K);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0; r < nr; ++r) {
                        AscendC::WholeReduceSum(ubDots[r * 128u], ubWF32[r * K], 64,
                                                static_cast<int32_t>(n_sub_k64), 1, 1, 8);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0; r < nr; ++r) {
                        AscendC::WholeReduceSum(ubOut[r], ubDots[r * 128u],
                                                static_cast<int32_t>(n_sub_k64), 1, 1, 1, 8);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    dequant_q4k_q5k_split_f16(kind, cb, ubQs, ubQh, ubHdr, ubConst,
                                              ubLoI8, ubHiI8, ubLoH, ubHiH, ubTmp1, ubTmp2,
                                              ubScI8, ubScH, ubDH, ubNdmH);
                    AscendC::Cast(ubWF32, ubLoH, AscendC::RoundMode::CAST_NONE, cb * 128u);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0; r < nr; ++r) {
                        AscendC::Mul(ubWF32[r * k_half], ubWF32[r * k_half], ubA0, k_half);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0; r < nr; ++r) {
                        AscendC::WholeReduceSum(ubDots[r * 64u], ubWF32[r * k_half], 64,
                                                static_cast<int32_t>(n_sub_kh64), 1, 1, 8);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubWF32, ubHiH, AscendC::RoundMode::CAST_NONE, cb * 128u);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0; r < nr; ++r) {
                        AscendC::Mul(ubWF32[r * k_half], ubWF32[r * k_half], ubA1, k_half);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0; r < nr; ++r) {
                        AscendC::WholeReduceSum(ubDots[2048u + r * 64u], ubWF32[r * k_half], 64,
                                                static_cast<int32_t>(n_sub_kh64), 1, 1, 8);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0; r < nr; ++r) {
                        AscendC::Add(ubDots[r * 64u], ubDots[r * 64u], ubDots[2048u + r * 64u], n_sub_kh64);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0; r < nr; ++r) {
                        AscendC::WholeReduceSum(ubOut[r], ubDots[r * 64u],
                                                static_cast<int32_t>(n_sub_kh64), 1, 1, 1, 8);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::PipeBarrier<PIPE_ALL>();
                const uint64_t c_off = c_base_elem + static_cast<uint64_t>(m) * c_row_stride + n0;
                AscendC::DataCopyPad(gC[c_off], ubOut,
                                     AscendC::DataCopyExtParams{1u, nr * static_cast<uint32_t>(sizeof(float)), 0u, 0u, 0u});
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        return;
    }

    for (uint32_t m = 0; m < M; ++m) {
        const uint64_t a_row = static_cast<uint64_t>(m) * a_row_stride;
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t b0 = 0; b0 < nb_k; b0 += kMaxTileBlks) {
                const uint32_t cb = (nb_k - b0 < kMaxTileBlks) ? (nb_k - b0) : kMaxTileBlks;
                const uint32_t cb_elems = cb * kQkK;
                const uint32_t cb_half  = cb * 128u;
                const uint64_t b_off = b_base_bytes + static_cast<uint64_t>(n) * row_bytes +
                                       static_cast<uint64_t>(b0) * blk_bytes;
                load_kquant_blocks(kind, gB, b_off, cb, ubQs, ubQh, ubHdr);
                if (kind == kKindQ6K) {
                    AscendC::DataCopy(ubA0, gA[a_row + b0 * kQkK], cb_elems);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    dequant_q6k_linear_f16(cb, ubQs, ubQh, ubHdr, ubConst, ubLoI8,
                                           ubLoH, ubTmp1, ubTmp2, ubScI8, ubScH, ubDH);
                    AscendC::Cast(ubWF32, ubLoH, AscendC::RoundMode::CAST_NONE, cb_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubWF32, ubWF32, ubA0, cb_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    const uint32_t n64 = cb_elems / 64u;
                    AscendC::WholeReduceSum(ubDots, ubWF32, 64, static_cast<int32_t>(n64), 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(ubOut, ubDots, static_cast<int32_t>(n64), 1, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    acc += ubOut.GetValue(0);
                } else {
                    const AscendC::DataCopyParams gather_p{static_cast<uint16_t>(cb * 4u), 4u, 4u, 0u};
                    AscendC::DataCopy(ubA0, gA[a_row + b0 * kQkK],       gather_p);
                    AscendC::DataCopy(ubA1, gA[a_row + b0 * kQkK + 32u], gather_p);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    dequant_q4k_q5k_split_f16(kind, cb, ubQs, ubQh, ubHdr, ubConst,
                                              ubLoI8, ubHiI8, ubLoH, ubHiH, ubTmp1, ubTmp2,
                                              ubScI8, ubScH, ubDH, ubNdmH);
                    const uint32_t n64 = cb_half / 64u;
                    AscendC::Cast(ubWF32, ubLoH, AscendC::RoundMode::CAST_NONE, cb_half);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubWF32, ubWF32, ubA0, cb_half);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(ubDots, ubWF32, 64, static_cast<int32_t>(n64), 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ubWF32, ubHiH, AscendC::RoundMode::CAST_NONE, cb_half);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubWF32, ubWF32, ubA1, cb_half);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(ubDots[128u], ubWF32, 64, static_cast<int32_t>(n64), 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubDots, ubDots, ubDots[128u], n64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(ubOut, ubDots, static_cast<int32_t>(n64), 1, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    acc += ubOut.GetValue(0);
                }
            }
            ubOut.SetValue(0, acc);
            AscendC::PipeBarrier<PIPE_ALL>();
            const uint64_t c_off = c_base_elem + static_cast<uint64_t>(m) * c_row_stride + n;
            AscendC::DataCopyPad(gC[c_off], ubOut,
                                 AscendC::DataCopyExtParams{1u, sizeof(float), 0u, 0u, 0u});
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_dequant_kquant_f16(asckit_kquant_params_t p) {
    if (p.N == 0u || p.K == 0u || (p.K % kQkK) != 0u || p.kind > kKindQ6K) return;

    const uint64_t total_blks  = (static_cast<uint64_t>(p.N) * p.K) / kQkK;
    const uint64_t total_elems = static_cast<uint64_t>(p.N) * p.K;
    const uint32_t blk_bytes   = kquant_block_bytes(p.kind);

    constexpr uint32_t kTileBlks = 32u;

    AscendC::GlobalTensor<uint8_t> gB;
    AscendC::GlobalTensor<half>    gOut;
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.B), total_blks * blk_bytes);
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.C), total_elems);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bQh, bHdr, bConst;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bLoI8, bHiI8, bLoH, bHiH, bOutH;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bTmp1, bTmp2, bScI8, bScH, bDH, bNdmH;

    pipe.InitBuffer(bQs,    kTileBlks * 128u);
    pipe.InitBuffer(bQh,    kTileBlks * 64u);
    pipe.InitBuffer(bHdr,   kTileBlks * 32u);
    pipe.InitBuffer(bConst, 512u * sizeof(uint16_t));
    pipe.InitBuffer(bLoI8,  kTileBlks * 256u);
    pipe.InitBuffer(bHiI8,  kTileBlks * 128u);
    pipe.InitBuffer(bLoH,   kTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bHiH,   kTileBlks * 128u * sizeof(half));
    pipe.InitBuffer(bOutH,  kTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bTmp1,  kTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bTmp2,  kTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bScI8,  512u);
    pipe.InitBuffer(bScH,   512u * sizeof(half));
    pipe.InitBuffer(bDH,    kTileBlks * sizeof(half));
    pipe.InitBuffer(bNdmH,  kTileBlks * sizeof(half));

    auto ubQs    = bQs.Get<uint8_t>();
    auto ubQh    = bQh.Get<uint8_t>();
    auto ubHdr   = bHdr.Get<uint8_t>();
    auto ubConst = bConst.Get<uint16_t>();
    auto ubLoI8  = bLoI8.Get<int8_t>();
    auto ubHiI8  = bHiI8.Get<int8_t>();
    auto ubLoH   = bLoH.Get<half>();
    auto ubHiH   = bHiH.Get<half>();
    auto ubOutH  = bOutH.Get<half>();
    auto ubTmp1  = bTmp1.Get<half>();
    auto ubTmp2  = bTmp2.Get<half>();
    auto ubScI8  = bScI8.Get<int8_t>();
    auto ubScH   = bScH.Get<half>();
    auto ubDH    = bDH.Get<half>();
    auto ubNdmH  = bNdmH.Get<half>();

    init_kquant_masks(ubConst);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint64_t b0 = 0; b0 < total_blks; b0 += kTileBlks) {
        const uint32_t cb = (total_blks - b0 < kTileBlks) ? static_cast<uint32_t>(total_blks - b0) : kTileBlks;
        const uint32_t cb_elems = cb * kQkK;
        load_kquant_blocks(p.kind, gB, b0 * blk_bytes, cb, ubQs, ubQh, ubHdr);
        AscendC::PipeBarrier<PIPE_ALL>();

        if (p.kind == kKindQ6K) {
            dequant_q6k_linear_f16(cb, ubQs, ubQh, ubHdr, ubConst, ubLoI8,
                                   ubOutH, ubTmp1, ubTmp2, ubScI8, ubScH, ubDH);
        } else {
            dequant_q4k_q5k_split_f16(p.kind, cb, ubQs, ubQh, ubHdr, ubConst,
                                      ubLoI8, ubHiI8, ubLoH, ubHiH, ubTmp1, ubTmp2,
                                      ubScI8, ubScH, ubDH, ubNdmH);
            interleave_32h_to_linear(ubOutH, ubLoH, ubHiH, cb);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gOut[b0 * kQkK], ubOutH, cb_elems);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void asckit_k_gemv_kquant_f32(asckit_kquant_params_t p) {
    if (p.M == 0u || p.N == 0u || p.K == 0u || (p.K % kQkK) != 0u || p.kind > kKindQ6K) return;

    constexpr uint32_t kMaxTileBlks = 32u;
    const uint32_t blk_bytes = kquant_block_bytes(p.kind);

    AscendC::GlobalTensor<float>   gA, gC;
    AscendC::GlobalTensor<uint8_t> gB;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.A), static_cast<uint64_t>(p.M) * p.K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.B), static_cast<uint64_t>(p.N) * (p.K / kQkK) * blk_bytes);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.C), static_cast<uint64_t>(p.M) * p.N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bQh, bHdr, bConst;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bLoI8, bHiI8, bLoH, bHiH, bTmp1, bTmp2;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScI8, bScH, bDH, bNdmH;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bWF32, bA0, bA1, bDots, bOut;

    pipe.InitBuffer(bQs,    kMaxTileBlks * 128u);
    pipe.InitBuffer(bQh,    kMaxTileBlks * 64u);
    pipe.InitBuffer(bHdr,   kMaxTileBlks * 32u);
    pipe.InitBuffer(bConst, 512u * sizeof(uint16_t));
    pipe.InitBuffer(bLoI8,  kMaxTileBlks * 256u);
    pipe.InitBuffer(bHiI8,  kMaxTileBlks * 128u);
    pipe.InitBuffer(bLoH,   kMaxTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bHiH,   kMaxTileBlks * 128u * sizeof(half));
    pipe.InitBuffer(bTmp1,  kMaxTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bTmp2,  kMaxTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bScI8,  512u);
    pipe.InitBuffer(bScH,   512u * sizeof(half));
    pipe.InitBuffer(bDH,    kMaxTileBlks * sizeof(half));
    pipe.InitBuffer(bNdmH,  kMaxTileBlks * sizeof(half));
    pipe.InitBuffer(bWF32,  kMaxTileBlks * 256u * sizeof(float));
    pipe.InitBuffer(bA0,    kMaxTileBlks * 256u * sizeof(float));
    pipe.InitBuffer(bA1,    kMaxTileBlks * 128u * sizeof(float));
    pipe.InitBuffer(bDots,  4096u * sizeof(float));
    pipe.InitBuffer(bOut,   64u * sizeof(float));

    auto ubConst = bConst.Get<uint16_t>();
    init_kquant_masks(ubConst);
    AscendC::PipeBarrier<PIPE_ALL>();

    gemv_kquant_batched(gA, gB, gC, p.kind, p.M, p.N, p.K,
                        p.K, 0u, 0u, p.N,
                        bQs.Get<uint8_t>(), bQh.Get<uint8_t>(), bHdr.Get<uint8_t>(), ubConst,
                        bLoI8.Get<int8_t>(), bHiI8.Get<int8_t>(),
                        bLoH.Get<half>(), bHiH.Get<half>(),
                        bTmp1.Get<half>(), bTmp2.Get<half>(),
                        bScI8.Get<int8_t>(), bScH.Get<half>(),
                        bDH.Get<half>(), bNdmH.Get<half>(),
                        bWF32.Get<float>(), bA0.Get<float>(), bA1.Get<float>(),
                        bDots.Get<float>(), bOut.Get<float>());
}

extern "C" __global__ __aicore__ void asckit_k_mul_mat_id_kquant_f32(asckit_kquant_id_params_t p) {
    if (p.N == 0u || p.K == 0u || (p.K % kQkK) != 0u || p.kind > kKindQ6K ||
        p.n_expert == 0u || p.n_used == 0u || p.n_tokens == 0u ||
        (p.n_b != 1u && p.n_b != p.n_used)) return;

    constexpr uint32_t kMaxTileBlks = 32u;

    AscendC::GlobalTensor<float>   gA, gC;
    AscendC::GlobalTensor<uint8_t> gB;
    AscendC::GlobalTensor<int32_t> gIds;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.A),
                       static_cast<uint64_t>(p.n_tokens) * p.n_b * p.K);
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.B_base),
                       static_cast<uint64_t>(p.n_expert) * p.b_stride_bytes);
    gIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.ids),
                         static_cast<uint64_t>(p.n_tokens) * p.n_used);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.C),
                       static_cast<uint64_t>(p.n_tokens) * p.n_used * p.N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bQh, bHdr, bConst;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bLoI8, bHiI8, bLoH, bHiH, bTmp1, bTmp2;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScI8, bScH, bDH, bNdmH;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bWF32, bA0, bA1, bDots, bOut, bZero;

    pipe.InitBuffer(bQs,    kMaxTileBlks * 128u);
    pipe.InitBuffer(bQh,    kMaxTileBlks * 64u);
    pipe.InitBuffer(bHdr,   kMaxTileBlks * 32u);
    pipe.InitBuffer(bConst, 512u * sizeof(uint16_t));
    pipe.InitBuffer(bLoI8,  kMaxTileBlks * 256u);
    pipe.InitBuffer(bHiI8,  kMaxTileBlks * 128u);
    pipe.InitBuffer(bLoH,   kMaxTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bHiH,   kMaxTileBlks * 128u * sizeof(half));
    pipe.InitBuffer(bTmp1,  kMaxTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bTmp2,  kMaxTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bScI8,  512u);
    pipe.InitBuffer(bScH,   512u * sizeof(half));
    pipe.InitBuffer(bDH,    kMaxTileBlks * sizeof(half));
    pipe.InitBuffer(bNdmH,  kMaxTileBlks * sizeof(half));
    pipe.InitBuffer(bWF32,  kMaxTileBlks * 256u * sizeof(float));
    pipe.InitBuffer(bA0,    kMaxTileBlks * 256u * sizeof(float));
    pipe.InitBuffer(bA1,    kMaxTileBlks * 128u * sizeof(float));
    pipe.InitBuffer(bDots,  4096u * sizeof(float));
    pipe.InitBuffer(bOut,   64u * sizeof(float));
    pipe.InitBuffer(bZero,  256u * sizeof(float));

    auto ubConst = bConst.Get<uint16_t>();
    auto ubZero  = bZero.Get<float>();
    init_kquant_masks(ubConst);
    AscendC::Duplicate(ubZero, 0.0f, 256);
    AscendC::PipeBarrier<PIPE_ALL>();

    const uint32_t total_jobs = p.n_tokens * p.n_used;
    for (uint32_t job = 0; job < total_jobs; ++job) {
        const int32_t eid = gIds.GetValue(job);
        const uint32_t t    = job / p.n_used;
        const uint32_t slot = job % p.n_used;
        const uint64_t c_off = static_cast<uint64_t>(job) * p.N;

        if (eid < 0 || static_cast<uint32_t>(eid) >= p.n_expert) {
            for (uint32_t n0 = 0; n0 < p.N; n0 += 256u) {
                const uint32_t cnt = (p.N - n0 < 256u) ? (p.N - n0) : 256u;
                AscendC::DataCopyPad(gC[c_off + n0], ubZero,
                                     AscendC::DataCopyExtParams{1u, cnt * static_cast<uint32_t>(sizeof(float)), 0u, 0u, 0u});
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            continue;
        }

        const uint64_t a_row = static_cast<uint64_t>(t) * p.n_b + (p.n_b == 1u ? 0u : slot);
        AscendC::GlobalTensor<float> gAt;
        gAt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.A) + a_row * p.K, p.K);

        gemv_kquant_batched(gAt, gB, gC, p.kind, 1u, p.N, p.K,
                            p.K, static_cast<uint64_t>(eid) * p.b_stride_bytes, c_off, p.N,
                            bQs.Get<uint8_t>(), bQh.Get<uint8_t>(), bHdr.Get<uint8_t>(), ubConst,
                            bLoI8.Get<int8_t>(), bHiI8.Get<int8_t>(),
                            bLoH.Get<half>(), bHiH.Get<half>(),
                            bTmp1.Get<half>(), bTmp2.Get<half>(),
                            bScI8.Get<int8_t>(), bScH.Get<half>(),
                            bDH.Get<half>(), bNdmH.Get<half>(),
                            bWF32.Get<float>(), bA0.Get<float>(), bA1.Get<float>(),
                            bDots.Get<float>(), bOut.Get<float>());
    }
}

extern "C" __global__ __aicore__ void asckit_k_get_rows_kquant_f32(asckit_rows_params_t p) {
    const uint32_t kind = p.reserved;
    if (p.n_idx == 0u || p.cols == 0u || (p.cols % kQkK) != 0u || kind > kKindQ6K) return;

    const uint32_t nb_k      = p.cols / kQkK;
    const uint32_t blk_bytes = kquant_block_bytes(kind);
    const uint64_t row_bytes = static_cast<uint64_t>(nb_k) * blk_bytes;

    constexpr uint32_t kTileBlks = 16u;

    AscendC::GlobalTensor<uint8_t> gSrc;
    AscendC::GlobalTensor<float>   gDst;
    gSrc.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.src), static_cast<uint64_t>(p.src_rows) * row_bytes);
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.dst), static_cast<uint64_t>(p.n_idx) * p.cols);

    __gm__ int32_t* idx_i32 = reinterpret_cast<__gm__ int32_t*>(p.idx);
    __gm__ int64_t* idx_i64 = reinterpret_cast<__gm__ int64_t*>(p.idx);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bQh, bHdr, bConst;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bLoI8, bHiI8, bLoH, bHiH, bOutH;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bTmp1, bTmp2, bScI8, bScH, bDH, bNdmH, bF32;

    pipe.InitBuffer(bQs,    kTileBlks * 128u);
    pipe.InitBuffer(bQh,    kTileBlks * 64u);
    pipe.InitBuffer(bHdr,   kTileBlks * 32u);
    pipe.InitBuffer(bConst, 512u * sizeof(uint16_t));
    pipe.InitBuffer(bLoI8,  kTileBlks * 256u);
    pipe.InitBuffer(bHiI8,  kTileBlks * 128u);
    pipe.InitBuffer(bLoH,   kTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bHiH,   kTileBlks * 128u * sizeof(half));
    pipe.InitBuffer(bOutH,  kTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bTmp1,  kTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bTmp2,  kTileBlks * 256u * sizeof(half));
    pipe.InitBuffer(bScI8,  512u);
    pipe.InitBuffer(bScH,   512u * sizeof(half));
    pipe.InitBuffer(bDH,    kTileBlks * sizeof(half));
    pipe.InitBuffer(bNdmH,  kTileBlks * sizeof(half));
    pipe.InitBuffer(bF32,   kTileBlks * 256u * sizeof(float));

    auto ubQs    = bQs.Get<uint8_t>();
    auto ubQh    = bQh.Get<uint8_t>();
    auto ubHdr   = bHdr.Get<uint8_t>();
    auto ubConst = bConst.Get<uint16_t>();
    auto ubLoI8  = bLoI8.Get<int8_t>();
    auto ubHiI8  = bHiI8.Get<int8_t>();
    auto ubLoH   = bLoH.Get<half>();
    auto ubHiH   = bHiH.Get<half>();
    auto ubOutH  = bOutH.Get<half>();
    auto ubTmp1  = bTmp1.Get<half>();
    auto ubTmp2  = bTmp2.Get<half>();
    auto ubScI8  = bScI8.Get<int8_t>();
    auto ubScH   = bScH.Get<half>();
    auto ubDH    = bDH.Get<half>();
    auto ubNdmH  = bNdmH.Get<half>();
    auto ubF32   = bF32.Get<float>();

    init_kquant_masks(ubConst);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t r = 0; r < p.n_idx; ++r) {
        const int64_t row_id = p.idx_is_i64 ? idx_i64[r] : static_cast<int64_t>(idx_i32[r]);
        const uint64_t dst_row = static_cast<uint64_t>(r) * p.cols;
        if (row_id < 0 || row_id >= static_cast<int64_t>(p.src_rows)) {
            AscendC::Duplicate(ubF32, 0.0f, kTileBlks * kQkK);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t b0 = 0; b0 < nb_k; b0 += kTileBlks) {
                const uint32_t cb = (nb_k - b0 < kTileBlks) ? (nb_k - b0) : kTileBlks;
                AscendC::DataCopy(gDst[dst_row + b0 * kQkK], ubF32, cb * kQkK);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            continue;
        }

        const uint64_t src_row_off = static_cast<uint64_t>(row_id) * row_bytes;
        for (uint32_t b0 = 0; b0 < nb_k; b0 += kTileBlks) {
            const uint32_t cb = (nb_k - b0 < kTileBlks) ? (nb_k - b0) : kTileBlks;
            const uint32_t cb_elems = cb * kQkK;
            load_kquant_blocks(kind, gSrc, src_row_off + static_cast<uint64_t>(b0) * blk_bytes,
                               cb, ubQs, ubQh, ubHdr);
            AscendC::PipeBarrier<PIPE_ALL>();

            if (kind == kKindQ6K) {
                dequant_q6k_linear_f16(cb, ubQs, ubQh, ubHdr, ubConst, ubLoI8,
                                       ubOutH, ubTmp1, ubTmp2, ubScI8, ubScH, ubDH);
            } else {
                dequant_q4k_q5k_split_f16(kind, cb, ubQs, ubQh, ubHdr, ubConst,
                                          ubLoI8, ubHiI8, ubLoH, ubHiH, ubTmp1, ubTmp2,
                                          ubScI8, ubScH, ubDH, ubNdmH);
                interleave_32h_to_linear(ubOutH, ubLoH, ubHiH, cb);
            }

            AscendC::Cast(ubF32, ubOutH, AscendC::RoundMode::CAST_NONE, cb_elems);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gDst[dst_row + b0 * kQkK], ubF32, cb_elems);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}
