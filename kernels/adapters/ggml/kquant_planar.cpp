#include "kernel_operator.h"
#include "abi_params.h"

namespace {

static constexpr uint32_t kQkK     = 256u;
static constexpr uint32_t kKindQ4K = 0u;
static constexpr uint32_t kKindQ5K = 1u;
static constexpr uint32_t kKindQ6K = 2u;

__aicore__ inline void init_masks(const AscendC::LocalTensor<uint16_t>& ubC) {
    AscendC::Duplicate(ubC[0],   static_cast<uint16_t>(0x0F0Fu), 128);
    AscendC::Duplicate(ubC[128], static_cast<uint16_t>(0x0101u), 128);
    AscendC::Duplicate(ubC[256], static_cast<uint16_t>(0x0303u), 128);
    AscendC::Duplicate(ubC[384], static_cast<uint16_t>(0x0010u), 128);
}

// Pure 1D load helper: fast 1D DataCopy when byte count is 32B-aligned, else DataCopyPad tail.
template <typename T>
__aicore__ inline void load_1d(const AscendC::LocalTensor<T>& dst,
                               const AscendC::GlobalTensor<T>& src,
                               uint64_t off_elems,
                               uint32_t count_elems) {
    const uint32_t bytes = count_elems * static_cast<uint32_t>(sizeof(T));
    if ((bytes & 31u) == 0u) {
        AscendC::DataCopy(dst, src[off_elems], count_elems);
    } else {
        AscendC::DataCopyExtParams ep{1u, bytes, 0u, 0u, 0u};
        AscendC::DataCopyPadExtParams<T> pp{false, 0u, 0u, static_cast<T>(0)};
        AscendC::DataCopyPad(dst, src[off_elems], ep, pp);
    }
}

// Unpack Q4_K / Q5_K nibbles directly into linear order ubOut_i8[cb * 256] (32B chunks interleaved!).
// Full-width 256B PAT_ALL via vsldb/vsstb (8x fewer vector ops than p16!), zero scalar ops!
__aicore__ inline void unpack_q4k_q5k_linear_i8(
    uint32_t kind,
    uint32_t cb,
    const AscendC::LocalTensor<uint8_t>&  ubQs,
    const AscendC::LocalTensor<uint8_t>&  ubQh,
    const AscendC::LocalTensor<uint16_t>& ubC,
    const AscendC::LocalTensor<int8_t>&   ubOut_i8) {
    __ubuf__ uint16_t* pS = (__ubuf__ uint16_t*)ubQs.GetPhyAddr();
    __ubuf__ uint16_t* pH = (__ubuf__ uint16_t*)ubQh.GetPhyAddr();
    __ubuf__ uint16_t* pO = (__ubuf__ uint16_t*)ubOut_i8.GetPhyAddr();
    __ubuf__ uint16_t* pC = (__ubuf__ uint16_t*)ubC.GetPhyAddr();

    // Each block has 4 groups of 32 bytes (16 u16) -> 64 bytes (32 u16) linear [lo, hi].
    const uint16_t n_grp  = static_cast<uint16_t>(cb * 4u);
    const uint16_t n_v8   = static_cast<uint16_t>(n_grp >> 3u);
    const uint16_t n_vec8 = static_cast<uint16_t>(n_v8 << 3u);
    if (kind == kKindQ4K) {
        __VEC_SCOPE__ {
            vector_u16 v0F, s, l, h;
            vlds(v0F, pC, 0, NORM);
            vector_bool pALL = pset_b16(PAT_ALL);
            uint32_t sc2 = (2u << 16);
            for (uint16_t gi = 0; gi < n_v8; ++gi) {
                const uint32_t so = static_cast<uint32_t>(gi) * 128u;
                const uint32_t oo = static_cast<uint32_t>(gi) * 256u;
                vlds(s, pS, so, NORM);
                vand(l, s, v0F, pALL, MODE_ZEROING);
                vshrs(h, s, (int16_t)4, pALL, MODE_ZEROING);
                vand(h, h, v0F, pALL, MODE_ZEROING);
                vsstb(l, pO + oo,       sc2, pALL);
                vsstb(h, pO + oo + 16u, sc2, pALL);
            }
            if (n_vec8 < n_grp) {
                uint32_t s16 = 16u;
                vector_bool p16 = plt_b16(s16, POST_UPDATE);
                for (uint16_t g = n_vec8; g < n_grp; ++g) {
                    const uint32_t so = static_cast<uint32_t>(g) * 16u;
                    const uint32_t oo = static_cast<uint32_t>(g) * 32u;
                    vlds(s, pS, so, NORM);
                    vand(l, s, v0F, p16, MODE_ZEROING);
                    vshrs(h, s, (int16_t)4, p16, MODE_ZEROING);
                    vand(h, h, v0F, p16, MODE_ZEROING);
                    vsts(l, pO, oo,       NORM_B16, p16);
                    vsts(h, pO, oo + 16u, NORM_B16, p16);
                }
            }
        }
    } else {
        const uint16_t cb16  = static_cast<uint16_t>(cb);
        const uint16_t n_b8  = static_cast<uint16_t>(cb16 >> 3u);
        const uint16_t cb_v8 = static_cast<uint16_t>(n_b8 << 3u);
        __VEC_SCOPE__ {
            vector_u16 v0F, v01, v16, qh_v, s, l, h, t;
            vlds(v0F, pC,        0, NORM);
            vlds(v01, pC + 128u, 0, NORM);
            vlds(v16, pC + 384u, 0, NORM);
            vector_bool pALL = pset_b16(PAT_ALL);
            uint32_t sc4 = (4u << 16);
            uint32_t sc8 = (8u << 16);
            for (uint16_t bi = 0; bi < n_b8; ++bi) {
                const uint32_t b = static_cast<uint32_t>(bi) * 8u;
                vlds(qh_v, pH, b * 16u, NORM);
                for (uint16_t g = 0; g < 4u; ++g) {
                    const uint32_t so = b * 64u  + static_cast<uint32_t>(g) * 16u;
                    const uint32_t oo = b * 128u + static_cast<uint32_t>(g) * 32u;
                    vsldb(s, pS + so, sc4, pALL);

                    vand(l, s, v0F, pALL, MODE_ZEROING);
                    vshrs(t, qh_v, static_cast<int16_t>(2u * g), pALL, MODE_ZEROING);
                    vand(t, t, v01, pALL, MODE_ZEROING);
                    vmul(t, t, v16, pALL, MODE_ZEROING);
                    vor(l, l, t, pALL, MODE_ZEROING);
                    vsstb(l, pO + oo, sc8, pALL);

                    vshrs(h, s, (int16_t)4, pALL, MODE_ZEROING);
                    vand(h, h, v0F, pALL, MODE_ZEROING);
                    vshrs(t, qh_v, static_cast<int16_t>(2u * g + 1u), pALL, MODE_ZEROING);
                    vand(t, t, v01, pALL, MODE_ZEROING);
                    vmul(t, t, v16, pALL, MODE_ZEROING);
                    vor(h, h, t, pALL, MODE_ZEROING);
                    vsstb(h, pO + oo + 16u, sc8, pALL);
                }
            }
            if (cb_v8 < cb16) {
                uint32_t s16 = 16u;
                vector_bool p16 = plt_b16(s16, POST_UPDATE);
                for (uint16_t b = cb_v8; b < cb16; ++b) {
                    vlds(qh_v, pH, static_cast<uint32_t>(b) * 16u, NORM);
                    for (uint16_t g = 0; g < 4u; ++g) {
                        const uint32_t so = static_cast<uint32_t>(b) * 64u  + static_cast<uint32_t>(g) * 16u;
                        const uint32_t oo = static_cast<uint32_t>(b) * 128u + static_cast<uint32_t>(g) * 32u;
                        vlds(s, pS, so, NORM);

                        vand(l, s, v0F, p16, MODE_ZEROING);
                        vshrs(t, qh_v, static_cast<int16_t>(2u * g), p16, MODE_ZEROING);
                        vand(t, t, v01, p16, MODE_ZEROING);
                        vmul(t, t, v16, p16, MODE_ZEROING);
                        vor(l, l, t, p16, MODE_ZEROING);
                        vsts(l, pO, oo, NORM_B16, p16);

                        vshrs(h, s, (int16_t)4, p16, MODE_ZEROING);
                        vand(h, h, v0F, p16, MODE_ZEROING);
                        vshrs(t, qh_v, static_cast<int16_t>(2u * g + 1u), p16, MODE_ZEROING);
                        vand(t, t, v01, p16, MODE_ZEROING);
                        vmul(t, t, v16, p16, MODE_ZEROING);
                        vor(h, h, t, p16, MODE_ZEROING);
                        vsts(h, pO, oo + 16u, NORM_B16, p16);
                    }
                }
            }
        }
    }
}

__aicore__ inline void unpack_q6k_linear_i8(
    uint32_t cb,
    const AscendC::LocalTensor<uint8_t>&  ubQl,
    const AscendC::LocalTensor<uint8_t>&  ubQh,
    const AscendC::LocalTensor<uint16_t>& ubC,
    const AscendC::LocalTensor<int8_t>&   ubOut_i8) {
    __ubuf__ uint16_t* pL = (__ubuf__ uint16_t*)ubQl.GetPhyAddr();
    __ubuf__ uint16_t* pH = (__ubuf__ uint16_t*)ubQh.GetPhyAddr();
    __ubuf__ uint16_t* pO = (__ubuf__ uint16_t*)ubOut_i8.GetPhyAddr();
    __ubuf__ uint16_t* pC = (__ubuf__ uint16_t*)ubC.GetPhyAddr();

    const uint16_t n_halves = static_cast<uint16_t>(cb * 2u);
    const uint16_t nh_8     = static_cast<uint16_t>(n_halves >> 3u);
    const uint16_t nh_v8    = static_cast<uint16_t>(nh_8 << 3u);
    __VEC_SCOPE__ {
        vector_u16 v0F, v03, v16, ql0, ql1, qh, q, t;
        vlds(v0F, pC,        0, NORM);
        vlds(v03, pC + 256u, 0, NORM);
        vlds(v16, pC + 384u, 0, NORM);
        vector_bool pALL = pset_b16(PAT_ALL);
        uint32_t sc2 = (2u << 16);
        uint32_t sc4 = (4u << 16);
        for (uint16_t hi = 0; hi < nh_8; ++hi) {
            const uint32_t h  = static_cast<uint32_t>(hi) * 8u;
            const uint32_t lo = h * 32u;
            const uint32_t ho = h * 16u;
            const uint32_t oo = h * 64u;
            vsldb(ql0, pL + lo,       sc2, pALL);
            vsldb(ql1, pL + lo + 16u, sc2, pALL);
            vlds(qh,   pH, ho, NORM);

            vand(q, ql0, v0F, pALL, MODE_ZEROING);
            vand(t, qh,  v03, pALL, MODE_ZEROING);
            vmul(t, t,   v16, pALL, MODE_ZEROING);
            vor(q, q, t, pALL, MODE_ZEROING);
            vsstb(q, pO + oo, sc4, pALL);

            vand(q, ql1, v0F, pALL, MODE_ZEROING);
            vshrs(t, qh, (int16_t)2, pALL, MODE_ZEROING);
            vand(t, t, v03, pALL, MODE_ZEROING);
            vmul(t, t, v16, pALL, MODE_ZEROING);
            vor(q, q, t, pALL, MODE_ZEROING);
            vsstb(q, pO + oo + 16u, sc4, pALL);

            vshrs(q, ql0, (int16_t)4, pALL, MODE_ZEROING);
            vand(q, q, v0F, pALL, MODE_ZEROING);
            vshrs(t, qh, (int16_t)4, pALL, MODE_ZEROING);
            vand(t, t, v03, pALL, MODE_ZEROING);
            vmul(t, t, v16, pALL, MODE_ZEROING);
            vor(q, q, t, pALL, MODE_ZEROING);
            vsstb(q, pO + oo + 32u, sc4, pALL);

            vshrs(q, ql1, (int16_t)4, pALL, MODE_ZEROING);
            vand(q, q, v0F, pALL, MODE_ZEROING);
            vshrs(t, qh, (int16_t)6, pALL, MODE_ZEROING);
            vand(t, t, v03, pALL, MODE_ZEROING);
            vmul(t, t, v16, pALL, MODE_ZEROING);
            vor(q, q, t, pALL, MODE_ZEROING);
            vsstb(q, pO + oo + 48u, sc4, pALL);
        }
        if (nh_v8 < n_halves) {
            uint32_t s16 = 16u;
            vector_bool p16 = plt_b16(s16, POST_UPDATE);
            for (uint16_t h = nh_v8; h < n_halves; ++h) {
                const uint32_t lo = static_cast<uint32_t>(h) * 32u;
                const uint32_t ho = static_cast<uint32_t>(h) * 16u;
                const uint32_t oo = static_cast<uint32_t>(h) * 64u;
                vlds(ql0, pL, lo,       NORM);
                vlds(ql1, pL, lo + 16u, NORM);
                vlds(qh,  pH, ho,       NORM);

                vand(q, ql0, v0F, p16, MODE_ZEROING);
                vand(t, qh,  v03, p16, MODE_ZEROING);
                vmul(t, t,   v16, p16, MODE_ZEROING);
                vor(q, q, t, p16, MODE_ZEROING);
                vsts(q, pO, oo, NORM_B16, p16);

                vand(q, ql1, v0F, p16, MODE_ZEROING);
                vshrs(t, qh, (int16_t)2, p16, MODE_ZEROING);
                vand(t, t, v03, p16, MODE_ZEROING);
                vmul(t, t, v16, p16, MODE_ZEROING);
                vor(q, q, t, p16, MODE_ZEROING);
                vsts(q, pO, oo + 16u, NORM_B16, p16);

                vshrs(q, ql0, (int16_t)4, p16, MODE_ZEROING);
                vand(q, q, v0F, p16, MODE_ZEROING);
                vshrs(t, qh, (int16_t)4, p16, MODE_ZEROING);
                vand(t, t, v03, p16, MODE_ZEROING);
                vmul(t, t, v16, p16, MODE_ZEROING);
                vor(q, q, t, p16, MODE_ZEROING);
                vsts(q, pO, oo + 32u, NORM_B16, p16);

                vshrs(q, ql1, (int16_t)4, p16, MODE_ZEROING);
                vand(q, q, v0F, p16, MODE_ZEROING);
                vshrs(t, qh, (int16_t)6, p16, MODE_ZEROING);
                vand(t, t, v03, p16, MODE_ZEROING);
                vmul(t, t, v16, p16, MODE_ZEROING);
                vor(q, q, t, p16, MODE_ZEROING);
                vsts(q, pO, oo + 48u, NORM_B16, p16);
            }
        }
    }
}

// Compute FP16 linear dequantized weights ubOutH[cb * 256] from planar UB tensors.
// ZERO scalar ops, ZERO branches, ZERO mem_bar, 100% FP32-exact scale*d and min*(-dmin)!
__aicore__ inline void dequant_planar_tile_f16(
    uint32_t kind,
    uint32_t cb,
    const AscendC::LocalTensor<uint8_t>&  ubQs,
    const AscendC::LocalTensor<uint8_t>&  ubQh,
    const AscendC::LocalTensor<int8_t>&   ubScI8,
    const AscendC::LocalTensor<int8_t>&   ubMnI8,
    const AscendC::LocalTensor<half>&     ubDH,
    const AscendC::LocalTensor<half>&     ubNdmH,
    const AscendC::LocalTensor<uint16_t>& ubC,
    const AscendC::LocalTensor<int8_t>&   ubQI8,
    const AscendC::LocalTensor<half>&     ubOutH,
    const AscendC::LocalTensor<half>&     ubT1,
    const AscendC::LocalTensor<half>&     ubT2,
    const AscendC::LocalTensor<float>&    ubScF,
    const AscendC::LocalTensor<float>&    ubDF,
    const AscendC::LocalTensor<half>&     ubScH) {
    const uint32_t cb_elems = cb * kQkK;
    const uint32_t cb_p8    = (cb + 7u) & ~7u;

    if (kind == kKindQ6K) {
        const uint32_t sc_cnt = cb * 16u;
        const uint32_t sc_p8  = (sc_cnt + 7u) & ~7u;
        const uint8_t  d_rep  = static_cast<uint8_t>(cb_p8 / 8u);

        unpack_q6k_linear_i8(cb, ubQs, ubQh, ubC, ubQI8);
        AscendC::Cast(ubScH, ubScI8, AscendC::RoundMode::CAST_NONE, sc_cnt);
        AscendC::Cast(ubDF,  ubDH,   AscendC::RoundMode::CAST_NONE, cb_p8);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(ubOutH, ubQI8, AscendC::RoundMode::CAST_NONE, cb_elems);
        AscendC::Cast(ubScF,  ubScH, AscendC::RoundMode::CAST_NONE, sc_cnt);
        auto ubDF16 = ubDF[64u];
        AscendC::Brcb(ubDF16[0], ubDF, d_rep, AscendC::BrcbRepeatParams(2, 16));
        AscendC::Brcb(ubDF16[8], ubDF, d_rep, AscendC::BrcbRepeatParams(2, 16));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Adds(ubOutH, ubOutH, static_cast<half>(-32.0f), cb_elems);
        AscendC::Mul(ubScF, ubScF, ubDF16, sc_cnt);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(ubScH, ubScF, AscendC::RoundMode::CAST_RINT, sc_cnt);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Brcb(ubT1, ubScH, static_cast<uint8_t>(sc_p8 / 8u), AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(ubOutH, ubOutH, ubT1, cb_elems);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        const uint32_t sc_cnt = cb * 8u;
        const uint32_t sc_p8  = (sc_cnt + 7u) & ~7u;
        const uint8_t  d_rep  = static_cast<uint8_t>(cb_p8 / 8u);
        const uint8_t  sc_rep = static_cast<uint8_t>(sc_p8 / 8u);
        const AscendC::BrcbRepeatParams bp32(2, 16);

        unpack_q4k_q5k_linear_i8(kind, cb, ubQs, ubQh, ubC, ubQI8);
        AscendC::Cast(ubScH[0],    ubScI8, AscendC::RoundMode::CAST_NONE, sc_cnt);
        AscendC::Cast(ubScH[512u], ubMnI8, AscendC::RoundMode::CAST_NONE, sc_cnt);
        AscendC::Cast(ubDF[0],     ubDH,   AscendC::RoundMode::CAST_NONE, cb_p8);
        AscendC::Cast(ubDF[64u],   ubNdmH, AscendC::RoundMode::CAST_NONE, cb_p8);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(ubOutH,       ubQI8,        AscendC::RoundMode::CAST_NONE, cb_elems);
        AscendC::Cast(ubScF[0],     ubScH[0],     AscendC::RoundMode::CAST_NONE, sc_cnt);
        AscendC::Cast(ubScF[512u],  ubScH[512u],  AscendC::RoundMode::CAST_NONE, sc_cnt);
        auto ubDF8   = ubDF[128u];
        auto ubNdmF8 = ubDF[640u];
        AscendC::Brcb(ubDF8,   ubDF[0],   d_rep, AscendC::BrcbRepeatParams(1, 8));
        AscendC::Brcb(ubNdmF8, ubDF[64u], d_rep, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(ubScF[0],    ubScF[0],    ubDF8,   sc_cnt);
        AscendC::Mul(ubScF[512u], ubScF[512u], ubNdmF8, sc_cnt);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(ubScH[0],    ubScF[0],    AscendC::RoundMode::CAST_RINT, sc_cnt);
        AscendC::Cast(ubScH[512u], ubScF[512u], AscendC::RoundMode::CAST_RINT, sc_cnt);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Brcb(ubT1[0],  ubScH[0],    sc_rep, bp32);
        AscendC::Brcb(ubT1[16], ubScH[0],    sc_rep, bp32);
        AscendC::Brcb(ubT2[0],  ubScH[512u], sc_rep, bp32);
        AscendC::Brcb(ubT2[16], ubScH[512u], sc_rep, bp32);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(ubOutH, ubOutH, ubT1, cb_elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubOutH, ubOutH, ubT2, cb_elems);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

// Zero-ubWF32 register-accumulated FP16 dot product -> nr * 128 partial sums (FP16).
// Eliminates Cast(f16->f32), 32KB ubWF32 write/read, and per-row Mul/WholeReduceSum!
__aicore__ inline void dot_f16_rows_accum_128(
    const AscendC::LocalTensor<half>& ubAccH,
    const AscendC::LocalTensor<half>& ubW,
    const AscendC::LocalTensor<half>& ubAH,
    uint32_t nr,
    uint32_t K) {
    __ubuf__ half* pAcc = (__ubuf__ half*)ubAccH.GetPhyAddr();
    __ubuf__ half* pW   = (__ubuf__ half*)ubW.GetPhyAddr();
    __ubuf__ half* pA   = (__ubuf__ half*)ubAH.GetPhyAddr();
    const uint16_t nr16 = static_cast<uint16_t>(nr);
    const uint16_t n128 = static_cast<uint16_t>(K >> 7u);
    __VEC_SCOPE__ {
        vector_f16 acc, wv, av, prod;
        vector_bool preg = pset_b16(PAT_ALL);
        for (uint16_t r = 0; r < nr16; ++r) {
            const uint32_t ro = static_cast<uint32_t>(r) * K;
            vlds(wv, pW + ro, 0, NORM);
            vlds(av, pA,      0, NORM);
            vmul(acc, wv, av, preg, MODE_ZEROING);
            for (uint16_t c = 1; c < n128; ++c) {
                const uint32_t co = static_cast<uint32_t>(c) * 128u;
                vlds(wv, pW + ro + co, 0, NORM);
                vlds(av, pA + co,      0, NORM);
                vmul(prod, wv, av, preg, MODE_ZEROING);
                vadd(acc, acc, prod, preg, MODE_ZEROING);
            }
            vsts(acc, pAcc + static_cast<uint32_t>(r) * 128u, 0, NORM_B16, preg);
        }
    }
}

// Clean, zero-scalar-loop, manual 2-slot Ping-Pong planar K-quant GEMV worker.
// Uses dequant_planar_tile_f16 + zero-ubWF32 FP16 register-accumulated dot + FP32 final reduce!
__aicore__ inline void gemv_planar_worker(
    const AscendC::GlobalTensor<float>&   gA,
    const AscendC::GlobalTensor<uint8_t>& gQs,
    const AscendC::GlobalTensor<uint8_t>& gQh,
    const AscendC::GlobalTensor<int8_t>&  gSc,
    const AscendC::GlobalTensor<int8_t>&  gMn,
    const AscendC::GlobalTensor<half>&    gD,
    const AscendC::GlobalTensor<half>&    gNdm,
    const AscendC::GlobalTensor<float>&   gC,
    uint32_t kind,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t a_row_stride,
    uint64_t b_blk_base,
    uint64_t c_base,
    uint32_t c_row_stride,
    const AscendC::LocalTensor<uint8_t>&  bQs0, const AscendC::LocalTensor<uint8_t>& bQs1,
    const AscendC::LocalTensor<uint8_t>&  bQh0, const AscendC::LocalTensor<uint8_t>& bQh1,
    const AscendC::LocalTensor<int8_t>&   bSc0, const AscendC::LocalTensor<int8_t>&  bSc1,
    const AscendC::LocalTensor<int8_t>&   bMn0, const AscendC::LocalTensor<int8_t>&  bMn1,
    const AscendC::LocalTensor<half>&     bD0,  const AscendC::LocalTensor<half>&    bD1,
    const AscendC::LocalTensor<half>&     bNdm0,const AscendC::LocalTensor<half>&    bNdm1,
    const AscendC::LocalTensor<uint16_t>& ubC,
    const AscendC::LocalTensor<int8_t>&   ubQI8,
    const AscendC::LocalTensor<half>&     ubOutH,
    const AscendC::LocalTensor<half>&     ubT1,
    const AscendC::LocalTensor<half>&     ubT2,
    const AscendC::LocalTensor<float>&    ubScF,
    const AscendC::LocalTensor<float>&    ubDF,
    const AscendC::LocalTensor<half>&     ubScH,
    const AscendC::LocalTensor<float>&    ubWF32,
    const AscendC::LocalTensor<float>&    ubA,
    const AscendC::LocalTensor<float>&    ubDots,
    const AscendC::LocalTensor<float>&    ubOut) {
    constexpr uint32_t kMaxBlks = 32u;
    const uint32_t nb_k = K / kQkK;

    if (nb_k <= kMaxBlks) {
        const uint32_t R_max  = kMaxBlks / nb_k;
        const uint32_t R_cap  = (R_max > 32u) ? 32u : R_max;
        const uint32_t n_tile = (N + R_cap - 1u) / R_cap;

        // Reuse ubWF32 (32 KB) as ubAH[0..K-1] (fp16 A) + ubAccH[K..] (fp16 partial sums)
        // and ubDots[0..4095] as ubAccF32[0..4095] (fp32 partial sums).
        auto ubAH    = ubWF32.ReinterpretCast<half>();
        auto ubAccH  = ubAH[8192u];  // max K = 8192 halfs = 16 KB; leaves 16 KB = 8192 halfs for acc (max 32*128=4096)
        auto ubAccF  = ubDots;       // up to 32*128 = 4096 floats
        auto ubPair  = ubA;          // reuse after A is cast to ubAH!

        auto issue_tile = [&](uint32_t ti, uint32_t slot) __aicore__ {
            const uint32_t n0 = ti * R_cap;
            const uint32_t nr = (N - n0 < R_cap) ? (N - n0) : R_cap;
            const uint32_t cb = nr * nb_k;
            const uint64_t bo = b_blk_base + static_cast<uint64_t>(n0) * nb_k;
            const event_t  ev = slot ? EVENT_ID1 : EVENT_ID0;
            auto lQs  = slot ? bQs1  : bQs0;
            auto lQh  = slot ? bQh1  : bQh0;
            auto lSc  = slot ? bSc1  : bSc0;
            auto lMn  = slot ? bMn1  : bMn0;
            auto lD   = slot ? bD1   : bD0;
            auto lNdm = slot ? bNdm1 : bNdm0;

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev);
            load_1d(lQs, gQs, bo * 128u, cb * 128u);
            if (kind == kKindQ5K)      load_1d(lQh, gQh, bo * 32u, cb * 32u);
            else if (kind == kKindQ6K) load_1d(lQh, gQh, bo * 64u, cb * 64u);
            if (kind == kKindQ6K) {
                load_1d(lSc, gSc, bo * 16u, cb * 16u);
            } else {
                load_1d(lSc,  gSc,  bo * 8u, cb * 8u);
                load_1d(lMn,  gMn,  bo * 8u, cb * 8u);
                load_1d(lNdm, gNdm, bo, cb);
            }
            load_1d(lD, gD, bo, cb);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
        };

        for (uint32_t m = 0; m < M; ++m) {
            AscendC::DataCopy(ubA, gA[static_cast<uint64_t>(m) * a_row_stride], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::Cast(ubAH, ubA, AscendC::RoundMode::CAST_RINT, K);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            if (n_tile > 0u) issue_tile(0u, 0u);
            for (uint32_t ti = 0u; ti < n_tile; ++ti) {
                const uint32_t slot = ti & 1u;
                const event_t  ev   = slot ? EVENT_ID1 : EVENT_ID0;
                const uint32_t n0   = ti * R_cap;
                const uint32_t nr   = (N - n0 < R_cap) ? (N - n0) : R_cap;
                const uint32_t cb   = nr * nb_k;

                if (ti + 1u < n_tile) {
                    issue_tile(ti + 1u, slot ^ 1u);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
                auto lQs  = slot ? bQs1  : bQs0;
                auto lQh  = slot ? bQh1  : bQh0;
                auto lSc  = slot ? bSc1  : bSc0;
                auto lMn  = slot ? bMn1  : bMn0;
                auto lD   = slot ? bD1   : bD0;
                auto lNdm = slot ? bNdm1 : bNdm0;

                dequant_planar_tile_f16(kind, cb, lQs, lQh, lSc, lMn, lD, lNdm,
                                        ubC, ubQI8, ubOutH, ubT1, ubT2, ubScF, ubDF, ubScH);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);

                // Register-accumulated FP16 dot: 64x less UB traffic, ZERO ubWF32!
                dot_f16_rows_accum_128(ubAccH, ubOutH, ubAH, nr, K);
                AscendC::PipeBarrier<PIPE_V>();

                // Cast only nr*128 partial sums (<= 4 KB) to FP32 and reduce cleanly!
                AscendC::Cast(ubAccF, ubAccH, AscendC::RoundMode::CAST_NONE, nr * 128u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(ubPair, ubAccF, 64, static_cast<int32_t>(nr * 2u), 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::PairReduceSum(ubOut, ubPair, 1, 64, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopyPad(gC[c_base + static_cast<uint64_t>(m) * c_row_stride + n0],
                                     ubOut, AscendC::DataCopyExtParams{1u, nr * 4u, 0u, 0u, 0u});
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            // Ensure last tile's PairReduceSum(ubOut, ubPair) on PIPE_V completes before next m reloads ubA!
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        }
        return;
    }

    // Fallback K > 8192
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t b0 = 0; b0 < nb_k; b0 += kMaxBlks) {
                const uint32_t cb = (nb_k - b0 < kMaxBlks) ? (nb_k - b0) : kMaxBlks;
                const uint32_t cb_elems = cb * kQkK;
                const uint64_t bo = b_blk_base + static_cast<uint64_t>(n) * nb_k + b0;
                AscendC::DataCopy(ubA, gA[static_cast<uint64_t>(m) * a_row_stride + b0 * kQkK], cb_elems);
                load_1d(bQs0, gQs, bo * 128u, cb * 128u);
                if (kind == kKindQ5K)      load_1d(bQh0, gQh, bo * 32u, cb * 32u);
                else if (kind == kKindQ6K) load_1d(bQh0, gQh, bo * 64u, cb * 64u);
                if (kind == kKindQ6K) load_1d(bSc0, gSc, bo * 16u, cb * 16u);
                else {
                    load_1d(bSc0,  gSc,  bo * 8u, cb * 8u);
                    load_1d(bMn0,  gMn,  bo * 8u, cb * 8u);
                    load_1d(bNdm0, gNdm, bo, cb);
                }
                load_1d(bD0, gD, bo, cb);
                AscendC::PipeBarrier<PIPE_ALL>();
                dequant_planar_tile_f16(kind, cb, bQs0, bQh0, bSc0, bMn0, bD0, bNdm0,
                                        ubC, ubQI8, ubOutH, ubT1, ubT2, ubScF, ubDF, ubScH);
                AscendC::Cast(ubWF32, ubOutH, AscendC::RoundMode::CAST_NONE, cb_elems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubWF32, ubWF32, ubA, cb_elems);
                AscendC::PipeBarrier<PIPE_V>();
                const uint32_t n64 = cb_elems / 64u;
                AscendC::WholeReduceSum(ubDots, ubWF32, 64, static_cast<int32_t>(n64), 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(ubOut, ubDots, static_cast<int32_t>(n64), 1, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_ALL>();
                acc += ubOut.GetValue(0);
            }
            ubOut.SetValue(0, acc);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(gC[c_base + static_cast<uint64_t>(m) * c_row_stride + n],
                                 ubOut, AscendC::DataCopyExtParams{1u, 4u, 0u, 0u, 0u});
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Ping-Pong Double-Buffered Planar K-quant Dequant -> FP16
//    1D burst DMA, zero DataCopyPad on full tiles, zero scalar ops!
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void asckit_k_dequant_kquant_planar_f16(asckit_kquant_planar_params_t p) {
    if (p.N == 0u || p.K == 0u || (p.K % kQkK) != 0u || p.kind > kKindQ6K) return;

    const uint64_t total_blks = (static_cast<uint64_t>(p.N) * p.K) / kQkK;
    constexpr uint32_t kTB = 64u;  // 16384 elems = 32 KB fp16 per tile

    AscendC::GlobalTensor<uint8_t> gQs, gQh;
    AscendC::GlobalTensor<int8_t>  gSc, gMn;
    AscendC::GlobalTensor<half>    gD, gNdm, gOut;
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.qs), total_blks * 128u);
    gQh.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.qh), total_blks * 64u);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.sc),  total_blks * 16u);
    gMn.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.mn),  total_blks * 8u);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.d),      total_blks);
    gNdm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.ndm),  total_blks);
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.C),    total_blks * kQkK);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2>  qQs, qQh, qSc, qMn, qD, qNdm;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qOut;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bC, bQI8, bT1, bT2, bScF, bDF, bScH;

    // UB: 2*(8+4+1+0.5+0.125+0.125) + 2*32 + 1 + 16 + 32 + 32 + 4 + 4 + 2 = 182.5 KB <= 248 KB
    pipe.InitBuffer(qQs,  2, kTB * 128u);
    pipe.InitBuffer(qQh,  2, kTB * 64u);
    pipe.InitBuffer(qSc,  2, kTB * 16u);
    pipe.InitBuffer(qMn,  2, kTB * 8u);
    pipe.InitBuffer(qD,   2, kTB * sizeof(half));
    pipe.InitBuffer(qNdm, 2, kTB * sizeof(half));
    pipe.InitBuffer(qOut, 2, kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bC,   1024u * sizeof(uint16_t));
    pipe.InitBuffer(bQI8, kTB * kQkK);
    pipe.InitBuffer(bT1,  kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bT2,  kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bScF, 1024u * sizeof(float));
    pipe.InitBuffer(bDF,  1280u * sizeof(float));
    pipe.InitBuffer(bScH, 1024u * sizeof(half));

    auto ubC = bC.Get<uint16_t>();
    init_masks(ubC);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint64_t b0 = 0; b0 < total_blks; b0 += kTB) {
        const uint32_t cb = (total_blks - b0 < kTB) ? static_cast<uint32_t>(total_blks - b0) : kTB;
        const uint32_t cb_elems = cb * kQkK;

        auto lQs  = qQs.AllocTensor<uint8_t>();
        auto lQh  = qQh.AllocTensor<uint8_t>();
        auto lSc  = qSc.AllocTensor<int8_t>();
        auto lMn  = qMn.AllocTensor<int8_t>();
        auto lD   = qD.AllocTensor<half>();
        auto lNdm = qNdm.AllocTensor<half>();

        load_1d(lQs, gQs, b0 * 128u, cb * 128u);
        if (p.kind == kKindQ5K)      load_1d(lQh, gQh, b0 * 32u, cb * 32u);
        else if (p.kind == kKindQ6K) load_1d(lQh, gQh, b0 * 64u, cb * 64u);
        if (p.kind == kKindQ6K) {
            load_1d(lSc, gSc, b0 * 16u, cb * 16u);
        } else {
            load_1d(lSc,  gSc,  b0 * 8u, cb * 8u);
            load_1d(lMn,  gMn,  b0 * 8u, cb * 8u);
            load_1d(lNdm, gNdm, b0, cb);
        }
        load_1d(lD, gD, b0, cb);

        qQs.EnQue(lQs); qQh.EnQue(lQh); qSc.EnQue(lSc);
        qMn.EnQue(lMn); qD.EnQue(lD);   qNdm.EnQue(lNdm);

        lQs  = qQs.DeQue<uint8_t>();
        lQh  = qQh.DeQue<uint8_t>();
        lSc  = qSc.DeQue<int8_t>();
        lMn  = qMn.DeQue<int8_t>();
        lD   = qD.DeQue<half>();
        lNdm = qNdm.DeQue<half>();
        auto lOut = qOut.AllocTensor<half>();

        dequant_planar_tile_f16(p.kind, cb, lQs, lQh, lSc, lMn, lD, lNdm,
                                ubC, bQI8.Get<int8_t>(), lOut,
                                bT1.Get<half>(), bT2.Get<half>(),
                                bScF.Get<float>(), bDF.Get<float>(), bScH.Get<half>());

        qQs.FreeTensor(lQs); qQh.FreeTensor(lQh); qSc.FreeTensor(lSc);
        qMn.FreeTensor(lMn); qD.FreeTensor(lD);   qNdm.FreeTensor(lNdm);
        qOut.EnQue(lOut);

        lOut = qOut.DeQue<half>();
        AscendC::DataCopy(gOut[b0 * kQkK], lOut, cb_elems);
        qOut.FreeTensor(lOut);
    }
}

// ---------------------------------------------------------------------------
// 2. Planar K-quant Batched GEMV
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void asckit_k_gemv_kquant_planar_f32(asckit_kquant_planar_params_t p) {
    if (p.M == 0u || p.N == 0u || p.K == 0u || (p.K % kQkK) != 0u || p.kind > kKindQ6K) return;

    const uint64_t total_blks = (static_cast<uint64_t>(p.N) * p.K) / kQkK;
    constexpr uint32_t kTB = 32u;

    AscendC::GlobalTensor<float>   gA, gC;
    AscendC::GlobalTensor<uint8_t> gQs, gQh;
    AscendC::GlobalTensor<int8_t>  gSc, gMn;
    AscendC::GlobalTensor<half>    gD, gNdm;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.A), static_cast<uint64_t>(p.M) * p.K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.qs), total_blks * 128u);
    gQh.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.qh), total_blks * 64u);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.sc),  total_blks * 16u);
    gMn.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.mn),  total_blks * 8u);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.d),      total_blks);
    gNdm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.ndm),  total_blks);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.C), static_cast<uint64_t>(p.M) * p.N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs0, bQs1, bQh0, bQh1, bSc0, bSc1, bMn0, bMn1, bD0, bD1, bNdm0, bNdm1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bC, bQI8, bOutH, bT1, bT2, bScF, bDF, bScH;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bWF32, bA, bDots, bOut;

    pipe.InitBuffer(bQs0,  kTB * 128u);         pipe.InitBuffer(bQs1,  kTB * 128u);
    pipe.InitBuffer(bQh0,  kTB * 64u);          pipe.InitBuffer(bQh1,  kTB * 64u);
    pipe.InitBuffer(bSc0,  kTB * 16u);          pipe.InitBuffer(bSc1,  kTB * 16u);
    pipe.InitBuffer(bMn0,  kTB * 8u);           pipe.InitBuffer(bMn1,  kTB * 8u);
    pipe.InitBuffer(bD0,   kTB * sizeof(half)); pipe.InitBuffer(bD1,   kTB * sizeof(half));
    pipe.InitBuffer(bNdm0, kTB * sizeof(half)); pipe.InitBuffer(bNdm1, kTB * sizeof(half));
    pipe.InitBuffer(bC,    1024u * sizeof(uint16_t));
    pipe.InitBuffer(bQI8,  kTB * kQkK);
    pipe.InitBuffer(bOutH, kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bT1,   kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bT2,   kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bScF,  1024u * sizeof(float));
    pipe.InitBuffer(bDF,   1280u * sizeof(float));
    pipe.InitBuffer(bScH,  1024u * sizeof(half));
    pipe.InitBuffer(bWF32, kTB * kQkK * sizeof(float));
    pipe.InitBuffer(bA,    kTB * kQkK * sizeof(float));
    pipe.InitBuffer(bDots, 4096u * sizeof(float));
    pipe.InitBuffer(bOut,  64u * sizeof(float));

    auto ubC = bC.Get<uint16_t>();
    init_masks(ubC);
    AscendC::PipeBarrier<PIPE_ALL>();

    gemv_planar_worker(gA, gQs, gQh, gSc, gMn, gD, gNdm, gC,
                       p.kind, p.M, p.N, p.K, p.K, 0u, 0u, p.N,
                       bQs0.Get<uint8_t>(), bQs1.Get<uint8_t>(),
                       bQh0.Get<uint8_t>(), bQh1.Get<uint8_t>(),
                       bSc0.Get<int8_t>(),  bSc1.Get<int8_t>(),
                       bMn0.Get<int8_t>(),  bMn1.Get<int8_t>(),
                       bD0.Get<half>(),     bD1.Get<half>(),
                       bNdm0.Get<half>(),   bNdm1.Get<half>(),
                       ubC,
                       bQI8.Get<int8_t>(), bOutH.Get<half>(),
                       bT1.Get<half>(), bT2.Get<half>(),
                       bScF.Get<float>(), bDF.Get<float>(), bScH.Get<half>(),
                       bWF32.Get<float>(), bA.Get<float>(), bDots.Get<float>(), bOut.Get<float>());
}

// ---------------------------------------------------------------------------
// 3. Planar K-quant MoE MUL_MAT_ID
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void asckit_k_mul_mat_id_kquant_planar_f32(asckit_kquant_planar_id_params_t p) {
    if (p.N == 0u || p.K == 0u || (p.K % kQkK) != 0u || p.kind > kKindQ6K ||
        p.n_expert == 0u || p.n_used == 0u || p.n_tokens == 0u ||
        (p.n_b != 1u && p.n_b != p.n_used)) return;

    constexpr uint32_t kTB = 32u;

    AscendC::GlobalTensor<float>   gA, gC;
    AscendC::GlobalTensor<int32_t> gIds;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.A),
                       static_cast<uint64_t>(p.n_tokens) * p.n_b * p.K);
    gIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.ids),
                         static_cast<uint64_t>(p.n_tokens) * p.n_used);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.C),
                       static_cast<uint64_t>(p.n_tokens) * p.n_used * p.N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs0, bQs1, bQh0, bQh1, bSc0, bSc1, bMn0, bMn1, bD0, bD1, bNdm0, bNdm1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bC, bQI8, bOutH, bT1, bT2, bScF, bDF, bScH;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bWF32, bA, bDots, bOut, bZero;

    pipe.InitBuffer(bQs0,  kTB * 128u);         pipe.InitBuffer(bQs1,  kTB * 128u);
    pipe.InitBuffer(bQh0,  kTB * 64u);          pipe.InitBuffer(bQh1,  kTB * 64u);
    pipe.InitBuffer(bSc0,  kTB * 16u);          pipe.InitBuffer(bSc1,  kTB * 16u);
    pipe.InitBuffer(bMn0,  kTB * 8u);           pipe.InitBuffer(bMn1,  kTB * 8u);
    pipe.InitBuffer(bD0,   kTB * sizeof(half)); pipe.InitBuffer(bD1,   kTB * sizeof(half));
    pipe.InitBuffer(bNdm0, kTB * sizeof(half)); pipe.InitBuffer(bNdm1, kTB * sizeof(half));
    pipe.InitBuffer(bC,    1024u * sizeof(uint16_t));
    pipe.InitBuffer(bQI8,  kTB * kQkK);
    pipe.InitBuffer(bOutH, kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bT1,   kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bT2,   kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bScF,  1024u * sizeof(float));
    pipe.InitBuffer(bDF,   1280u * sizeof(float));
    pipe.InitBuffer(bScH,  1024u * sizeof(half));
    pipe.InitBuffer(bWF32, kTB * kQkK * sizeof(float));
    pipe.InitBuffer(bA,    kTB * kQkK * sizeof(float));
    pipe.InitBuffer(bDots, 4096u * sizeof(float));
    pipe.InitBuffer(bOut,  64u * sizeof(float));
    pipe.InitBuffer(bZero, 256u * sizeof(float));

    auto ubC    = bC.Get<uint16_t>();
    auto ubZero = bZero.Get<float>();
    init_masks(ubC);
    AscendC::Duplicate(ubZero, 0.0f, 256);
    AscendC::PipeBarrier<PIPE_ALL>();

    const uint64_t exp_blks   = (static_cast<uint64_t>(p.N) * p.K) / kQkK;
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
                                     AscendC::DataCopyExtParams{1u, cnt * 4u, 0u, 0u, 0u});
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            continue;
        }

        const uint64_t a_row = static_cast<uint64_t>(t) * p.n_b + (p.n_b == 1u ? 0u : slot);
        AscendC::GlobalTensor<float> gAt;
        gAt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.A) + a_row * p.K, p.K);

        AscendC::GlobalTensor<uint8_t> gQs, gQh;
        AscendC::GlobalTensor<int8_t>  gSc, gMn;
        AscendC::GlobalTensor<half>    gD, gNdm;
        gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.qs_base + static_cast<uint64_t>(eid) * p.qs_stride), exp_blks * 128u);
        gQh.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.qh_base + static_cast<uint64_t>(eid) * p.qh_stride), exp_blks * 64u);
        gSc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.sc_base  + static_cast<uint64_t>(eid) * p.sc_stride), exp_blks * 16u);
        gMn.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.mn_base  + static_cast<uint64_t>(eid) * p.mn_stride), exp_blks * 8u);
        gD.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.d_base      + static_cast<uint64_t>(eid) * p.d_stride),  exp_blks);
        gNdm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.ndm_base  + static_cast<uint64_t>(eid) * p.ndm_stride),exp_blks);

        gemv_planar_worker(gAt, gQs, gQh, gSc, gMn, gD, gNdm, gC,
                           p.kind, 1u, p.N, p.K, p.K, 0u, c_off, p.N,
                           bQs0.Get<uint8_t>(), bQs1.Get<uint8_t>(),
                           bQh0.Get<uint8_t>(), bQh1.Get<uint8_t>(),
                           bSc0.Get<int8_t>(),  bSc1.Get<int8_t>(),
                           bMn0.Get<int8_t>(),  bMn1.Get<int8_t>(),
                           bD0.Get<half>(),     bD1.Get<half>(),
                           bNdm0.Get<half>(),   bNdm1.Get<half>(),
                           ubC,
                           bQI8.Get<int8_t>(), bOutH.Get<half>(),
                           bT1.Get<half>(), bT2.Get<half>(),
                           bScF.Get<float>(), bDF.Get<float>(), bScH.Get<half>(),
                           bWF32.Get<float>(), bA.Get<float>(), bDots.Get<float>(), bOut.Get<float>());
    }
}

// ---------------------------------------------------------------------------
// 4. Planar K-quant GET_ROWS -> FP32
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void asckit_k_get_rows_kquant_planar_f32(asckit_kquant_planar_params_t p) {
    const uint32_t n_idx    = p.M;
    const uint32_t src_rows = p.N;
    const uint32_t cols     = p.K;
    if (n_idx == 0u || cols == 0u || (cols % kQkK) != 0u || p.kind > kKindQ6K) return;

    const uint32_t nb_k       = cols / kQkK;
    const uint64_t total_blks = static_cast<uint64_t>(src_rows) * nb_k;
    constexpr uint32_t kTB    = 16u;

    AscendC::GlobalTensor<uint8_t> gQs, gQh;
    AscendC::GlobalTensor<int8_t>  gSc, gMn;
    AscendC::GlobalTensor<half>    gD, gNdm;
    AscendC::GlobalTensor<float>   gDst;
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.qs), total_blks * 128u);
    gQh.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.qh), total_blks * 64u);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.sc),  total_blks * 16u);
    gMn.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.mn),  total_blks * 8u);
    gD.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.d),      total_blks);
    gNdm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.ndm),  total_blks);
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.C),   static_cast<uint64_t>(n_idx) * cols);

    __gm__ int32_t* idx_i32 = reinterpret_cast<__gm__ int32_t*>(p.A);
    __gm__ int64_t* idx_i64 = reinterpret_cast<__gm__ int64_t*>(p.A);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bQh, bScI8, bMnI8, bDH, bNdmH, bC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQI8, bOutH, bT1, bT2, bScF, bDF, bScH, bF32;

    pipe.InitBuffer(bQs,   kTB * 128u);
    pipe.InitBuffer(bQh,   kTB * 64u);
    pipe.InitBuffer(bScI8, kTB * 16u);
    pipe.InitBuffer(bMnI8, kTB * 8u);
    pipe.InitBuffer(bDH,   kTB * sizeof(half));
    pipe.InitBuffer(bNdmH, kTB * sizeof(half));
    pipe.InitBuffer(bC,    1024u * sizeof(uint16_t));
    pipe.InitBuffer(bQI8,  kTB * kQkK);
    pipe.InitBuffer(bOutH, kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bT1,   kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bT2,   kTB * kQkK * sizeof(half));
    pipe.InitBuffer(bScF,  1024u * sizeof(float));
    pipe.InitBuffer(bDF,   1280u * sizeof(float));
    pipe.InitBuffer(bScH,  1024u * sizeof(half));
    pipe.InitBuffer(bF32,  kTB * kQkK * sizeof(float));

    auto ubC  = bC.Get<uint16_t>();
    auto ubF32 = bF32.Get<float>();
    init_masks(ubC);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t r = 0; r < n_idx; ++r) {
        const int64_t row_id = p.idx_is_i64 ? idx_i64[r] : static_cast<int64_t>(idx_i32[r]);
        const uint64_t dst_row = static_cast<uint64_t>(r) * cols;
        if (row_id < 0 || row_id >= static_cast<int64_t>(src_rows)) {
            AscendC::Duplicate(ubF32, 0.0f, kTB * kQkK);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t b0 = 0; b0 < nb_k; b0 += kTB) {
                const uint32_t cb = (nb_k - b0 < kTB) ? (nb_k - b0) : kTB;
                AscendC::DataCopy(gDst[dst_row + b0 * kQkK], ubF32, cb * kQkK);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            continue;
        }
        const uint64_t rbo = static_cast<uint64_t>(row_id) * nb_k;
        for (uint32_t b0 = 0; b0 < nb_k; b0 += kTB) {
            const uint32_t cb = (nb_k - b0 < kTB) ? (nb_k - b0) : kTB;
            const uint64_t bo = rbo + b0;
            load_1d(bQs.Get<uint8_t>(), gQs, bo * 128u, cb * 128u);
            if (p.kind == kKindQ5K)      load_1d(bQh.Get<uint8_t>(), gQh, bo * 32u, cb * 32u);
            else if (p.kind == kKindQ6K) load_1d(bQh.Get<uint8_t>(), gQh, bo * 64u, cb * 64u);
            if (p.kind == kKindQ6K) load_1d(bScI8.Get<int8_t>(), gSc, bo * 16u, cb * 16u);
            else {
                load_1d(bScI8.Get<int8_t>(), gSc, bo * 8u, cb * 8u);
                load_1d(bMnI8.Get<int8_t>(), gMn, bo * 8u, cb * 8u);
                load_1d(bNdmH.Get<half>(),   gNdm, bo, cb);
            }
            load_1d(bDH.Get<half>(), gD, bo, cb);
            AscendC::PipeBarrier<PIPE_ALL>();
            dequant_planar_tile_f16(p.kind, cb, bQs.Get<uint8_t>(), bQh.Get<uint8_t>(),
                                    bScI8.Get<int8_t>(), bMnI8.Get<int8_t>(),
                                    bDH.Get<half>(), bNdmH.Get<half>(), ubC,
                                    bQI8.Get<int8_t>(), bOutH.Get<half>(),
                                    bT1.Get<half>(), bT2.Get<half>(),
                                    bScF.Get<float>(), bDF.Get<float>(), bScH.Get<half>());
            AscendC::Cast(ubF32, bOutH.Get<half>(), AscendC::RoundMode::CAST_NONE, cb * kQkK);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gDst[dst_row + b0 * kQkK], ubF32, cb * kQkK);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}
