#include "kernel_operator.h"
#include "m300_hw.h"

namespace {

// Double-buffered full-width FP16 vectorized planar Q8_0 -> FP16 dequantization.
//   dst_f16[i] = half(qs_i8[i]) * scales_f16[i / 32]
// Eliminates FP32 up/down casts and uses dual Brcb(dstBlkStride=2) to build [s0,s0,s1,s1,...]
// for ONE full-width 256B Mul(half) per 16384 elements!
static constexpr uint32_t kQ8Block    = 32;
static constexpr uint32_t kTileBlks   = 512;
static constexpr uint32_t kTileElems  = kTileBlks * kQ8Block;  // 16384 elems
static constexpr uint32_t kBufNum     = 2;

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_dequant_q8_0_planar_to_f16(
    GM_ADDR qs_i8, GM_ADDR scales_f16, GM_ADDR dst_f16, uint64_t n_blocks) {
    if (n_blocks == 0) {
        return;
    }

    const uint64_t total_elems = n_blocks * kQ8Block;

    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc, gDst;
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qs_i8), total_elems);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scales_f16), n_blocks);
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dst_f16), total_elems);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufNum>  qQs, qSc;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufNum> qDst;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bSc32;

    // UB: 2*16KB(qs) + 2*1KB(sc) + 2*32KB(dst) + 32KB(sc32) = 130 KB <= 248 KB UB.
    pipe.InitBuffer(qQs,   kBufNum, kTileElems * sizeof(int8_t));
    pipe.InitBuffer(qSc,   kBufNum, kTileBlks * sizeof(half));
    pipe.InitBuffer(qDst,  kBufNum, kTileElems * sizeof(half));
    pipe.InitBuffer(bSc32, kTileElems * sizeof(half));

    auto ubSc32 = bSc32.Get<half>();

    // Brcb<half> broadcasts 8 half scalars -> 8 datablocks of 16 halfs each.
    // With dstBlkStride=2, dstRepStride=16, two calls fill [s0,s0,s1,s1,...,s7,s7]
    // matching Q8_0's 32-element blocks 1-to-1 for full-width 256B Mul!
    const AscendC::BrcbRepeatParams brcb_p(2, 16);

    for (uint64_t b0 = 0; b0 < n_blocks; b0 += kTileBlks) {
        const uint32_t blks    = (n_blocks - b0 < kTileBlks) ? static_cast<uint32_t>(n_blocks - b0) : kTileBlks;
        const uint32_t elems   = blks * kQ8Block;
        const bool     is_full = (blks == kTileBlks);
        const uint64_t e0      = b0 * kQ8Block;

        auto lQs = qQs.AllocTensor<int8_t>();
        auto lSc = qSc.AllocTensor<half>();
        if (is_full) {
            AscendC::DataCopy(lQs, gQs[e0], elems);
            AscendC::DataCopy(lSc, gSc[b0], blks);
        } else {
            AscendC::DataCopyExtParams qs_p{1, elems, 0, 0, 0};
            AscendC::DataCopyPadExtParams<int8_t> qs_pad{true, 0, 0, static_cast<int8_t>(0)};
            AscendC::DataCopyPad(lQs, gQs[e0], qs_p, qs_pad);

            AscendC::DataCopyExtParams sc_p{1, blks * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<half> sc_pad{true, 0, 0, static_cast<half>(0)};
            AscendC::DataCopyPad(lSc, gSc[b0], sc_p, sc_pad);
        }
        qQs.EnQue(lQs);
        qSc.EnQue(lSc);

        lQs = qQs.DeQue<int8_t>();
        lSc = qSc.DeQue<half>();
        auto lDst = qDst.AllocTensor<half>();

        const uint32_t blks_pad  = is_full ? kTileBlks  : asckit::hw::align_up_u32(blks, 8u);
        const uint32_t elems_pad = is_full ? kTileElems : (blks_pad * kQ8Block);
        const uint8_t  brcb_rep  = static_cast<uint8_t>(blks_pad / 8u);

        AscendC::Cast(lDst, lQs, AscendC::RoundMode::CAST_NONE, elems_pad);
        AscendC::Brcb(ubSc32[0],  lSc, brcb_rep, brcb_p);
        AscendC::Brcb(ubSc32[16], lSc, brcb_rep, brcb_p);
        qQs.FreeTensor(lQs);
        qSc.FreeTensor(lSc);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(lDst, lDst, ubSc32, elems_pad);
        qDst.EnQue(lDst);

        lDst = qDst.DeQue<half>();
        if (is_full) {
            AscendC::DataCopy(gDst[e0], lDst, elems);
        } else {
            AscendC::DataCopyExtParams out_p{1, elems * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPad(gDst[e0], lDst, out_p);
        }
        qDst.FreeTensor(lDst);
    }
}

// Double-buffered linear Q8_0 NZ128-slab1024 -> F16 NZ128-slab1024 dequantization.
// Layout: qs [N/128, K/1024, 32, 2, 128, 16] i8, scales [N/128, K/1024, 32, 128] f16,
//         dst [N/128, K/1024, 64, 128, 16] f16 (100% linear 1D in & out!).
extern "C" __global__ __aicore__ void asckit_k_dequant_q8_0_nz128_to_f16(
    GM_ADDR qs_nz, GM_ADDR scales_nz, GM_ADDR dst_f16_nz, uint64_t n_blocks) {
    if (n_blocks == 0) return;

    // 4 Q8_0 b-groups per tile (4 * 2 * 128 * 16 = 16384 elems, 4 * 128 = 512 scales).
    constexpr uint32_t kTileB     = 4u;
    constexpr uint32_t kTileSc    = kTileB * 128u;        // 512 scales
    constexpr uint32_t kTileElems = kTileSc * 32u;        // 16384 elems
    const uint64_t n_b_groups     = n_blocks / 128u;      // multiple of 32
    const uint64_t total_elems    = n_blocks * 32u;

    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc, gDst;
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qs_nz), total_elems);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scales_nz), n_blocks);
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dst_f16_nz), total_elems);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2>  qQs, qSc;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qDst;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bSc16;

    // UB: 2*16KB(qs) + 2*1KB(sc) + 2*32KB(dst) + 16KB(sc16) = 114 KB <= 248 KB.
    pipe.InitBuffer(qQs,   2, kTileElems * sizeof(int8_t));
    pipe.InitBuffer(qSc,   2, kTileSc * sizeof(half));
    pipe.InitBuffer(qDst,  2, kTileElems * sizeof(half));
    pipe.InitBuffer(bSc16, kTileSc * 16u * sizeof(half));

    auto ubSc16 = bSc16.Get<half>();
    const AscendC::BrcbRepeatParams brcb_p(1, 8);

    for (uint64_t bg = 0; bg < n_b_groups; bg += kTileB) {
        const uint64_t e0 = bg * 4096u;
        const uint64_t s0 = bg * 128u;

        auto lQs = qQs.AllocTensor<int8_t>();
        auto lSc = qSc.AllocTensor<half>();
        AscendC::DataCopy(lQs, gQs[e0], kTileElems);
        AscendC::DataCopy(lSc, gSc[s0], kTileSc);
        qQs.EnQue(lQs);
        qSc.EnQue(lSc);

        lQs = qQs.DeQue<int8_t>();
        lSc = qSc.DeQue<half>();
        auto lDst = qDst.AllocTensor<half>();

        AscendC::Cast(lDst, lQs, AscendC::RoundMode::CAST_NONE, kTileElems);
        AscendC::Brcb(ubSc16, lSc, static_cast<uint8_t>(kTileSc / 8u), brcb_p);
        qQs.FreeTensor(lQs);
        qSc.FreeTensor(lSc);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t b = 0; b < kTileB; ++b) {
            AscendC::Mul(lDst[b * 4096u],         lDst[b * 4096u],         ubSc16[b * 2048u], 2048u);
            AscendC::Mul(lDst[b * 4096u + 2048u], lDst[b * 4096u + 2048u], ubSc16[b * 2048u], 2048u);
        }
        qDst.EnQue(lDst);

        lDst = qDst.DeQue<half>();
        AscendC::DataCopy(gDst[e0], lDst, kTileElems);
        qDst.FreeTensor(lDst);
    }
}

// 4x-unrolled full-width 256B split: [128, 32] -> [2, 128, 16] half/uint16 via dav-m300 vsldb(blkStride=2).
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

// Convert native INT8 Cube C0=32 Q8_0 NZ128-slab1024 -> F16 NZ128-slab1024.
//   qs:     [N/128, K/1024, 32, 128, 32] int8
//   scales: [N/128, K/1024, 32, 128]     fp16
//   dst:    [N/128, K/1024, 64, 128, 16] fp16
extern "C" __global__ __aicore__ void asckit_k_dequant_q8_0_i8nz_to_f16(
    GM_ADDR qs_i8nz, GM_ADDR scales_nz, GM_ADDR dst_f16_nz, uint64_t n_blocks) {
    if (n_blocks == 0) return;

    constexpr uint32_t kTileB     = 4u;
    constexpr uint32_t kTileSc    = kTileB * 128u;   // 512 scales
    constexpr uint32_t kTileElems = kTileSc * 32u;   // 16384 elems
    const uint64_t n_b_groups     = n_blocks / 128u;
    const uint64_t total_elems    = n_blocks * 32u;

    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc, gDst;
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qs_i8nz), total_elems);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scales_nz), n_blocks);
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dst_f16_nz), total_elems);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2>  qQs, qSc;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qDst;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bSc32, bTmp;

    // UB: 2*16KB(qs) + 2*1KB(sc) + 2*32KB(dst) + 32KB(sc32) + 32KB(tmp) = 162 KB <= 248 KB.
    // Repack [4, 128, 32] -> [4, 2, 128, 16] via vsldb(blkStride=2) so GM write is 100% linear 32KB burst!
    pipe.InitBuffer(qQs,   2, kTileElems * sizeof(int8_t));
    pipe.InitBuffer(qSc,   2, kTileSc * sizeof(half));
    pipe.InitBuffer(qDst,  2, kTileElems * sizeof(half));
    pipe.InitBuffer(bSc32, kTileElems * sizeof(half));
    pipe.InitBuffer(bTmp,  kTileElems * sizeof(half));

    auto ubSc32    = bSc32.Get<half>();
    auto ubTmp     = bTmp.Get<half>();
    auto ubTmp_u16 = bTmp.Get<uint16_t>();
    const AscendC::BrcbRepeatParams brcb_p(2, 16);

    for (uint64_t bg = 0; bg < n_b_groups; bg += kTileB) {
        const uint64_t e0 = bg * 4096u;
        const uint64_t s0 = bg * 128u;

        auto lQs = qQs.AllocTensor<int8_t>();
        auto lSc = qSc.AllocTensor<half>();
        AscendC::DataCopy(lQs, gQs[e0], kTileElems);
        AscendC::DataCopy(lSc, gSc[s0], kTileSc);
        qQs.EnQue(lQs);
        qSc.EnQue(lSc);

        lQs = qQs.DeQue<int8_t>();
        lSc = qSc.DeQue<half>();
        auto lDst     = qDst.AllocTensor<half>();
        auto lDst_u16 = lDst.template ReinterpretCast<uint16_t>();

        AscendC::Cast(ubTmp, lQs, AscendC::RoundMode::CAST_NONE, kTileElems);
        AscendC::Brcb(ubSc32[0],  lSc, static_cast<uint8_t>(kTileSc / 8u), brcb_p);
        AscendC::Brcb(ubSc32[16], lSc, static_cast<uint8_t>(kTileSc / 8u), brcb_p);
        qQs.FreeTensor(lQs);
        qSc.FreeTensor(lSc);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(ubTmp, ubTmp, ubSc32, kTileElems);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t b = 0; b < kTileB; ++b) {
            split_128x32_to_2x128x16_u16(lDst_u16[b * 4096u], lDst_u16[b * 4096u + 2048u], ubTmp_u16[b * 4096u]);
        }
        qDst.EnQue(lDst);

        lDst = qDst.DeQue<half>();
        AscendC::DataCopy(gDst[e0], lDst, kTileElems);
        qDst.FreeTensor(lDst);
    }
}
