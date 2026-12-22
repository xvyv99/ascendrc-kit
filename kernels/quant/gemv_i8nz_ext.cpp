#include "kernel_operator.h"
#include "abi_params.h"
#include "m300_hw.h"

namespace {

// ============================================================================
// 1. Q8_0 i8nz-slab256 M==1 INT8 Cube GEMV (N % 128 == 0, K == 256)
//    Targets Qwen4 hyper-connection up projections [256, 8192] (x81 calls).
//    4-engine software pipeline (MTE2 / MTE1+Cube / Fixpipe+Vector / batched MTE3).
//    Layout:
//      B_qs: [N/128, 8, 128, 32] int8  (32 KB per tile)
//      B_sc: [N/128, 8, 128]     fp16  (2 KB per tile)
// ============================================================================
extern "C" __global__ __aicore__ void asckit_k_gemv_q8_0_i8nz_s256(asckit_quant_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M != 1u || N == 0u || K != 256u) return;

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlab     = 256u;
    constexpr uint32_t kSlabBlks = 8u;                 // 256 / 32
    constexpr uint32_t kSlabElem = BN * kSlab;         // 32768 B (32 KB)
    constexpr uint32_t kSlabSc   = kSlabBlks * BN;     // 1024 halfs (2 KB)
    constexpr uint32_t kTileC    = BM * BN;            // 2048
    constexpr uint32_t kNTB      = 64u;                // 32 KB ubAcc (1 flush for N <= 8192!)
    constexpr uint16_t nB        = BN / 16u;           // 8

    const uint32_t nTiles = N / BN;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), kSlab);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * kSlab);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * kSlabBlks);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TBuf<AscendC::TPosition::A2>  bufA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bScF, bAScBrcb, bCI32, bCF32, bAcc, bASc;

    pipe.InitBuffer(bufA1,    kSlabBlks * BM * 32u * sizeof(int8_t));      // 4 KB
    pipe.InitBuffer(bufB1,    2 * kSlabElem * sizeof(int8_t));             // 64 KB
    pipe.InitBuffer(bufA2,    kSlabBlks * BM * 32u * sizeof(int8_t));      // 4 KB
    pipe.InitBuffer(qB2,      2, kSlabBlks * BN * 32u * sizeof(int8_t));   // 64 KB
    pipe.InitBuffer(bufC,     2 * kSlabBlks * kTileC * sizeof(int32_t));   // 128 KB

    pipe.InitBuffer(bScH,     2 * kSlabSc * sizeof(half));                 // 4 KB
    pipe.InitBuffer(bScF,     2 * kSlabSc * sizeof(float));                // 8 KB (double-buffered!)
    pipe.InitBuffer(bAScBrcb, kSlabSc * sizeof(float));                    // 4 KB
    pipe.InitBuffer(bCI32,    2 * kSlabSc * sizeof(int32_t));              // 8 KB
    pipe.InitBuffer(bCF32,    kSlabSc * sizeof(float));                    // 4 KB
    pipe.InitBuffer(bAcc,     kNTB * BN * sizeof(float));                  // 32 KB
    pipe.InitBuffer(bASc,     64u * sizeof(float));                        // 0.25 KB

    auto a1        = bufA1.Get<int8_t>();
    auto b1_0      = bufB1.Get<int8_t>()[0];
    auto b1_1      = bufB1.Get<int8_t>()[kSlabElem];
    auto a2_res    = bufA2.Get<int8_t>();
    auto c_0       = bufC.Get<int32_t>()[0];
    auto c_1       = bufC.Get<int32_t>()[kSlabBlks * kTileC];
    auto ubScH0    = bScH.Get<half>()[0];
    auto ubScH1    = bScH.Get<half>()[kSlabSc];
    auto ubScF0    = bScF.Get<float>()[0];
    auto ubScF1    = bScF.Get<float>()[kSlabSc];
    auto ubAScBrcb = bAScBrcb.Get<float>();
    auto ubCI32_0  = bCI32.Get<int32_t>()[0];
    auto ubCI32_1  = bCI32.Get<int32_t>()[kSlabSc];
    auto ubCF32    = bCF32.Get<float>();
    auto ubAcc     = bAcc.Get<float>();
    auto ubASc     = bASc.Get<float>();

    // Prologue: quantize A[0..255] -> L0A resident!
    {
        auto ubAF32 = ubScF0[0];
        auto ubAbs  = ubScF0[256u];
        auto ubAF16 = ubScH0.template ReinterpretCast<half>();
        auto ubAI8  = ubScH1.template ReinterpretCast<int8_t>();
        auto ubANz  = ubAScBrcb.template ReinterpretCast<int8_t>();
        auto ubAmax = ubASc;
        float a_sc_s[kSlabBlks];

        AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                           (kSlabBlks * BM * 32u) / 2u);
        AscendC::DataCopy(ubAF32, gA[0], kSlab);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Abs(ubAbs, ubAF32, kSlab);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kSlabBlks), 1, 1, 4,
                                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t b = 0; b < kSlabBlks; ++b) {
            const float amax = ubAmax.GetValue(b);
            const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            a_sc_s[b] = sc;
            AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kSlab);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kSlab);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyParams cp(static_cast<uint16_t>(kSlabBlks), 1, 0, static_cast<uint16_t>(BM - 1u));
        AscendC::DataCopy(ubANz, ubAI8, cp);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(a1, ubANz, kSlabBlks * BM * 32u);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::LoadData(a2_res, a1,
                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(kSlabBlks), 1, 0, 0, false, 0));
        for (uint32_t b = 0; b < kSlabBlks; ++b) {
            AscendC::Duplicate(ubAScBrcb[b * BN], a_sc_s[b], BN);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB;
    fp1.burstLen  = 2u;
    fp1.srcStride = 0u;
    fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    // Prefetch tile 0
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopy(b1_0,   gQs[0], kSlabElem);
    AscendC::DataCopy(ubScH0, gSc[0], kSlabSc);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    for (uint32_t nb = 0; nb < nTiles; nb += kNTB) {
        const uint32_t nt_cnt = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
        bool has_prev = false;
        uint32_t prev_cur = 0u, prev_ni = 0u;

        for (uint32_t ni = 0; ni < nt_cnt; ++ni) {
            const uint32_t nt  = nb + ni;
            if (nt + 1u < nTiles) {
                const uint32_t nnt = nt + 1u;
                const uint32_t nsl = nnt & 1u;
                const event_t  nev = nsl ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                AscendC::DataCopy(nsl ? b1_1 : b1_0,
                                  gQs[static_cast<uint64_t>(nnt) * kSlabElem], kSlabElem);
                AscendC::DataCopy(nsl ? ubScH1 : ubScH0,
                                  gSc[static_cast<uint64_t>(nnt) * kSlabSc],   kSlabSc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
            }

            const uint32_t cur = nt & 1u;
            const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
            auto b1_cur  = cur ? b1_1   : b1_0;
            auto sc_cur  = cur ? ubScH1 : ubScH0;
            auto scf_cur = cur ? ubScF1 : ubScF0;
            auto lC      = cur ? c_1    : c_0;

            // Issue Mmad for current tile BEFORE draining previous tile's Fixpipe/Vector!
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);
            auto b2 = qB2.template AllocTensor<int8_t>();
            AscendC::LoadData(b2, b1_cur,
                              AscendC::LoadData2DParams(0, static_cast<uint16_t>(kSlabBlks * nB), 1, 0, 0, false, 0));
            qB2.EnQue(b2);
            b2 = qB2.template DeQue<int8_t>();

            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(bev);
            AscendC::MmadParams mp;
            mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                AscendC::Mmad(lC[b * kTileC], a2_res[b * BM * 32u], b2[b * BN * 32u], mp);
            }
            qB2.FreeTensor(b2);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(bev);

            // Prepare current tile's scales (overlaps with Cube Mmad(nt)!).
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
            AscendC::Cast(scf_cur, sc_cur, AscendC::RoundMode::CAST_NONE, kSlabSc);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(scf_cur, scf_cur, ubAScBrcb, kSlabSc);

            // Drain previous tile (overlaps with Cube Mmad(nt) + MTE2(nt+1)!).
            if (has_prev) {
                const event_t pev = prev_cur ? EVENT_ID1 : EVENT_ID0;
                auto lCp     = prev_cur ? c_1      : c_0;
                auto ci_prv  = prev_cur ? ubCI32_1 : ubCI32_0;
                auto scf_prv = prev_cur ? ubScF1   : ubScF0;
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                for (uint32_t b = 0; b < kSlabBlks; ++b) {
                    AscendC::Fixpipe(ci_prv[b * BN], lCp[b * kTileC], fp1);
                }
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, kSlabSc);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubCF32, ubCF32, scf_prv, kSlabSc);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u], 512u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u], 256u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubAcc[prev_ni * BN], ubCF32[0], ubCF32[128u], 128u);
            }
            has_prev = true;
            prev_cur = cur;
            prev_ni  = ni;
        }
        if (has_prev) {
            const event_t pev = prev_cur ? EVENT_ID1 : EVENT_ID0;
            auto lCp     = prev_cur ? c_1      : c_0;
            auto ci_prv  = prev_cur ? ubCI32_1 : ubCI32_0;
            auto scf_prv = prev_cur ? ubScF1   : ubScF0;
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                AscendC::Fixpipe(ci_prv[b * BN], lCp[b * kTileC], fp1);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

            AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, kSlabSc);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubCF32, ubCF32, scf_prv, kSlabSc);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u], 512u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u], 256u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubAcc[prev_ni * BN], ubCF32[0], ubCF32[128u], 128u);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gC[nb * BN], ubAcc, nt_cnt * BN);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

// ============================================================================
// 2. Lossless Q5_K -> i8nz_affine M==1 INT8 Cube GEMV (N % 128 == 0, K % 512 == 0, K <= 4096)
//    Layout (kSlab = 1024 if K % 1024 == 0 else 512):
//      B_qs: [N/128, K/kSlab, kSlab/32, 128, 32] int8  (q5 in [0..31])
//      B_sc: [N/128, K/kSlab, kSlab/32, 128]     fp16  (d * sc)
//      B_mn: [N/128, K/kSlab, kSlab/32, 128]     fp16  (-dmin * m)
// ============================================================================
template <uint32_t kSlab>
__aicore__ inline void gemv_q5k_i8nz_impl(const asckit_quant_affine_params_t& p) {
    const uint32_t N = p.N, K = p.K;
    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlabBlks = kSlab / 32u;          // 32 or 16
    constexpr uint32_t kSlabElem = BN * kSlab;           // 128 KB or 64 KB
    constexpr uint32_t kSlabSc   = kSlabBlks * BN;       // 4096 or 2048
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kNG       = kSlabBlks / kBG;      // 4 or 2
    constexpr uint32_t kRow      = kBG * BN;             // 1024 floats
    constexpr uint32_t kTileC    = BM * BN;              // 2048
    constexpr uint16_t nB        = BN / 16u;             // 8

    const uint32_t nTiles      = N / BN;
    const uint32_t nSlabs      = K / kSlab;
    const uint32_t n_blocks_k  = K / 32u;
    const uint32_t total_steps = nTiles * nSlabs;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc, gMn;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * n_blocks_k);
    gMn.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_mins)), static_cast<uint64_t>(N) * n_blocks_k);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TBuf<AscendC::TPosition::A2>  bufA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bMnH, bScF, bMnF, bAScBrcb, bASumBrcb, bCI32, bCF32, bAcc, bASc;

    // UB (kSlab=1024, max K=4096):
    //   scH[2]=16, mnH[2]=16, scF=16, mnF=16, aScBrcb(nSlabs*16), aSumBrcb(nSlabs*16), CI32[2]=8, CF32=4, Acc=0.5, ASc=0.5
    //   For K=2048 (nSlabs=2): 16+16+16+16+32+32+8+4+1 = 141 KB <= 248 KB!
    //   For K=4096 (nSlabs=4): 16+16+16+16+64+64+8+4+1 = 205 KB <= 248 KB!
    pipe.InitBuffer(bufA1,     nSlabs * kSlabBlks * BM * 32u * sizeof(int8_t));
    pipe.InitBuffer(bufB1,     2 * kSlabElem * sizeof(int8_t));
    pipe.InitBuffer(bufA2,     nSlabs * kSlabBlks * BM * 32u * sizeof(int8_t));
    pipe.InitBuffer(qB2,       2, kBG * BN * 32u * sizeof(int8_t));
    pipe.InitBuffer(bufC,      2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bScH,      2 * kSlabSc * sizeof(half));
    pipe.InitBuffer(bMnH,      2 * kSlabSc * sizeof(half));
    pipe.InitBuffer(bScF,      kSlabSc * sizeof(float));
    pipe.InitBuffer(bMnF,      kSlabSc * sizeof(float));
    pipe.InitBuffer(bAScBrcb,  nSlabs * kSlabSc * sizeof(float));
    pipe.InitBuffer(bASumBrcb, nSlabs * kSlabSc * sizeof(float));
    pipe.InitBuffer(bCI32,     2 * kRow * sizeof(int32_t));
    pipe.InitBuffer(bCF32,     kRow * sizeof(float));
    pipe.InitBuffer(bAcc,      BN * sizeof(float));
    pipe.InitBuffer(bASc,      128u * sizeof(float));

    auto a1         = bufA1.Get<int8_t>();
    auto b1_0       = bufB1.Get<int8_t>()[0];
    auto b1_1       = bufB1.Get<int8_t>()[kSlabElem];
    auto a2_res     = bufA2.Get<int8_t>();
    auto c_0        = bufC.Get<int32_t>()[0];
    auto c_1        = bufC.Get<int32_t>()[kBG * kTileC];
    auto ubScH0     = bScH.Get<half>()[0];
    auto ubScH1     = bScH.Get<half>()[kSlabSc];
    auto ubMnH0     = bMnH.Get<half>()[0];
    auto ubMnH1     = bMnH.Get<half>()[kSlabSc];
    auto ubScF      = bScF.Get<float>();
    auto ubMnF      = bMnF.Get<float>();
    auto ubAScBrcb  = bAScBrcb.Get<float>();
    auto ubASumBrcb = bASumBrcb.Get<float>();
    auto ubCI32_0   = bCI32.Get<int32_t>()[0];
    auto ubCI32_1   = bCI32.Get<int32_t>()[kRow];
    auto ubCF32     = bCF32.Get<float>();
    auto ubAcc      = bAcc.Get<float>();
    auto ubASc      = bASc.Get<float>();

    // Prologue: quantize A -> L0A AND compute per-block-32 sum(A) for the exact affine min term!
    {
        auto ubAF32 = ubScF[0];
        auto ubAbs  = ubMnF[0];
        auto ubAF16 = ubScH0.template ReinterpretCast<half>();
        auto ubAI8  = ubScH1.template ReinterpretCast<int8_t>();
        auto ubANz  = ubAScBrcb.template ReinterpretCast<int8_t>();
        auto ubAmax = ubASc;
        auto ubAsum = ubMnH0.template ReinterpretCast<float>();
        float a_sc_s[128];
        float a_sum_s[128];

        for (uint32_t ks = 0; ks < nSlabs; ++ks) {
            AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                               (kSlabBlks * BM * 32u) / 2u);
            AscendC::DataCopy(ubAF32, gA[ks * kSlab], kSlab);
            AscendC::PipeBarrier<PIPE_ALL>();
            // Per-block-32 exact float32 sum(A) BEFORE scaling!
            AscendC::WholeReduceSum(ubAsum, ubAF32, 32, static_cast<int32_t>(kSlabBlks), 1, 1, 4);
            AscendC::Abs(ubAbs, ubAF32, kSlab);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kSlabBlks), 1, 1, 4,
                                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                const float amax = ubAmax.GetValue(b);
                const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                a_sc_s[ks * kSlabBlks + b]  = sc;
                a_sum_s[ks * kSlabBlks + b] = ubAsum.GetValue(b);
                AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kSlab);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kSlab);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyParams cp(static_cast<uint16_t>(kSlabBlks), 1, 0, static_cast<uint16_t>(BM - 1u));
            AscendC::DataCopy(ubANz, ubAI8, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(a1[ks * kSlabBlks * BM * 32u], ubANz, kSlabBlks * BM * 32u);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::LoadData(a2_res, a1,
                          AscendC::LoadData2DParams(0, static_cast<uint16_t>(nSlabs * kSlabBlks), 1, 0, 0, false, 0));
        for (uint32_t ks = 0; ks < nSlabs; ++ks) {
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                AscendC::Duplicate(ubAScBrcb[ks * kSlabSc + b * BN],  a_sc_s[ks * kSlabBlks + b],  BN);
                AscendC::Duplicate(ubASumBrcb[ks * kSlabSc + b * BN], a_sum_s[ks * kSlabBlks + b], BN);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB;
    fp1.burstLen  = 2u;
    fp1.srcStride = 0u;
    fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopy(b1_0,   gQs[0], kSlabElem);
    AscendC::DataCopy(ubScH0, gSc[0], kSlabSc);
    AscendC::DataCopy(ubMnH0, gMn[0], kSlabSc);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    uint32_t g_step = 0;

    for (uint32_t step = 0; step < total_steps; ++step) {
        if (step + 1u < total_steps) {
            const uint32_t nstep = step + 1u;
            const uint32_t nsl   = nstep & 1u;
            const event_t  nev   = nsl ? EVENT_ID1 : EVENT_ID0;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
            AscendC::DataCopy(nsl ? b1_1 : b1_0,
                              gQs[static_cast<uint64_t>(nstep) * kSlabElem], kSlabElem);
            AscendC::DataCopy(nsl ? ubScH1 : ubScH0,
                              gSc[static_cast<uint64_t>(nstep) * kSlabSc],   kSlabSc);
            AscendC::DataCopy(nsl ? ubMnH1 : ubMnH0,
                              gMn[static_cast<uint64_t>(nstep) * kSlabSc],   kSlabSc);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
        }

        const uint32_t nt  = step / nSlabs;
        const uint32_t ks  = step % nSlabs;
        const uint32_t cur = step & 1u;
        const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
        auto b1_cur = cur ? b1_1 : b1_0;
        auto sc_cur = cur ? ubScH1 : ubScH0;
        auto mn_cur = cur ? ubMnH1 : ubMnH0;
        const uint32_t a_blk_base = ks * kSlabBlks;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
        AscendC::Cast(ubScF, sc_cur, AscendC::RoundMode::CAST_NONE, kSlabSc);
        AscendC::Cast(ubMnF, mn_cur, AscendC::RoundMode::CAST_NONE, kSlabSc);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ubScF, ubScF, ubAScBrcb[ks * kSlabSc],  kSlabSc);
        AscendC::Mul(ubMnF, ubMnF, ubASumBrcb[ks * kSlabSc], kSlabSc);
        if (ks == 0u) {
            AscendC::Duplicate(ubAcc, 0.0f, BN);
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);

        for (uint32_t gb = 0; gb < kNG; ++gb) {
            const uint32_t sbuf = g_step & 1u;
            const event_t  sev  = sbuf ? EVENT_ID1 : EVENT_ID0;
            auto lC     = sbuf ? c_1      : c_0;
            auto ci_cur = sbuf ? ubCI32_1 : ubCI32_0;

            auto b2 = qB2.template AllocTensor<int8_t>();
            AscendC::LoadData(b2, b1_cur[gb * kBG * BN * 32u],
                              AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
            qB2.EnQue(b2);
            b2 = qB2.template DeQue<int8_t>();

            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(sev);
            AscendC::MmadParams mp;
            mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
            for (uint32_t i = 0; i < kBG; ++i) {
                const uint32_t b = gb * kBG + i;
                AscendC::Mmad(lC[i * kTileC], a2_res[(a_blk_base + b) * BM * 32u], b2[i * BN * 32u], mp);
            }
            qB2.FreeTensor(b2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(sev);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(sev);

            AscendC::WaitFlag<AscendC::HardEvent::V_S>(sev);
            for (uint32_t i = 0; i < kBG; ++i) {
                AscendC::Fixpipe(ci_cur[i * BN], lC[i * kTileC], fp1);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(sev);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(sev);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(sev);

            AscendC::Cast(ubCF32, ci_cur, AscendC::RoundMode::CAST_NONE, kRow);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubCF32, ubCF32, ubScF[gb * kRow], kRow);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32, ubCF32, ubMnF[gb * kRow], kRow);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u], 512u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u], 256u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[128u], 128u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubAcc,     ubAcc,     ubCF32[0],    128u);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(sev);
            ++g_step;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);

        if (ks + 1u == nSlabs) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gC[nt * BN], ubAcc, BN);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

extern "C" __global__ __aicore__ void asckit_k_gemv_q5k_i8nz_affine(asckit_quant_affine_params_t p) {
    if (p.M != 1u || p.N == 0u || p.K == 0u || (p.N % 128u) != 0u || p.K > 4096u) return;
    if ((p.K % 1024u) == 0u) {
        gemv_q5k_i8nz_impl<1024u>(p);
    } else if (p.K == 512u) {
        gemv_q5k_i8nz_impl<512u>(p);
    }
}

// ============================================================================
// 3. Lossless Q6_K -> i8nz_s16 M==1 INT8 Cube GEMV (N % 128 == 0, K % 1024 == 0, K <= 4096)
//    Single DDR read of B_qs! Splits A into even-16 & odd-16 in L1 so each
//    L0B-resident weight tile runs BOTH Mmad(A_even16, B_qs) and Mmad(A_odd16, B_qs).
//    Layout:
//      B_qs: [N/128, K/1024, 32, 128, 32] int8  (q6 - 32 in [-32..31])
//      B_sc: [N/128, K/1024, 64, 128]     fp16  (even16 at 2*b, odd16 at 2*b+1)
// ============================================================================
extern "C" __global__ __aicore__ void asckit_k_gemv_q6k_i8nz_s16(asckit_quant_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M != 1u || N == 0u || K == 0u || (N % 128u) != 0u || (K % 1024u) != 0u || K > 4096u) return;

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlab     = 1024u;
    constexpr uint32_t kSlabBlks = 32u;                    // 1024 / 32
    constexpr uint32_t kSlabElem = BN * kSlab;             // 128 KB
    constexpr uint32_t kSlabSc16 = 2u * kSlabBlks * BN;    // 8192 halfs (16 KB)
    constexpr uint32_t kBG       = 4u;                     // 4 b-blocks per group
    constexpr uint32_t kNG       = kSlabBlks / kBG;        // 8 groups/slab
    constexpr uint32_t kRow      = kBG * BN;               // 512 floats
    constexpr uint32_t kRow2     = 2u * kRow;              // 1024 floats (even + odd)
    constexpr uint32_t kTileC    = BM * BN;                // 2048
    constexpr uint32_t kNTB      = 16u;                    // 8 KB ubAcc batch (16x fewer gC stalls!)
    constexpr uint16_t nB        = BN / 16u;               // 8

    const uint32_t nTiles      = N / BN;
    const uint32_t nSlabs      = K / kSlab;
    const uint32_t n_sc16_k    = K / 16u;
    const uint32_t total_steps = nTiles * nSlabs;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * n_sc16_k);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bScF, bAScBrcb, bCI32, bCF32, bAcc, bASc;

    // L1: A1(even+odd) = 2 * nSlabs * 16 KB (<= 128 KB), B1[2] = 256 KB -> <= 384 KB!
    // L0: A2[2] = 8 KB, B2[2] = 32 KB, CO1[2] = 128 KB!
    // UB: scH[2]=32, scF[2]=64, aScBrcb=nSlabs*16 (<=64), CI32[2]=8, CF32=4, Acc=8, ASc=0.5 -> <= 180.5 KB!
    pipe.InitBuffer(bufA1,    2 * nSlabs * kSlabBlks * BM * 32u * sizeof(int8_t));
    pipe.InitBuffer(bufB1,    2 * kSlabElem * sizeof(int8_t));
    pipe.InitBuffer(qA2,      2, 2 * kBG * BM * 32u * sizeof(int8_t));
    pipe.InitBuffer(qB2,      2, kBG * BN * 32u * sizeof(int8_t));
    pipe.InitBuffer(bufC,     2 * 2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bScH,     2 * kSlabSc16 * sizeof(half));
    pipe.InitBuffer(bScF,     2 * kSlabSc16 * sizeof(float));
    pipe.InitBuffer(bAScBrcb, nSlabs * kSlabBlks * BN * sizeof(float));
    pipe.InitBuffer(bCI32,    2 * kRow2 * sizeof(int32_t));
    pipe.InitBuffer(bCF32,    kRow2 * sizeof(float));
    pipe.InitBuffer(bAcc,     kNTB * BN * sizeof(float));
    pipe.InitBuffer(bASc,     128u * sizeof(float));

    const uint32_t a1_half_elems = nSlabs * kSlabBlks * BM * 32u;
    auto a1_even   = bufA1.Get<int8_t>()[0];
    auto a1_odd    = bufA1.Get<int8_t>()[a1_half_elems];
    auto b1_0      = bufB1.Get<int8_t>()[0];
    auto b1_1      = bufB1.Get<int8_t>()[kSlabElem];
    auto c_0       = bufC.Get<int32_t>()[0];
    auto c_1       = bufC.Get<int32_t>()[2 * kBG * kTileC];
    auto ubScH0    = bScH.Get<half>()[0];
    auto ubScH1    = bScH.Get<half>()[kSlabSc16];
    auto ubScF0    = bScF.Get<float>()[0];
    auto ubScF1    = bScF.Get<float>()[kSlabSc16];
    auto ubAScBrcb = bAScBrcb.Get<float>();
    auto ubCI32_0  = bCI32.Get<int32_t>()[0];
    auto ubCI32_1  = bCI32.Get<int32_t>()[kRow2];
    auto ubCF32    = bCF32.Get<float>();
    auto ubAcc     = bAcc.Get<float>();
    auto ubASc     = bASc.Get<float>();

    // Prologue: quantize A per block-32, split into even16 [0..15, zeros] and odd16 [zeros, 16..31] in L1!
    {
        auto ubAF32 = ubScF0[0];
        auto ubAbs  = ubScF0[1024u];
        auto ubAF16 = ubScH0.template ReinterpretCast<half>();
        auto ubAI8  = ubScH1.template ReinterpretCast<int8_t>();
        auto ubANzE = ubScF0[2048u].template ReinterpretCast<int8_t>();  // 16 KB
        auto ubANzO_s = ubAScBrcb.template ReinterpretCast<int8_t>();
        auto ubAmax = ubASc;
        float a_sc_s[128];

        for (uint32_t ks = 0; ks < nSlabs; ++ks) {
            AscendC::Duplicate(ubANzE.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                               (kSlabBlks * BM * 32u) / 2u);
            AscendC::Duplicate(ubANzO_s.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                               (kSlabBlks * BM * 32u) / 2u);
            AscendC::DataCopy(ubAF32, gA[ks * kSlab], kSlab);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Abs(ubAbs, ubAF32, kSlab);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kSlabBlks), 1, 1, 4,
                                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                const float amax = ubAmax.GetValue(b);
                const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                a_sc_s[ks * kSlabBlks + b] = sc;
                AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kSlab);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kSlab);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                for (uint32_t l = 0; l < 16u; ++l) {
                    ubANzE.SetValue(b * BM * 32u + l,        ubAI8.GetValue(b * 32u + l));
                    ubANzO_s.SetValue(b * BM * 32u + 16u + l, ubAI8.GetValue(b * 32u + 16u + l));
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(a1_even[ks * kSlabBlks * BM * 32u], ubANzE,   kSlabBlks * BM * 32u);
            AscendC::DataCopy(a1_odd[ks * kSlabBlks * BM * 32u],  ubANzO_s, kSlabBlks * BM * 32u);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t ks = 0; ks < nSlabs; ++ks) {
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                AscendC::Duplicate(ubAScBrcb[ks * kSlabBlks * BN + b * BN], a_sc_s[ks * kSlabBlks + b], BN);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB;
    fp1.burstLen  = 2u;
    fp1.srcStride = 0u;
    fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopy(b1_0,   gQs[0], kSlabElem);
    AscendC::DataCopy(ubScH0, gSc[0], kSlabSc16);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    uint32_t g_step = 0;

    for (uint32_t nb = 0; nb < nTiles; nb += kNTB) {
        const uint32_t nt_cnt = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
        const uint32_t b_start = nb * nSlabs;
        const uint32_t b_end   = (nb + nt_cnt) * nSlabs;
        AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * BN);
        AscendC::PipeBarrier<PIPE_V>();

        bool has_prev = false;
        uint32_t prev_sbuf = 0u, prev_gb = 0u, prev_ni = 0u, prev_scf_sl = 0u;

        for (uint32_t step = b_start; step < b_end; ++step) {
            if (step + 1u < total_steps) {
                const uint32_t nstep = step + 1u;
                const uint32_t nsl   = nstep & 1u;
                const event_t  nev   = nsl ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                AscendC::DataCopy(nsl ? b1_1 : b1_0,
                                  gQs[static_cast<uint64_t>(nstep) * kSlabElem], kSlabElem);
                AscendC::DataCopy(nsl ? ubScH1 : ubScH0,
                                  gSc[static_cast<uint64_t>(nstep) * kSlabSc16], kSlabSc16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
            }

            const uint32_t ni  = (step / nSlabs) - nb;
            const uint32_t ks  = step % nSlabs;
            const uint32_t cur = step & 1u;
            const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
            auto b1_cur  = cur ? b1_1   : b1_0;
            auto sc_cur  = cur ? ubScH1 : ubScH0;
            auto scf_cur = cur ? ubScF1 : ubScF0;
            const uint32_t a_blk_base = ks * kSlabBlks;

            // Safe: prev_scf_sl is strictly (step-1)&1 != cur (if has_prev)!
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
            AscendC::Cast(scf_cur, sc_cur, AscendC::RoundMode::CAST_NONE, kSlabSc16);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(scf_cur[0],              scf_cur[0],              ubAScBrcb[ks * kSlabBlks * BN], kSlabBlks * BN);
            AscendC::Mul(scf_cur[kSlabBlks * BN], scf_cur[kSlabBlks * BN], ubAScBrcb[ks * kSlabBlks * BN], kSlabBlks * BN);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);

            for (uint32_t gb = 0; gb < kNG; ++gb) {
                const uint32_t sbuf = g_step & 1u;
                const event_t  sev  = sbuf ? EVENT_ID1 : EVENT_ID0;
                auto lC = sbuf ? c_1 : c_0;

                auto a2 = qA2.template AllocTensor<int8_t>();
                auto b2 = qB2.template AllocTensor<int8_t>();
                AscendC::LoadData(a2[0],                  a1_even[(a_blk_base + gb * kBG) * BM * 32u],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG), 1, 0, 0, false, 0));
                AscendC::LoadData(a2[kBG * BM * 32u],     a1_odd[(a_blk_base  + gb * kBG) * BM * 32u],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG), 1, 0, 0, false, 0));
                AscendC::LoadData(b2, b1_cur[gb * kBG * BN * 32u],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                qA2.EnQue(a2);
                qB2.EnQue(b2);
                a2 = qA2.template DeQue<int8_t>();
                b2 = qB2.template DeQue<int8_t>();

                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(sev);
                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                for (uint32_t i = 0; i < kBG; ++i) {
                    AscendC::Mmad(lC[i * kTileC],              a2[i * BM * 32u],              b2[i * BN * 32u], mp);
                    AscendC::Mmad(lC[(kBG + i) * kTileC],      a2[(kBG + i) * BM * 32u],      b2[i * BN * 32u], mp);
                }
                qA2.FreeTensor(a2);
                qB2.FreeTensor(b2);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(sev);

                // Drain previous group while Cube runs current group's Mmad!
                if (has_prev) {
                    const event_t pev = prev_sbuf ? EVENT_ID1 : EVENT_ID0;
                    auto lCp     = prev_sbuf ? c_1      : c_0;
                    auto ci_prv  = prev_sbuf ? ubCI32_1 : ubCI32_0;
                    auto scf_prv = prev_scf_sl ? ubScF1 : ubScF0;
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                    for (uint32_t i = 0; i < kBG; ++i) {
                        AscendC::Fixpipe(ci_prv[i * BN],          lCp[i * kTileC],         fp1);
                        AscendC::Fixpipe(ci_prv[(kBG + i) * BN],  lCp[(kBG + i) * kTileC], fp1);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                    AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, kRow2);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubCF32[0],    ubCF32[0],    scf_prv[prev_gb * kRow],                    kRow);
                    AscendC::Mul(ubCF32[kRow], ubCF32[kRow], scf_prv[kSlabBlks * BN + prev_gb * kRow],   kRow);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u], 512u);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u], 256u);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[128u], 128u);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubAcc[prev_ni * BN], ubAcc[prev_ni * BN], ubCF32[0], 128u);
                }
                has_prev    = true;
                prev_sbuf   = sbuf;
                prev_gb     = gb;
                prev_ni     = ni;
                prev_scf_sl = cur;
                ++g_step;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);
        }

        if (has_prev) {
            const event_t pev = prev_sbuf ? EVENT_ID1 : EVENT_ID0;
            auto lCp     = prev_sbuf ? c_1      : c_0;
            auto ci_prv  = prev_sbuf ? ubCI32_1 : ubCI32_0;
            auto scf_prv = prev_scf_sl ? ubScF1 : ubScF0;
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
            for (uint32_t i = 0; i < kBG; ++i) {
                AscendC::Fixpipe(ci_prv[i * BN],          lCp[i * kTileC],         fp1);
                AscendC::Fixpipe(ci_prv[(kBG + i) * BN],  lCp[(kBG + i) * kTileC], fp1);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

            AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, kRow2);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubCF32[0],    ubCF32[0],    scf_prv[prev_gb * kRow],                    kRow);
            AscendC::Mul(ubCF32[kRow], ubCF32[kRow], scf_prv[kSlabBlks * BN + prev_gb * kRow],   kRow);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u], 512u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u], 256u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[128u], 128u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubAcc[prev_ni * BN], ubAcc[prev_ni * BN], ubCF32[0], 128u);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gC[nb * BN], ubAcc, nt_cnt * BN);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

// ============================================================================
// 4. Vectorized dequant -> row-major FP16 [N, K] for M > 1 prefill
// ============================================================================
template <uint32_t kSlab>
__aicore__ inline void dequant_q5k_i8nz_to_f16_impl(const asckit_quant_affine_params_t& p) {
    const uint32_t N = p.N, K = p.K;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlabBlks = kSlab / 32u;
    constexpr uint32_t kSlabElem = BN * kSlab;
    constexpr uint32_t kSlabSc   = kSlabBlks * BN;
    const uint32_t nTiles = N / BN;
    const uint32_t nSlabs = K / kSlab;

    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc, gMn, gDst;
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * (K / 32u));
    gMn.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_mins)),   static_cast<uint64_t>(N) * (K / 32u));
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.C)),       static_cast<uint64_t>(N) * K);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bSc, bMn, bOut;
    pipe.InitBuffer(bQs,  BN * 32u * sizeof(int8_t));      // 4 KB (1 block-32 x 128 rows)
    pipe.InitBuffer(bSc,  BN * sizeof(half));
    pipe.InitBuffer(bMn,  BN * sizeof(half));
    pipe.InitBuffer(bOut, BN * 32u * sizeof(half));        // 8 KB

    auto ubQs  = bQs.Get<int8_t>();
    auto ubSc  = bSc.Get<half>();
    auto ubMn  = bMn.Get<half>();
    auto ubOut = bOut.Get<half>();

    AscendC::TBuf<AscendC::TPosition::VECCALC> bSc32, bMn32;
    pipe.InitBuffer(bSc32, BN * 32u * sizeof(half));
    pipe.InitBuffer(bMn32, BN * 32u * sizeof(half));
    auto ubSc32 = bSc32.Get<half>();
    auto ubMn32 = bMn32.Get<half>();

    const AscendC::BrcbRepeatParams brcb_p(2, 16);
    const uint8_t rep = static_cast<uint8_t>(BN / 8u);
    const uint16_t kStride = static_cast<uint16_t>((K - 32u) * 2u / 32u);
    AscendC::DataCopyParams cpOut{static_cast<uint16_t>(BN), 2u, 0u, kStride};

    for (uint32_t nt = 0; nt < nTiles; ++nt) {
        for (uint32_t ks = 0; ks < nSlabs; ++ks) {
            const uint64_t sidx = static_cast<uint64_t>(nt * nSlabs + ks);
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                AscendC::DataCopy(ubQs, gQs[sidx * kSlabElem + b * BN * 32u], BN * 32u);
                AscendC::DataCopy(ubSc, gSc[sidx * kSlabSc   + b * BN],       BN);
                AscendC::DataCopy(ubMn, gMn[sidx * kSlabSc   + b * BN],       BN);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(ubOut, ubQs, AscendC::RoundMode::CAST_NONE, BN * 32u);
                AscendC::Brcb(ubSc32[0],   ubSc, rep, brcb_p);
                AscendC::Brcb(ubSc32[16u], ubSc, rep, brcb_p);
                AscendC::Brcb(ubMn32[0],   ubMn, rep, brcb_p);
                AscendC::Brcb(ubMn32[16u], ubMn, rep, brcb_p);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubOut, ubOut, ubSc32, BN * 32u);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubOut, ubOut, ubMn32, BN * 32u);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(gDst[static_cast<uint64_t>(nt * BN) * K + ks * kSlab + b * 32u], ubOut, cpOut);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

extern "C" __global__ __aicore__ void asckit_k_dequant_q5k_i8nz_to_f16(asckit_quant_affine_params_t p) {
    if (p.N == 0u || p.K == 0u || (p.N % 128u) != 0u) return;
    if ((p.K % 1024u) == 0u) {
        dequant_q5k_i8nz_to_f16_impl<1024u>(p);
    } else if (p.K == 512u) {
        dequant_q5k_i8nz_to_f16_impl<512u>(p);
    }
}

extern "C" __global__ __aicore__ void asckit_k_dequant_q6k_i8nz_to_f16(asckit_quant_gemm_params_t p) {
    const uint32_t N = p.N, K = p.K;
    if (N == 0u || K == 0u || (N % 128u) != 0u || (K % 1024u) != 0u) return;

    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlab     = 1024u;
    constexpr uint32_t kSlabBlks = 32u;
    constexpr uint32_t kSlabElem = BN * kSlab;
    constexpr uint32_t kSlabSc16 = 2u * kSlabBlks * BN;
    const uint32_t nTiles = N / BN;
    const uint32_t nSlabs = K / kSlab;

    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc, gDst;
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * (K / 16u));
    gDst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.C)),       static_cast<uint64_t>(N) * K);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bQs, bScE, bScO, bSc32, bOut;
    pipe.InitBuffer(bQs,   BN * 32u * sizeof(int8_t));
    pipe.InitBuffer(bScE,  BN * sizeof(half));
    pipe.InitBuffer(bScO,  BN * sizeof(half));
    pipe.InitBuffer(bSc32, BN * 32u * sizeof(half));
    pipe.InitBuffer(bOut,  BN * 32u * sizeof(half));

    auto ubQs   = bQs.Get<int8_t>();
    auto ubScE  = bScE.Get<half>();
    auto ubScO  = bScO.Get<half>();
    auto ubSc32 = bSc32.Get<half>();
    auto ubOut  = bOut.Get<half>();

    const AscendC::BrcbRepeatParams brcb_p(2, 16);
    const uint8_t rep = static_cast<uint8_t>(BN / 8u);
    const uint16_t kStride = static_cast<uint16_t>((K - 32u) * 2u / 32u);
    AscendC::DataCopyParams cpOut{static_cast<uint16_t>(BN), 2u, 0u, kStride};

    for (uint32_t nt = 0; nt < nTiles; ++nt) {
        for (uint32_t ks = 0; ks < nSlabs; ++ks) {
            const uint64_t sidx = static_cast<uint64_t>(nt * nSlabs + ks);
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                AscendC::DataCopy(ubQs,  gQs[sidx * kSlabElem + b * BN * 32u],                        BN * 32u);
                AscendC::DataCopy(ubScE, gSc[sidx * kSlabSc16 + b * BN],                              BN);
                AscendC::DataCopy(ubScO, gSc[sidx * kSlabSc16 + kSlabBlks * BN + b * BN],             BN);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(ubOut, ubQs, AscendC::RoundMode::CAST_NONE, BN * 32u);
                AscendC::Brcb(ubSc32[0],   ubScE, rep, brcb_p);
                AscendC::Brcb(ubSc32[16u], ubScO, rep, brcb_p);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubOut, ubOut, ubSc32, BN * 32u);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(gDst[static_cast<uint64_t>(nt * BN) * K + ks * kSlab + b * 32u], ubOut, cpOut);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// ============================================================================
// 6. Q8_0 i8nz-slab1024 M==1 INT8 Cube GEMV for large K (K % 1024 == 0, K <= 8192)
//    Uses TQue<A2, 2> (32 KB L0A) so L0A never overflows even at K = 8192!
//    Targets Qwen4 hc_*_down_inject [260, 8192] (main 256 rows -> ~0.068 ms!).
// ============================================================================
extern "C" __global__ __aicore__ void asckit_k_gemv_q8_0_i8nz_k8192(asckit_quant_gemm_params_t p) {
    const uint32_t M = p.M, N = p.N, K = p.K;
    if (M != 1u || N == 0u || (N % 128u) != 0u || K == 0u || (K % 1024u) != 0u || K > 8192u) return;

    constexpr uint32_t BM        = 16u;
    constexpr uint32_t BN        = 128u;
    constexpr uint32_t kSlab     = 1024u;
    constexpr uint32_t kSlabBlks = 32u;
    constexpr uint32_t kSlabElem = BN * kSlab;         // 128 KB
    constexpr uint32_t kSlabSc   = kSlabBlks * BN;     // 4096 halfs (8 KB)
    constexpr uint32_t kBG       = 8u;
    constexpr uint32_t kNG       = kSlabBlks / kBG;    // 4
    constexpr uint32_t kRow      = kBG * BN;           // 1024 floats (4 KB)
    constexpr uint32_t kTileC    = BM * BN;            // 2048
    constexpr uint32_t kNTB      = 16u;                // 8 KB ubAcc batch
    constexpr uint16_t nB        = BN / 16u;           // 8

    const uint32_t nTiles      = N / BN;
    const uint32_t nSlabs      = K / kSlab;
    const uint32_t n_blocks_k  = K / 32u;
    const uint32_t total_steps = nTiles * nSlabs;

    AscendC::GlobalTensor<float>  gA, gC;
    AscendC::GlobalTensor<int8_t> gQs;
    AscendC::GlobalTensor<half>   gSc;
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.A)), K);
    gQs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(static_cast<uintptr_t>(p.B_qs)), static_cast<uint64_t>(N) * K);
    gSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(p.B_scales)), static_cast<uint64_t>(N) * n_blocks_k);
    gC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(p.C)), N);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  bufA1;
    AscendC::TBuf<AscendC::TPosition::B1>  bufB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> qA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> qB2;
    AscendC::TBuf<AscendC::TPosition::CO1> bufC;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bScH, bScF, bAScBrcb, bCI32, bCF32, bAcc, bASc;

    // L1: 128(A1) + 256(B1[2]) = 384 KB <= 1 MB.
    // L0: 32(A2[2]) + 64(B2[2]) + 128(CO1[2]).
    // UB: 16(scH[2]) + 32(scF[2]) + 16(aScBrcb) + 8(CI32[2]) + 4(CF32) + 8(Acc) + 1(ASc) = 85 KB <= 248 KB!
    pipe.InitBuffer(bufA1,    BM * 8192u * sizeof(int8_t));
    pipe.InitBuffer(bufB1,    2 * kSlabElem * sizeof(int8_t));
    pipe.InitBuffer(qA2,      2, kSlabBlks * BM * 32u * sizeof(int8_t));
    pipe.InitBuffer(qB2,      2, kBG * BN * 32u * sizeof(int8_t));
    pipe.InitBuffer(bufC,     2 * kBG * kTileC * sizeof(int32_t));

    pipe.InitBuffer(bScH,     2 * kSlabSc * sizeof(half));
    pipe.InitBuffer(bScF,     2 * kSlabSc * sizeof(float));
    pipe.InitBuffer(bAScBrcb, kSlabSc * sizeof(float));
    pipe.InitBuffer(bCI32,    2 * kRow * sizeof(int32_t));
    pipe.InitBuffer(bCF32,    kRow * sizeof(float));
    pipe.InitBuffer(bAcc,     kNTB * BN * sizeof(float));
    pipe.InitBuffer(bASc,     128u * sizeof(float));

    auto a1        = bufA1.Get<int8_t>();
    auto b1_0      = bufB1.Get<int8_t>()[0];
    auto b1_1      = bufB1.Get<int8_t>()[kSlabElem];
    auto c_0       = bufC.Get<int32_t>()[0];
    auto c_1       = bufC.Get<int32_t>()[kBG * kTileC];
    auto ubScH0    = bScH.Get<half>()[0];
    auto ubScH1    = bScH.Get<half>()[kSlabSc];
    auto ubScF0    = bScF.Get<float>()[0];
    auto ubScF1    = bScF.Get<float>()[kSlabSc];
    auto ubAScBrcb = bAScBrcb.Get<float>();
    auto ubCI32_0  = bCI32.Get<int32_t>()[0];
    auto ubCI32_1  = bCI32.Get<int32_t>()[kRow];
    auto ubCF32    = bCF32.Get<float>();
    auto ubAcc     = bAcc.Get<float>();
    auto ubASc     = bASc.Get<float>();

    float a_sc_s[256];
    {
        auto ubAF32 = ubScF0[0];
        auto ubAbs  = ubScF0[1024u];
        auto ubAF16 = ubScH0.template ReinterpretCast<half>();
        auto ubAI8  = ubScH1.template ReinterpretCast<int8_t>();
        auto ubANz  = ubAScBrcb.template ReinterpretCast<int8_t>();
        auto ubAmax = ubASc;

        for (uint32_t ks = 0; ks < nSlabs; ++ks) {
            AscendC::Duplicate(ubANz.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                               (kSlabBlks * BM * 32u) / 2u);
            AscendC::DataCopy(ubAF32, gA[ks * kSlab], kSlab);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Abs(ubAbs, ubAF32, kSlab);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceMax(ubAmax, ubAbs, 32, static_cast<int32_t>(kSlabBlks), 1, 1, 4,
                                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                const float amax = ubAmax.GetValue(b);
                const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                a_sc_s[ks * kSlabBlks + b] = sc;
                AscendC::Muls(ubAF32[b * 32u], ubAF32[b * 32u], inv, 32u);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAF16, ubAF32, AscendC::RoundMode::CAST_RINT, kSlab);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubAI8, ubAF16, AscendC::RoundMode::CAST_RINT, kSlab);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyParams cp(static_cast<uint16_t>(kSlabBlks), 1, 0, static_cast<uint16_t>(BM - 1u));
            AscendC::DataCopy(ubANz, ubAI8, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(a1[ks * kSlabBlks * BM * 32u], ubANz, kSlabBlks * BM * 32u);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    AscendC::FixpipeParams<int32_t> fp1;
    fp1.cburstNum = nB;
    fp1.burstLen  = 2u;
    fp1.srcStride = 0u;
    fp1.dstStride = 0u;
    fp1.nz2ndParams.nz2ndEn = false;

    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopy(b1_0,   gQs[0], kSlabElem);
    AscendC::DataCopy(ubScH0, gSc[0], kSlabSc);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    uint32_t g_step = 0;

    for (uint32_t nb = 0; nb < nTiles; nb += kNTB) {
        const uint32_t nt_cnt = (nTiles - nb < kNTB) ? (nTiles - nb) : kNTB;
        const uint32_t b_start = nb * nSlabs;
        const uint32_t b_end   = (nb + nt_cnt) * nSlabs;
        AscendC::Duplicate(ubAcc, 0.0f, nt_cnt * BN);
        AscendC::PipeBarrier<PIPE_V>();

        bool has_prev = false;
        uint32_t prev_sbuf = 0u, prev_gb = 0u, prev_ni = 0u, prev_scf_sl = 0u;

        for (uint32_t step = b_start; step < b_end; ++step) {
            if (step + 1u < total_steps) {
                const uint32_t nstep = step + 1u;
                const uint32_t nsl   = nstep & 1u;
                const event_t  nev   = nsl ? EVENT_ID1 : EVENT_ID0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nev);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nev);
                AscendC::DataCopy(nsl ? b1_1 : b1_0,
                                  gQs[static_cast<uint64_t>(nstep) * kSlabElem], kSlabElem);
                AscendC::DataCopy(nsl ? ubScH1 : ubScH0,
                                  gSc[static_cast<uint64_t>(nstep) * kSlabSc],   kSlabSc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nev);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nev);
            }

            const uint32_t ni  = (step / nSlabs) - nb;
            const uint32_t ks  = step % nSlabs;
            const uint32_t cur = step & 1u;
            const event_t  bev = cur ? EVENT_ID1 : EVENT_ID0;
            auto b1_cur  = cur ? b1_1   : b1_0;
            auto sc_cur  = cur ? ubScH1 : ubScH0;
            auto scf_cur = cur ? ubScF1 : ubScF0;

            auto a2 = qA2.template AllocTensor<int8_t>();
            AscendC::LoadData(a2, a1[ks * kSlabBlks * BM * 32u],
                              AscendC::LoadData2DParams(0, static_cast<uint16_t>(kSlabBlks), 1, 0, 0, false, 0));
            qA2.EnQue(a2);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bev);
            AscendC::Cast(scf_cur, sc_cur, AscendC::RoundMode::CAST_NONE, kSlabSc);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bev);
            for (uint32_t b = 0; b < kSlabBlks; ++b) {
                AscendC::Duplicate(ubAScBrcb[b * BN], a_sc_s[ks * kSlabBlks + b], BN);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(scf_cur, scf_cur, ubAScBrcb, kSlabSc);

            a2 = qA2.template DeQue<int8_t>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bev);

            for (uint32_t gb = 0; gb < kNG; ++gb) {
                const uint32_t sbuf = g_step & 1u;
                const event_t  sev  = sbuf ? EVENT_ID1 : EVENT_ID0;
                auto lC = sbuf ? c_1 : c_0;

                auto b2 = qB2.template AllocTensor<int8_t>();
                AscendC::LoadData(b2, b1_cur[gb * kBG * BN * 32u],
                                  AscendC::LoadData2DParams(0, static_cast<uint16_t>(kBG * nB), 1, 0, 0, false, 0));
                qB2.EnQue(b2);
                b2 = qB2.template DeQue<int8_t>();

                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(sev);
                AscendC::MmadParams mp;
                mp.m = BM; mp.n = BN; mp.k = 32; mp.cmatrixInitVal = true;
                for (uint32_t i = 0; i < kBG; ++i) {
                    AscendC::Mmad(lC[i * kTileC], a2[(gb * kBG + i) * BM * 32u], b2[i * BN * 32u], mp);
                }
                qB2.FreeTensor(b2);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(sev);

                if (has_prev) {
                    const event_t pev = prev_sbuf ? EVENT_ID1 : EVENT_ID0;
                    auto lCp     = prev_sbuf ? c_1      : c_0;
                    auto ci_prv  = prev_sbuf ? ubCI32_1 : ubCI32_0;
                    auto scf_prv = prev_scf_sl ? ubScF1 : ubScF0;
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
                    for (uint32_t i = 0; i < kBG; ++i) {
                        AscendC::Fixpipe(ci_prv[i * BN], lCp[i * kTileC], fp1);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

                    AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, kRow);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(ubCF32, ubCF32, scf_prv[prev_gb * kRow], kRow);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u], 512u);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u], 256u);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[128u], 128u);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(ubAcc[prev_ni * BN], ubAcc[prev_ni * BN], ubCF32[0], 128u);
                }
                has_prev    = true;
                prev_sbuf   = sbuf;
                prev_gb     = gb;
                prev_ni     = ni;
                prev_scf_sl = cur;
                ++g_step;
            }
            qA2.FreeTensor(a2);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bev);
        }

        if (has_prev) {
            const event_t pev = prev_sbuf ? EVENT_ID1 : EVENT_ID0;
            auto lCp     = prev_sbuf ? c_1      : c_0;
            auto ci_prv  = prev_sbuf ? ubCI32_1 : ubCI32_0;
            auto scf_prv = prev_scf_sl ? ubScF1 : ubScF0;
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(pev);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(pev);
            for (uint32_t i = 0; i < kBG; ++i) {
                AscendC::Fixpipe(ci_prv[i * BN], lCp[i * kTileC], fp1);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(pev);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(pev);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(pev);

            AscendC::Cast(ubCF32, ci_prv, AscendC::RoundMode::CAST_NONE, kRow);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(pev);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubCF32, ubCF32, scf_prv[prev_gb * kRow], kRow);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[512u], 512u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[256u], 256u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubCF32[0], ubCF32[0], ubCF32[128u], 128u);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubAcc[prev_ni * BN], ubAcc[prev_ni * BN], ubCF32[0], 128u);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gC[nb * BN], ubAcc, nt_cnt * BN);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
}

}  // namespace
