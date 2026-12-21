#include "kernel_operator.h"
#include "m300_hw.h"

namespace {

// Double-buffered UB tile size: 2 * (8192*4 + 8192*4) = 128 KB <= 248 KB UB.
static constexpr uint32_t kCastTileElems = 8192;
static constexpr uint32_t kCopyTileBytes = 32768;  // 2 * (32K + 32K) = 128 KB UB
static constexpr uint32_t kBufferNum     = 2;

template <typename SrcT, typename DstT, AscendC::RoundMode Mode>
__aicore__ inline void cast_tiled(GM_ADDR src, GM_ADDR dst, uint64_t n) {
    if (n == 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufferNum>  q_in;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufferNum> q_out;

    pipe.InitBuffer(q_in,  kBufferNum, kCastTileElems * sizeof(SrcT));
    pipe.InitBuffer(q_out, kBufferNum, kCastTileElems * sizeof(DstT));

    AscendC::GlobalTensor<SrcT> g_src;
    AscendC::GlobalTensor<DstT> g_dst;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(src), n);
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ DstT*>(dst), n);

    for (uint64_t offset = 0; offset < n; offset += kCastTileElems) {
        const uint64_t rem   = n - offset;
        const uint32_t count = (rem < kCastTileElems) ? static_cast<uint32_t>(rem) : kCastTileElems;
        const bool is_full   = (count == kCastTileElems);

        auto l_in = q_in.AllocTensor<SrcT>();
        if (is_full) {
            AscendC::DataCopy(l_in, g_src[offset], count);
        } else {
            AscendC::DataCopyExtParams in_params{
                1, static_cast<uint32_t>(count * sizeof(SrcT)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<SrcT> pad_params{
                true, 0, 0, static_cast<SrcT>(0)};
            AscendC::DataCopyPad(l_in, g_src[offset], in_params, pad_params);
        }
        q_in.EnQue(l_in);

        l_in = q_in.DeQue<SrcT>();
        auto l_out = q_out.AllocTensor<DstT>();

        // Round compute length up to 64 elements (<= kCastTileElems) so Cast
        // satisfies vector block/repeat alignment even for tiny tails (e.g. n=1).
        // Exact `count` bytes are written back via DataCopyPad.
        const uint32_t compute_n = is_full ? count : asckit::hw::align_up_u32(count, 64u);
        AscendC::Cast(l_out, l_in, Mode, compute_n);

        q_out.EnQue(l_out);
        q_in.FreeTensor(l_in);

        l_out = q_out.DeQue<DstT>();
        if (is_full) {
            AscendC::DataCopy(g_dst[offset], l_out, count);
        } else {
            AscendC::DataCopyExtParams out_params{
                1, static_cast<uint32_t>(count * sizeof(DstT)), 0, 0, 0};
            AscendC::DataCopyPad(g_dst[offset], l_out, out_params);
        }
        q_out.FreeTensor(l_out);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void asckit_k_cast_f32_to_f16(
    GM_ADDR src, GM_ADDR dst, uint64_t n) {
    cast_tiled<float, half, AscendC::RoundMode::CAST_NONE>(src, dst, n);
}

extern "C" __global__ __aicore__ void asckit_k_cast_f16_to_f32(
    GM_ADDR src, GM_ADDR dst, uint64_t n) {
    cast_tiled<half, float, AscendC::RoundMode::CAST_NONE>(src, dst, n);
}

extern "C" __global__ __aicore__ void asckit_k_cast_f32_to_bf16(
    GM_ADDR src, GM_ADDR dst, uint64_t n) {
    cast_tiled<float, bfloat16_t, AscendC::RoundMode::CAST_RINT>(src, dst, n);
}

extern "C" __global__ __aicore__ void asckit_k_cast_bf16_to_f32(
    GM_ADDR src, GM_ADDR dst, uint64_t n) {
    cast_tiled<bfloat16_t, float, AscendC::RoundMode::CAST_NONE>(src, dst, n);
}

extern "C" __global__ __aicore__ void asckit_k_cast_i32_to_f32(
    GM_ADDR src, GM_ADDR dst, uint64_t n) {
    cast_tiled<int32_t, float, AscendC::RoundMode::CAST_NONE>(src, dst, n);
}

extern "C" __global__ __aicore__ void asckit_k_cast_f32_to_i32(
    GM_ADDR src, GM_ADDR dst, uint64_t n) {
    cast_tiled<float, int32_t, AscendC::RoundMode::CAST_RINT>(src, dst, n);
}

extern "C" __global__ __aicore__ void asckit_k_cast_f16_to_i8(
    GM_ADDR src, GM_ADDR dst, uint64_t n) {
    cast_tiled<half, int8_t, AscendC::RoundMode::CAST_RINT>(src, dst, n);
}

extern "C" __global__ __aicore__ void asckit_k_cast_i8_to_f16(
    GM_ADDR src, GM_ADDR dst, uint64_t n) {
    cast_tiled<int8_t, half, AscendC::RoundMode::CAST_NONE>(src, dst, n);
}

extern "C" __global__ __aicore__ void asckit_k_copy_bytes(
    GM_ADDR src, GM_ADDR dst, uint64_t nbytes) {
    if (nbytes == 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufferNum>  q_in;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufferNum> q_out;

    pipe.InitBuffer(q_in,  kBufferNum, kCopyTileBytes);
    pipe.InitBuffer(q_out, kBufferNum, kCopyTileBytes);

    AscendC::GlobalTensor<uint8_t> g_src;
    AscendC::GlobalTensor<uint8_t> g_dst;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src), nbytes);
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst), nbytes);

    for (uint64_t offset = 0; offset < nbytes; offset += kCopyTileBytes) {
        const uint64_t rem   = nbytes - offset;
        const uint32_t count = (rem < kCopyTileBytes) ? static_cast<uint32_t>(rem) : kCopyTileBytes;
        const bool is_full   = (count == kCopyTileBytes);

        auto l_in = q_in.AllocTensor<uint8_t>();
        if (is_full) {
            AscendC::DataCopy(l_in, g_src[offset], count);
        } else {
            AscendC::DataCopyExtParams in_params{1, count, 0, 0, 0};
            AscendC::DataCopyPadExtParams<uint8_t> pad_params{true, 0, 0, 0};
            AscendC::DataCopyPad(l_in, g_src[offset], in_params, pad_params);
        }
        q_in.EnQue(l_in);

        l_in = q_in.DeQue<uint8_t>();
        auto l_out = q_out.AllocTensor<uint8_t>();
        const uint32_t copy_n = is_full ? count : asckit::hw::align_up_u32(count, 32u);
        AscendC::DataCopy(l_out, l_in, copy_n);
        q_out.EnQue(l_out);
        q_in.FreeTensor(l_in);

        l_out = q_out.DeQue<uint8_t>();
        if (is_full) {
            AscendC::DataCopy(g_dst[offset], l_out, count);
        } else {
            AscendC::DataCopyExtParams out_params{1, count, 0, 0, 0};
            AscendC::DataCopyPad(g_dst[offset], l_out, out_params);
        }
        q_out.FreeTensor(l_out);
    }
}
