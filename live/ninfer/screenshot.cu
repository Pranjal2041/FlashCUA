// Qwen4 screen input. The processor already checked the 32-pixel alignment.
// Match append_patch(): four adjacent patches in merge order, three channels,
// two identical temporal planes per channel, 16 x 16 samples per plane.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "ops/kernel/add_bias.cuh"
#include "ops/kernel/gelu.cuh"
#include "ops/kernel/rope.cuh"

namespace ninfer::models::qwen3_5::execution {
namespace {
using ops::Bf16x8Pack;

// Preserve the intermediate BF16 rounding of the two original kernels.
// Keep that rounded value in a register instead of writing an entire
// projection and immediately reading it back for the activation or add.
template <bool Gelu, bool FloatBias>
__global__ void finish_projection(const void* bias, Bf16x8Pack* projection,
                                  Bf16x8Pack* residual, unsigned width, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto col = i % width;
    Bf16x8Pack value = ops::load_vec<Bf16x8Pack>(projection + i);
    Bf16x8Pack add, skip;
    if constexpr (!FloatBias) {
        add = ops::load_vec<Bf16x8Pack>(static_cast<const Bf16x8Pack*>(bias) + col);
    }
    if constexpr (!Gelu) skip = ops::load_vec<Bf16x8Pack>(residual + i);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto& pair = value.pair[j];
        if constexpr (FloatBias) {
            const auto b = static_cast<const float2*>(bias)[col * 4 + j];
            pair = __floats2bfloat162_rn(__low2float(pair) + b.x, __high2float(pair) + b.y);
        } else {
            pair = ops::add_bias_pair(pair, add.pair[j]);
        }
        if constexpr (Gelu) pair = ops::gelu_pair<true>(pair);
        else pair = ops::add_bias_pair(skip.pair[j], pair);
    }
    ops::store_vec((Gelu ? projection : residual) + i, value);
}

// Qwen4 ViT uses 16 heads of 72 channels per projection. The 288
// threads cover one pair of frequencies each, first for Q, then K.
// Use the upstream frequency table and the same BF16 bias rounding.
// On SM 8.6 the reference rotation contracts the product of the first
// component in both outputs. Make that order explicit for the fused op.
__global__ void __launch_bounds__(288)
rotate_qkv(const std::int32_t* positions, const __nv_bfloat16* bias,
           __nv_bfloat16* data, int tokens) {
    constexpr int plane = 16 * 72;
    const int tid = threadIdx.x;
    const int token = blockIdx.x;
    data += std::int64_t(token) * (3 * plane);
    __shared__ float cosine[36], sine[36];
    if (tid < 36) {
        ops::fixed_sincos<ops::RopeKernelMode::Vision2D>(
            positions, tokens, token, tid, &sine[tid], &cosine[tid]);
    }
    __syncthreads();
    const auto* add = reinterpret_cast<const __nv_bfloat162*>(bias);
    auto* pairs = reinterpret_cast<__nv_bfloat162*>(data);
    const int part = tid % 18;
    const int freq = 2 * part;
    const float c0 = cosine[freq], c1 = cosine[freq + 1];
    const float s0 = sine[freq], s1 = sine[freq + 1];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int i = p * (plane / 2) + (tid / 18) * 36 + part;
        const float2 a = __bfloat1622float2(ops::add_bias_pair(pairs[i], add[i]));
        const float2 b = __bfloat1622float2(ops::add_bias_pair(pairs[i + 18], add[i + 18]));
        pairs[i] = __floats2bfloat162_rn(__fmaf_rn(a.x, c0, -__fmul_rn(b.x, s0)),
                                          __fmaf_rn(a.y, c1, -__fmul_rn(b.y, s1)));
        pairs[i + 18] = __floats2bfloat162_rn(__fmaf_rn(a.x, s0, __fmul_rn(b.x, c0)),
                                               __fmaf_rn(a.y, s1, __fmul_rn(b.y, c1)));
    }
    // V has only the bias.
    if (tid < plane / 8) {
        auto* v = reinterpret_cast<Bf16x8Pack*>(data + 2 * plane) + tid;
        const auto bv = ops::load_vec<Bf16x8Pack>(
            reinterpret_cast<const Bf16x8Pack*>(bias + 2 * plane) + tid);
        auto x = ops::load_vec<Bf16x8Pack>(v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) x.pair[j] = ops::add_bias_pair(x.pair[j], bv.pair[j]);
        ops::store_vec(v, x);
    }
}

__global__ void unpack_rgb(const std::uint8_t* rgb, __nv_bfloat16* out, unsigned width) {
    const unsigned patch = blockIdx.x;
    const unsigned cell = patch / 4;
    const unsigned lane = threadIdx.x;
    const unsigned x = cell % (width / 32) * 32 + (patch % 2) * 16 + lane % 16;
    const unsigned y = cell / (width / 32) * 32 + (patch / 2 % 2) * 16 + lane / 16;
    const auto* pixel = rgb + (y * width + x) * 3;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        // Explicit rounding keeps the processor's LUT even with --use_fast_math.
        const float v = __fsub_rn(__fdiv_rn(float(pixel[c]), 127.5f), 1.0f);
        auto* plane = out + (patch * 6 + c * 2) * 256 + lane;
        plane[0] = plane[256] = __float2bfloat16_rn(v);
    }
}
} // namespace

cudaError_t screenshot_qkv(const void* positions, const void* bias, void* data,
                           int patches, cudaStream_t stream) {
    rotate_qkv<<<patches, 288, 0, stream>>>(static_cast<const std::int32_t*>(positions),
                                           static_cast<const __nv_bfloat16*>(bias),
                                           static_cast<__nv_bfloat16*>(data), patches);
    return cudaGetLastError();
}

cudaError_t screenshot_bias(const void* bias, bool fp32, void* projection, void* residual,
                            unsigned channels, unsigned rows, cudaStream_t stream) {
    const auto launch = [&]<bool Gelu, bool FloatBias>() {
        const unsigned width = channels / 8, count = width * rows;
        finish_projection<Gelu, FloatBias><<<(count + 255) / 256, 256, 0, stream>>>(
            bias, static_cast<Bf16x8Pack*>(projection), static_cast<Bf16x8Pack*>(residual),
            width, count);
        return cudaGetLastError();
    };
    if (residual) return fp32 ? launch.operator()<false, true>() : launch.operator()<false, false>();
    return fp32 ? launch.operator()<true, true>() : launch.operator()<true, false>();
}

cudaError_t screenshot_patches(const void* rgb, void* out, unsigned patches, unsigned width,
                               cudaStream_t stream) {
    unpack_rgb<<<patches, 256, 0, stream>>>(static_cast<const std::uint8_t*>(rgb),
                                            static_cast<__nv_bfloat16*>(out), width);
    return cudaGetLastError();
}
} // namespace ninfer::models::qwen3_5::execution
