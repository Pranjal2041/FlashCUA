// SM 8.6, Qwen4-35B-A3B. Flip the tensor-core product so each lane owns
// adjacent hidden values of one token. Load the rank-256 inputs directly
// into registers and share only the Q8_0 up projection across three tiles.
// The order of the dot products and of the four stream sums is unchanged.
constexpr int kAmpereMixSpan = 3 * kMixTile;

__global__ void __launch_bounds__(kMixThreads)
    ampere_prompt_mix(const float* __restrict__ stack, const float* __restrict__ scales,
                      DirectWeight norm, float offset, const void* __restrict__ up,
                      const __nv_bfloat16* __restrict__ low, __nv_bfloat16* __restrict__ mixed,
                      int tokens) {
    constexpr int kHidden = 2048;
    constexpr int kRank   = Shape<kHidden>::kRank;
    constexpr int kRuns   = kRank / 32;
    constexpr int kStride = MixShared<kHidden, kRank>::kUpStride;
    static_assert(kRank == 256 && kStreams == 4 && kMixHidden * kRuns == kMixThreads);
    __shared__ __align__(16) unsigned char weights[kStreams * kMixHidden * kStride];
    const int d0   = blockIdx.x * kMixHidden;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, pair = lane & 3;
    const int row = d0 + threadIdx.x / kRuns, run = threadIdx.x % kRuns;
    Q8Run runs[kStreams];
#pragma unroll
    for (int c = 0; c < kStreams; ++c)
        runs[c] =
            Q8Run::load(static_cast<const unsigned char*>(up), (c * kHidden + row) * kRuns + run);
#pragma unroll
    for (int c = 0; c < kStreams; ++c)
        runs[c].store(weights + (c * kMixHidden + threadIdx.x / kRuns) * kStride + run * 64);
    __syncthreads();
    float gain[kStreams][2][2];
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
                gain[c][j][i] = offset + norm[c * kHidden + d0 + 8 * j + 2 * pair + i];
        }
    }
    const unsigned address =
        smem_addr(weights + ((lane >> 4) * 8 + (lane & 7)) * kStride + ((lane >> 3) & 1) * 16);
    const int start = blockIdx.y * kAmpereMixSpan + warp * 16;
#pragma unroll 1
    for (int tile = 0; tile < 3; ++tile) {
        const int first = start + tile * kMixTile;
        if (first >= tokens) return;
        // All lanes participate in the MMA even on a partial final tile.
        const int t0 = min(first + g, tokens - 1), t1 = min(first + g + 8, tokens - 1);
        float acc[kStreams][2][4] = {};
        float2 x[kStreams][2][2];
        float4 f[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int t = q ? t1 : t0;
            f[q]        = reinterpret_cast<const float4*>(scales)[t];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int c = 0; c < kStreams; ++c)
                    x[c][j][q] = *reinterpret_cast<const float2*>(
                        stack + (t * kStreams + c) * kHidden + d0 + j * 8 + 2 * pair);
            }
        }
#pragma unroll
        for (int k = 0; k < kRank; k += 16) {
            const auto* a = reinterpret_cast<const unsigned*>(low + t0 * kRank + k) + pair;
            const auto* b = reinterpret_cast<const unsigned*>(low + t1 * kRank + k) + pair;
#pragma unroll
            for (int c = 0; c < kStreams; ++c) {
                unsigned w0, w1, w2, w3;
                ldmatrix_x4(w0, w1, w2, w3, address + c * kMixHidden * kStride + 2 * k);
                mma_bf16(acc[c][0][0], acc[c][0][1], acc[c][0][2], acc[c][0][3], a[0], b[0], a[4],
                         b[4], w0, w1);
                mma_bf16(acc[c][1][0], acc[c][1][1], acc[c][1][2], acc[c][1][3], a[0], b[0], a[4],
                         b[4], w2, w3);
            }
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int t = first + g + 8 * q;
            if (t >= tokens) continue;
            const float scale[kStreams] = {f[q].x, f[q].y, f[q].z, f[q].w};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float a = 0.f, b = 0.f;
#pragma unroll
                for (int c = 0; c < kStreams; ++c) {
                    a = fmaf(sigmoid_of(acc[c][j][2 * q]), x[c][j][q].x * scale[c] * gain[c][j][0],
                             a);
                    b = fmaf(sigmoid_of(acc[c][j][2 * q + 1]),
                             x[c][j][q].y * scale[c] * gain[c][j][1], b);
                }
                *reinterpret_cast<__nv_bfloat162*>(mixed + t * kHidden + d0 + j * 8 + 2 * pair) =
                    __floats2bfloat162_rn(a / kStreams, b / kStreams);
            }
        }
    }
}
