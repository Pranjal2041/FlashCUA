// Included in sparse_attention.cu inside ninfer::ops' anonymous namespace.
// The Windows Qwen4 model has eight query heads per KV head. Keep each
// 32-key softmax tile and its three BF16 probability terms in the same order
// as sparse_attention_tc_kernel. Transposing V and P lets each m16n8k16
// compute 16 value dimensions by exactly eight heads.
constexpr int kFlashHeads = 8;
constexpr int kFlashPart  = kFlashHeads * kTcPStride;
constexpr int kFlashSparseBytes =
    ((kFlashHeads + 2 * kTcTile) * kTcStride + 3 * kFlashPart) * sizeof(__nv_bfloat16) +
    kFlashHeads * kTcWarps * sizeof(float);
static_assert(kTcTile == 32 && kTcWarps == 4 && kHeadDim == 256 && kFlashSparseBytes <= 48 * 1024);

__global__ void __launch_bounds__(kTcThreads, 2)
    flashcua_sparse_bf16(const __nv_bfloat16* __restrict__ q, const int* __restrict__ first,
                         const int* __restrict__ selected, const int* __restrict__ counts,
                         KvPlanes planes, const std::int32_t* __restrict__ block_table, float scale,
                         __nv_bfloat16* __restrict__ out) {
    using Element = __nv_bfloat16;
    extern __shared__ __align__(16) unsigned char flash_shared[];
    auto* queries = reinterpret_cast<Element*>(flash_shared);
    auto* keys    = queries + kFlashHeads * kTcStride;
    auto* values  = keys + kTcTile * kTcStride;
    auto* probs   = values + kTcTile * kTcStride;
    auto* partial = reinterpret_cast<float*>(probs + 3 * kFlashPart);
    const int t = blockIdx.x, kv_head = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, tq = lane & 3;
    const int end   = *first + t + 1;
    const int count = counts[t], total = 4 * count + (end & 3);
    const int* blocks = selected + static_cast<std::int64_t>(t) * kTopBlocks;
    const int tiles   = (total + kTcTile - 1) / kTcTile;
    const std::int64_t dest =
        (static_cast<std::int64_t>(t) * planes.heads + kv_head) * kFlashHeads * kHeadDim;

    // Each lane resolves a four-position block. All four rows share a 64-row
    // page. Broadcast the base to the copying warp for both K and V. A warp's
    // 32 registers cover four tiles, with the next four resolved in advance.
    const auto lookup = [&](int group) -> unsigned {
        const int index = group * 32 + lane;
        if (index * 4 >= total) return 0;
        const int p         = index < count ? 4 * blocks[index] : (end & ~3);
        const unsigned page = block_table[p >> 6];
        return ((page * planes.heads + kv_head) << 6) + (p & 63);
    };
    unsigned active = lookup(0), lookahead = lookup(1);
    const auto stage = [&](int c, bool value) {
        if (!value && c != 0 && (c & 3) == 0) {
            active    = lookahead;
            lookahead = lookup((c >> 2) + 1);
        }
        Element* tile     = value ? values : keys;
        const auto* pages = static_cast<const Element*>(value ? planes.v : planes.k);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row      = warp + 4 * j;
            const unsigned off = __shfl_sync(0xffffffffu, active, (c & 3) * 8 + j);
            const bool valid   = c * kTcTile + row < total;
            const auto idx     = static_cast<std::int64_t>(off + warp) * kHeadDim + lane * 8;
            cp_async_zfill<16, Cache::cg>(tile + row * kTcStride + lane * 8,
                                          pages + (valid ? idx : 0), valid ? 16 : 0);
        }
        cp_commit();
    };
    stage(0, false);
    stage(0, true);
#pragma unroll
    for (int row = warp; row < kFlashHeads; row += kTcWarps) {
        *reinterpret_cast<uint4*>(queries + row * kTcStride + 8 * lane) =
            *reinterpret_cast<const uint4*>(q + dest + row * kHeadDim + 8 * lane);
    }

    const unsigned query_address =
        smem_addr(queries + (lane & 7) * kTcStride + ((lane >> 3) & 1) * 8);
    const unsigned key_address =
        smem_addr(keys + (8 * warp + (lane & 7)) * kTcStride + ((lane >> 3) & 1) * 8);
    const unsigned prob_address =
        smem_addr(probs + (lane & 7) * kTcPStride + ((lane >> 3) & 1) * 8);
    const unsigned value_address = smem_addr(values + ((lane & 7) + (lane >> 4) * 8) * kTcStride +
                                             64 * warp + ((lane >> 3) & 1) * 8);
    // Q K^T is grouped by head, V^T P^T by pairs of heads. A row's
    // normalization factors are replicated across its four lanes.
    const auto factor = [&](float x, int i) { return __shfl_sync(0xffffffffu, x, 8 * tq + 4 * i); };
    float running_max = -INFINITY;
    float running_sum = 0.f;
    float acc[4][4]   = {};
    for (int c = 0; c < tiles; ++c) {
        cp_wait<1>();
        __syncthreads(); // K and Q ready
        float score[4] = {};
#pragma unroll
        for (int k = 0; k < kHeadDim / 16; k++) {
            unsigned a0, a1, b0, b1;
            ldmatrix_x2(a0, a1, query_address + 32 * k);
            ldmatrix_x2(b0, b1, key_address + 32 * k);
            tc_mma<Element>(score, a0, 0, a1, 0, b0, b1);
        }
        const int key0 = c * kTcTile + 8 * warp + 2 * tq;
        const float m0 = key0 < total ? score[0] * scale : -INFINITY;
        const float m1 = key0 + 1 < total ? score[1] * scale : -INFINITY;
        float m        = fmaxf(m0, m1);
        m              = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m              = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        if (tq == 0) partial[warp * 8 + g] = m;
        __syncthreads(); // all four maxima ready and K can be overwritten
        if (c + 1 < tiles)
            stage(c + 1, false);
        else
            cp_commit(); // the V wait below always has a younger group
        float rowmax = running_max;
#pragma unroll
        for (int w = 0; w < 4; w++) rowmax = fmaxf(rowmax, partial[w * 8 + g]);
        const float correction = __expf(running_max - rowmax);
        running_max            = rowmax;
        const float p0         = key0 < total ? __expf(m0 - running_max) : 0.f;
        const float p1         = key0 + 1 < total ? __expf(m1 - running_max) : 0.f;
        float denom            = p0 + p1;
        denom += __shfl_xor_sync(0xffffffffu, denom, 1);
        denom += __shfl_xor_sync(0xffffffffu, denom, 2);
        running_sum = running_sum * correction + denom;

        const unsigned high  = pack_pair<Element>(p0, p1);
        const float2 rounded = unpack_pair<Element>(high);
        const float r0 = p0 - rounded.x, r1 = p1 - rounded.y;
        const unsigned low                                    = pack_pair<Element>(r0, r1);
        const float2 mid                                      = unpack_pair<Element>(low);
        const int at                                          = g * kTcPStride + 8 * warp + 2 * tq;
        *reinterpret_cast<unsigned*>(probs + at)              = high;
        *reinterpret_cast<unsigned*>(probs + kFlashPart + at) = low;
        *reinterpret_cast<unsigned*>(probs + 2 * kFlashPart + at) =
            pack_pair<Element>(r0 - mid.x, r1 - mid.y);
        const float factors[2] = {factor(correction, 0), factor(correction, 1)};
        cp_wait<1>();
        __syncthreads(); // V and all three parts of P ready
        float tile[4][4] = {};
#pragma unroll
        for (int k = 0; k < 2; k++) {
            unsigned p[3][2];
#pragma unroll
            for (int i = 0; i < 3; i++)
                ldmatrix_x2(p[i][0], p[i][1], prob_address + 2 * (i * kFlashPart + 16 * k));
#pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned a0, a1, a2, a3;
                ldmatrix_x4_t(a0, a1, a2, a3, value_address + 2 * (16 * k * kTcStride + 16 * j));
#pragma unroll
                for (int i = 0; i < 3; i++)
                    tc_mma<Element>(tile[j], a0, a1, a2, a3, p[i][0], p[i][1]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++)
                acc[j][i] = __fadd_rn(__fmul_rn(acc[j][i], factors[i & 1]), tile[j][i]);
        }
        __syncthreads(); // all warps have consumed V and the maxima
        if (c + 1 < tiles) stage(c + 1, true);
    }
    cp_wait<0>();
    if (tq == 0) partial[warp * 8 + g] = running_sum;
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) sum += partial[8 * w + g];
    const float inv       = sum > 0.f ? 1.f / sum : 0.f;
    const float scales[2] = {factor(inv, 0), factor(inv, 1)};
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int head = 2 * tq + (i & 1), d = 64 * warp + 16 * j + g + (i >> 1) * 8;
            out[dest + head * kHeadDim + d] = __float2bfloat16_rn(acc[j][i] * scales[i & 1]);
        }
    }
}
