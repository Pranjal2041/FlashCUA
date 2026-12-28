// Included by ggml_bridge.cu in ninfer::ops::gguf. A Qwen4 expert's
// 128 rows by 64 routed pairs fit one CTA on SM 8.6. The warp owns 16
// rows and dequantizes its weights directly into the MMA registers.
// Each buffer holds a raw 256-wide weight tile and two Q8 activation
// blocks per column. The next buffer fills during this one's products.
namespace {
constexpr int kExpertRows = 128, kExpertCols = 64;
constexpr int kExpertWords = 36; // 144 bytes per row, including IQ4_XS alignment space
constexpr int kExpertStage = (kExpertRows + 2 * kExpertCols) * kExpertWords;
constexpr int kExpertBytes = (kExpertCols + 2 * kExpertStage) * sizeof(int);
static_assert(sizeof(block_iq4_xs) == 136 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q8_1_mmq) == 144 && QK8_1_MMQ == 128 && QK_K == 256);

// One 32-value group of the rows g and g+8 in the warp. IQ4_XS
// uses one FP32 multiplier. Q4_K has a half-rounded scale and offset.
struct ExpertCodes {
    int2 bits;
    float2 dm;
};

template <bool IQ>
__device__ __forceinline__ ExpertCodes expert_codes(const int* row, int k, int lane4) {
    if constexpr (IQ) {
        const unsigned hi = static_cast<unsigned>(row[0]);
        const unsigned lo = static_cast<unsigned>(row[1]);
        const int scale   = int(((lo >> (4 * k)) & 15) | (((hi >> (16 + 2 * k)) & 3) << 4)) - 32;
        const float d     = __half2float(__ushort_as_half(static_cast<unsigned short>(hi)));
        return {get_int_from_table_16(row[2 + 4 * k + lane4], kvalues_iq4nl),
                make_float2(d * scale, 0.f)};
    } else {
        const int offset = 4 + (k / 2) * 8 + lane4;
        const int shift  = (k % 2) * 4;
        const auto code  = [&](int i) { return (row[i] >> shift) & 0x0f0f0f0f; };
        const int scale  = (unpack_scales_q45_K(row + 1, k / 4) >> (8 * (k % 4))) & 255;
        const int bias   = (unpack_scales_q45_K(row + 1, k / 4 + 2) >> (8 * (k % 4))) & 255;
        const half2 dm   = *reinterpret_cast<const half2*>(row) * make_half2(1.f, -1.f);
        return {make_int2(code(offset), code(offset + 4)),
                __half22float2(dm * make_half2(scale, bias))};
    }
}

template <bool IQ>
__global__ __launch_bounds__(256, 1) void flashcua_expert_mmq(
    const void* const* __restrict__ experts, const int* __restrict__ y,
    const std::int32_t* __restrict__ sorted, const std::int32_t* __restrict__ bounds,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ tile_count,
    float* __restrict__ dst, int pairs) {
    if (int(blockIdx.y) >= *tile_count) return;
    constexpr int rows        = IQ ? 512 : 2048;
    constexpr int steps       = IQ ? 8 : 2;
    constexpr int block_words = IQ ? 34 : kExpertWords;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, lane4 = lane % 4;
    const int tile = tiles[blockIdx.y], expert = tile & 65535;
    const int col = bounds[expert] + (tile >> 16) * kExpertCols;
    const int n   = bounds[expert + 1] - col;
    const int* x =
        static_cast<const int*>(experts[expert]) + blockIdx.x * kExpertRows * steps * block_words;
    y += col * kExpertWords;
    extern __shared__ int expert_shared[];
    int* buf         = expert_shared + kExpertCols;
    const auto stage = [&](int s) {
        int* xx          = buf + (s & 1) * kExpertStage;
        int* yy          = xx + kExpertRows * kExpertWords;
        const unsigned a = ggml_cuda_cvta_generic_to_shared(xx);
        const unsigned b = ggml_cuda_cvta_generic_to_shared(yy);
        // 136-byte blocks start alternately at 0 and 8 mod 16. Put
        // the odd ones two words later in shared memory. Each then
        // takes eight aligned 16-byte copies and one 8-byte copy.
        if constexpr (IQ) {
            const int ofs = (s & 1) * 2;
#pragma unroll
            for (int u = 0; u < kExpertRows * 8; u += 256) {
                const int at = u + tid, i = at / 8, d = at % 8;
                cp_async_cg_16<0>(a + 4 * (i * kExpertWords + 2 * ofs + 4 * d),
                                  x + (i * steps + s) * block_words + ofs + 4 * d);
            }
            if (tid < kExpertRows) {
                const int tail = (s & 1) ? 0 : 32;
                cp_async_ca_8(a + 4 * (tid * kExpertWords + ofs + tail),
                              x + (tid * steps + s) * block_words + tail);
            }
        } else {
#pragma unroll
            for (int u = 0; u < kExpertRows * 9; u += 256) {
                const int at = u + tid;
                if (at < kExpertRows * 9) {
                    const int i = at / 9, d = at % 9;
                    cp_async_cg_16<0>(a + 16 * at, x + (i * steps + s) * block_words + 4 * d);
                }
            }
        }
        // Don't stage unused 8-column groups. Fill any lanes past
        // the last pair in a group from the tile's first valid fragment.
#pragma unroll
        for (int u = 0; u < kExpertCols * 9; u += 256) {
            const int at = tid + u;
            if (at < kExpertCols * 9 && at < ((n + 7) & ~7) * 9) {
                const int src = at < n * 9 ? 4 * at : 0;
                cp_async_cg_16<0>(b + 16 * at, y + pairs * 2 * s * kExpertWords + src);
                cp_async_cg_16<0>(b + 16 * at + 4 * kExpertCols * kExpertWords,
                                  y + pairs * (2 * s + 1) * kExpertWords + src);
            }
        }
    };
    stage(0);
    if (tid < kExpertCols) expert_shared[tid] = tid < n ? sorted[col + tid] : 0;
    float sum[kExpertCols / 8][4] = {};
#pragma unroll 1
    for (int s = 0; s < steps; s++) {
        cp_async_wait_all();
        __syncthreads();
        if (s + 1 < steps) stage(s + 1);
        const int* xx  = buf + (s & 1) * kExpertStage;
        const int* yy  = xx + kExpertRows * kExpertWords;
        const int* row = xx + (IQ ? (s & 1) * 2 : 0) + (warp * 16 + g) * kExpertWords;
        ExpertCodes a[8][2];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            a[k][0] = expert_codes<IQ>(row, k, lane4);
            a[k][1] = expert_codes<IQ>(row + 8 * kExpertWords, k, lane4);
        }
#pragma unroll
        for (int j = 0; j < kExpertCols / 8; j++) {
            if (n <= j * 8) break;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const int c = (k / 4) * kExpertCols + j * 8, t = k % 4;
                const int* b      = yy + (c + g) * kExpertWords + 4 + t * 8 + lane4;
                const int* scales = yy + (c + 2 * lane4) * kExpertWords + t;
                int p[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
                    : "=r"(p[0]), "=r"(p[1]), "=r"(p[2]), "=r"(p[3])
                    : "r"(a[k][0].bits.x), "r"(a[k][1].bits.x), "r"(a[k][0].bits.y),
                      "r"(a[k][1].bits.y), "r"(b[0]), "r"(b[4]));
                // Preserve ggml's product and accumulation order, including
                // the separately rounded half pairs of Q4_K and its input.
#pragma unroll
                for (int l = 0; l < 4; l++) {
                    const float2 d    = a[k][l / 2].dm;
                    const int* packed = scales + (l & 1) * kExpertWords;
                    if constexpr (IQ) {
                        sum[j][l] += p[l] * d.x * __int_as_float(*packed);
                    } else {
                        const float2 ds = __half22float2(*reinterpret_cast<const half2*>(packed));
                        sum[j][l] += d.x * ds.x * p[l];
                        sum[j][l] += d.y * ds.y;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kExpertCols / 8; j++) {
        if (n <= j * 8) break;
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int pos = j * 8 + 2 * lane4 + r;
            if (pos < n) {
                float* out =
                    dst + expert_shared[pos] * rows + blockIdx.x * kExpertRows + warp * 16 + g;
                out[0] = sum[j][r];
                out[8] = sum[j][r + 2];
            }
        }
    }
}

bool flashcua_expert_product(GgmlType type, const MoeTable& table, const MoeRouting& routing,
                             int max_active, int pairs, const void* activation, float* out,
                             cudaStream_t stream) {
    const bool iq = type == GgmlType::IQ4_XS && table.rows == 512 && table.k == 2048 &&
                    table.row_bytes == 8 * sizeof(block_iq4_xs);
    const bool q4 = type == GgmlType::Q4_K && table.rows == 2048 && table.k == 512 &&
                    table.row_bytes == 2 * sizeof(block_q4_K);
    // Eight selected experts per token. NInfer can group two 1,024-token
    // chunks for the expert layers during long prompt and history prefills.
    if ((!iq && !q4) || !table.aligned16 || max_active != 256 || pairs < 256 * 8 ||
        pairs > 2048 * 8 || (reinterpret_cast<std::uintptr_t>(activation) & 15) != 0 ||
        !flashcua_ampere())
        return false;
    const int listed = (pairs + kExpertCols - 1) / kExpertCols + max_active;
    if (listed > routing.tile_capacity || !routing.sorted || !routing.tile_count) return false;
    constexpr int width = 2;
    static_assert(detail::kMatrixColumnTiles[width] == kExpertCols);
    const auto kernel = iq ? flashcua_expert_mmq<true> : flashcua_expert_mmq<false>;
    ninfer::raise_dynamic_shared_memory(kernel, kExpertBytes);
    kernel<<<dim3(table.rows / kExpertRows, listed), 256, kExpertBytes, stream>>>(
        table.experts, static_cast<const int*>(activation), routing.sorted, routing.bounds,
        routing.tiles + std::int64_t(width) * routing.tile_capacity, routing.tile_count + width,
        out, pairs);
    detail::check(cudaGetLastError(), "FlashCUA expert product launch");
    return true;
}
} // namespace
