// Included from the uniform packed-attention launcher. The Windows vision
// encoder interleaves Q, K and V at width 1152 with 16 heads of size 72.
// Nine aligned 16-byte pieces give ldmatrix a different bank group for
// each of its eight rows, without padding the row out to 128 elements.
namespace ninfer::ops {
constexpr int kVisionStride = 3 * 16 * 72;
constexpr int kVisionBytes  = 2 * 64 * 72 * sizeof(__nv_bfloat16);

__device__ __forceinline__ void flashcua_load72(__nv_bfloat16* dst, const __nv_bfloat16* src,
                                                int available) {
    constexpr int stride = kVisionStride;
    const int tid        = threadIdx.x;
    auto copy            = [&](int row, int col) {
        const bool valid = row < available;
        cp_async_zfill<16, Cache::cg>(dst + row * 72 + col * 8,
                                      src + (valid ? row : 0) * stride + col * 8, valid ? 16 : 0);
    };
    // Each pass copies up to 14 entire rows with 126 of the 128 threads.
    constexpr int step = 14;
#pragma unroll
    for (int i = 0; i < 64; i += step)
        if (tid < step * 9 && i + tid / 9 < 64) copy(i + tid / 9, tid % 9);
}

__global__ __launch_bounds__(128, 4) void flashcua_vision72(const __nv_bfloat16* __restrict__ q,
                                                            const __nv_bfloat16* __restrict__ k,
                                                            const __nv_bfloat16* __restrict__ v,
                                                            __nv_bfloat16* __restrict__ out,
                                                            int end) {
    constexpr int Br = 64, stride = kVisionStride;
    constexpr int Bc      = 64;
    constexpr float scale = kPackedAttentionScaleLog2E<72>;
    const int lane        = threadIdx.x % 32;
    const int warp        = threadIdx.x / 32;
    const int q0          = blockIdx.x * Br;
    const int head        = blockIdx.y;
    const int row         = (lane & 15);
    const int rowQ        = warp * 16 + row;
    const int rowK        = (lane & 7) + (lane >> 4) * 8;
    const int aIdx        = warp * 16 + (lane >> 2);
    const int bIdx        = (lane & 3) * 2;
    const auto start      = static_cast<std::int64_t>(blockIdx.z) * end;
    q += start * stride + 72 * head;
    k += start * stride + 72 * head;
    v += start * stride + 72 * head;
    out += start * 16 * 72;
    // V storage holds Q until each warp has read its own 16 rows.
    extern __shared__ __align__(16) __nv_bfloat16 s[];
    __nv_bfloat16* sk = s;
    __nv_bfloat16* sv = s + Bc * 72;
    flashcua_load72(sv, q + q0 * stride, end - q0);
    cp_commit();
    flashcua_load72(sk, k, end);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    // Keep Q in registers across all 64-key tiles. Only the final MMA
    // needs zero padding, supplied directly in the upper two registers.
    unsigned af[5][4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        ldmatrix_x4(af[i][0], af[i][1], af[i][2], af[i][3],
                    smem_addr(sv + rowQ * 72 + i * 16 + (lane >> 4) * 8));
    }
    ldmatrix_x2(af[4][0], af[4][1], smem_addr(sv + rowQ * 72 + 64));
    af[4][2] = af[4][3] = 0;
    float acc[9][4]     = {};
    float mx[2]         = {-CUDART_INF_F, -CUDART_INF_F};
    float sum[2]        = {};
    for (int base = 0; base < end; base += Bc) {
        cp_wait<0>();
        __syncthreads();
        flashcua_load72(sv, v + base * stride, end - base);
        cp_commit();
        float score[8][4] = {};
#pragma unroll
        for (int i = 0; i < 5; i++) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                unsigned a = 0, b = 0, c = 0, d = 0;
                if (i < 4) {
                    ldmatrix_x4(
                        a, b, c, d,
                        smem_addr(sk + (rowK + n * 8) * 72 + i * 16 + ((lane >> 3) & 1) * 8));
                } else {
                    ldmatrix_x2(a, c, smem_addr(sk + (row + n * 8) * 72 + 64));
                }
                mma_bf16(score[n][0], score[n][1], score[n][2], score[n][3], af[i][0], af[i][1],
                         af[i][2], af[i][3], a, b);
                mma_bf16(score[n + 1][0], score[n + 1][1], score[n + 1][2], score[n + 1][3],
                         af[i][0], af[i][1], af[i][2], af[i][3], c, d);
            }
        }
        if (base + Bc > end) {
#pragma unroll
            for (int n = 0; n < 8; n++) {
                if (base + n * 8 + bIdx >= end) score[n][0] = score[n][2] = -CUDART_INF_F;
                if (base + n * 8 + bIdx + 1 >= end) score[n][1] = score[n][3] = -CUDART_INF_F;
            }
        }
        // Keep the original key order, probability rounding, and online
        // softmax rescaling. Inactive queries never reach the output.
        float m[2] = {mx[0], mx[1]};
#pragma unroll
        for (int n = 0; n < 8; n++) {
            m[0] = fmaxf(m[0], fmaxf(score[n][0], score[n][1]));
            m[1] = fmaxf(m[1], fmaxf(score[n][2], score[n][3]));
        }
        unsigned p[4][4];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            m[r]              = warp_max<4>(m[r], 0xffffffffu);
            const float l2    = m[r] * scale;
            const float alpha = softmax_history_rescale(mx[r], scale, l2);
            float ps          = 0.f;
#pragma unroll
            for (int n = 0; n < 8; n++) {
                const float a = score[n][2 * r] > -CUDART_INF_F
                                    ? exp2_approx(__fmaf_rn(score[n][2 * r], scale, -l2))
                                    : 0.f;
                const float b = score[n][2 * r + 1] > -CUDART_INF_F
                                    ? exp2_approx(__fmaf_rn(score[n][2 * r + 1], scale, -l2))
                                    : 0.f;
                ps += a + b;
                p[n / 2][(n % 2) * 2 + r] = pack_attention_p(a, b);
            }
            sum[r] = __fmaf_rn(sum[r], alpha, ps);
            mx[r]  = m[r];
#pragma unroll
            for (int j = 0; j < 9; j++) {
                acc[j][2 * r] *= alpha;
                acc[j][2 * r + 1] *= alpha;
            }
        }
        cp_wait<0>();
        __syncthreads();

        if (base + Bc < end) flashcua_load72(sk, k + (base + Bc) * stride, end - base - Bc);
        cp_commit();

#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int n = 0; n < 9; n += 2) {
                unsigned a, b, c, d;
                if (n < 8) {
                    ldmatrix_x4_t(a, b, c, d,
                                  smem_addr(sv + (row + i * 16) * 72 + n * 8 + (lane >> 4) * 8));
                } else {
                    ldmatrix_x2_t(a, b, smem_addr(sv + (row + i * 16) * 72 + 64));
                }
                attention_pv_mma(acc[n][0], acc[n][1], acc[n][2], acc[n][3], p[i][0], p[i][1],
                                 p[i][2], p[i][3], a, b);
                if (n < 8)
                    attention_pv_mma(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3],
                                     p[i][0], p[i][1], p[i][2], p[i][3], c, d);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        float total = warp_sum<4>(sum[r], 0xffffffffu);
        float inv   = total > 0.f ? __frcp_rn(total) : 0.f;
        int qi      = q0 + aIdx + r * 8;
        if (qi < end) {
#pragma unroll
            for (int n = 0; n < 9; n++)
                store_vec(out + (qi * gridDim.y + head) * 72 + n * 8 + bIdx,
                          pack_bf16x2(acc[n][r * 2] * inv, acc[n][r * 2 + 1] * inv));
        }
    }
}
} // namespace ninfer::ops