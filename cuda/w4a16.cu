// Row-major offset-binary INT4 weights. The low nibble is the first
// element; one FP16 or BF16 scale per contiguous group of 128 weights.
// No CUDA headers required by NVRTC.
template<bool bf16>
__device__ __forceinline__ float decode(unsigned short h) {
    if constexpr (bf16) return __uint_as_float(unsigned(h) << 16);
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

template<bool bf16>
__device__ __forceinline__ unsigned short encode(float x) {
    unsigned short h;
    if constexpr (bf16) asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    else asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

// Four warps per block, one output row per warp. Each lane reads four
// consecutive weights and the corresponding four activations.
template<bool bf16>
__device__ __forceinline__ void gemv(
    const unsigned short* __restrict__ packed,
    const unsigned short* __restrict__ scales,
    const unsigned long long* __restrict__ x,
    unsigned short* __restrict__ result, int rows, int groups) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    float acc = 0.0f;
    #pragma unroll 4
    for (int g = 0; g < groups; ++g) {
        int group = row * groups + g;
        unsigned bits = packed[group * 32 + lane];
        unsigned long long vec = x[g * 32 + lane];
        float scale = decode<bf16>(scales[group]);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q = int((bits >> (4 * i)) & 15u) - 8;
            sum = fmaf(float(q), decode<bf16>((unsigned short)(vec >> (16 * i))), sum);
        }
        acc = fmaf(sum, scale, acc);
    }
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    if (lane == 0) result[row] = encode<bf16>(acc);
}

extern "C" __global__ void w4a16_fp16(const unsigned short* w, const unsigned short* scales,
                                       const unsigned long long* x, unsigned short* y,
                                       int rows, int groups) {
    gemv<false>(w, scales, x, y, rows, groups);
}

extern "C" __global__ void w4a16_bf16(const unsigned short* w, const unsigned short* scales,
                                       const unsigned long long* x, unsigned short* y,
                                       int rows, int groups) {
    gemv<true>(w, scales, x, y, rows, groups);
}

// Matrix input uses Ada's 16 x 8 x 16 Tensor Core instruction. A block
// computes 16 output rows for 8, 16 or 24 positions. The eight warps split
// the K dimension at scale boundaries and reduce in a fixed order.
template<bool bf16>
__device__ __forceinline__ unsigned unpack_pair(unsigned bits) {
    // Place two nibbles in the mantissas, at a base with unit spacing.
    // Subtracting base + 8 converts both to exact signed values in [-8,7].
    unsigned q = bits & 0x000f000fu;
    unsigned result;
    if constexpr (bf16) {
        // BF16 base 128. The packed FMA is available on sm_89.
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(result)
            : "r"(q | 0x43004300u), "r"(0x3f803f80u), "r"(0xc308c308u));
    } else {
        // FP16 base 1024.
        asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(result)
            : "r"(q | 0x64006400u), "r"(0x64086408u));
    }
    return result;
}

template<bool bf16>
__device__ __forceinline__ void dot16(float4& sum, unsigned lo, unsigned hi,
                                      unsigned x0, unsigned x1) {
    // Each lane supplies weight pairs (0,4) and (1,5) from two rows.
    // Permute the corresponding activations identically, within registers.
    unsigned a = unpack_pair<bf16>(lo), b = unpack_pair<bf16>(hi);
    unsigned c = unpack_pair<bf16>(lo >> 4), d = unpack_pair<bf16>(hi >> 4);
    unsigned u = __byte_perm(x0, x1, 0x5410), v = __byte_perm(x0, x1, 0x7632);
#define DOT16(type) asm("mma.sync.aligned.m16n8k16.row.col.f32." type "." type ".f32 " \
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
    : "+f"(sum.x), "+f"(sum.y), "+f"(sum.z), "+f"(sum.w) \
    : "r"(a), "r"(b), "r"(c), "r"(d), "r"(u), "r"(v))
    if constexpr (bf16) { DOT16("bf16"); }
    else { DOT16("f16"); }
#undef DOT16
}

template<bool bf16, int tiles>
__device__ __forceinline__ void project(const uint4* __restrict__ w,
    const unsigned short* __restrict__ scales, const uint4* __restrict__ x,
    unsigned short* __restrict__ result, int rows, int groups, int positions) {
    constexpr int warps = 8;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = blockIdx.x * 16 + lane / 4;
    int first = blockIdx.y * (tiles * 8);
    // All lanes participate in MMA and the block barrier. Replicate a valid
    // row or position for incomplete tiles and mask only the final stores.
    int row0 = min(row, rows - 1), row1 = min(row + 8, rows - 1);
    int part = lane % 4;
    float4 acc[tiles] = {};
    #pragma unroll 1
    for (int g = warp; g < groups; g += warps) {
        int i = row0 * groups + g, j = row1 * groups + g;
        uint4 a = w[i * 4 + part], b = w[j * 4 + part];
        unsigned lo[] = {a.x, a.y, a.z, a.w}, hi[] = {b.x, b.y, b.z, b.w};
        float scale0 = decode<bf16>(scales[i]), scale1 = decode<bf16>(scales[j]);
        #pragma unroll
        for (int tile = 0; tile < tiles; ++tile) {
            int pos = min(first + tile * 8 + lane / 4, positions - 1);
            size_t base = (size_t(pos) * groups + g) * 16 + part * 4;
            float4 sum = {};
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                uint4 vec = x[base + h];
                dot16<bf16>(sum, lo[h], hi[h], vec.x, vec.z);
                dot16<bf16>(sum, lo[h] >> 8, hi[h] >> 8, vec.y, vec.w);
            }
            // Apply the scale in FP32 after all 128 products in the group.
            acc[tile].x = fmaf(sum.x, scale0, acc[tile].x);
            acc[tile].y = fmaf(sum.y, scale0, acc[tile].y);
            acc[tile].z = fmaf(sum.z, scale1, acc[tile].z);
            acc[tile].w = fmaf(sum.w, scale1, acc[tile].w);
        }
    }

    __shared__ float4 partial[tiles][warps - 1][32];
    if (warp) {
        #pragma unroll
        for (int t = 0; t < tiles; ++t) partial[t][warp - 1][lane] = acc[t];
    }
    __syncthreads();
    if (warp) return;
    #pragma unroll
    for (int t = 0; t < tiles; ++t) {
        float4 y = acc[t];
        #pragma unroll
        for (int i = 0; i < warps - 1; ++i) {
            float4 p = partial[t][i][lane];
            y.x += p.x; y.y += p.y; y.z += p.z; y.w += p.w;
        }
        int pos = first + t * 8 + 2 * part;
        size_t base = size_t(pos) * rows + row;
        if (pos < positions && row < rows) result[base] = encode<bf16>(y.x);
        if (pos + 1 < positions && row < rows) result[base + rows] = encode<bf16>(y.y);
        if (pos < positions && row + 8 < rows) result[base + 8] = encode<bf16>(y.z);
        if (pos + 1 < positions && row + 8 < rows) result[base + rows + 8] = encode<bf16>(y.w);
    }
}

#define MATRIX_KERNEL(name, bf, tiles) \
extern "C" __global__ void name(const uint4* w, const unsigned short* scales, const uint4* x, \
                                unsigned short* y, int rows, int groups, int positions) { \
    project<bf, tiles>(w, scales, x, y, rows, groups, positions); \
}
MATRIX_KERNEL(w4a16_fp16_8, false, 1)
MATRIX_KERNEL(w4a16_fp16_16, false, 2)
MATRIX_KERNEL(w4a16_fp16_24, false, 3)
MATRIX_KERNEL(w4a16_bf16_8, true, 1)
MATRIX_KERNEL(w4a16_bf16_16, true, 2)
MATRIX_KERNEL(w4a16_bf16_24, true, 3)
#undef MATRIX_KERNEL
