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
