// Compact independent compressed frames without changing their representation.
// All sizes, pointer arrays and allocation extents belong to a checked arena.
// Invalid vendor outputs are ignored by these kernels and rejected by the host.
#include <cuda_runtime.h>

using Word = unsigned long long;
constexpr unsigned threads = 256;
constexpr unsigned warp_size = 32;

extern "C" __global__ void compact_prefix(
    const Word* sizes, const int* statuses, Word* offsets, Word count, Word bound) {
    __shared__ Word warp_totals[threads / warp_size];
    const unsigned lane = threadIdx.x;
    const unsigned warp = lane / warp_size;
    const unsigned local = lane % warp_size;
    const Word per = (count + threads - 1) / threads;
    const Word begin = lane * per;
    const Word end = min(begin + per, count);
    Word total = 0;
    for (Word i = begin; i < end; ++i) {
        const Word n = sizes[i];
        if (statuses[i] == 0 && n > 0 && n <= bound)
            total += (n + 15) & ~15ull;
    }
    Word scan = total;
    for (unsigned shift = 1; shift < warp_size; shift *= 2) {
        const Word other = __shfl_up_sync(0xffffffffu, scan, shift);
        if (local >= shift) scan += other;
    }
    if (local == warp_size - 1) warp_totals[warp] = scan;
    __syncthreads();
    if (warp == 0) {
        Word sum = local < threads / warp_size ? warp_totals[local] : 0;
        for (unsigned shift = 1; shift < warp_size; shift *= 2) {
            const Word other = __shfl_up_sync(0xffffffffu, sum, shift);
            if (local >= shift) sum += other;
        }
        if (local < threads / warp_size) {
            if (local == threads / warp_size - 1) offsets[count] = sum;
            warp_totals[local] = sum;
        }
    }
    __syncthreads();
    Word offset = scan - total + (warp == 0 ? 0 : warp_totals[warp - 1]);
    for (Word i = begin; i < end; ++i) {
        offsets[i] = offset;
        const Word n = sizes[i];
        if (statuses[i] == 0 && n > 0 && n <= bound)
            offset += (n + 15) & ~15ull;
    }
}

extern "C" __global__ void compact_copy(
    const unsigned char* input, unsigned char* output, const Word* sizes,
    const int* statuses, const Word* offsets, Word count, Word stride, Word bound) {
    const Word frame = blockIdx.x;
    if (frame >= count) return;
    const Word n = sizes[frame];
    if (statuses[frame] != 0 || n == 0 || n > bound) return;
    const unsigned char* src = input + frame * stride;
    unsigned char* dst = output + offsets[frame];
    const Word words = n / 16;
    for (Word i = threadIdx.x; i < words; i += blockDim.x)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    const unsigned tail = n % 16;
    if (tail != 0 && threadIdx.x < 16) {
        // Initialize alignment padding too. Never read beyond the frame.
        dst[words * 16 + threadIdx.x] =
            threadIdx.x < tail ? src[words * 16 + threadIdx.x] : 0;
    }
}
