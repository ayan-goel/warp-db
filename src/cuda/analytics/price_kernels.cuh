#pragma once

#include "price_pack.hpp"
#include "window_kernels.cuh"

namespace warpdb::analytics::window {
namespace detail {

__device__ __forceinline__ unsigned three_quantities(unsigned triple) {
    return (triple & 1023u) + ((triple >> 10) & 1023u) + ((triple >> 20) & 1023u);
}

__device__ __forceinline__ Word hot_amount(const Word* words, Segment segment, unsigned lane) {
    // A warp covers the entire segment. Padding must contain zero quantities,
    // while zero-quantity trades still count through the physical row length.
    static_assert(price_rows == 32 * 6);
    const Word price = segment.base & (wide_flag - 1u);
    if (segment.base & wide_flag) {
        Word units = 0;
        if (2 * lane < segment.rows) {
            const Word word = words[segment.first + lane];
            units = (word >> 32) + static_cast<unsigned>(word);
        }
        // Up to 64 signed-positive 32-bit quantities can exceed a native
        // warp sum. Tape bounds the final product and all group additions.
        #pragma unroll
        for (unsigned step = 16; step; step >>= 1)
            units += __shfl_xor_sync(0xffffffffu, units, step);
        return price * units;
    }
    unsigned units = 0;
    if (6 * lane < segment.rows) {
        const Word word = words[segment.first + lane];
        units = three_quantities(static_cast<unsigned>(word))
              + three_quantities(static_cast<unsigned>(word >> 30));
    }
    // The sum is at most 192 * 1023. Widen only the price multiplication.
    return price * warp_sum(units);
}

template<bool direct>
__global__ void scan_prices(const Word* words, const Segment* segments, unsigned n,
                            const std::uint16_t* labels, unsigned fanout, unsigned stride, Word* sums) {
    const unsigned index = blockIdx.x * warps + threadIdx.x / 32;
    if (index >= n) return;
    const unsigned lane = threadIdx.x % 32;
    const auto segment = segments[index];
    // Each descriptor belongs to a whole warp, so mixed layouts still reach
    // the chosen decoder's full-mask reductions with all lanes participating.
    const Word amount = (segment.base & price_flag) ? hot_amount(words, segment, lane)
                                                  : cold_amount(words, segment, lane);
    publish<direct>(segment, lane, amount, labels, fanout, stride, sums);
}
} // namespace detail

inline void reduce_prices(const unsigned long long* words, const Segment* segments, unsigned n,
                          const std::uint16_t* labels, unsigned fanout, unsigned symbols,
                          unsigned groups, unsigned long long* scratch, unsigned long long* totals,
                          cudaStream_t stream, bool direct) {
    if (!n) return;
    const unsigned blocks = (n + detail::warps - 1) / detail::warps;
    if (direct) {
        detail::scan_prices<true><<<blocks, detail::threads, 0, stream>>>(
            words, segments, n, labels, fanout, groups, totals);
    } else {
        detail::scan_prices<false><<<blocks, detail::threads, 0, stream>>>(
            words, segments, n, labels, fanout, symbols, scratch);
    }
    cuda::check(cudaGetLastError(), "reduce price runs");
}
} // namespace warpdb::analytics::window
