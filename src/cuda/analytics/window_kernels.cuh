#pragma once

#include "resources.cuh"
#include "window_pack.hpp"

namespace warpdb::analytics::window {
namespace detail {
using Word = unsigned long long;
constexpr unsigned threads = 256;
constexpr unsigned warps = threads / 32;
// The unrolled loads cover eight words per lane. A longer segment would
// contribute its entire count but only part of its turnover.
static_assert(segment_rows == 8 * 32 * 3);

__device__ __forceinline__ unsigned warp_sum(unsigned value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, value);
#else
    // Every label lane needs the same sum, including lanes without trades.
    #pragma unroll
    for (unsigned step = 16; step; step >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, step);
    }
    return value;
#endif
}

__device__ __forceinline__ void unpack(Word word, unsigned& quantity, unsigned& weighted) {
    // Bucket boundaries exactly match the query. Retained timestamp bits
    // need no comparison, and zero-filled tail slots contribute no quantity.
    #pragma unroll
    for (unsigned i = 0; i < 3; ++i) {
        const unsigned row = static_cast<unsigned>(word >> (21 * i));
        const unsigned qty = row & 1023u;
        quantity += qty;
        weighted += ((row >> 10) & 127u) * qty;
    }
}

template<bool direct>
__global__ void scan(const Word* words, const Segment* segments, unsigned n,
                     const std::uint16_t* labels, unsigned fanout, unsigned stride, Word* sums) {
    const unsigned index = blockIdx.x * warps + threadIdx.x / 32;
    if (index >= n) return;
    const unsigned lane = threadIdx.x % 32;
    const auto segment = segments[index];
    const unsigned count = (segment.rows + 2) / 3;
    const auto* input = words + segment.first;
    unsigned quantity = 0, weighted = 0;
    // Avoid issuing seven more rounds of lane predicates for short runs.
    // All lanes rejoin before both full-warp reductions.
    if (count <= 32) {
        if (lane < count) unpack(input[lane], quantity, weighted);
    } else {
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned pos = 32 * i + lane;
            if (pos < count) unpack(input[pos], quantity, weighted);
        }
    }
    // Each sum fits 32 bits since 768 * 1023 * 127 < 2^27. Factor out
    // the common price before widening so the device can reduce native ints.
    const unsigned units = warp_sum(quantity);
    const unsigned delta = warp_sum(weighted);
    const Word amount = static_cast<Word>(segment.base) * units + delta;
    const Word rows = segment.rows;
    if constexpr (direct) {
        // Every physical label contributes, even when IDs repeat. Count
        // real rows from the directory so zero-quantity trades still match.
        for (unsigned i = lane; i < fanout; i += 32) {
            const unsigned group = labels[segment.symbol * fanout + i];
            atomicAdd(sums + group, amount);
            atomicAdd(sums + stride + group, rows);
        }
    } else if (!lane) {
        atomicAdd(sums + segment.symbol, amount);
        atomicAdd(sums + stride + segment.symbol, rows);
    }
}

__global__ void distribute(const std::uint16_t* labels, unsigned fanout, unsigned symbols,
                           unsigned groups, const Word* scratch, Word* totals) {
    const unsigned index = blockIdx.x * threads + threadIdx.x;
    if (index >= symbols * fanout) return;
    const unsigned symbol = index / fanout;
    const Word rows = scratch[symbols + symbol];
    if (!rows) return;
    const unsigned group = labels[index];
    atomicAdd(totals + group, scratch[symbol]);
    atomicAdd(totals + groups + group, rows);
}
} // namespace detail

inline void reduce_segments(const unsigned long long* words, const Segment* segments, unsigned n,
                            const std::uint16_t* labels, unsigned fanout, unsigned symbols,
                            unsigned groups, unsigned long long* scratch, unsigned long long* totals,
                            cudaStream_t stream, bool direct) {
    if (!n) return;
    const unsigned blocks = (n + detail::warps - 1) / detail::warps;
    if (direct) {
        detail::scan<true><<<blocks, detail::threads, 0, stream>>>(
            words, segments, n, labels, fanout, groups, totals);
    } else {
        detail::scan<false><<<blocks, detail::threads, 0, stream>>>(
            words, segments, n, labels, fanout, symbols, scratch);
    }
    cuda::check(cudaGetLastError(), "reduce time bucket");
}

inline void join_labels(const std::uint16_t* labels, unsigned fanout, unsigned symbols,
                        unsigned groups, const unsigned long long* scratch,
                        unsigned long long* totals, cudaStream_t stream) {
    const unsigned n = symbols * fanout;
    if (!n) return;
    const unsigned blocks = (n + detail::threads - 1) / detail::threads;
    detail::distribute<<<blocks, detail::threads, 0, stream>>>(
        labels, fanout, symbols, groups, scratch, totals);
    cuda::check(cudaGetLastError(), "join time bucket labels");
}

inline void enqueue(const unsigned long long* words, const Segment* segments, unsigned n,
                    const std::uint16_t* labels, unsigned fanout, unsigned symbols, unsigned groups,
                    unsigned long long* scratch, unsigned long long* totals, cudaStream_t stream,
                    bool direct = false) {
    if (!n) return;
    reduce_segments(words, segments, n, labels, fanout, symbols, groups, scratch, totals, stream, direct);
    if (!direct) join_labels(labels, fanout, symbols, groups, scratch, totals, stream);
}
} // namespace warpdb::analytics::window
