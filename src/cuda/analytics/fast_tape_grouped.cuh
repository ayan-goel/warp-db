#pragma once

#include "fast_tape_grouped.hpp"
#include "fast_tape_top.cuh"

namespace warpdb::analytics::fast {
template<unsigned lanes>
__global__ void reduce_segments(const Word* trades, const Segment* segments, unsigned n,
                                std::int64_t epoch, Word* sums, unsigned symbols) {
    const unsigned index = (blockIdx.x * width + threadIdx.x) / lanes;
    const unsigned lane = threadIdx.x % lanes;
    // Padding lanes participate in every shuffle with zero inputs. This
    // also covers partially populated warps in the last block.
    const Segment segment = index < n ? segments[index] : Segment{};
    const unsigned rows = segment.size_flags & (split_flag - 1);
    Word turnover = 0;
    unsigned count = 0;
    static_assert((lanes == 8 ? short_rows : segment_rows) == lanes * 8);
    #pragma unroll
    for (unsigned k = 0; k < 8; ++k) {
        const unsigned i = k * lanes + lane;
        if (i < rows) {
            const Word row = trades[segment.first + i];
            const auto ts = epoch + static_cast<std::int64_t>(row >> 48);
            if (ts >= 100 && ts < 110) {
                const unsigned qty = (row >> 16) & 4095;
                const unsigned price = (row >> 28) & 1048575;
                turnover += static_cast<Word>(price) * qty;
                ++count;
            }
        }
    }
    #pragma unroll
    for (unsigned delta = lanes / 2; delta; delta /= 2) {
        turnover += __shfl_down_sync(0xffffffffu, turnover, delta, lanes);
        count += __shfl_down_sync(0xffffffffu, count, delta, lanes);
    }
    if (lane || !count) return;
    const unsigned id = segment.symbol;
    if (segment.size_flags & split_flag) {
        atomicAdd(sums + id, turnover);
        atomicAdd(sums + symbols + id, static_cast<Word>(count));
    } else {
        sums[id] = turnover;
        sums[symbols + id] = count;
    }
}

struct Grouped {
    cuda::DeviceBuffer<Segment> segments;
    unsigned small, large;

    Grouped(const Directory& host, cuda::Stream& stream)
        : segments(host.segments.size()), small(host.small),
          large(static_cast<unsigned>(host.segments.size()) - small) {
        cuda::check(cudaMemcpyAsync(segments.data(), host.segments.data(), segments.bytes(),
                                    cudaMemcpyHostToDevice, stream.get()), "load trade segments");
        stream.wait();
    }

    void enqueue(const Word* trades, Shape s, Word* sums, cudaStream_t stream) {
        if (small) {
            reduce_segments<8><<<blocks(8 * small), width, 0, stream>>>(
                trades, segments.data(), small, s.epoch, sums, s.symbols);
            cuda::check(cudaGetLastError(), "aggregate short trade runs");
        }
        if (large) {
            reduce_segments<32><<<blocks(32 * large), width, 0, stream>>>(
                trades, segments.data() + small, large, s.epoch, sums, s.symbols);
            cuda::check(cudaGetLastError(), "aggregate long trade runs");
        }
    }
};
} // namespace warpdb::analytics::fast
