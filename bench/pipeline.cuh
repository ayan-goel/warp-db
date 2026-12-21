#pragma once

#include "expand.cuh"
#include "resources.cuh"

#include <algorithm>
#include <stdexcept>

namespace warpdb::pipeline {
using cuda::Expansion;
using cuda::check;
using Row = std::uint64_t;
using Cursor = unsigned long long;

enum class Stage { Fused, Write, Reduce, Combined };

struct Job {
    Expansion work;
    Pair* pairs;
    Cursor* cursors;
};

__device__ inline void write_pairs(const Job& job, Row begin, Row length) {
    const auto& work = job.work;
    // Keep owner lookup and lane traversal identical to expand_tile. This
    // variant stops at the pair buffer instead of updating group state.
    __shared__ Row first;
    if (threadIdx.x == 0) first = cuda::detail::owner(work, begin);
    __syncthreads();
    auto probe = first;
    for (Row i = threadIdx.x; i < length; i += blockDim.x) {
        const auto p = begin + i;
        while (work.ranges.offsets[probe + 1] <= p) ++probe;
        const auto index = work.ranges.starts[probe] + (p - work.ranges.offsets[probe]);
        job.pairs[p] = Pair{work.selected.rows[probe], work.ranges.sorted_labels[index]};
    }
}

__device__ inline void reduce_pairs(const Job& job, Row begin, Row length) {
    const auto& work = job.work;
    // A different warp consumes each pair in both variants. Even the combined
    // kernel must publish the intermediate instead of forwarding it in registers.
    const auto lane = (threadIdx.x + 32) % blockDim.x;
    for (Row i = lane; i < length; i += blockDim.x) {
        const auto pair = job.pairs[begin + i];
        const auto group = work.groups.ids[pair.label_row];
        // The benchmark checks that selection preserves every trade in order.
        const auto value = static_cast<unsigned long long>(work.selected.turnover[pair.trade_row]);
        atomicAdd(work.groups.sums + group, value);
        atomicAdd(work.groups.matches + group, 1ULL);
    }
}

template <Stage stage, bool persistent>
__global__ void process(Job job, unsigned width, Row tiles) {
    __shared__ Cursor ticket;
    Row tile = blockIdx.x;
    for (;;) {
        if constexpr (persistent) {
            // Distinct cursors let the two-launch version reserve each tile once
            // per stage, with no host reset or wait between launches.
            constexpr unsigned index = stage == Stage::Reduce ? 1 : 0;
            if (threadIdx.x == 0) ticket = atomicAdd(job.cursors + index, 1ULL);
            __syncthreads();
            tile = ticket;
        }
        if (tile >= tiles) return;
        if constexpr (stage == Stage::Fused) {
            cuda::expand_tile(job.work, tile, width);
        } else {
            const Row begin = tile * width;
            const Row remaining = job.work.total - begin;
            const Row length = remaining < width ? remaining : width;
            if constexpr (stage != Stage::Reduce) write_pairs(job, begin, length);
            // Producer and consumer touch the same disjoint tile. A block
            // barrier suffices without waiting on any other resident workers.
            if constexpr (stage == Stage::Combined) __syncthreads();
            if constexpr (stage != Stage::Write) reduce_pairs(job, begin, length);
        }
        if constexpr (!persistent) return;
        __syncthreads();
    }
}

inline unsigned occupancy_grid(unsigned threads) {
    int device, sms;
    check(cudaGetDevice(&device), "read E2 device");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "read SM count");
    // Hold the grid fixed at the smallest resident wave so a change in
    // register demand cannot silently change the number of worker blocks.
    int resident = 0;
    for (auto kernel : {process<Stage::Fused, true>, process<Stage::Write, true>,
                        process<Stage::Reduce, true>, process<Stage::Combined, true>}) {
        int blocks;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel,
              static_cast<int>(threads), 0), "measure E2 occupancy");
        if (blocks < 1) throw std::runtime_error("no resident E2 worker");
        resident = resident ? std::min(resident, blocks) : blocks;
    }
    return static_cast<unsigned>(resident * sms);
}

enum class Policy { Fused, Separate, Combined };

struct Run {
    unsigned threads, width, workers;
    const char* grid;
    Policy policy;
    bool persistent;
};

template <bool persistent>
void launch(const Job& job, const Run& run, cudaStream_t stream) {
    const auto tiles = (job.work.total + run.width - 1) / run.width;
    const auto blocks = run.workers;
    const auto threads = run.threads;
    if constexpr (persistent) {
        check(cudaMemsetAsync(job.cursors, 0, 2 * sizeof(Cursor), stream), "reset E2 cursors");
    }
    switch (run.policy) {
    case Policy::Fused:
        process<Stage::Fused, persistent><<<blocks, threads, 0, stream>>>(job, run.width, tiles);
        break;
    case Policy::Separate:
        process<Stage::Write, persistent><<<blocks, threads, 0, stream>>>(job, run.width, tiles);
        check(cudaGetLastError(), "launch E2 materialization");
        process<Stage::Reduce, persistent><<<blocks, threads, 0, stream>>>(job, run.width, tiles);
        break;
    case Policy::Combined:
        process<Stage::Combined, persistent><<<blocks, threads, 0, stream>>>(job, run.width, tiles);
        break;
    }
    check(cudaGetLastError(), "launch E2 pipeline");
}
} // namespace warpdb::pipeline
