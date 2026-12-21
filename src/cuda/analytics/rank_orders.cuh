#pragma once

#include "columns.cuh"

#include <cub/block/block_reduce.cuh>

namespace warpdb::analytics {
constexpr unsigned limit = 10;

struct Account {
    Word revenue;
    unsigned eligible, zero_seen;
};

struct Candidate {
    std::int64_t revenue;
    Key date, order;
};

struct Answer {
    Candidate rows[limit];
    unsigned invalid;
};

struct Better {
    __device__ Candidate operator()(Candidate a, Candidate b) const {
        if (a.revenue != b.revenue) return a.revenue > b.revenue ? a : b;
        if (a.date != b.date) return a.date < b.date ? a : b;
        return a.order < b.order ? a : b;
    }
};

__global__ void top_orders(const Account* accounts, const Key* dates, const Candidate* input,
                           Row count, Candidate* output) {
    const Row i = Row{blockIdx.x} * threads + threadIdx.x;
    constexpr Candidate empty{-1, 0, -1};
    Candidate candidate = empty;
    if (i < count) {
        if (input) {
            candidate = input[i];
        } else if (accounts[i].revenue || accounts[i].zero_seen) {
            candidate = {static_cast<std::int64_t>(accounts[i].revenue), dates[i], static_cast<Key>(i)};
        }
    }

    // Each order has one complete sum. An order outside its block's top ten
    // already has ten better competitors, so later passes may discard it.
    using Block = cub::BlockReduce<Candidate, threads>;
    __shared__ Block::TempStorage scratch;
    __shared__ Key winner;
    for (unsigned k = 0; k < limit; ++k) {
        const auto best = Block(scratch).Reduce(candidate, Better{});
        if (!threadIdx.x) {
            output[Row{blockIdx.x} * limit + k] = best;
            winner = best.order;
        }
        __syncthreads();
        if (candidate.order == winner) candidate = empty;
        // Every lane must finish reading winner before the next reduction.
        __syncthreads();
    }
}

void rank_orders(const Account* accounts, const Key* dates, Row count, Arena& arena,
                 Answer* answer, const Stream& stream) {
    // Alternate two disjoint buffers. Each pass reduces 256 entries to ten,
    // and the final pass writes directly into the bounded host result slot.
    const auto capacity = Row{blocks(count)} * limit;
    auto* first = arena.scratch<Candidate>(capacity);
    auto* second = arena.scratch<Candidate>(capacity);
    Candidate* input = nullptr;
    for (;;) {
        const auto grid = blocks(count);
        auto* output = grid == 1 ? answer->rows : (input == first ? second : first);
        top_orders<<<grid, threads, 0, stream.get()>>>(accounts, dates, input, count, output);
        check(cudaGetLastError(), "launch Q3 top ten");
        if (grid == 1) return;
        count = Row{grid} * limit;
        input = output;
    }
}
} // namespace warpdb::analytics
