#pragma once

#include "fast_tape_pack.hpp"
#include "resources.cuh"

#include <cub/block/block_reduce.cuh>

namespace warpdb::analytics::fast {
constexpr unsigned width = 256;
constexpr unsigned top = 10;
constexpr unsigned absent = ~0u;

struct Result {
    Word sums[top], counts[top];
    unsigned ids[top];
};

struct Entry {
    Word sum;
    unsigned id;
};

struct Better {
    __device__ Entry operator()(Entry a, Entry b) const {
        if (a.sum != b.sum) return a.sum > b.sum ? a : b;
        return a.id < b.id ? a : b;
    }
};

__global__ void rank(const Word* totals, unsigned groups, const unsigned* candidates,
                     unsigned n, unsigned* next, Result* answer) {
    const unsigned i = blockIdx.x * width + threadIdx.x;
    unsigned id = i >= n ? absent : (candidates ? candidates[i] : i);
    // Nonempty portfolios may have zero turnover. The absent sentinel loses
    // every such tie to a valid ID, including the largest compact key.
    if (id != absent && !totals[groups + id]) id = absent;
    Entry item{id == absent ? 0 : totals[id], id};

    using Block = cub::BlockReduce<Entry, width>;
    __shared__ Block::TempStorage temp;
    __shared__ unsigned winners[top];
    // Ten better rows in the same block already rule out a global winner.
    // Keep distinct winner slots so the next round cannot overwrite a read.
    for (unsigned k = 0; k < top; ++k) {
        const Entry best = Block(temp).Reduce(item, Better{});
        if (!threadIdx.x) winners[k] = best.id;
        __syncthreads();
        if (item.id == winners[k]) item = {0, absent};
    }

    const unsigned k = threadIdx.x;
    if (k >= top) return;
    const unsigned key = winners[k];
    if (gridDim.x != 1) {
        next[blockIdx.x * top + k] = key;
    } else {
        answer->ids[k] = key;
        answer->sums[k] = key == absent ? 0 : totals[key];
        answer->counts[k] = key == absent ? 0 : totals[groups + key];
    }
}

inline unsigned blocks(unsigned size) { return (size + width - 1) / width; }

inline void select(const Word* totals, unsigned groups, unsigned* temp, Result* answer,
                   cudaStream_t stream) {
    unsigned* input = nullptr;
    unsigned n = groups;
    for (;;) {
        const auto grid = blocks(n);
        auto* next = input == temp ? temp + top * blocks(groups) : temp;
        rank<<<grid, width, 0, stream>>>(totals, groups, input, n, next, answer);
        cuda::check(cudaGetLastError(), "select compact portfolios");
        if (grid == 1) return;
        input = next;
        n = grid * top;
    }
}
} // namespace warpdb::analytics::fast
