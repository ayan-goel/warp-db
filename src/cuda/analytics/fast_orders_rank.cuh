#pragma once

#include "fast_orders_layout.cuh"

#include <cub/block/block_reduce.cuh>

namespace warpdb::analytics::orders_fast {

struct State {
    std::uint8_t* eligible;
    Word* totals;
    unsigned* live;
    unsigned* count;
};

struct Winner {
    Word amount;
    unsigned date, id;
};

struct Earlier {
    __device__ Winner operator()(Winner a, Winner b) const {
        if (a.amount != b.amount) return a.amount > b.amount ? a : b;
        if (a.date != b.date) return a.date < b.date ? a : b;
        return a.id < b.id ? a : b;
    }
};

__global__ void reduce_top(State state, const unsigned* orders, const Winner* previous,
                           unsigned level, Winner* output) {
    // The live count stays on the device. Upper levels consume ten rows
    // per active block, including empty sentinels in partially filled blocks.
    unsigned n = *state.count;
    for (unsigned pass = 0; pass < level; ++pass) n = ((n + threads - 1) / threads) * top;
    const unsigned start = blockIdx.x * threads;
    if (start >= n && blockIdx.x != 0) return;

    constexpr Winner empty{0, date_mask + 1, order_mask + 1};
    const unsigned index = start + threadIdx.x;
    auto item = empty;
    if (index < n) {
        if (previous) {
            item = previous[index];
        } else {
            const auto id = state.live[index];
            item = {state.totals[id] >> 1, orders[id] & date_mask, id};
        }
    }

    // Every candidate now has its complete sum. A row outside this
    // block's ten best cannot outrank all ten in a wider merge.
    using Block = cub::BlockReduce<Winner, threads>;
    __shared__ Block::TempStorage scratch;
    __shared__ unsigned selected;
    for (unsigned k = 0; k < top; ++k) {
        auto best = Block(scratch).Reduce(item, Earlier{});
        if (!threadIdx.x) {
            output[blockIdx.x * top + k] = best;
            selected = best.id;
        }
        __syncthreads();
        if (item.id == selected) item = empty;
        __syncthreads();
    }
}

inline Winner* rank(State state, Packed input, unsigned size, Winner* a, Winner* b,
                    const Stream& stream) {
    Winner* previous = nullptr;
    for (unsigned level = 0;; ++level) {
        const unsigned grid = blocks(size);
        Winner* next = previous == a ? b : a;
        reduce_top<<<grid, threads, 0, stream.get()>>>(state, input.orders, previous, level, next);
        check(cudaGetLastError(), "rank complete fast Q3 orders");
        if (grid == 1) return next;
        previous = next;
        size = grid * top;
    }
}

} // namespace warpdb::analytics::orders_fast
