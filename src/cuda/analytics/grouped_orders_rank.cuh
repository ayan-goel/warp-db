#pragma once

#include "grouped_orders_layout.cuh"

#include <cub/block/block_reduce.cuh>

namespace warpdb::analytics::grouped {

using orders_fast::top;

struct Candidate {
    Word amount;
    unsigned date, id;
};

__device__ inline Candidate vacant() { return {0, ~0u, ~0u}; }

struct Earlier {
    __device__ Candidate operator()(Candidate a, Candidate b) const {
        if (a.amount != b.amount) return a.amount > b.amount ? a : b;
        if (a.date != b.date) return a.date < b.date ? a : b;
        return a.id < b.id ? a : b;
    }
};

__device__ Candidate sum_order(View input, unsigned id, bool active) {
    const unsigned n = active ? input.counts[id] : 0u;
    unsigned end = n;
    // A warp shares one base offset. Inactive tail lanes supply zeros so
    // all 32 lanes take part in deriving exact per-order spans.
    for (unsigned d = 1; d < 32; d *= 2) {
        const auto prev = __shfl_up_sync(0xffffffffu, end, d);
        if ((id & 31) >= d) end += prev;
    }
    if (!n) return vacant();
    const auto order = input.dims.orders[id];
    const auto date = order & orders_fast::date_mask;
    if (date >= orders_fast::cutoff || input.dims.segments[order >> orders_fast::date_bits] != 1) {
        return vacant();
    }

    const auto begin = input.base[id / 32] + end - n;
    Word sum = 0;
    bool seen = false;
    for (unsigned i = 0; i < n; ++i) {
        const auto* item = input.payload + 5u * (begin + i);
        const unsigned ship = item[0] | ((item[1] & 15u) << 8);
        if (ship <= orders_fast::cutoff - (2u << 9)) continue;
        const unsigned price = item[2] | (item[3] << 8) | (item[4] << 16);
        sum += Word{price} * (100u - (item[1] >> 4));
        seen = true;
    }
    return seen ? Candidate{sum, date, id} : vacant();
}

__device__ void select(Candidate item, Candidate* out, bool final) {
    // Sparse blocks can forward every match directly. The final block must
    // still order them using the same total order as dense reductions.
    __shared__ unsigned masks[threads / 32];
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    const auto mask = __ballot_sync(0xffffffffu, item.id != ~0u);
    if (!lane) masks[warp] = mask;
    const int count = __syncthreads_count(item.id != ~0u);
    if (!final && count <= static_cast<int>(top)) {
        if (threadIdx.x >= static_cast<unsigned>(count) && threadIdx.x < top) out[threadIdx.x] = vacant();
        if (item.id != ~0u) {
            unsigned slot = __popc(mask & ((1u << lane) - 1));
            for (unsigned w = 0; w < warp; ++w) slot += __popc(masks[w]);
            out[slot] = item;
        }
        return;
    }

    using Block = cub::BlockReduce<Candidate, threads>;
    __shared__ Block::TempStorage storage;
    __shared__ unsigned winner;
    for (unsigned k = 0; k < top; ++k) {
        const auto best = Block(storage).Reduce(item, Earlier{});
        if (!threadIdx.x) {
            winner = best.id;
            out[k] = best;
        }
        __syncthreads();
        if (item.id == winner) item = vacant();
        __syncthreads();
    }
}

__global__ void aggregate(View input, unsigned first, unsigned n, Candidate* out) {
    const auto i = blockIdx.x * threads + threadIdx.x;
    const auto item = sum_order(input, first + i, i < n);
    select(item, out + blockIdx.x * top, false);
}

__global__ void merge(const Candidate* input, unsigned n, Candidate* out) {
    const auto i = blockIdx.x * threads + threadIdx.x;
    select(i < n ? input[i] : vacant(), out + blockIdx.x * top, gridDim.x == 1);
}

} // namespace warpdb::analytics::grouped
