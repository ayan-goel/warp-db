#pragma once

#include "groups.cuh"
#include "join.cuh"
#include "selection.cuh"

#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace warpdb::cuda {

// All buffers belong to the caller. The terminal offset must equal total,
// and the group accumulators must be zeroed before each independent run.
struct Expansion {
    Selection selected;
    JoinRanges ranges;
    Groups groups;
    std::uint64_t total;
    Pair* pairs = nullptr;
};

void validate_expansion_threads(unsigned threads);
void expand_rows(const Expansion& work, const Stream& stream, unsigned threads = 128);
void expand_tiles(const Expansion& work, unsigned matches_per_tile, const Stream& stream,
                  unsigned threads = 128);

#ifdef __CUDACC__
namespace detail {

__device__ inline void emit(const Expansion& work, std::uint64_t probe, std::uint64_t position) {
    const auto in_run = position - work.ranges.offsets[probe];
    const auto label = work.ranges.sorted_labels[work.ranges.starts[probe] + in_run];
    const auto group = work.groups.ids[label];
    if (work.pairs) work.pairs[position] = Pair{work.selected.rows[probe], label};

    // INVARIANT: the caller bounds final signed sums and total matches before launch.
    // Unsigned atomic addition preserves the final two's-complement bits in any order.
    const auto contribution = static_cast<unsigned long long>(work.selected.turnover[probe]);
    atomicAdd(work.groups.sums + group, contribution);
    atomicAdd(work.groups.matches + group, 1ULL);
}

__device__ inline std::uint64_t owner(const Expansion& work, std::uint64_t position) {
    // The first run ending strictly after position skips any repeated empty offsets.
    std::uint64_t lo = 0, hi = work.selected.count;
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (work.ranges.offsets[mid + 1] <= position) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

} // namespace detail

// Every lane enters with the same valid tile ID. A persistent caller must
// synchronize before the next claim so it cannot overwrite first_probe early.
__device__ inline void expand_tile(const Expansion& work, std::uint64_t tile,
                                   unsigned matches_per_tile) {
    const auto begin = tile * matches_per_tile;
    const auto remaining = work.total - begin;
    const auto length = remaining < matches_per_tile ? remaining : matches_per_tile;
    __shared__ std::uint64_t first_probe;
    if (threadIdx.x == 0) first_probe = detail::owner(work, begin);
    __syncthreads();

    // Each lane walks forward from the tile's first owner. Relative positions
    // avoid adding a full block width to a final position near UINT64_MAX.
    auto probe = first_probe;
    for (std::uint64_t i = threadIdx.x; i < length; i += blockDim.x) {
        const auto position = begin + i;
        while (work.ranges.offsets[probe + 1] <= position) ++probe;
        detail::emit(work, probe, position);
    }
}
#endif

} // namespace warpdb::cuda
