#include "expand.cuh"
#include "resources.cuh"

#include <limits>
#include <stdexcept>

namespace warpdb::cuda {
namespace {

__global__ void row_kernel(Expansion work) {
    const auto probe = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (probe >= work.selected.count) return;

    // Keep each run on one thread to expose the cost of uneven probe fanout.
    const auto end = work.ranges.offsets[probe + 1];
    for (auto p = work.ranges.offsets[probe]; p < end; ++p) {
        detail::emit(work, probe, p);
    }
}

__global__ void tile_kernel(Expansion work, unsigned matches_per_tile) {
    expand_tile(work, blockIdx.x, matches_per_tile);
}

unsigned grid_size(std::uint64_t count, unsigned per_block) {
    // Reject an unrepresentable launch rather than dropping its final pairs.
    const auto blocks = count / per_block + (count % per_block != 0);
    if (blocks > std::numeric_limits<int>::max()) {
        throw std::length_error("expansion exceeds one-dimensional CUDA grid");
    }
    return static_cast<unsigned>(blocks);
}

} // namespace

void validate_expansion_threads(unsigned threads) {
    // Only the two E2 block sizes have matching replay and one-worker tests.
    if (threads != 128 && threads != 256) {
        throw std::invalid_argument("expansion requires 128 or 256 threads per block");
    }
}

void expand_rows(const Expansion& work, const Stream& stream, unsigned threads) {
    validate_expansion_threads(threads);
    if (!work.total) return;
    const auto blocks = grid_size(work.selected.count, threads);
    row_kernel<<<blocks, threads, 0, stream.get()>>>(work);
    check(cudaGetLastError(), "launch row expansion");
}

void expand_tiles(const Expansion& work, unsigned matches_per_tile, const Stream& stream,
                  unsigned threads) {
    validate_expansion_threads(threads);
    // Reject an invalid width consistently, including on empty validation inputs.
    if (!matches_per_tile) throw std::invalid_argument("matches per tile must be positive");
    if (!work.total) return;
    const auto blocks = grid_size(work.total, matches_per_tile);
    tile_kernel<<<blocks, threads, 0, stream.get()>>>(work, matches_per_tile);
    check(cudaGetLastError(), "launch tiled expansion");
}

} // namespace warpdb::cuda
