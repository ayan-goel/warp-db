#include "scan.cuh"
#include "arena.cuh"
#include "resources.cuh"

#include <limits>
#include <stdexcept>

namespace warpdb::cuda {
namespace {

using Word = std::uint64_t;
constexpr unsigned width = 128;

constexpr Word block_count(Word count) {
    return count / width + (count % width != 0);
}

__global__ void scan_blocks(const Word* input, Word* offsets, Word count, Word* totals) {
    __shared__ Word tree[width];
    const unsigned lane = threadIdx.x;
    const Word row = Word{blockIdx.x} * width + lane;
    // Zero leaves let every lane reach every barrier, including partial blocks.
    tree[lane] = row < count ? input[row] : 0;
    __syncthreads();

    // The upsweep stores a subtree sum at its rightmost leaf. Each level
    // reads the preceding level, so its writes must be visible to the whole block.
    for (unsigned span = 2; span <= width; span *= 2) {
        const unsigned right = (lane + 1) * span - 1;
        if (right < width) tree[right] += tree[right - span / 2];
        __syncthreads();
    }
    if (lane == 0) {
        totals[blockIdx.x] = tree[width - 1];
        tree[width - 1] = 0;
    }
    __syncthreads();

    // Each left child inherits its parent's exclusive prefix. The right
    // child also needs the entire left sum before that sum is overwritten.
    for (unsigned span = width; span >= 2; span /= 2) {
        const unsigned right = (lane + 1) * span - 1;
        if (right < width) {
            const Word left_sum = tree[right - span / 2];
            tree[right - span / 2] = tree[right];
            tree[right] += left_sum;
        }
        __syncthreads();
    }
    if (row < count) offsets[row] = tree[lane];
}

__global__ void add_prefixes(Word* offsets, Word count, const Word* bases) {
    const Word row = Word{blockIdx.x} * width + threadIdx.x;
    if (row < count) offsets[row] += bases[blockIdx.x];
    if (row == 0) offsets[count] = bases[gridDim.x];
}

void scan_level(const Word* input, Word* offsets, Word count, Word* scratch, cudaStream_t stream) {
    const auto blocks = static_cast<unsigned>(block_count(count));
    auto* totals = blocks == 1 ? offsets + count : scratch;
    scan_blocks<<<blocks, width, 0, stream>>>(input, offsets, count, totals);
    check(cudaGetLastError(), "block scan launch");
    if (blocks == 1) return;

    // Scanning totals in place saves a second array per level. Blocks load
    // disjoint ranges before writing, and stream order separates all passes.
    scan_level(totals, totals, blocks, scratch + blocks + 1, stream);
    add_prefixes<<<blocks, width, 0, stream>>>(offsets, count, totals);
    check(cudaGetLastError(), "scan offset-add launch");
}

} // namespace

std::size_t scan_scratch_bytes(std::uint64_t count) {
    // A single x-grid must cover every row. This limit also bounds the
    // geometric sum of all scratch sizes well below the 64-bit byte limit.
    static_assert(sizeof(std::size_t) >= sizeof(Word));
    if (block_count(count) > std::numeric_limits<int>::max()) {
        throw std::length_error("scan exceeds one-dimensional CUDA grid capacity");
    }
    std::size_t words = 0;
    for (auto blocks = block_count(count); blocks > 1; blocks = block_count(blocks)) {
        words += blocks + 1;
    }
    return words * sizeof(Word);
}

void exclusive_scan(const std::uint64_t* input, std::uint64_t* offsets, std::uint64_t count,
                    Arena& arena, const Stream& stream) {
    // Empty scans still own a terminal zero. CUDA rejects zero-block launches.
    if (count == 0) {
        check(cudaMemsetAsync(offsets, 0, sizeof(Word), stream.get()), "zero empty scan");
        return;
    }
    // Reserve every level before launching so capacity errors leave no scan in flight.
    const auto bytes = scan_scratch_bytes(count);
    auto* scratch = bytes ? arena.allocate<Word>(bytes / sizeof(Word)) : nullptr;
    scan_level(input, offsets, count, scratch, stream.get());
}

} // namespace warpdb::cuda
