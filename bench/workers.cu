#include "common.hpp"

#include <cstdint>
#include <iostream>

namespace warpdb::bench {
namespace {

constexpr unsigned threads = 128;
constexpr unsigned tile_size = 4096;

struct Interval {
    unsigned long long start_ns, end_ns;
};

__device__ unsigned long long timestamp() {
    // The device-wide clock lets us compare blocks scheduled on different SMs.
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}

template <bool tiled>
__global__ void trace(Expansion work, Interval* intervals) {
    // Bracket the entire block, even when only one probe owns a long run.
    // Keep timer reads and extra barriers out of the regular benchmark kernels.
    unsigned long long start = 0;
    if (threadIdx.x == 0) start = timestamp();
    __syncthreads();
    if constexpr (tiled) {
        cuda::expand_tile(work, blockIdx.x, tile_size);
    } else {
        const auto row = std::uint64_t{blockIdx.x} * threads + threadIdx.x;
        if (row < work.selected.count) {
            const auto end = work.ranges.offsets[row + 1];
            for (auto p = work.ranges.offsets[row]; p < end; ++p) {
                cuda::detail::emit(work, row, p);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) intervals[blockIdx.x] = {start, timestamp()};
}

template <bool tiled>
void diagnose(const Case& input, const Expansion& work, Arena& arena, const Stream& stream) {
    // prepare() validates the fixed E1 sizes, both exact multiples of the launch widths.
    const auto blocks = static_cast<unsigned>(tiled ? work.total / tile_size
                                                    : work.selected.count / threads);
    auto* device = arena.allocate<Interval>(blocks);
    std::vector<Interval> intervals(blocks);
    for (auto* buffer : {work.groups.sums, work.groups.matches}) {
        check(cudaMemsetAsync(buffer, 0, portfolios * sizeof(*buffer), stream.get()),
              "clear diagnostic aggregates");
    }
    trace<tiled><<<blocks, threads, 0, stream.get()>>>(work, device);
    check(cudaGetLastError(), "launch diagnostic expansion");
    check(cudaMemcpyAsync(intervals.data(), device, blocks * sizeof(Interval),
                          cudaMemcpyDeviceToHost, stream.get()), "read block intervals");
    // Publish records only after checking all groups for this launch.
    verify(work.groups, stream);
    for (unsigned block = 0; block < blocks; ++block) {
        const auto [start, end] = intervals[block];
        if (end < start) throw std::runtime_error("inverted block interval");
        std::cout << "{\"distribution\":\"" << input.name << "\",\"mode\":\""
                  << (tiled ? "tiles" : "rows") << "\",\"block\":" << block
                  << ",\"start_ns\":" << start << ",\"end_ns\":" << end << "}\n";
    }
}

void compare(const Case& input) {
    const auto data = join_skew(input.distribution);
    Stream stream;
    std::size_t free, total;
    check(cudaMemGetInfo(&free, &total), "query diagnostic memory");
    Arena arena(std::min<std::size_t>(cuda::default_device_budget(free), 256u << 20));
    const auto work = prepare(data, input, arena, stream);
    diagnose<false>(input, work, arena, stream);
    diagnose<true>(input, work, arena, stream);
}

} // namespace
} // namespace warpdb::bench

int main() {
    using namespace warpdb;
    using namespace warpdb::bench;
    constexpr Case inputs[] = {{Distribution::Uniform, "uniform", 16},
                               {Distribution::Concentrated, "concentrated", 1024},
                               {Distribution::SingleKey, "single-key", 1'048'576}};
    for (const auto& input : inputs) {
        try {
            compare(input);
        } catch (const std::exception& error) {
            std::cerr << "device=0 query=E1 stage=worker-trace distribution=" << input.name
                      << " error=" << error.what() << '\n';
            return 1;
        }
    }
}
