#include "selection.cuh"
#include "arena.cuh"
#include "resources.cuh"
#include "scan.cuh"

#include <limits>
#include <stdexcept>
#include <vector>

namespace warpdb::cuda {
namespace {

constexpr unsigned lanes = 32;
constexpr unsigned threads = 128;
constexpr unsigned warps = threads / lanes;

__global__ void filter(const std::int64_t* ts, std::uint64_t size, std::int64_t begin,
                       std::int64_t end, unsigned* masks, std::uint64_t* counts) {
    __shared__ unsigned selected[warps];
    const auto block = static_cast<std::uint64_t>(blockIdx.x);
    const auto row = block * threads + threadIdx.x;
    const unsigned warp = threadIdx.x / lanes;

    // Tail lanes vote false but still reach both the ballot and the block barrier.
    const bool keep = row < size && begin <= ts[row] && ts[row] < end;
    const unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (threadIdx.x % lanes == 0) {
        masks[block * warps + warp] = mask;
        selected[warp] = __popc(mask);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned total = 0;
        for (unsigned i = 0; i < warps; ++i) total += selected[i];
        counts[block] = total;
    }
}

__global__ void scatter(const unsigned* masks, const std::uint64_t* offsets,
                        const std::int64_t* prices, const std::int32_t* quantities,
                        std::uint64_t* rows, std::int64_t* turnover, unsigned* overflow) {
    const auto block = static_cast<std::uint64_t>(blockIdx.x);
    const auto* block_masks = masks + block * warps;
    const unsigned warp = threadIdx.x / lanes;
    const unsigned bit = 1u << (threadIdx.x % lanes);
    const unsigned mask = block_masks[warp];
    if (!(mask & bit)) return;

    // Prefixes of earlier blocks, warps and lanes give a stable destination
    // regardless of the order in which blocks reach this point.
    unsigned rank = __popc(mask & (bit - 1u));
    for (unsigned i = 0; i < warp; ++i) rank += __popc(block_masks[i]);
    const auto dest = offsets[block] + rank;
    const auto row = block * threads + threadIdx.x;
    const std::int64_t price = prices[row];
    const std::int64_t qty = quantities[row];

    // Unsigned multiplication yields the low bits without signed overflow.
    // A representable product has only copies of the low word's sign bit above it.
    const auto low = static_cast<std::uint64_t>(price) * static_cast<std::uint64_t>(qty);
    const auto product = static_cast<std::int64_t>(low);
    if (__mul64hi(price, qty) != (product < 0 ? -1LL : 0LL)) {
        atomicExch(overflow, 1u);
        return;
    }
    rows[dest] = row;
    turnover[dest] = product;
}

template <typename T>
const T* upload(const std::vector<T>& column, Arena& arena, const Stream& stream) {
    auto* device = arena.allocate<T>(column.size());
    check(cudaMemcpyAsync(device, column.data(), column.size() * sizeof(T),
                          cudaMemcpyHostToDevice, stream.get()), "upload trade column");
    return device;
}

} // namespace

Selection select_trades(const Trades& trades, const TurnoverPlan& plan,
                        Arena& arena, const Stream& stream) {
    const auto size = trades.size();
    // The ballot masks protect tails only when every column shares the same row domain.
    if (trades.symbol_id.size() != size || trades.ts.size() != size ||
        trades.price_ticks.size() != size || trades.qty.size() != size) {
        throw std::invalid_argument("inconsistent trades column lengths");
    }
    if (!plan.limit) throw std::invalid_argument("LIMIT must be positive");
    if (!size || plan.begin >= plan.end) return {};

    // Prevent grid truncation from silently leaving a suffix unprocessed.
    const auto blocks = 1 + (size - 1) / threads;
    if (blocks > std::numeric_limits<int>::max()) {
        throw std::length_error("selection exceeds one-dimensional CUDA grid");
    }
    const auto grid = static_cast<unsigned>(blocks);
    auto* masks = arena.allocate<unsigned>(blocks * warps);
    auto* counts = arena.allocate<std::uint64_t>(blocks);
    auto* offsets = arena.allocate<std::uint64_t>(blocks + 1);
    auto* overflow = arena.allocate<unsigned>(1);
    // Reserve worst-case output so the scan and scatter need no host allocation round trip.
    Selection result{arena.allocate<std::uint64_t>(size), arena.allocate<std::int64_t>(size), 0};
    unsigned failed = 0;
    try {
        const auto* ts = upload(trades.ts, arena, stream);
        const auto* prices = upload(trades.price_ticks, arena, stream);
        const auto* qty = upload(trades.qty, arena, stream);
        check(cudaMemsetAsync(overflow, 0, sizeof(unsigned), stream.get()), "reset projection error");
        filter<<<grid, threads, 0, stream.get()>>>(ts, size, plan.begin, plan.end, masks, counts);
        check(cudaGetLastError(), "launch timestamp filter");
        // Each row votes at most once, so the prefix total cannot exceed size.
        exclusive_scan(counts, offsets, blocks, arena, stream);
        scatter<<<grid, threads, 0, stream.get()>>>(masks, offsets, prices, qty,
                                                   result.rows, result.turnover, overflow);
        check(cudaGetLastError(), "launch selection scatter");
        check(cudaMemcpyAsync(&result.count, offsets + blocks, sizeof(result.count),
                              cudaMemcpyDeviceToHost, stream.get()), "read selection count");
        check(cudaMemcpyAsync(&failed, overflow, sizeof(failed), cudaMemcpyDeviceToHost,
                              stream.get()), "read projection error");
        stream.wait();
    } catch (...) {
        // Finish any queued copies before the stack destinations or input buffers expire.
        // Preserve the first error if the stream also reports a failure during cleanup.
        cudaStreamSynchronize(stream.get());
        throw;
    }
    if (failed) throw std::overflow_error("price_ticks * qty exceeds int64");
    return result;
}

} // namespace warpdb::cuda
