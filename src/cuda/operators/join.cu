#include "join.cuh"
#include "arena.cuh"
#include "resources.cuh"
#include "scan.cuh"

#include <cub/device/device_radix_sort.cuh>

#include <limits>
#include <stdexcept>

namespace warpdb::cuda {
namespace {

using Key = std::int32_t;
using Row = std::uint64_t;
constexpr unsigned threads = 128;

// Callers bound nonempty grids before narrowing the block count.
unsigned blocks(Row count) {
    return static_cast<unsigned>(1 + (count - 1) / threads);
}

__global__ void init_rows(Row* rows, Row size) {
    const Row row = Row{blockIdx.x} * threads + threadIdx.x;
    if (row < size) rows[row] = row;
}

__device__ Row bound(const Key* keys, Row lo, Row hi, Key key, bool upper) {
    // Compare directly so the upper bound is defined even for INT32_MAX.
    while (lo < hi) {
        const Row mid = lo + (hi - lo) / 2;
        const Key value = keys[mid];
        if (value < key || (upper && value == key)) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void probe(const Key* keys, Row size, const Key* symbols,
                      const Row* selected, Row count, Row* starts, Row* counts) {
    const Row row = Row{blockIdx.x} * threads + threadIdx.x;
    if (row >= count) return;

    const Key key = symbols[selected[row]];
    const Row start = bound(keys, 0, size, key, false);
    starts[row] = start;
    counts[row] = bound(keys, start, size, key, true) - start;
}

const Key* build_index(const Labels& labels, Row* sorted_rows, Arena& arena, cudaStream_t stream) {
    const auto count = labels.size();
    const auto items = static_cast<int>(count);
    auto* keys = arena.allocate<Key>(count);
    auto* sorted_keys = arena.allocate<Key>(count);
    auto* rows = arena.allocate<Row>(count);
    std::size_t bytes = 0;
    check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, sorted_keys, rows, sorted_rows,
                                          items, 0, 32, stream), "size CUB label sort");
    auto* scratch = arena.allocate<std::byte>(bytes ? bytes : 1);

    // A stable signed-key sort groups equal symbols while retaining every
    // physical label row, including identical payloads, in source order.
    check(cudaMemcpyAsync(keys, labels.symbol_id.data(), count * sizeof(Key),
                          cudaMemcpyHostToDevice, stream), "upload label symbols");
    init_rows<<<blocks(count), threads, 0, stream>>>(rows, count);
    check(cudaGetLastError(), "launch label row IDs");
    check(cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, sorted_keys, rows, sorted_rows,
                                          items, 0, 32, stream), "CUB label sort");
    return sorted_keys;
}

} // namespace

JoinRanges probe_labels(const Dataset& data, const Selection& selected,
                        Arena& arena, const Stream& stream) {
    const Row labels = data.labels.size();
    const Row count = selected.count;
    // The sort uses CUB's int item count. One probe lane handles each selected
    // row, so truncation in either launch would silently drop matches.
    constexpr Row max_items = std::numeric_limits<int>::max();
    if (labels > max_items) throw std::length_error("CUB label sort exceeds int capacity");
    if (count > max_items * threads) throw std::length_error("probe exceeds CUDA grid capacity");
    // INVARIANT: Even if all keys coincide, the exclusive scan must fit uint64.
    if (labels && count > std::numeric_limits<Row>::max() / labels) {
        throw std::overflow_error("join match bound exceeds uint64");
    }

    JoinRanges result{arena.allocate<Row>(labels), arena.allocate<Row>(count),
                      arena.allocate<Row>(count), arena.allocate<Row>(count + 1)};
    try {
        if (labels) {
            const auto* keys = build_index(data.labels, result.sorted_labels, arena, stream.get());
            if (count) {
                auto* symbols = arena.allocate<Key>(data.trades.size());
                check(cudaMemcpyAsync(symbols, data.trades.symbol_id.data(), data.trades.size() * sizeof(Key),
                                      cudaMemcpyHostToDevice, stream.get()), "upload trade symbols");
                probe<<<blocks(count), threads, 0, stream.get()>>>(
                    keys, labels, symbols, selected.rows, count, result.starts, result.counts);
                check(cudaGetLastError(), "launch label probe");
            }
        } else if (count) {
            // With no keys every insertion point is zero. Avoid uploading the trade column.
            check(cudaMemsetAsync(result.starts, 0, count * sizeof(Row), stream.get()), "empty starts");
            check(cudaMemsetAsync(result.counts, 0, count * sizeof(Row), stream.get()), "empty counts");
        }
        exclusive_scan(result.counts, result.offsets, count, arena, stream);
    } catch (...) {
        // Drain any pending host reads before stack unwinding can release the input.
        cudaStreamSynchronize(stream.get());
        throw;
    }
    return result;
}

} // namespace warpdb::cuda
