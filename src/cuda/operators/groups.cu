#include "groups.cuh"
#include "arena.cuh"
#include "resources.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace warpdb::cuda {
namespace {

using Key = std::int32_t;
using Row = std::uint64_t;
using Sum = std::int64_t;
constexpr unsigned threads = 128;

unsigned blocks(Row size) {
    return static_cast<unsigned>(1 + (size - 1) / threads);
}

// Size and execute the same dispatch so every library allocation counts
// against the stage budget, including scratch for the final ordering.
template <typename Dispatch>
void run_cub(Arena& arena, const char* operation, Dispatch dispatch) {
    std::size_t bytes = 0;
    check(dispatch(nullptr, bytes), operation);
    // CUB interprets a null pointer as a size query even for zero scratch.
    auto* scratch = arena.allocate<std::byte>(bytes ? bytes : 1);
    check(dispatch(scratch, bytes), operation);
}

Row read_count(const Row* device, const Stream& stream) {
    Row count;
    check(cudaMemcpyAsync(&count, device, sizeof(count), cudaMemcpyDeviceToHost, stream.get()),
          "read group cardinality");
    stream.wait();
    return count;
}

__global__ void map_labels(const Key* input, Row size, Groups groups) {
    const Row row = Row{blockIdx.x} * threads + threadIdx.x;
    if (row >= size) return;
    // The dictionary contains every input key, including both signed extremes.
    // A lower bound gives all duplicates one slot without a sentinel key.
    Row lo = 0, hi = groups.size;
    while (lo < hi) {
        const Row mid = lo + (hi - lo) / 2;
        if (groups.keys[mid] < input[row]) lo = mid + 1;
        else hi = mid;
    }
    groups.ids[row] = lo;
}

struct Nonempty {
    const unsigned long long* matches;

    __device__ bool operator()(Row id) const {
        // A valid portfolio can sum to zero or have offsetting contributions.
        return matches[id] != 0;
    }
};

__global__ void collect_sums(const unsigned long long* sums, const Row* ids, Row size, Sum* keys) {
    const Row i = Row{blockIdx.x} * threads + threadIdx.x;
    // The accumulator uses unsigned atomics. Recover the signed value before
    // sorting so negative turnovers follow positive ones without negating INT64_MIN.
    if (i < size) keys[i] = static_cast<Sum>(sums[ids[i]]);
}

__global__ void gather(Groups groups, const Row* ids, const Sum* sums, Row size, Group* result) {
    const Row i = Row{blockIdx.x} * threads + threadIdx.x;
    if (i >= size) return;
    const Row id = ids[i];
    result[i].portfolio_id = groups.keys[id];
    result[i].turnover = sums[i];
    result[i].matches = groups.matches[id];
}

} // namespace

Groups prepare_groups(const Labels& labels, Arena& arena, const Stream& stream) {
    const Row size = labels.size();
    // CUB's int item count and the label-to-slot map must cover the same rows.
    if (size != labels.portfolio_id.size()) {
        throw std::invalid_argument("inconsistent labels column lengths");
    }
    if (!size) return {};
    if (size > std::numeric_limits<int>::max()) {
        throw std::length_error("CUB portfolio sort exceeds int capacity");
    }
    const int items = static_cast<int>(size);
    auto* input = arena.allocate<Key>(size);
    auto* sorted = arena.allocate<Key>(size);
    auto* keys = arena.allocate<Key>(size);
    auto* count = arena.allocate<Row>(1);
    Row unique;
    try {
        check(cudaMemcpyAsync(input, labels.portfolio_id.data(), size * sizeof(Key),
                              cudaMemcpyHostToDevice, stream.get()), "upload portfolio IDs");
        run_cub(arena, "CUB portfolio sort", [&](void* scratch, std::size_t& bytes) {
            return cub::DeviceRadixSort::SortKeys(scratch, bytes, input, sorted, items, 0, 32,
                                                  stream.get());
        });
        run_cub(arena, "CUB portfolio dictionary", [&](void* scratch, std::size_t& bytes) {
            return cub::DeviceSelect::Unique(scratch, bytes, sorted, keys, count, items, stream.get());
        });
        // A scalar round trip sizes the two accumulators by distinct keys,
        // avoiding one slot per label on highly duplicated inputs.
        unique = read_count(count, stream);
    } catch (...) {
        // The input may be released as soon as this function throws.
        cudaStreamSynchronize(stream.get());
        throw;
    }

    Groups groups{arena.allocate<Row>(size), arena.allocate<unsigned long long>(unique),
                  arena.allocate<unsigned long long>(unique), keys, unique};
    check(cudaMemsetAsync(groups.sums, 0, unique * sizeof(*groups.sums), stream.get()), "clear sums");
    check(cudaMemsetAsync(groups.matches, 0, unique * sizeof(*groups.matches), stream.get()),
          "clear match counts");
    map_labels<<<blocks(size), threads, 0, stream.get()>>>(input, size, groups);
    check(cudaGetLastError(), "launch portfolio mapping");
    return groups;
}

std::vector<Group> finish_groups(const Groups& groups, Row limit, Arena& arena, const Stream& stream,
                                 Row* cardinality) {
    if (cardinality) *cardinality = 0;
    if (!limit) throw std::invalid_argument("LIMIT must be positive");
    if (!groups.size) return {};

    // Both selection and radix sorting are stable. The ascending dictionary
    // therefore supplies the secondary ordering for every tied turnover.
    auto* live = arena.allocate<Row>(groups.size);
    auto* count = arena.allocate<Row>(1);
    run_cub(arena, "CUB select matched groups", [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceSelect::If(scratch, bytes, thrust::make_counting_iterator(Row{0}),
                                     live, count, static_cast<int>(groups.size),
                                     Nonempty{groups.matches}, stream.get());
    });
    const Row size = read_count(count, stream);
    if (cardinality) *cardinality = size;
    if (!size) return {};

    auto* sums = arena.allocate<Sum>(size);
    auto* ordered_sums = arena.allocate<Sum>(size);
    auto* ordered_ids = arena.allocate<Row>(size);
    collect_sums<<<blocks(size), threads, 0, stream.get()>>>(groups.sums, live, size, sums);
    check(cudaGetLastError(), "launch signed turnover keys");
    run_cub(arena, "CUB turnover sort", [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceRadixSort::SortPairsDescending(
            scratch, bytes, sums, ordered_sums, live, ordered_ids, static_cast<int>(size),
            0, 64, stream.get());
    });

    const Row rows = std::min(limit, size);
    std::vector<Group> result(rows);
    auto* output = arena.allocate<Group>(rows);
    // A whole-struct download includes alignment padding after portfolio_id.
    // Clear those bytes so the transfer cannot expose prior arena contents.
    check(cudaMemsetAsync(output, 0, rows * sizeof(Group), stream.get()), "clear group padding");
    gather<<<blocks(rows), threads, 0, stream.get()>>>(groups, ordered_ids, ordered_sums, rows, output);
    check(cudaGetLastError(), "launch top groups");
    check(cudaMemcpyAsync(result.data(), output, rows * sizeof(Group), cudaMemcpyDeviceToHost,
                          stream.get()), "read top groups");
    stream.wait();
    return result;
}

} // namespace warpdb::cuda
