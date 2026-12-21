#include "engine/partition.hpp"
#include "arena.cuh"
#include "scan.cuh"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace warpdb {
namespace {
using namespace warpdb::cuda;
using Row = std::uint64_t;
constexpr unsigned threads = 128;
constexpr Row chunk_rows = 65'536;

__global__ void histogram(const std::int32_t* symbols, Row* first, Row count) {
    const auto row = Row{blockIdx.x} * blockDim.x + threadIdx.x;
    if (row >= count) return;
    // Both sides use the same wrapping 32-bit hash. For two destinations,
    // rank one's histogram is the complement of rank zero's.
    const auto hash = (static_cast<std::uint32_t>(symbols[row]) ^ 42u) * 2654435761u;
    first[row] = hash % 2 == 0;
}

template <class T>
__global__ void scatter(const T* input, T* output, const Row* offsets, Row count) {
    const auto row = Row{blockIdx.x} * blockDim.x + threadIdx.x;
    if (row >= count) return;
    // Prefixes count earlier rank-zero rows. The remaining earlier rows go
    // after the entire rank-zero region, preserving source order in both.
    const auto before = offsets[row];
    const Row dest = offsets[row + 1] != before ? before : offsets[count] + (row - before);
    output[dest] = input[row];
}

template <class Table>
void partition_table(const Table& input, Table& first, Table& second,
                     Arena& arena, const Stream& stream) {
    for (Row begin = 0; begin < input.size(); ) {
        const Row count = std::min(chunk_rows, input.size() - begin);
        const auto blocks = static_cast<unsigned>((count + threads - 1) / threads);
        auto* symbols = arena.allocate<std::int32_t>(count);
        auto* flags = arena.allocate<Row>(count);
        auto* offsets = arena.allocate<Row>(count + 1);
        check(cudaMemcpyAsync(symbols, input.symbol_id.data() + begin, count * sizeof(*symbols),
                              cudaMemcpyHostToDevice, stream.get()), "upload partition keys");
        histogram<<<blocks, threads, 0, stream.get()>>>(symbols, flags, count);
        check(cudaGetLastError(), "launch two-rank histogram");
        exclusive_scan(flags, offsets, count, arena, stream);
        Row split;
        check(cudaMemcpyAsync(&split, offsets + count, sizeof(split), cudaMemcpyDeviceToHost,
                              stream.get()), "read partition sizes");
        stream.wait();
        // A corrupt split would underflow the second length before host allocation.
        if (split > count) throw std::runtime_error("invalid partition histogram");

        auto column = [&]<class T>(const std::vector<T>& values, std::vector<T>& left,
                                   std::vector<T>& right, const T* resident = nullptr) {
            if (!resident) {
                auto* buffer = arena.allocate<T>(count);
                check(cudaMemcpyAsync(buffer, values.data() + begin, count * sizeof(T),
                                      cudaMemcpyHostToDevice, stream.get()), "upload partition column");
                resident = buffer;
            }
            auto* output = arena.allocate<T>(count);
            scatter<<<blocks, threads, 0, stream.get()>>>(resident, output, offsets, count);
            check(cudaGetLastError(), "launch partition scatter");
            auto append = [&](std::vector<T>& destination, Row start, Row length) {
                if (!length) return;
                const auto old = destination.size();
                destination.resize(old + length);
                check(cudaMemcpyAsync(destination.data() + old, output + start, length * sizeof(T),
                                      cudaMemcpyDeviceToHost, stream.get()), "download partition column");
            };
            append(left, 0, split);
            append(right, split, count - split);
        };
        column(input.symbol_id, first.symbol_id, second.symbol_id, symbols);
        if constexpr (std::is_same_v<Table, Trades>) {
            column(input.trade_id, first.trade_id, second.trade_id);
            column(input.ts, first.ts, second.ts);
            column(input.price_ticks, first.price_ticks, second.price_ticks);
            column(input.qty, first.qty, second.qty);
        } else {
            column(input.portfolio_id, first.portfolio_id, second.portfolio_id);
        }
        // Complete both destinations before resizing host vectors or reusing device memory.
        arena.reset(stream);
        begin += count;
    }
}
} // namespace

std::array<Dataset, 2> partition_gpu(const Dataset& data) {
    data.validate();
    std::array<Dataset, 2> parts;
    if (!data.trades.size() && !data.labels.size()) return parts;
    cuda::check(cudaSetDevice(0), "select partition device");
    cuda::Stream stream;
    // A maximum-sized trade chunk needs 4 MiB of input/output plus 1 MiB
    // of histogram and prefix data. Leave room for scan scratch and padding.
    cuda::Arena arena(8 << 20);
    try {
        partition_table(data.trades, parts[0].trades, parts[1].trades, arena, stream);
        partition_table(data.labels, parts[0].labels, parts[1].labels, arena, stream);
    } catch (...) {
        // Pending copies still borrow the host columns when a later launch fails.
        cudaStreamSynchronize(stream.get());
        throw;
    }
    return parts;
}

} // namespace warpdb
