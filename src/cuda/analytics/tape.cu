#include "engine/tape.hpp"
#include "snapshot.cuh"
#include "groups.cuh"

#include <algorithm>

namespace warpdb {
namespace {
using namespace warpdb::cuda;
using Key = std::int32_t;
using Amount = unsigned long long;
constexpr unsigned threads = 256;

struct Totals {
    Amount* sum;
    Amount* count;
};

__global__ void by_symbol(unsigned n, const Key* symbol, const std::int64_t* ts,
                          const std::int64_t* price, const Key* qty, TurnoverPlan plan,
                          Totals totals) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || ts[i] < plan.begin || ts[i] >= plan.end) return;
    const auto key = symbol[i];
    atomicAdd(totals.sum + key, static_cast<Amount>(price[i] * qty[i]));
    atomicAdd(totals.count + key, 1ULL);
}

template<bool combine>
__global__ void by_portfolio(unsigned n, const Key* symbol, const Key* portfolio,
                             Totals source, Totals result, Key* keys, unsigned groups) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (keys && i < groups) keys[i] = static_cast<Key>(i);
    Amount weight = 1;
    if constexpr (combine) {
        // The last warp may be partial. Every lane in the ballot must reach
        // the peer match, even when a symbol has no selected trades.
        const auto active = __ballot_sync(0xffffffffu, i < n);
        if (i >= n) return;
        const auto key = (static_cast<Amount>(symbol[i]) << 32) | static_cast<unsigned>(portfolio[i]);
#if __CUDA_ARCH__ >= 700
        const auto peers = __match_any_sync(active, key);
#else
        unsigned peers = 0;
        for (auto lanes = active; lanes; lanes &= lanes - 1) {
            const auto owner = __ffs(lanes) - 1;
            if (__shfl_sync(active, key, owner) == key) peers |= 1u << owner;
        }
#endif
        if ((i & 31u) != static_cast<unsigned>(__ffs(peers) - 1)) return;
        weight = __popc(peers);
    } else if (i >= n) {
        return;
    }
    // Each warp owns disjoint physical labels. A key spanning two warps
    // contributes two weighted partials, preserving the exact multiplicity.
    const auto count = source.count[symbol[i]];
    if (!count) return;
    atomicAdd(result.sum + portfolio[i], source.sum[symbol[i]] * weight);
    atomicAdd(result.count + portfolio[i], count * weight);
}

template<class T>
T* copy(const std::vector<T>& column, Arena& arena, const Stream& stream) {
    auto* buffer = arena.allocate<T>(column.size());
    check(cudaMemcpyAsync(buffer, column.data(), sizeof(T) * column.size(),
                          cudaMemcpyHostToDevice, stream.get()), "upload tape column");
    return buffer;
}

Totals zeroed(unsigned n, Arena& arena, const Stream& stream) {
    auto* sums = arena.allocate<Amount>(2u * n);
    check(cudaMemsetAsync(sums, 0, 2u * n * sizeof(Amount), stream.get()), "clear tape totals");
    return {sums, sums + n};
}

unsigned blocks(unsigned n) { return (n + threads - 1) / threads; }
std::vector<Group> portfolios(const Key* build, const Key* portfolio, unsigned labels,
                              unsigned groups, Totals trades, Totals output, Key* keys,
                              TurnoverPlan plan, Arena& arena, const Stream& stream,
                              bool combine_labels) {
    const auto grid = blocks(std::max(groups, labels));
    if (combine_labels) {
        by_portfolio<true><<<grid, threads, 0, stream.get()>>>(
            labels, build, portfolio, trades, output, keys, groups);
    } else {
        by_portfolio<false><<<grid, threads, 0, stream.get()>>>(
            labels, build, portfolio, trades, output, keys, groups);
    }
    cuda::check(cudaGetLastError(), "merge tape portfolios");
    return finish_groups({nullptr, output.sum, output.count, keys, groups},
                         plan.limit, arena, stream);
}

analytics::Plan snapshot_tape(const Tape& tape, bool resident, bool partials) {
    const auto& [t, l] = tape.data();
    if (!t.size() || !l.size()) throw std::invalid_argument("empty tape snapshot");
    const auto symbols = tape.symbols(), groups = tape.portfolios();
    const auto n = static_cast<unsigned>(t.size()), m = static_cast<unsigned>(l.size());
    const auto bytes = 24ull * n + 8ull * m;
    const auto scratch = partials ? 16ull * (symbols + groups) + 256
                                  : (8ull << 20) + 16ull * symbols + 256ull * groups;
    auto snapshot = std::make_unique<analytics::Snapshot>(bytes, scratch, resident);
    // Pack wide columns first so odd row counts still align every pointer.
    const auto* ts = snapshot->add(t.ts.data(), n);
    const auto* price = snapshot->add(t.price_ticks.data(), n);
    const auto* symbol = snapshot->add(t.symbol_id.data(), n);
    const auto* qty = snapshot->add(t.qty.data(), n);
    const auto* build = snapshot->add(l.symbol_id.data(), m);
    const auto* portfolio = snapshot->add(l.portfolio_id.data(), m);
    auto accumulate = [=](Arena& arena, const Stream& stream, void* out) {
        auto trades = zeroed(symbols, arena, stream);
        auto output = zeroed(groups, arena, stream);
        const TurnoverPlan plan{};
        by_symbol<<<blocks(n), threads, 0, stream.get()>>>(n, symbol, ts, price, qty, plan, trades);
        check(cudaGetLastError(), "aggregate snapshot symbols");
        if (partials) {
            // Local order has no meaning before the global sum. Export every
            // portfolio, including zeros, as contiguous sums then counts.
            by_portfolio<false><<<blocks(m), threads, 0, stream.get()>>>(
                m, build, portfolio, trades, output, nullptr, groups);
            check(cudaGetLastError(), "aggregate rank partials");
            check(cudaMemcpyAsync(out, output.sum, 2ull * groups * sizeof(Amount),
                                  cudaMemcpyDeviceToHost, stream.get()), "return dense totals");
            stream.wait();
            return static_cast<int>(groups);
        }
        auto* keys = arena.allocate<Key>(groups);
        const auto rows = portfolios(build, portfolio, m, groups, trades, output, keys,
                                     plan, arena, stream, false);
        std::copy(rows.begin(), rows.end(), static_cast<Group*>(out));
        return static_cast<int>(rows.size());
    };
    if (partials) snapshot->bind<Amount>(2ull * groups, accumulate);
    else snapshot->bind<Group>(10, accumulate);
    return snapshot;
}
} // namespace

std::vector<Group> aggregate_tape(const Tape& tape, TurnoverPlan plan, int device,
                                  bool combine_labels) {
    if (!plan.limit) throw std::invalid_argument("zero limit");
    const auto& [t, l] = tape.data();
    if (!t.size() || !l.size() || plan.begin >= plan.end) return {};
    cuda::check(cudaSetDevice(device), "select tape device");
    cuda::Stream stream;
    const unsigned groups = tape.portfolios();
    std::size_t free, total;
    cuda::check(cudaMemGetInfo(&free, &total), "tape capacity");
    const auto bytes = (8ull << 20) + 24 * t.size() + 8 * l.size()
                       + 16ull * tape.symbols() + 256ull * groups;
    cuda::Arena arena(std::min<std::size_t>(bytes, cuda::default_device_budget(free)));
    try {
        auto trades = zeroed(tape.symbols(), arena, stream);
        auto output = zeroed(groups, arena, stream);
        auto* keys = arena.allocate<Key>(groups);
        auto* symbol = copy(t.symbol_id, arena, stream);
        auto* ts = copy(t.ts, arena, stream);
        auto* price = copy(t.price_ticks, arena, stream);
        auto* qty = copy(t.qty, arena, stream);
        const unsigned probes = static_cast<unsigned>(t.size());
        by_symbol<<<blocks(probes), threads, 0, stream.get()>>>(
            probes, symbol, ts, price, qty, plan, trades);
        cuda::check(cudaGetLastError(), "aggregate tape by symbol");
        auto* build = copy(l.symbol_id, arena, stream);
        auto* portfolio = copy(l.portfolio_id, arena, stream);
        const unsigned labels = static_cast<unsigned>(l.size());
        return portfolios(build, portfolio, labels, groups, trades, output, keys,
                          plan, arena, stream, combine_labels);
    } catch (...) {
        // Host column storage may be released immediately after an error.
        cudaStreamSynchronize(stream.get());
        throw;
    }
}

analytics::Plan analytics::prepare_tape(const Tape& tape, bool resident) {
    return snapshot_tape(tape, resident, false);
}

analytics::Plan analytics::prepare_partials(const Tape& tape, bool resident, int device) {
    cuda::check(cudaSetDevice(device), "select rank device");
    return snapshot_tape(tape, resident, true);
}
} // namespace warpdb
