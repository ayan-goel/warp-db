#include "engine/gpu.hpp"
#include "arena.cuh"
#include "schedule.cuh"
#include "profile.cuh"
#include "task_runtime.cuh"

#include <algorithm>
#include <limits>
#include <string>

namespace warpdb {
namespace {
using namespace warpdb::cuda;

std::size_t reservation(const Dataset& data, std::size_t requested) {
    std::size_t free, total;
    check(cudaMemGetInfo(&free, &total), "read device capacity");
    if (requested > free) throw std::length_error("requested budget exceeds free device memory");
    if (requested) return requested;

    // The budget is a ceiling. Reserve a smaller working set for tiny plans
    // to avoid allocating most of the device on every correctness check.
    const auto budget = default_device_budget(free);
    constexpr std::size_t base = 8 << 20;
    const auto rows = data.trades.size() + data.labels.size();
    if (budget <= base || rows > (budget - base) / 256) return budget;
    return base + 256 * rows;
}

void check_sums(const Trades& trades, const TurnoverPlan& plan, std::uint64_t total) {
    if (!total) return;
    // Selection already proved each product fits int64. Bounding every positive
    // and negative partial sum protects unordered atomics even before cancellation.
    using Limits = std::numeric_limits<std::int64_t>;
    for (std::size_t i = 0; i < trades.size(); ++i) {
        if (trades.ts[i] < plan.begin || trades.ts[i] >= plan.end) continue;
        const auto product = static_cast<__int128_t>(trades.price_ticks[i]) * trades.qty[i];
        if (product * total > Limits::max() || product * total < Limits::min()) {
            throw std::overflow_error("cannot prove exact 64-bit group turnover");
        }
    }
}

template<class T>
std::vector<T> download(const T* input, std::uint64_t count, const Stream& stream) {
    if (!count) return {};
    std::vector<T> values(count);
    check(cudaMemcpyAsync(values.data(), input, count * sizeof(T), cudaMemcpyDeviceToHost,
                          stream.get()), "read diagnostics");
    stream.wait();
    return values;
}

QueryResult run(const Dataset& data, const TurnoverPlan& plan, const GpuOptions& options) {
    data.validate();
    Stream stream;
    Arena arena(reservation(data, options.budget_bytes));
    Timeline timer(options.profile, stream, arena);
    const auto selection = select_trades(data.trades, plan, arena, stream);
    timer.mark("select_project");
    const auto ranges = probe_labels(data, selection, arena, stream);
    std::uint64_t total;
    check(cudaMemcpyAsync(&total, ranges.offsets + selection.count, sizeof(total),
                          cudaMemcpyDeviceToHost, stream.get()), "read total matches");
    stream.wait();
    timer.mark("build_probe_scan");
    check_sums(data.trades, plan, total);
    timer.mark("validate_sums");

    // A diagnostic run reserves one fixed slot per pair only after the scan
    // establishes the true count. Normal runs stream directly into aggregates.
    auto* pairs = options.diagnostics ? arena.allocate<Pair>(total) : nullptr;
    const auto groups = prepare_groups(data.labels, arena, stream);
    timer.mark("group_dictionary");
    const Expansion work{selection, ranges, groups, total, pairs};
    if (options.mode == Mode::Tasks) {
        if (options.threads != 128) throw std::invalid_argument("task blocks require 128 threads");
        if (!options.tile_size) throw std::invalid_argument("tile size must be positive");
        const auto tiles = total / options.tile_size + (total % options.tile_size != 0);
        // Limit metadata to the remaining arena before constructing the host graph.
        // The allocator checks the exact layout, including edges and ring storage.
        const auto parents = tiles / 8 + (tiles % 8 != 0);
        if (parents > (arena.capacity_bytes() - arena.used_bytes()) / sizeof(TileTask)) {
            throw std::length_error("task descriptors exceed remaining capacity");
        }
        const GraphOptions config{options.tile_size, options.workers ? options.workers : 32u, 8, 4};
        const auto graph = expansion_graph(tiles);
        timer.mark("schedule_setup");
        const auto stats = run_graph(work, graph, config, arena, stream);
        if (auto* profile = options.profile) {
            profile->tasks = stats.completed;
            profile->tiles = stats.tiles;
            profile->scans = stats.scans;
            profile->steals = stats.steals;
            profile->misses = stats.misses;
        }
    } else {
        Schedule schedule(work, options, arena, stream);
        timer.mark("schedule_setup");
        schedule.submit(stream);
    }
    timer.mark("expand");
    QueryResult result;
    result.rows = finish_groups(groups, plan.limit, arena, stream, &result.stats.groups);
    timer.mark("order_download");
    timer.finish();
    result.stats.selected = selection.count;
    result.stats.matches = total;
    if (options.diagnostics) {
        result.selected = download(selection.rows, selection.count, stream);
        result.counts = download(ranges.counts, selection.count, stream);
        result.offsets = download(ranges.offsets, selection.count + 1, stream);
        result.pairs = download(pairs, total, stream);
    }
    result.stats.scratch_bytes = arena.scratch_bytes();
    result.stats.peak_bytes = arena.peak_bytes();
    result.stats.requested_bytes = arena.requested_bytes();
    result.stats.reserved_bytes = arena.capacity_bytes();
    return result;
}
} // namespace

QueryResult execute_gpu(const Dataset& data, const TurnoverPlan& plan, const GpuOptions& options) {
    try {
        cuda::check(cudaSetDevice(0), "select device");
        return run(data, plan, options);
    } catch (const std::overflow_error&) {
        throw;
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(std::string("device=0 query=turnover stage=query: ") + e.what());
    }
}
} // namespace warpdb
