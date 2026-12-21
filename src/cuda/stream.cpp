#include "engine/gpu.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <span>
#include <unordered_map>

namespace warpdb {
namespace {
using Rows = std::span<std::size_t>;
using Count = std::uint64_t;

Dataset gather(const Dataset& input, Rows probes, Rows build) {
    Dataset batch;
    const auto& [t, l] = input;
    for (auto row : probes) {
        batch.trades.trade_id.push_back(t.trade_id[row]);
        batch.trades.ts.push_back(t.ts[row]);
        batch.trades.price_ticks.push_back(t.price_ticks[row]);
        batch.trades.qty.push_back(t.qty[row]);
        batch.trades.symbol_id.push_back(t.symbol_id[row]);
    }
    for (auto row : build) {
        batch.labels.symbol_id.push_back(l.symbol_id[row]);
        batch.labels.portfolio_id.push_back(l.portfolio_id[row]);
    }
    return batch;
}

struct Partial {
    __int128_t sum{};
    Count matches{};
};

struct StreamQuery {
    const Dataset& input;
    TurnoverPlan plan;
    const GpuOptions& options;
    ExecutionStats stats{};
    std::unordered_map<std::int32_t, Partial> groups{};

    void merge(const QueryResult& batch) {
        const auto& s = batch.stats;
        // Bounding the global count also bounds each group's signed 128-bit
        // accumulator, including cancellation across different partitions.
        if (__builtin_add_overflow(stats.matches, s.matches, &stats.matches)) {
            throw std::overflow_error("streaming join exceeds uint64");
        }
        for (auto row : batch.rows) {
            auto& partial = groups[row.portfolio_id];
            partial.sum += row.turnover;
            partial.matches += row.matches;
        }
        ++stats.batches;
        stats.scratch_bytes = std::max(stats.scratch_bytes, s.scratch_bytes);
        stats.peak_bytes = std::max(stats.peak_bytes, s.peak_bytes);
        stats.requested_bytes = std::max(stats.requested_bytes, s.requested_bytes);
        stats.reserved_bytes = std::max(stats.reserved_bytes, s.reserved_bytes);
    }

    void visit(Rows probes, Rows build, unsigned bit = 0) {
        if (probes.empty() || build.empty()) return;
        // The 192-byte estimate avoids repeatedly trying oversized sorts.
        // Actual arena allocations, including CUB scratch, enforce the cap.
        if (probes.size() + build.size() <= options.budget_bytes / 192 ||
            (probes.size() == 1 && build.size() == 1)) {
            auto data = gather(input, probes, build);
            QueryResult result;
            bool complete = false;
            try {
                result = execute_gpu(data, plan, options);
                complete = true;
            } catch (const std::length_error&) {
                if (probes.size() == 1 && build.size() == 1) throw;
            }
            if (complete) {
                merge(result);
                return;
            }
        }

        // Equal keys always take the same branch. Each split consumes one
        // bit even if skew sends the entire relation to one child.
        if (bit < 32) {
            auto split = [bit](Rows rows, const auto& keys) {
                auto mid = std::partition(rows.begin(), rows.end(), [&](auto row) {
                    auto hash = static_cast<std::uint32_t>(keys[row]) * 2654435761u;
                    return !(hash & (1u << bit));
                });
                return static_cast<std::size_t>(mid - rows.begin());
            };
            auto p = split(probes, input.trades.symbol_id);
            auto b = split(build, input.labels.symbol_id);
            visit(probes.first(p), build.first(b), bit + 1);
            visit(probes.subspan(p), build.subspan(b), bit + 1);
            return;
        }

        // A hot key cannot be split by hashing. Bisect one axis of the
        // Cartesian product, retaining the opposite run in both children.
        if (probes.size() >= build.size()) {
            auto mid = probes.size() / 2;
            visit(probes.first(mid), build, bit);
            visit(probes.subspan(mid), build, bit);
        } else {
            auto mid = build.size() / 2;
            visit(probes, build.first(mid), bit);
            visit(probes, build.subspan(mid), bit);
        }
    }

    QueryResult finish(Count limit) {
        QueryResult result;
        stats.groups = groups.size();
        result.stats = stats;
        for (auto [key, value] : groups) {
            using Sum = std::numeric_limits<std::int64_t>;
            if (value.sum < Sum::min() || value.sum > Sum::max()) {
                throw std::overflow_error("streamed turnover exceeds int64");
            }
            result.rows.push_back({key, static_cast<std::int64_t>(value.sum), value.matches});
        }
        std::sort(result.rows.begin(), result.rows.end(), [](Group a, Group b) {
            return a.turnover == b.turnover ? a.portfolio_id < b.portfolio_id
                                           : a.turnover > b.turnover;
        });
        if (result.rows.size() > limit) result.rows.resize(limit);
        return result;
    }
};
} // namespace

QueryResult execute_streamed(const Dataset& input, const TurnoverPlan& plan, const GpuOptions& gpu) {
    input.validate();
    if (!gpu.budget_bytes || !plan.limit || gpu.diagnostics || gpu.profile) {
        throw std::invalid_argument("streaming requires a budget, positive LIMIT and no batch traces");
    }
    StreamQuery query{input, plan, gpu};
    query.stats.batches = 0;
    // A local runner-up may win globally. Preserve every partial until the
    // coordinator has checked all group sums, including groups outside top K.
    query.plan.limit = std::numeric_limits<Count>::max();
    const auto& t = input.trades;
    std::vector<std::size_t> probes, build(input.labels.size());
    std::iota(build.begin(), build.end(), std::size_t{0});
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (t.ts[i] < plan.begin || t.ts[i] >= plan.end) continue;
        // Validate even unmatched trades before empty partitions are pruned.
        std::int64_t product;
        if (__builtin_mul_overflow(t.price_ticks[i], t.qty[i], &product)) {
            throw std::overflow_error("streamed projection exceeds int64");
        }
        probes.push_back(i);
    }
    query.stats.selected = probes.size();
    query.visit(probes, build);
    return query.finish(plan.limit);
}

} // namespace warpdb
