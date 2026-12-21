#include "engine/cpu.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace warpdb {
namespace {

using LabelIndex = std::unordered_map<std::int32_t, std::vector<std::uint64_t>>;

LabelIndex build_index(const Labels& labels) {
    LabelIndex index;
    // Keep every physical row, including duplicates, in nested-loop order.
    // The extra row IDs avoid a full label scan per trade on the E1 datasets.
    for (std::uint64_t row = 0; row < labels.size(); ++row) {
        index[labels.symbol_id[row]].push_back(row);
    }
    return index;
}

std::int64_t project(std::int64_t price, std::int32_t qty) {
    // SQL evaluates the product as BIGINT before widening it for SUM.
    std::int64_t turnover;
    if (__builtin_mul_overflow(price, qty, &turnover)) {
        throw std::overflow_error("price_ticks * qty exceeds int64");
    }
    return turnover;
}

struct Aggregate {
    __int128_t turnover = 0;
    std::uint64_t matches = 0;
};
using Groups = std::unordered_map<std::int32_t, Aggregate>;

std::vector<Group> finish(const Groups& groups, std::uint64_t limit) {
    std::vector<Group> rows;
    rows.reserve(groups.size());
    for (const auto& [portfolio, state] : groups) {
        // Validate every completed group before ordering so LIMIT cannot mask overflow.
        using Bounds = std::numeric_limits<std::int64_t>;
        if (state.turnover < Bounds::min() || state.turnover > Bounds::max()) {
            throw std::overflow_error("group turnover exceeds int64");
        }
        rows.push_back({portfolio, static_cast<std::int64_t>(state.turnover), state.matches});
    }
    // Break ties explicitly so hash iteration order never changes the selected rows.
    std::sort(rows.begin(), rows.end(), [](const Group& a, const Group& b) {
        if (a.turnover != b.turnover) return a.turnover > b.turnover;
        return a.portfolio_id < b.portfolio_id;
    });
    if (rows.size() > limit) rows.resize(limit);
    return rows;
}

} // namespace

QueryResult execute(const Dataset& data, const TurnoverPlan& plan,
                    JoinStrategy strategy, bool materialize_pairs) {
    data.validate();
    // Reject unsupported plans up front. A silent strategy change invalidates comparisons.
    if (plan.limit == 0) throw std::invalid_argument("LIMIT must be positive");
    if (strategy != JoinStrategy::NestedLoop && strategy != JoinStrategy::Indexed) {
        throw std::invalid_argument("unknown join strategy");
    }

    const auto& [trades, labels] = data;
    const auto index = strategy == JoinStrategy::Indexed ? build_index(labels) : LabelIndex{};
    Groups groups;
    QueryResult result;
    // The initial zero also serves as the terminal offset when no trades survive.
    result.offsets.push_back(0);
    std::uint64_t total = 0;
    for (std::uint64_t trade = 0; trade < trades.size(); ++trade) {
        if (trades.ts[trade] < plan.begin || trades.ts[trade] >= plan.end) continue;
        result.selected.push_back(trade);
        const auto turnover = project(trades.price_ticks[trade], trades.qty[trade]);
        const auto symbol = trades.symbol_id[trade];

        auto emit = [&](std::uint64_t label) {
            // INVARIANT: Each group has fewer than 2^64 terms of magnitude at most
            // 2^63. Checking the total protects offsets, counts and the signed 128-bit sum.
            if (total == std::numeric_limits<std::uint64_t>::max()) {
                throw std::overflow_error("join offsets exceed uint64");
            }
            ++total;
            auto& group = groups[labels.portfolio_id[label]];
            group.turnover += turnover;
            ++group.matches;
            if (materialize_pairs) result.pairs.push_back({trade, label});
        };

        if (strategy == JoinStrategy::NestedLoop) {
            for (std::uint64_t label = 0; label < labels.size(); ++label) {
                if (labels.symbol_id[label] == symbol) emit(label);
            }
        } else if (auto found = index.find(symbol); found != index.end()) {
            for (auto label : found->second) emit(label);
        }
        result.counts.push_back(total - result.offsets.back());
        result.offsets.push_back(total);
    }

    result.stats = {result.selected.size(), total, groups.size()};
    result.rows = finish(groups, plan.limit);
    return result;
}

} // namespace warpdb
