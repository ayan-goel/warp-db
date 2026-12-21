#include "engine/cpu.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <utility>

namespace {
using namespace warpdb;

struct Case {
    Dataset data;
    TurnoverPlan plan;
};

Case generate(std::uint64_t seed) {
    // Raw engine draws keep each seed replayable across standard libraries.
    // Small key domains favor duplicates, including repeated portfolio labels.
    std::mt19937_64 rng(seed);
    auto draw = [&](std::uint64_t bound) { return static_cast<std::int32_t>(rng() % bound); };
    constexpr std::array<std::uint64_t, 8> tails{0, 1, 31, 32, 33, 127, 128, 129};
    const auto probe_rows = seed < tails.size() ? tails[seed] : rng() % 32;
    const auto build_rows = rng() % 32;
    const auto symbols = 1 + rng() % 12;
    Case test;
    auto& [trades, labels] = test.data;
    for (std::uint64_t row = 0; row < probe_rows; ++row) {
        trades.trade_id.push_back(draw(10));
        trades.symbol_id.push_back(draw(symbols) - 4);
        trades.ts.push_back(draw(16) + 95);
        trades.price_ticks.push_back(draw(21) - 10);
        trades.qty.push_back(draw(5));
    }
    for (std::uint64_t row = 0; row < build_rows; ++row) {
        labels.symbol_id.push_back(draw(symbols) - 4);
        labels.portfolio_id.push_back(draw(9) - 4);
    }
    test.plan = {draw(6) + 95, draw(10) + 101, 1 + rng() % 10};
    return test;
}

void canonicalize(QueryResult& result) {
    // Join order is not part of SQL bag semantics. Keep duplicates during comparison.
    std::ranges::sort(result.pairs, {}, [](Pair pair) {
        return std::pair{pair.trade_row, pair.label_row};
    });
}

QueryResult oracle(const Dataset& data, const TurnoverPlan& plan) {
    const auto& [trades, labels] = data;
    QueryResult expected;
    expected.offsets.push_back(0);
    for (std::uint64_t i = 0; i < trades.size(); ++i) {
        if (plan.begin <= trades.ts[i] && trades.ts[i] < plan.end) {
            expected.selected.push_back(i);
            const auto count = std::ranges::count(labels.symbol_id, trades.symbol_id[i]);
            expected.counts.push_back(static_cast<std::uint64_t>(count));
            expected.offsets.push_back(expected.offsets.back() + expected.counts.back());
        }
    }

    // Traverse labels first so neither strategy's shared projection and aggregation
    // path can validate itself. Generated products and totals fit comfortably in int64.
    std::map<std::int32_t, Group> groups;
    for (std::uint64_t j = 0; j < labels.size(); ++j) {
        for (auto i : expected.selected) {
            if (labels.symbol_id[j] != trades.symbol_id[i]) continue;
            expected.pairs.push_back({i, j});
            auto& group = groups[labels.portfolio_id[j]];
            group.portfolio_id = labels.portfolio_id[j];
            group.turnover += trades.price_ticks[i] * trades.qty[i];
            ++group.matches;
        }
    }
    // Stable sorting preserves ascending portfolio order from the map on ties.
    for (const auto& entry : groups) expected.rows.push_back(entry.second);
    std::ranges::stable_sort(expected.rows, std::greater{}, &Group::turnover);
    if (expected.rows.size() > plan.limit) expected.rows.resize(plan.limit);
    canonicalize(expected);
    return expected;
}

void check(const Case& test, const QueryResult& expected, JoinStrategy strategy) {
    auto actual = execute(test.data, test.plan, strategy, true);
    if (actual.selected != expected.selected) throw std::runtime_error("selection");
    if (actual.counts != expected.counts) throw std::runtime_error("probe counts");
    if (actual.offsets != expected.offsets) throw std::runtime_error("offsets");
    canonicalize(actual);
    if (actual.pairs != expected.pairs) throw std::runtime_error("join pairs");
    if (actual.rows != expected.rows) throw std::runtime_error("ordered groups");
}
} // namespace

int main() {
    for (std::uint64_t seed = 0; seed < 1'000; ++seed) {
        const auto test = generate(seed);
        const auto expected = oracle(test.data, test.plan);
        for (auto strategy : {JoinStrategy::NestedLoop, JoinStrategy::Indexed}) {
            try {
                check(test, expected, strategy);
            } catch (const std::exception& error) {
                std::cerr << "seed=" << seed << " strategy="
                          << (strategy == JoinStrategy::Indexed ? "indexed" : "nested")
                          << " failed: " << error.what() << '\n';
                return 1;
            }
        }
    }
}
