#include "engine/cpu.hpp"
#include "engine/fixtures.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace warpdb;
using Ids = std::vector<std::uint64_t>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <typename Error>
void expect_error(auto query, const char* message) {
    try {
        query();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void reference_query(JoinStrategy strategy) {
    const auto data = trades_small();
    const auto result = execute(data, {}, strategy, true);
    require(result.selected == Ids{0, 1, 2, 3}, "half-open timestamp filter");
    require(result.counts == Ids{2, 2, 2, 0}, "duplicate fanout");
    require(result.offsets == Ids{0, 2, 4, 6, 6}, "exclusive scan and sentinel");
    const std::vector<Pair> pairs{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 2}, {2, 3}};
    require(std::ranges::is_permutation(result.pairs, pairs), "reference pair multiset");
    require(result.rows == std::vector<Group>{{7, 940, 4}, {9, 540, 2}}, "reference groups");

    const auto limited = execute(data, {101, 103, 1}, strategy);
    require(limited.selected == Ids{1, 2}, "custom timestamp range");
    require(limited.rows == std::vector<Group>{{7, 700, 3}}, "limit after aggregation");
    require(limited.pairs.empty(), "pair collection must be opt-in");
}

void empty_inputs(JoinStrategy strategy) {
    auto data = trades_small();
    for (auto begin : {110, 111}) {
        const auto result = execute(data, {begin, 110, 1}, strategy, true);
        require(result.rows.empty() && result.selected.empty() && result.offsets == Ids{0},
                "empty timestamp range");
    }
    data.labels = {};
    const auto empty_build = execute(data, {}, strategy, true);
    require(empty_build.rows.empty() && empty_build.pairs.empty() &&
            empty_build.offsets == Ids{0, 0, 0, 0, 0}, "empty labels");

    data = trades_small();
    data.trades = {};
    const auto empty_probe = execute(data, {}, strategy, true);
    require(empty_probe.rows.empty() && empty_probe.pairs.empty() &&
            empty_probe.counts.empty() && empty_probe.offsets == Ids{0}, "empty trades");
}

void sparse_offsets(JoinStrategy strategy) {
    // Repeated trade IDs require physical row positions to distinguish equal payloads.
    const Dataset data{
        {{7, 7, 7, 7, 7, 7}, {3, 0, 3, 3, -1, 3}, {100, 100, 100, 100, 100, 100},
         {1, 0, 1, 1, 5, 1}, {1, 1, 1, 1, 1, 1}},
        {{-1, 0, -1, 0, -1}, {8, 0, 8, 0, 8}}
    };
    const auto result = execute(data, {}, strategy, true);
    require(result.counts == Ids{0, 2, 0, 0, 3, 0}, "sparse counts");
    require(result.offsets == Ids{0, 0, 2, 2, 2, 5, 5}, "sparse offsets");
    const std::vector<Pair> pairs{{1, 1}, {1, 3}, {4, 0}, {4, 2}, {4, 4}};
    require(std::ranges::is_permutation(result.pairs, pairs), "owners across empty runs");
    require(result.rows == std::vector<Group>{{8, 15, 3}, {0, 0, 2}}, "zero-sum group");
}

void signed_order(JoinStrategy strategy) {
    constexpr auto low = std::numeric_limits<std::int32_t>::min();
    constexpr auto high = std::numeric_limits<std::int32_t>::max();
    constexpr auto min_sum = std::numeric_limits<std::int64_t>::min();
    const Dataset data{
        {{1, 2}, {low, high}, {100, 109}, {min_sum, 42}, {1, 1}},
        {{low, high, high, high}, {0, high, low, 1}}
    };
    const auto result = execute(data, {}, strategy);
    require(result.rows == std::vector<Group>{{low, 42, 1}, {1, 42, 1}, {high, 42, 1}, {0, min_sum, 1}},
            "signed turnover and portfolio ordering");
    require(execute(data, {100, 110, 1}, strategy).rows == std::vector<Group>{{low, 42, 1}},
            "deterministic tie at limit");
}

void arithmetic(JoinStrategy strategy) {
    constexpr auto max = std::numeric_limits<std::int64_t>::max();
    Dataset data{{{1, 2, 3}, {1, 1, 1}, {100, 101, 102}, {max, 1, -1}, {1, 1, 1}}, {{1}, {0}}};
    const auto query = [&] { return execute(data, {}, strategy); };
    // A transient sum outside int64 can return to range before the group is complete.
    require(query().rows == std::vector<Group>{{0, max, 3}}, "wide accumulation");
    data.trades.ts[2] = 110;
    expect_error<std::overflow_error>(query, "sum overflow");
    data.trades.qty[0] = 2;
    data.labels.symbol_id[0] = 2;
    expect_error<std::overflow_error>(query, "projection overflow on unmatched row");
    data.trades.ts[0] = 99;
    require(query().rows.empty(), "overflowing projection on excluded trade");

    // LIMIT cannot conceal an inexact aggregate in a lower-ranked portfolio.
    constexpr auto min = std::numeric_limits<std::int64_t>::min();
    const Dataset underflow{
        {{1, 2}, {1, 2}, {100, 100}, {min, 3}, {1, 1}},
        {{1, 1, 2}, {0, 0, 1}}
    };
    expect_error<std::overflow_error>([&] { return execute(underflow, {100, 110, 1}, strategy); },
                                      "negative overflow in duplicate group");
}

void invalid_inputs(JoinStrategy strategy) {
    auto data = trades_small();
    expect_error<std::invalid_argument>([&] { return execute(data, {100, 110, 0}, strategy); },
                                        "zero limit");
    data.labels.portfolio_id.pop_back();
    expect_error<std::invalid_argument>([&] { return execute(data, {}, strategy); },
                                        "inconsistent column lengths");
}
} // namespace

int main() {
    for (auto strategy : {JoinStrategy::NestedLoop, JoinStrategy::Indexed}) {
        try {
            reference_query(strategy);
            empty_inputs(strategy);
            sparse_offsets(strategy);
            signed_order(strategy);
            arithmetic(strategy);
            invalid_inputs(strategy);
        } catch (const std::exception& e) {
            std::cerr << (strategy == JoinStrategy::Indexed ? "indexed" : "nested")
                      << " failed: " << e.what() << '\n';
            return 1;
        }
    }
}
