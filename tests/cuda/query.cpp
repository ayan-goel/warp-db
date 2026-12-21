#include "engine/fixtures.hpp"
#include "engine/gpu.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace warpdb;

void compare_trace(const QueryResult& actual, const QueryResult& expected) {
    if (actual.selected != expected.selected) throw std::runtime_error("selected rows");
    if (actual.counts != expected.counts) throw std::runtime_error("probe fanout");
    if (actual.offsets != expected.offsets) throw std::runtime_error("exclusive offsets");
    if (actual.rows != expected.rows) throw std::runtime_error("ordered groups");
}

void compare(const Dataset& data, const TurnoverPlan& plan, GpuOptions options) {
    options.diagnostics = true;
    const auto expected = execute(data, plan, JoinStrategy::NestedLoop, true);
    const auto actual = execute_gpu(data, plan, options);
    compare_trace(actual, expected);
    // SQL bag semantics preserve multiplicity but do not prescribe pair order.
    if (!std::ranges::is_permutation(actual.pairs, expected.pairs)) {
        throw std::runtime_error("physical join pair multiset");
    }
}

template <class Error>
void expect_error(auto query, const char* message) {
    try {
        query();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void edge_cases(GpuOptions options, bool quick) {
    const auto fixture = trades_small();
    options.tile_size = 3;
    compare(fixture, {}, options);

    // Leading, interior and trailing empty runs surround duplicate matches.
    // A width of three splits the second run and leaves a partial tile.
    constexpr auto low = std::numeric_limits<std::int32_t>::min();
    constexpr auto high = std::numeric_limits<std::int32_t>::max();
    const Dataset sparse{
        {{1, 1, 1, 1, 1, 1}, {0, low, 0, 0, high, 0}, {100, 100, 100, 100, 100, 100},
         {1, 0, 3, 4, -7, 6}, {1, 1, 1, 1, 2, 1}},
        {{high, low, high, low, high}, {low, high, 0, high, low}}
    };
    compare(sparse, {}, options);
    if (quick) return;

    const auto plain = execute_gpu(fixture, {}, options);
    if (plain.rows != execute(fixture).rows || !plain.selected.empty() ||
        !plain.counts.empty() || !plain.offsets.empty() || !plain.pairs.empty()) {
        throw std::runtime_error("non-diagnostic result");
    }
    compare(fixture, {101, 103, 1}, options);
    compare(fixture, {110, 110, 1}, options);
    compare({fixture.trades, {}}, {}, options);
    compare({{}, fixture.labels}, {}, options);

    Dataset bounded{{{1}, {7}, {100}, {1}, {1}}, {{7}, {0}}};
    for (auto value : {std::numeric_limits<std::int64_t>::max(),
                       std::numeric_limits<std::int64_t>::min()}) {
        bounded.trades.price_ticks[0] = value;
        compare(bounded, {}, options);
        auto repeated = bounded;
        repeated.labels = {{7, 7}, {0, 0}};
        expect_error<std::overflow_error>([&] { return execute_gpu(repeated, {}, options); },
                                          "accepted overflowing group");
    }
    options.tile_size = 0;
    expect_error<std::invalid_argument>([&] { return execute_gpu(fixture, {}, options); },
                                        "accepted zero tile size");
}

void randomized(std::uint64_t seed, GpuOptions options) {
    // Reset per plan so a printed seed replays the same input in either mode.
    std::mt19937_64 rng(seed);
    auto draw = [&](unsigned n) { return static_cast<std::int32_t>(rng() % n); };
    Dataset data;
    auto& [trades, labels] = data;
    const auto probes = draw(48) + 1;
    const auto build = draw(32) + 1;
    for (int i = 0; i < probes; ++i) {
        trades.trade_id.push_back(draw(5));
        trades.symbol_id.push_back(draw(9) - 4);
        trades.ts.push_back(95 + draw(20));
        trades.price_ticks.push_back(draw(201) - 100);
        trades.qty.push_back(draw(11) - 5);
    }
    for (int i = 0; i < build; ++i) {
        labels.symbol_id.push_back(draw(9) - 4);
        labels.portfolio_id.push_back(draw(13) - 6);
    }
    options.tile_size = 1 + static_cast<unsigned>(rng() % 37);
    compare(data, {95 + draw(6), 105 + draw(11), 1 + rng() % 13}, options);
}

void skew(Distribution distribution, std::optional<std::uint64_t> seed, GpuOptions options) {
    const auto data = join_skew(distribution, seed);
    // Compare every group, including those hidden by the benchmark's top-ten limit.
    // Indexed CPU execution avoids a quadratic nested loop at full E1 scale.
    const TurnoverPlan plan{100, 110, 1024};
    options.diagnostics = true;
    const auto actual = execute_gpu(data, plan, options);
    compare_trace(actual, execute(data, plan, JoinStrategy::Indexed));
    if (actual.rows.size() != 1024 || actual.pairs.size() != 1'048'576) {
        throw std::runtime_error("E1 cardinality");
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) {
        std::cerr << "usage: " << argv[0] << " [--quick]\n";
        return 1;
    }
    struct Configuration {
        const char* name;
        Mode mode;
        unsigned workers;
    };
    // A single persistent block must finish the entire workload without sibling progress.
    constexpr Configuration cases[] = {
        {"rows", Mode::Rows, 0}, {"tiles", Mode::Tiles, 0}, {"graph", Mode::Graph, 0},
        {"grid-stride", Mode::GridStride, 0}, {"persistent", Mode::Persistent, 0},
        {"persistent-one", Mode::Persistent, 1}, {"tasks", Mode::Tasks, 0},
    };
    for (auto [name, mode, workers] : cases) {
        GpuOptions options;
        options.mode = mode;
        options.workers = workers;
        std::string scenario = "fixed";
        try {
            edge_cases(options, quick);
            if (quick) continue;
            for (std::uint64_t seed = 0; seed < 100; ++seed) {
                scenario = "random seed=" + std::to_string(seed);
                randomized(seed, options);
            }
            for (auto distribution : {Distribution::Uniform, Distribution::Concentrated,
                                      Distribution::SingleKey}) {
                for (auto seed : {std::optional<std::uint64_t>{}, std::optional<std::uint64_t>{42}}) {
                    scenario = "E1 distribution=" + std::to_string(static_cast<int>(distribution)) +
                               (seed ? " seed=42" : " ordered");
                    skew(distribution, seed, options);
                }
            }
        } catch (const std::exception& e) {
            std::cerr << "device=0 query=turnover mode=" << name
                      << " case=" << scenario << " error=" << e.what() << '\n';
            return 1;
        }
    }
}
