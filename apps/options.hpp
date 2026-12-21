#pragma once

#include "engine/cpu.hpp"
#include "engine/fixtures.hpp"
#include <charconv>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace {
using namespace warpdb;

struct Options {
    std::string_view fixture = "trades-small";
    std::optional<Distribution> distribution;
    std::optional<std::uint64_t> seed;
    TurnoverPlan plan;
    std::string_view backend = "cpu";
    std::optional<std::string_view> policy;
    std::optional<unsigned> workers;
    std::optional<unsigned> tile_size;
    std::optional<std::size_t> budget_bytes;
    std::optional<std::string> stats;
    bool stream = false;
    bool verify = false;
};

template <typename T>
T number(std::string_view text) {
    T result;
    const auto end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, result);
    if (error != std::errc{} || ptr != end) {
        throw std::invalid_argument("expected integer, got " + std::string(text));
    }
    return result;
}

Distribution distribution(std::string_view text) {
    if (text == "uniform") return Distribution::Uniform;
    if (text == "concentrated") return Distribution::Concentrated;
    if (text == "single-key") return Distribution::SingleKey;
    throw std::invalid_argument("expected uniform, concentrated or single-key");
}

Options parse(int argc, char** argv) {
    Options options;
    std::set<std::string_view> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        // Do not let a later flag silently override a forced configuration.
        if (!seen.insert(key).second) {
            throw std::invalid_argument("duplicate option " + std::string(key));
        }
        if (key == "--stream") {
            options.stream = true;
            continue;
        }
        if (key == "--verify") {
            options.verify = true;
            continue;
        }
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + std::string(key));
        const std::string_view value = argv[++i];
        if (key == "--fixture") options.fixture = value;
        else if (key == "--distribution") options.distribution = distribution(value);
        else if (key == "--shuffle-seed") options.seed = number<std::uint64_t>(value);
        else if (key == "--stats-json") options.stats = value;
        else if (key == "--begin") options.plan.begin = number<std::int64_t>(value);
        else if (key == "--end") options.plan.end = number<std::int64_t>(value);
        else if (key == "--limit") options.plan.limit = number<std::uint64_t>(value);
        else if (key == "--backend") options.backend = value;
        else if (key == "--policy") options.policy = value;
        else if (key == "--workers") options.workers = number<unsigned>(value);
        else if (key == "--tile-size") options.tile_size = number<unsigned>(value);
        else if (key == "--device-budget-bytes") options.budget_bytes = number<std::size_t>(value);
        else throw std::invalid_argument("unknown option " + std::string(key));
    }
    if (options.fixture != "trades-small" && options.fixture != "join-skew") {
        throw std::invalid_argument("expected trades-small or join-skew");
    }
    if (options.fixture == "trades-small" && (options.seed || options.distribution)) {
        throw std::invalid_argument("distribution and shuffle seed require join-skew");
    }
    if (options.backend == "cpu" && (options.verify || options.budget_bytes || options.policy ||
                                     options.workers || options.tile_size)) {
        throw std::invalid_argument("verification and GPU settings require a GPU backend");
    }
    if (options.stream && !options.budget_bytes.value_or(0)) {
        throw std::invalid_argument("streaming requires a positive device budget");
    }
    if (options.backend == "all" && (options.stats || options.stream)) {
        throw std::invalid_argument("streaming and execution statistics require a single backend");
    }
    return options;
}

} // namespace
