#include "engine/cpu.hpp"
#include "engine/fixtures.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace warpdb;

void check(Distribution distribution, std::int32_t active_symbols,
           std::uint64_t fanout, std::optional<std::uint64_t> seed) {
    const auto data = join_skew(distribution, seed);
    const auto result = execute(data);
    const auto n = data.trades.size();
    if (result.selected.size() != n || result.counts.size() != n ||
        result.offsets.size() != n + 1 || result.offsets.front() != 0) {
        throw std::runtime_error("E1 trace shape or initial sentinel");
    }

    // Identical grouped answers can hide a broken skew generator. Verify each
    // probe's share of the work independently of its shuffled input position.
    for (std::uint64_t i = 0; i < n; ++i) {
        const auto expected = data.trades.symbol_id[i] < active_symbols ? fanout : 0;
        if (result.selected[i] != i || result.counts[i] != expected ||
            result.offsets[i + 1] != result.offsets[i] + expected) {
            throw std::runtime_error("E1 probe ownership mismatch at " + std::to_string(i));
        }
    }
    if (result.offsets.back() != 1'048'576 || !result.pairs.empty()) {
        throw std::runtime_error("E1 match count or unexpected materialization");
    }
}

} // namespace

int main() {
    try {
        for (auto seed : {std::optional<std::uint64_t>{}, std::optional<std::uint64_t>{42}}) {
            check(Distribution::Uniform, 65'536, 16, seed);
            check(Distribution::Concentrated, 1'024, 1'024, seed);
            check(Distribution::SingleKey, 1, 1'048'576, seed);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
