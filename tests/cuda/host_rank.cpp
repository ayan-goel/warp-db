#include "../../src/cuda/analytics/host_rank.hpp"

#include <algorithm>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace warpdb;
using Word = std::uint64_t;
constexpr Word canary = 0xfedcba9876543210ull;

void require(bool valid) {
    if (!valid) throw std::runtime_error("host rank mismatch");
}

std::vector<Word> oracle(const Tape& tape) {
    const auto& [trades, labels] = tape.data();
    const auto groups = tape.portfolios();
    std::vector<Word> result(2 * groups);
    // Evaluate the original join without the GPU's per-symbol grouping.
    // The oracle retains every duplicate and every zero-turnover match.
    for (std::size_t i = 0; i < trades.size(); ++i) {
        if (trades.ts[i] < 100 || trades.ts[i] >= 110) continue;
        for (std::size_t j = 0; j < labels.size(); ++j) {
            if (labels.symbol_id[j] != trades.symbol_id[i]) continue;
            const auto id = static_cast<unsigned>(labels.portfolio_id[j]);
            result[id] += static_cast<Word>(trades.price_ticks[i]) * static_cast<Word>(trades.qty[i]);
            ++result[groups + id];
        }
    }
    return result;
}

void compare(const Tape& tape, bool resident, bool packed, bool reject = false) {
    const auto groups = tape.portfolios();
    const auto expected = oracle(tape);
    auto plan = packed ? analytics::prepare_packed_rank(tape, resident)
                       : analytics::prepare_host_rank(tape, resident);
    const unsigned words = packed ? groups : 2 * groups;
    const auto bytes = words * sizeof(Word);
    std::vector<Word> out(words + 1, canary);
    try {
        plan->execute(out.data(), bytes - 1);
        require(false);
    } catch (const std::invalid_argument&) {
    }
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
        std::fill(out.begin(), out.end(), canary);
        try {
            const int count = plan->execute(out.data(), bytes);
            require(!reject && count == static_cast<int>(groups) && out.back() == canary);
        } catch (const std::overflow_error&) {
            require(reject && std::all_of(out.begin(), out.end(), [](Word w) { return w == canary; }));
            continue;
        }
        for (unsigned id = 0; id < groups; ++id) {
            const Word sum = packed ? out[id] & ((Word{1} << 48) - 1) : out[id];
            const Word matches = packed ? out[id] >> 48 : out[groups + id];
            require(sum == expected[id] && matches == expected[groups + id]);
        }
    }
}

Tape repeated(unsigned count, bool high) {
    Dataset data;
    data.trades = {{0}, {0}, {109}, {high ? 1048575 : 0}, {4095}};
    data.labels.symbol_id.assign(count, 0);
    // The last slot in a partial block must still participate in overflow checks.
    data.labels.portfolio_id.assign(count, 256);
    return Tape(std::move(data), 1, 257);
}

void boundaries() {
    Dataset data;
    data.trades = {{0, 1, 2, 3}, {0, 1, 0, 1}, {100, 109, 99, 110}, {0, 7, 1, 1}, {1, 3, 3, 1}};
    data.labels = {{0, 0, 1, 1}, {4095, 4095, 0, 1}};
    Tape shard(std::move(data), 2, 4096);
    for (bool resident : {false, true}) {
        compare(shard, resident, false);
        compare(shard, resident, true);
        compare(repeated(65535, true), resident, true);
        compare(repeated(65536, false), resident, true, true);
        compare(repeated(70000, true), resident, true, true);
        compare(repeated(70000, true), resident, false);
    }
}

Tape sample(unsigned seed) {
    Dataset data;
    auto& [trades, labels] = data;
    std::mt19937 rng(seed);
    for (unsigned i = 0; i < 1 + seed % 300; ++i) {
        trades.trade_id.push_back(i);
        trades.symbol_id.push_back(static_cast<int>(rng() % 7));
        trades.ts.push_back(95 + static_cast<int>(rng() % 20));
        trades.price_ticks.push_back(rng() % 256);
        trades.qty.push_back(static_cast<int>(rng() % 1024));
    }
    for (int id = 0; id < 7; ++id) {
        for (unsigned j = 0; j < 4; ++j) {
            labels.symbol_id.push_back(id);
            labels.portfolio_id.push_back(static_cast<int>(rng() % 19));
        }
    }
    return Tape(std::move(data), 7, 19);
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc > 1 && !quick) return 1;
    unsigned seed = 0;
    try {
        boundaries();
        for (; seed < (quick ? 4u : 1000u); ++seed) {
            compare(sample(seed), seed % 2 != 0, seed % 4 >= 2);
        }
    } catch (const std::exception& error) {
        std::cerr << "host rank seed=" << seed << " " << error.what() << '\n';
        return 1;
    }
}
