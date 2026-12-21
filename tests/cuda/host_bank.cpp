#include "../../src/cuda/analytics/host_bank.hpp"
#include "../../src/cuda/analytics/host_rank.hpp"

#include <algorithm>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace warpdb;
using namespace warpdb::analytics;
using Word = std::uint64_t;

void require(bool valid) {
    if (!valid) throw std::runtime_error("bank mismatch");
}

template<class Fn>
void reject(Fn fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("bad bank input accepted");
}

Tape repeated(unsigned rows, unsigned labels, bool high) {
    Dataset data;
    auto& [t, l] = data;
    t.trade_id.resize(rows);
    t.symbol_id.assign(rows, 0);
    t.ts.assign(rows, 109);
    t.price_ticks.assign(rows, high ? 1048575 : 0);
    t.qty.assign(rows, 4095);
    l.symbol_id.assign(labels, 0);
    l.portfolio_id.assign(labels, 256);
    return Tape(std::move(data), 1, 257);
}

void boundaries() {
    auto first = prepare_host_rank(repeated(1, 262144, false), true);
    auto last = prepare_host_rank(repeated(1, 262143, false), false);
    auto packed = prepare_packed_rank(repeated(1, 1, true), true);
    Prepared* inputs[] = {first.get(), last.get()};
    reject([&] { prepare_bank(inputs, 0); });
    reject([&] { prepare_bank(inputs, 9); });
    reject([&] { prepare_bank(nullptr, 1); });
    {
        auto plan = prepare_bank(inputs, 2, true);
        std::vector<Word> output(257);
        reject([&] { plan->execute(output.data(), 257 * sizeof(Word) - 1); });
        require(plan->execute(output.data(), 257 * sizeof(Word)) == 257);
        require(output.back() == (Word{524287} << 45));
    }
    for (auto* bad : {packed.get(), first.get(), static_cast<Prepared*>(nullptr)}) {
        inputs[1] = bad;
        reject([&] { prepare_bank(inputs, 2); });
    }
    auto other = prepare_host_rank(Tape({{{0}, {0}, {100}, {1}, {1}}, {{0}, {0}}}, 1, 1), true);
    inputs[1] = other.get();
    reject([&] { prepare_bank(inputs, 2); });
}

void overflow(unsigned rows, unsigned labels, bool high, bool packed) {
    auto a = prepare_host_rank(repeated(rows, labels, high), false);
    auto b = prepare_host_rank(repeated(rows, labels, high), true);
    Prepared* inputs[] = {a.get(), b.get()};
    auto bank = prepare_bank(inputs, 2, packed);
    std::vector<Word> output(514, 42);
    try {
        bank->execute(output.data(), output.size() * sizeof(Word));
    } catch (const std::overflow_error&) {
        require(std::all_of(output.begin(), output.end(), [](Word value) { return value == 42; }));
        return;
    }
    throw std::runtime_error("bank overflow accepted");
}

void compare(unsigned seed, unsigned groups, unsigned count) {
    std::mt19937 rng(seed);
    std::vector<Plan> plans;
    std::vector<Prepared*> sources;
    std::vector<Word> expected(2 * groups);
    for (unsigned rank = 0; rank < count; ++rank) {
        Dataset data;
        auto& [t, l] = data;
        for (int id = 0; id < 4; ++id) {
            for (int j = 0; j < 3; ++j) {
                l.symbol_id.push_back(id);
                l.portfolio_id.push_back(static_cast<int>(rng() % groups));
            }
        }
        for (int i = 0; i < 257; ++i) {
            t.trade_id.push_back(i);
            t.symbol_id.push_back(static_cast<int>(rng() % 4));
            t.qty.push_back(static_cast<int>(rng() % 1024));
            t.price_ticks.push_back(rng() % 256);
            t.ts.push_back(95 + static_cast<int>(rng() % 20));
            if (t.ts.back() < 100 || t.ts.back() >= 110) continue;
            for (unsigned j = 0; j < l.size(); ++j) {
                if (l.symbol_id[j] != t.symbol_id.back()) continue;
                const auto group = static_cast<unsigned>(l.portfolio_id[j]);
                expected[group] += static_cast<Word>(t.qty.back() * t.price_ticks.back());
                ++expected[groups + group];
            }
        }
        plans.push_back(prepare_host_rank(Tape(std::move(data), 4, groups), (rank + seed) % 2 != 0));
        sources.push_back(plans.back().get());
    }
    for (bool packed : {false, true}) {
        auto plan = prepare_bank(sources.data(), count, packed);
        std::vector<Word> output(packed ? groups : 2 * groups);
        for (int run = 0; run < 2; ++run) {
            require(plan->execute(output.data(), output.size() * sizeof(Word)) == static_cast<int>(groups));
            for (unsigned i = 0; i < groups; ++i) {
                require((packed ? output[i] & ((Word{1} << 45) - 1) : output[i]) == expected[i]);
                require((packed ? output[i] >> 45 : output[groups + i]) == expected[groups + i]);
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc > 1 && !quick) return 1;
    try {
        boundaries();
        // Each rank fits its own bounds. Only the combined result overflows.
        overflow(1, 262144, false, true);
        overflow(1, 5000, true, true);
        overflow(40000, 30000, true, false);
        compare(42, 4096, 8);
        for (unsigned i = 0; i < (quick ? 1u : 64u); ++i) compare(i, i + 1, i % 8 + 1);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
