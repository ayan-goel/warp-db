#include "../../src/cuda/analytics/fast_tape.hpp"
#include "../../src/cuda/analytics/fast_tape_pack.hpp"

#include <array>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace warpdb;

void require(bool ok) {
    if (!ok) throw std::runtime_error("fast tape mismatch");
}

void compare(const Tape& tape, bool resident, bool repeat = false) {
    const auto expected = execute(tape.data(), {}, JoinStrategy::NestedLoop).rows;
    analytics::FastTape plan(tape, resident);
    std::array<Group, 10> rows{};
    const auto n = plan.execute(rows.data(), sizeof(rows));
    require(static_cast<std::size_t>(n) == expected.size());
    require(std::equal(expected.begin(), expected.end(), rows.begin()));
    if (repeat) {
        // A rank can enqueue several rounds before host synchronization.
        // Reuse must reset every count and protect the previous upload.
        plan.enqueue();
        plan.enqueue();
        require(plan.finish(rows.data()) == n && std::equal(expected.begin(), expected.end(), rows.begin()));
        try {
            plan.execute(rows.data(), sizeof(Group));
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("short output accepted");
    }
}

void round_trip() {
    Dataset data;
    data.trades = {{0, 1}, {65535, 0}, {-65435, 100}, {1048575, 0}, {4095, 0}};
    data.labels = {{1, 65535}, {65535, 0}};
    const Tape tape(std::move(data), 65536, 65536);
    std::array<analytics::fast::Word, 2> t{};
    std::array<unsigned, 2> l{};
    const auto shape = analytics::fast::shape(tape);
    analytics::fast::pack(tape, shape, t.data(), l.data());
    require(shape.epoch == -65435 && shape.bytes() == 24);
    require(t[0] == 0x0000ffffffffffffull && t[1] == 0xffff000000000000ull);
    require(l[0] == 0xffff0001u && l[1] == 65535);
}

void boundaries() {
    Dataset data;
    data.trades = {{0, 1, 2, 3}, {65535, 65535, 0, 1}, {100, 109, 110, 99},
                   {1048575, 1048575, 1, 1}, {4095, 4095, 1, 1}};
    // Include duplicate labels and ties across multiple top-ten passes.
    for (int key = 65535; key >= 0; key -= 1024) {
        data.labels.symbol_id.push_back(65535);
        data.labels.portfolio_id.push_back(key);
    }
    data.labels.symbol_id.push_back(65535);
    data.labels.portfolio_id.push_back(65535);
    compare(Tape(data, 65536, 65536), false, true);
    data.trades.price_ticks.assign(4, 0);
    compare(Tape(data, 65536, 65536), true, true);
    data.trades.ts.assign(4, 110);
    compare(Tape(data, 65536, 65536), false);
}

void invalid() {
    Dataset data;
    data.trades = {{0, 1}, {0, 0}, {0, 0}, {1, 1}, {1, 1}};
    data.labels = {{0}, {0}};
    auto reject = [&] {
        try {
            auto plan = analytics::prepare_fast_tape(Tape(data, 1, 1), false);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("lossy input accepted");
    };
    data.trades.price_ticks[0] = 1 << 20;
    reject();
    data.trades.price_ticks[0] = 1;
    data.trades.qty[0] = 4096;
    reject();
    data.trades.qty[0] = 1;
    data.trades.ts = {INT64_MIN, INT64_MAX};
    reject();
}

Tape sample(unsigned seed, unsigned n, unsigned labels) {
    Dataset data;
    auto& [t, l] = data;
    std::mt19937 rng(seed);
    for (unsigned i = 0; i < n; ++i) {
        t.trade_id.push_back(i);
        t.symbol_id.push_back(static_cast<int>(rng() % 31));
        t.ts.push_back(95 + static_cast<int>(rng() % 20));
        t.price_ticks.push_back(rng() % 1048576);
        t.qty.push_back(static_cast<int>(rng() % 4096));
    }
    for (unsigned i = 0; i < labels; ++i) {
        l.symbol_id.push_back(static_cast<int>(rng() % 31));
        l.portfolio_id.push_back(static_cast<int>(rng() % 257));
    }
    return Tape(std::move(data), 31, 257);
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc > 1 && !quick) return 1;
    unsigned seed = 0;
    try {
        round_trip();
        boundaries();
        invalid();
        if (!quick) compare(sample(42, (1u << 18) + 3, 4), false, true);
        for (; seed < (quick ? 3u : 1000u); ++seed) {
            compare(sample(seed, 1 + seed % 300, 1 + seed % 100), seed % 2 != 0);
        }
    } catch (const std::exception& e) {
        std::cerr << "fast tape seed=" << seed << " " << e.what() << '\n';
        return 1;
    }
}
