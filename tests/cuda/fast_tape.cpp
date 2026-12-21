#include "../../src/cuda/analytics/fast_tape.hpp"
#include "../../src/cuda/analytics/fast_tape_delta.hpp"

#include <array>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace warpdb;

void require(bool ok) {
    if (!ok) throw std::runtime_error("fast tape mismatch");
}

void compare(const Tape& tape, bool resident, bool repeat = false, bool grouped = false) {
    const auto expected = execute(tape.data(), {}, JoinStrategy::NestedLoop).rows;
    analytics::FastTape plan(tape, resident, grouped);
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

void grouped_runs() {
    Dataset data;
    auto& [t, l] = data;
    constexpr std::array sizes{0, 1, 64, 65, 256, 257, 4097};
    for (unsigned i = 0; i < 4097; ++i) {
        for (unsigned key = 0; key < sizes.size(); ++key) {
            if (static_cast<int>(i) >= sizes[key]) continue;
            t.trade_id.push_back(static_cast<int>(t.size()));
            t.symbol_id.push_back(static_cast<int>(key));
            t.ts.push_back(i % 3 == 1 ? 110 : 100);
            t.price_ticks.push_back(1048575);
            t.qty.push_back(4095);
        }
    }
    l = {{0, 1, 2, 3, 4, 5, 6, 6}, {0, 1, 2, 3, 4, 5, 6, 6}};
    const Tape tape(std::move(data), sizes.size(), sizes.size());
    compare(tape, true, true, true);
    try {
        auto plan = analytics::prepare_grouped_tape(tape, false);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("grouped pinned trades accepted");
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
void delta_case(unsigned seed, unsigned n, unsigned fanout, bool fallback) {
    Dataset data;
    auto& [t, l] = data;
    std::mt19937 rng(seed);
    constexpr unsigned symbols = 5;
    for (unsigned i = 0; i < n; ++i) {
        const int id = static_cast<int>(i % symbols);
        t.trade_id.push_back(i);
        t.symbol_id.push_back(id);
        t.ts.push_back(78 + static_cast<int>(rng() % 32));
        t.price_ticks.push_back(id * 1000 + static_cast<int>(rng() % 256));
        t.qty.push_back(static_cast<int>(rng() % 1024));
    }
    for (unsigned i = 0; i < symbols * fanout; ++i) {
        l.symbol_id.push_back(static_cast<int>(i / fanout));
        l.portfolio_id.push_back(static_cast<int>(rng() % 3));
    }
    // Exercise a 255-tick delta and all-ones quantity and time fields.
    t.ts[0] = 78;
    t.price_ticks[0] = 0;
    t.ts[5] = 109;
    t.price_ticks[5] = 255;
    t.qty[5] = 1023;
    if (fallback) {
        switch (seed % 4) {
        case 0: t.price_ticks.back() = 1000000; break;
        case 1: t.ts.back() = 110; break;
        case 2: t.qty.back() = 1024; break;
        default: std::swap(l.symbol_id.front(), l.symbol_id.back());
        }
    }
    Tape tape(std::move(data), symbols, 3);
    const auto s = analytics::fast::shape(tape);
    std::vector<analytics::fast::Word> trades(n);
    std::vector<unsigned> labels(s.labels);
    const auto chosen = analytics::fast::delta_pack(tape, s, trades.data(), labels.data());
    require(chosen == (fallback ? 0u : fanout));
    compare(tape, false, seed == 0);
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc > 1 && !quick) return 1;
    unsigned seed = 0;
    try {
        round_trip();
        boundaries();
        grouped_runs();
        invalid();
        if (!quick) {
            compare(sample(42, (1u << 18) + 3, 4), false, true);
            for (bool fallback : {false, true}) delta_case(0, (1u << 18) + 3, 1, fallback);
        }
        for (; seed < (quick ? 4u : 1000u); ++seed) {
            for (bool fallback : {false, true}) delta_case(seed, 9 + seed % 300, 1 + seed % 8, fallback);
            const auto tape = sample(seed, 1 + seed % 300, 1 + seed % 100);
            compare(tape, seed % 2 != 0);
            compare(tape, true, false, true);
        }
    } catch (const std::exception& e) {
        std::cerr << "fast tape seed=" << seed << " " << e.what() << '\n';
        return 1;
    }
}
