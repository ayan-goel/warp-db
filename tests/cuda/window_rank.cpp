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
constexpr Word guard = 0xabc0123456789defull;

void require(bool ok) {
    if (!ok) throw std::runtime_error("window rank mismatch");
}

std::vector<Word> reference(const Tape& tape) {
    const auto& [t, l] = tape.data();
    const auto groups = tape.portfolios();
    std::vector<Word> result(2 * groups);
    // Evaluate the predicate on the original rows. Each physical label
    // contributes a match even when price or quantity is zero.
    for (unsigned i = 0; i < t.size(); ++i) {
        if (t.ts[i] < 100 || t.ts[i] >= 110) continue;
        for (unsigned j = 0; j < l.size(); ++j) {
            if (t.symbol_id[i] != l.symbol_id[j]) continue;
            const auto id = static_cast<unsigned>(l.portfolio_id[j]);
            result[id] += static_cast<Word>(t.price_ticks[i] * t.qty[i]);
            ++result[groups + id];
        }
    }
    return result;
}

void compare(Prepared& plan, unsigned groups, const std::vector<Word>& expected) {
    std::vector<Word> out(expected.size() + 1, guard);
    const auto bytes = expected.size() * sizeof(Word);
    try {
        plan.execute(out.data(), bytes - 1);
        throw std::runtime_error("short output accepted");
    } catch (const std::invalid_argument&) {
        require(std::all_of(out.begin(), out.end(), [](Word x) { return x == guard; }));
    }
    for (int repeat = 0; repeat < 2; ++repeat) {
        std::fill(out.begin(), out.end(), guard);
        require(plan.execute(out.data(), bytes) == static_cast<int>(groups));
        require(out.back() == guard && std::equal(expected.begin(), expected.end(), out.begin()));
    }
}

void check(const Tape& tape, unsigned mode) {
    auto plan = prepare_window_rank(tape, mode & 1u, mode & 2u, mode & 4u);
    compare(*plan, tape.portfolios(), reference(tape));
}

void limits() {
    Dataset data;
    data.trades = {{0}, {65535}, {109}, {1048575}, {1023}};
    for (int id = 0; id < 65536; ++id) {
        data.labels.symbol_id.push_back(id);
        data.labels.portfolio_id.push_back(id);
    }
    check(Tape(data, 65536, 65536), 6);
    data.trades.qty[0] = 1024;
    data.trades.ts[0] = 110;
    // Pruning does not relax the lossless domain for an excluded bucket.
    try {
        prepare_window_rank(Tape(std::move(data), 65536, 65536), false, true, true);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("out-of-range quantity accepted");
}

Tape tails() {
    Dataset data;
    auto& [t, l] = data;
    // Exercise partial words, warp boundaries, split segments, ties,
    // and the maximum delta under both the minimum and maximum base.
    int symbol = 0;
    for (int n : {1, 2, 3, 31, 32, 33, 95, 96, 97, 127, 128, 129, 767, 768, 769, 1537}) {
        for (int i = 0; i < n; ++i) {
            t.trade_id.push_back(i);
            t.symbol_id.push_back(symbol);
            t.ts.push_back(i % 2 ? 109 : 100);
            t.price_ticks.push_back((symbol % 2 ? 1048448 : 0) + (i % 2 ? 127 : 0));
            t.qty.push_back(i % 3 ? 1023 : 0);
        }
        for (int id : {0, 0, symbol + 1, 255, 256}) {
            l.symbol_id.push_back(symbol);
            l.portfolio_id.push_back(id);
        }
        ++symbol;
    }
    return Tape(std::move(data), static_cast<unsigned>(symbol), 257);
}

Tape sample(unsigned seed) {
    Dataset data;
    auto& [t, l] = data;
    std::mt19937 rng(seed);
    const auto fanout = 1 + rng() % 17;
    for (int id = 0; id < 7; ++id) {
        for (unsigned j = 0; j < fanout; ++j) {
            l.symbol_id.push_back(id);
            l.portfolio_id.push_back(static_cast<int>(rng() % 19));
        }
    }
    for (unsigned i = 0; i < 1 + seed % 257; ++i) {
        t.trade_id.push_back(i);
        t.symbol_id.push_back(static_cast<int>(rng() % 7));
        const auto ts = 90 + static_cast<int>(rng() % 40);
        t.ts.push_back(ts);
        t.price_ticks.push_back(10000 * (ts / 10) + static_cast<int>(rng() % 128));
        t.qty.push_back(static_cast<int>(rng() % 1024));
    }
    return Tape(std::move(data), 7, 19);
}

void mixed() {
    const auto tape = sample(123);
    auto window = prepare_window_rank(tape, false, true, true);
    auto legacy = prepare_host_rank(tape, true);
    auto resident = prepare_window_rank(tape, true, false, false);
    Prepared* sources[] = {window.get(), legacy.get(), resident.get()};
    auto expected = reference(tape);
    for (auto& value : expected) value *= 3;
    compare(*prepare_bank(sources, 3), 19, expected);
    for (unsigned i = 0; i < 19; ++i) expected[i] |= expected[19 + i] << 45;
    expected.resize(19);
    compare(*prepare_bank(sources, 3, true), 19, expected);
}

void overflow(bool high) {
    Dataset data;
    auto& [t, l] = data;
    // Each source fits. Only the combined amount or count exceeds its
    // field width, and neither failure may publish a truncated answer.
    const unsigned n = high ? 33 : 512;
    t.trade_id.resize(n);
    t.symbol_id.assign(n, 0);
    t.ts.assign(n, 109);
    t.qty.assign(n, 1023);
    t.price_ticks.assign(n, high ? 1048575 : 0);
    l.symbol_id.assign(512, 0);
    l.portfolio_id.assign(512, 256);
    Tape tape(std::move(data), 1, 257);
    auto first = prepare_window_rank(tape, false, true, true);
    auto last = prepare_window_rank(tape, true, false, false);
    Prepared* sources[] = {first.get(), last.get()};
    auto expected = reference(tape);
    for (auto& value : expected) value *= 2;
    compare(*prepare_bank(sources, 2), 257, expected);
    std::vector<Word> out(257, guard);
    try {
        prepare_bank(sources, 2, true)->execute(out.data(), out.size() * sizeof(Word));
    } catch (const std::overflow_error&) {
        require(std::all_of(out.begin(), out.end(), [](Word value) { return value == guard; }));
        return;
    }
    throw std::runtime_error("packed bank overflow accepted");
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc > 1 && !quick) return 1;
    unsigned seed = 0;
    try {
        const Tape absent({{{0,1,2,3}, {0,0,0,0}, {90,99,110,129}, {1,2,3,4}, {1,1,1,1}},
                           {{0}, {0}}}, 1, 1);
        const auto runs = tails();
        for (unsigned mode = 0; mode < 8; ++mode) {
            check(absent, mode);
            check(runs, mode);
        }
        limits();
        mixed();
        overflow(false);
        overflow(true);
        for (; seed < (quick ? 8u : 1000u); ++seed) check(sample(seed), seed % 8);
    } catch (const std::exception& e) {
        std::cerr << "window rank seed=" << seed << " " << e.what() << '\n';
        return 1;
    }
}
