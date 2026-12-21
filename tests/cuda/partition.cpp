#include "engine/partition.hpp"

#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace {
using namespace warpdb;

auto row(const Trades& t, std::size_t i) {
    return std::tie(t.trade_id[i], t.symbol_id[i], t.ts[i], t.price_ticks[i], t.qty[i]);
}

auto row(const Labels& l, std::size_t i) {
    return std::tie(l.symbol_id[i], l.portfolio_id[i]);
}

template <class Table>
void compare(const Table& input, const Table& first, const Table& second) {
    if (first.size() + second.size() != input.size()) throw std::runtime_error("row conservation");
    std::size_t next[2]{};
    for (std::size_t i = 0; i < input.size(); ++i) {
        // For two ranks, XOR with an even seed and multiplication by an odd
        // constant preserve parity. Check ownership independently of the hash code.
        const auto rank = static_cast<std::uint32_t>(input.symbol_id[i]) & 1u;
        const auto& output = rank ? second : first;
        const auto j = next[rank]++;
        if (j >= output.size() || row(input, i) != row(output, j)) {
            throw std::runtime_error("incorrect partition, row order or payload");
        }
    }
}

void verify(const Dataset& input) {
    const auto parts = partition_gpu(input);
    for (const auto& part : parts) part.validate();
    compare(input.trades, parts[0].trades, parts[1].trades);
    compare(input.labels, parts[0].labels, parts[1].labels);
}

Dataset generate(std::size_t trades, std::size_t labels, unsigned seed) {
    // A fresh seed replays only the failing input. Small domains force duplicates.
    std::mt19937 random(seed);
    auto symbol = [&] { return static_cast<std::int32_t>(random() % 17) - 8; };
    Dataset input;
    auto& [t, l] = input;
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(trades); ++i) {
        t.trade_id.push_back((1LL << 40) + i);
        t.symbol_id.push_back(symbol());
        t.ts.push_back(100 + i);
        t.price_ticks.push_back(-(1LL << 35) - i);
        t.qty.push_back(symbol());
    }
    for (std::size_t i = 0; i < labels; ++i) {
        l.symbol_id.push_back(symbol());
        l.portfolio_id.push_back(symbol());
    }
    return input;
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) return 1;
    unsigned seed = 0;
    try {
        verify({});
        verify(generate(0, 33, seed));
        verify(generate(31, 0, seed));
        auto hot = generate(129, 127, seed);
        for (auto key : {std::numeric_limits<std::int32_t>::min(),
                         std::numeric_limits<std::int32_t>::max()}) {
            hot.trades.symbol_id.assign(129, key);
            hot.labels.symbol_id.assign(127, key);
            verify(hot);
        }
        if (!quick) verify(generate(65'537, 131'075, seed));
        for (; seed < (quick ? 4u : 1000u); ++seed) {
            std::mt19937 random(seed);
            const auto trades = random() % 513;
            const auto labels = random() % 513;
            verify(generate(trades, labels, seed));
        }
    } catch (const std::exception& error) {
        std::cerr << "device=0 query=exchange stage=partition seed=" << seed
                  << " error=" << error.what() << '\n';
        return 1;
    }
}
