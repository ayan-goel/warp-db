#include "../src/cuda/analytics/symbol_shards.hpp"

#include <algorithm>
#include <stdexcept>

namespace {
using namespace warpdb;

void require(bool ok) {
    if (!ok) throw std::runtime_error("incorrect symbol shard");
}

Dataset fixture() {
    Dataset d;
    auto& [t, l] = d;
    for (int id = 18; id >= 0; --id) {
        t.trade_id.push_back(10000 + id);
        t.symbol_id.push_back(id);
        t.ts.push_back(109);
        t.price_ticks.push_back(20);
        t.qty.push_back(2);
        l.symbol_id.push_back(id);
        l.portfolio_id.push_back(id);
    }
    // A hot symbol has duplicate labels into a portfolio shared with
    // another rank. The other portfolios tie across the top-ten cutoff.
    for (int i = 0; i < 200; ++i) {
        t.trade_id.push_back(70000 + i);
        t.symbol_id.push_back(0);
        t.ts.push_back(99 + i % 12);
        t.price_ticks.push_back(i);
        t.qty.push_back(3);
    }
    for (int i = 0; i < 2; ++i) {
        l.symbol_id.push_back(0);
        l.portfolio_id.push_back(1);
    }
    return d;
}

void compare(const Tape& input, unsigned count) {
    const auto parts = analytics::symbol_shards(input, count);
    require(parts.size() == count);
    const auto& [t, l] = input.data();
    std::vector<std::size_t> rows(count), labels(count);
    for (std::size_t i = 0; i < t.size(); ++i) {
        const unsigned id = static_cast<unsigned>(t.symbol_id[i]), rank = id % count;
        const auto& local = parts[rank].data().trades;
        const auto j = rows[rank]++;
        require(j < local.size() && local.trade_id[j] == t.trade_id[i] &&
                static_cast<unsigned>(local.symbol_id[j]) * count + rank == id &&
                local.ts[j] == t.ts[i] && local.price_ticks[j] == t.price_ticks[i] &&
                local.qty[j] == t.qty[i]);
    }
    for (std::size_t i = 0; i < l.size(); ++i) {
        const unsigned id = static_cast<unsigned>(l.symbol_id[i]), rank = id % count;
        const auto& local = parts[rank].data().labels;
        const auto j = labels[rank]++;
        require(j < local.size() && static_cast<unsigned>(local.symbol_id[j]) * count + rank == id &&
                local.portfolio_id[j] == l.portfolio_id[i]);
    }

    // Merge every local group before the global limit, just like the
    // collective. Compare against an independent nested-loop join.
    const TurnoverPlan all{100, 110, input.portfolios()};
    std::vector<Group> merged(input.portfolios());
    for (unsigned rank = 0; rank < count; ++rank) {
        const auto& part = parts[rank];
        require(part.data().trades.size() == rows[rank] && part.data().labels.size() == labels[rank]);
        require(part.symbols() == input.symbols() / count + (rank < input.symbols() % count));
        require(part.portfolios() == input.portfolios());
        for (auto row : execute(part.data(), all).rows) {
            auto& bucket = merged.at(static_cast<unsigned>(row.portfolio_id));
            bucket.portfolio_id = row.portfolio_id;
            bucket.turnover += row.turnover;
            bucket.matches += row.matches;
        }
    }
    std::erase_if(merged, [](Group g) { return !g.matches; });
    std::sort(merged.begin(), merged.end(), [](Group a, Group b) {
        if (a.turnover != b.turnover) return a.turnover > b.turnover;
        return a.portfolio_id < b.portfolio_id;
    });
    require(merged == execute(input.data(), all, JoinStrategy::NestedLoop).rows);
    merged.resize(10);
    require(merged == execute(input.data(), {}, JoinStrategy::NestedLoop).rows);
}

void reject(const Tape& input, unsigned count) {
    try {
        analytics::symbol_shards(input, count);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid symbol shard accepted");
}
} // namespace

int main() {
    const Tape input(fixture(), 19, 21);
    for (auto count : {1u, 2u, 3u, 4u, 8u}) compare(input, count);
    reject(input, 0);
    reject(input, 9);
    auto d = fixture();
    std::fill(d.labels.symbol_id.begin(), d.labels.symbol_id.end(), 0);
    reject(Tape(d, 19, 21), 2);
    d = fixture();
    std::fill(d.trades.symbol_id.begin(), d.trades.symbol_id.end(), 1);
    reject(Tape(d, 19, 21), 2);
}
