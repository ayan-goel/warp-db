#include "engine/tape.hpp"

#include <iostream>
#include <random>
#include <string_view>

int main(int argc, char** argv) {
    using namespace warpdb;
    bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    for (int seed = 0; seed < (quick ? 4 : 1000); ++seed) {
        Dataset data;
        auto& [t, l] = data;
        std::mt19937 random(static_cast<unsigned>(seed));
        auto draw = [&](int n) { return static_cast<int>(random() % static_cast<unsigned>(n)); };
        const int symbols = 1 + draw(31), groups = 1 + draw(37);
        const int trades = draw(300), labels = draw(100);
        for (int i = 0; i < trades; ++i) {
            t.trade_id.push_back(i);
            t.symbol_id.push_back(draw(symbols));
            t.ts.push_back(95 + draw(18));
            t.price_ticks.push_back(draw(1'000'000));
            t.qty.push_back(draw(1000));
        }
        for (int i = 0; i < labels; ++i) {
            l.symbol_id.push_back(draw(symbols));
            l.portfolio_id.push_back(draw(groups));
        }
        if (seed % 7 == 0) {
            // Exercise a repeated pair across a warp boundary and a partial tail.
            l.symbol_id.assign(65, 0);
            l.portfolio_id.assign(65, 0);
        }
        const Tape tape(data, static_cast<unsigned>(symbols), static_cast<unsigned>(groups));
        // Compare all groups on alternating seeds so LIMIT cannot hide a
        // dropped duplicate, and test a deterministic top ten on the others.
        const TurnoverPlan plan{100, 110, seed % 2 ? 10u : 40u};
        const auto expected = execute(data, plan, JoinStrategy::NestedLoop).rows;
        if (aggregate_tape(tape, plan) != expected ||
            aggregate_tape(tape, plan, 0, true) != expected) {
            std::cerr << "tape mismatch seed=" << seed << '\n';
            return 1;
        }
    }
}
