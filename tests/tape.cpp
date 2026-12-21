#include "engine/fixtures.hpp"
#include "engine/tape.hpp"

#include <limits>

using namespace warpdb;
template<class Exception>
void reject(const Dataset& d) {
    try {
        Tape tape(d, 41, 10);
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("unsafe tape accepted");
}

int main() {
    auto d = trades_small();
    const Tape registered(d, 41, 10);
    d.trades.symbol_id[0] = -1;
    reject<std::invalid_argument>(d);
    if (registered.data().trades.symbol_id[0] != 10) return 1;
    d = trades_small();
    d.labels.portfolio_id[0] = 10;
    reject<std::invalid_argument>(d);
    d = trades_small();
    d.trades.price_ticks[0] = std::numeric_limits<std::int64_t>::max();
    reject<std::overflow_error>(d);
    d.trades.price_ticks[0] = -1;
    reject<std::invalid_argument>(d);
}
