#include "engine/tape.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace warpdb {
Tape::Tape(Dataset data, unsigned symbols, unsigned portfolios)
    : data_(std::move(data)), symbols_(symbols), portfolios_(portfolios) {
    data_.validate();
    const auto& [t, l] = data_;
    // This specialized plan addresses dense arrays by key. Reject sparse
    // or unbounded domains before allocating a histogram or launching CUDA.
    if (!symbols || symbols > (1u << 24) || !portfolios || portfolios > (1u << 20) ||
        t.size() > INT32_MAX || l.size() > INT32_MAX) {
        throw std::length_error("unsupported tape dimensions");
    }
    std::vector<unsigned> frequencies(symbols);
    unsigned fanout = 1;
    for (std::size_t i = 0; i < l.size(); ++i) {
        const auto key = static_cast<unsigned>(l.symbol_id[i]);
        if (key >= symbols || static_cast<unsigned>(l.portfolio_id[i]) >= portfolios) {
            throw std::invalid_argument("label outside tape domain");
        }
        fanout = std::max(fanout, ++frequencies[key]);
    }
    // The nonnegative aggregate can only increase. Charge each trade the
    // worst label multiplicity, including repeated identical labels.
    __int128_t bound = 0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (static_cast<unsigned>(t.symbol_id[i]) >= symbols ||
            t.price_ticks[i] < 0 || t.qty[i] < 0) {
            throw std::invalid_argument("trade outside tape domain");
        }
        bound += static_cast<__int128_t>(t.price_ticks[i]) * t.qty[i] * fanout;
        if (bound > std::numeric_limits<std::int64_t>::max()) {
            throw std::overflow_error("unprovable tape sum");
        }
    }
}
} // namespace warpdb
