#pragma once

#include "engine/cpu.hpp"

#include <cstdint>

namespace warpdb::cuda {

class Arena;
class Stream;

// Both columns borrow device storage until the caller resets the stage arena.
struct Selection {
    std::uint64_t* rows;
    std::int64_t* turnover;
    std::uint64_t count;
};

[[nodiscard]] Selection select_trades(const Trades& trades, const TurnoverPlan& plan,
                                      Arena& arena, const Stream& stream);

} // namespace warpdb::cuda
