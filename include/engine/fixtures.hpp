#pragma once

#include "engine/columns.hpp"

#include <cstdint>
#include <optional>

namespace warpdb {

enum class Distribution { Uniform, Concentrated, SingleKey };

[[nodiscard]] Dataset trades_small();

// No seed preserves physical clustering. Zero is a valid shuffle seed.
[[nodiscard]] Dataset join_skew(Distribution distribution,
                                std::optional<std::uint64_t> shuffle_seed = std::nullopt);

} // namespace warpdb
