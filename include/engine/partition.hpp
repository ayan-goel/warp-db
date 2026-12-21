#pragma once

#include "engine/columns.hpp"
#include <array>

namespace warpdb {
[[nodiscard]] std::array<Dataset, 2> partition_gpu(const Dataset&);
} // namespace warpdb
