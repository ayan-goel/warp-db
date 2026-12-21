#pragma once

#include "prepared.hpp"

namespace warpdb::analytics {

// The caller keeps the source ranks alive and idle until the bank is released.
Plan prepare_bank(Prepared* const* plans, unsigned count, bool packed = false);

} // namespace warpdb::analytics
