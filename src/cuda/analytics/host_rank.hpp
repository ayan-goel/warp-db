#pragma once

#include "prepared.hpp"

namespace warpdb::analytics {

// A local top ten can discard a global winner. Export every portfolio in
// key order, including empty slots, and return the number of slots.
Plan prepare_host_rank(const Tape&, bool resident);
Plan prepare_packed_rank(const Tape&, bool resident);

} // namespace warpdb::analytics
