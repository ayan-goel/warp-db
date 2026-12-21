#pragma once

#include <cstdint>
#include <vector>

namespace warpdb {

struct ExecutionStats {
    std::uint64_t selected{}, matches{}, groups{}, batches{1};
    std::uint64_t peak_bytes{}, requested_bytes{}, reserved_bytes{}, scratch_bytes{};
};

struct Phase {
    const char* name;
    float stream_ms;
    double host_ms;
    std::uint64_t live_bytes;
};

struct Profile {
    std::vector<Phase> phases;
    std::uint64_t tasks{}, tiles{}, scans{}, steals{}, misses{};
};

} // namespace warpdb
