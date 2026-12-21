#pragma once

#include "engine/task_graph.hpp"
#include "expand.cuh"

namespace warpdb::cuda {

struct GraphOptions {
    unsigned tile_size = 4096;
    unsigned workers = 1;
    unsigned capacity = 1;
    unsigned shards = 1;
    unsigned delay = 0;
    bool audit = false;
};

struct GraphStats {
    unsigned long long completed, tiles, scans, steals, misses;
};

[[nodiscard]] GraphStats run_graph(const Expansion&, const TaskGraph&,
                                   const GraphOptions&, Arena&, const Stream&);

} // namespace warpdb::cuda
