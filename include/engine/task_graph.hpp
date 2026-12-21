#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace warpdb {

// A task owns output tile IDs in [begin, end). An empty interval is a
// dependency barrier with no output of its own.
struct TileTask {
    std::uint64_t begin, end;
};

struct TaskGraph {
    std::vector<TileTask> tasks;
    // The terminal offset lets the device traverse the last task like any other.
    std::vector<std::uint32_t> first_edge, successors, indegree;
};

[[nodiscard]] TaskGraph make_graph(std::vector<TileTask> tasks,
                                   const std::vector<std::pair<std::uint32_t, std::uint32_t>>& edges,
                                   std::uint64_t tiles);
[[nodiscard]] TaskGraph expansion_graph(std::uint64_t tiles);

} // namespace warpdb
