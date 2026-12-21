#include "engine/task_graph.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace warpdb {
namespace {

using Id = std::uint32_t;
constexpr auto max_count = std::numeric_limits<Id>::max();

void validate_cover(std::vector<TileTask> ranges, std::uint64_t tiles) {
    // INVARIANT: each output tile has exactly one owner. Sort a copy so the
    // caller's task IDs remain valid even for out-of-order or empty ranges.
    std::ranges::sort(ranges, {}, &TileTask::begin);
    std::uint64_t next = 0;
    for (const auto [begin, end] : ranges) {
        if (begin > end || end > tiles) throw std::invalid_argument("invalid task range");
        if (begin == end) continue;
        if (begin != next) throw std::invalid_argument("gap or overlap in tile ownership");
        next = end;
    }
    if (next != tiles) throw std::invalid_argument("missing final output tiles");
}

void validate_acyclic(const TaskGraph& graph) {
    // Simulate readiness on a copy of the counters. A cycle would leave
    // workers scanning forever with unfinished work and no ready task.
    auto remaining = graph.indegree;
    std::vector<Id> ready;
    for (Id i = 0; i < remaining.size(); ++i) {
        if (!remaining[i]) ready.push_back(i);
    }
    for (std::size_t i = 0; i < ready.size(); ++i) {
        const Id task = ready[i];
        for (Id j = graph.first_edge[task]; j < graph.first_edge[task + 1]; ++j) {
            const Id successor = graph.successors[j];
            if (--remaining[successor] == 0) ready.push_back(successor);
        }
    }
    if (ready.size() != graph.tasks.size()) throw std::invalid_argument("cycle in task graph");
}

} // namespace

TaskGraph make_graph(std::vector<TileTask> tasks, const std::vector<std::pair<Id, Id>>& edges,
                     std::uint64_t tiles) {
    // The terminal edge offset must fit alongside device IDs and counters.
    if (tasks.size() > max_count || edges.size() > max_count) {
        throw std::length_error("task graph exceeds 32-bit capacity");
    }
    validate_cover(tasks, tiles);
    TaskGraph graph;
    graph.tasks = std::move(tasks);
    graph.first_edge.resize(graph.tasks.size() + 1);
    graph.indegree.resize(graph.tasks.size());
    graph.successors.reserve(edges.size());

    // Stable successor order makes the device layout independent of input
    // edge order and puts duplicate dependency releases next to each other.
    auto ordered = edges;
    std::sort(ordered.begin(), ordered.end());
    if (std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end()) {
        throw std::invalid_argument("duplicate task edge");
    }
    for (const auto& [from, to] : ordered) {
        if (from >= graph.tasks.size() || to >= graph.tasks.size()) {
            throw std::invalid_argument("task edge references an unknown task");
        }
        ++graph.first_edge[from + 1];
        ++graph.indegree[to];
        graph.successors.push_back(to);
    }
    auto& offsets = graph.first_edge;
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    validate_acyclic(graph);
    return graph;
}

TaskGraph expansion_graph(std::uint64_t tiles) {
    if (!tiles) return make_graph({}, {}, 0);
    constexpr std::uint64_t width = 8;
    const auto parents = 1 + (tiles - 1) / width;
    // Reserve one additional ID for the fan-in barrier before allocating.
    if (parents >= max_count) throw std::length_error("too many expansion tasks");
    const auto barrier = static_cast<Id>(parents);
    std::vector<TileTask> tasks;
    std::vector<std::pair<Id, Id>> edges;
    tasks.reserve(parents + 1);
    edges.reserve(parents);
    for (Id i = 0; i < barrier; ++i) {
        const auto begin = i * width;
        tasks.push_back({begin, std::min(tiles, begin + width)});
        edges.emplace_back(i, barrier);
    }
    tasks.push_back({tiles, tiles});
    return make_graph(std::move(tasks), edges, tiles);
}

} // namespace warpdb
