#include "engine/task_graph.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using namespace warpdb;
using Id = std::uint32_t;
using Ids = std::vector<Id>;
using Edges = std::vector<std::pair<Id, Id>>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void invalid(std::vector<TileTask> tasks, const Edges& edges, std::uint64_t tiles) {
    try {
        (void)make_graph(std::move(tasks), edges, tiles);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid graph accepted");
}

void check_validation() {
    invalid({}, {}, 1);
    invalid({{0, 1}, {2, 3}}, {}, 3);
    invalid({{0, 2}, {1, 3}}, {}, 3);
    invalid({{0, 3}, {2, 1}}, {}, 3);
    invalid({{0, 3}, {4, 4}}, {}, 3);
    invalid({{0, 1}}, {{1, 0}}, 1);
    invalid({{0, 1}}, {{0, 1}}, 1);
    invalid({{0, 1}}, {{0, 0}}, 1);
    const std::vector<TileTask> tasks{{0, 1}, {1, 2}, {2, 3}};
    invalid(tasks, {{0, 1}, {0, 2}, {0, 1}}, 3);
    invalid(tasks, {{1, 2}, {2, 1}}, 3);

    // Tile endpoints stay 64-bit even though adjacency offsets are 32-bit.
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    const auto wide = make_graph({{0, max}, {max, max}}, {{0, 1}}, max);
    require(wide.tasks[0].end == max, "tile ID narrowed");
    try {
        (void)expansion_graph(std::uint64_t{std::numeric_limits<Id>::max()} * 8);
    } catch (const std::length_error&) {
        return;
    }
    throw std::runtime_error("parent count left no room for a barrier");
}

void check_layout() {
    const auto graph = make_graph({{1, 1}, {1, 3}, {0, 1}, {3, 3}},
                                  {{2, 3}, {0, 2}, {1, 3}, {0, 1}}, 3);
    require(graph.tasks[1].begin == 1 && graph.tasks[2].begin == 0, "changed task IDs");
    require(graph.first_edge == Ids{0, 2, 3, 4, 4}, "diamond offsets");
    require(graph.successors == Ids{1, 2, 3, 3}, "diamond successors");
    require(graph.indegree == Ids{0, 1, 1, 2}, "diamond indegrees");
    require(make_graph({{0, 0}, {0, 0}}, {{1, 0}}, 0).indegree == Ids{1, 0},
            "barrier-only chain");
}

void check_expansion() {
    const auto empty = expansion_graph(0);
    require(empty.tasks.empty() && empty.first_edge == Ids{0} && empty.successors.empty()
            && empty.indegree.empty(), "empty graph");
    for (Id tiles : {1u, 7u, 8u, 9u, 16u, 8195u}) {
        const auto graph = expansion_graph(tiles);
        const Id parents = (tiles + 7) / 8;
        require(graph.tasks.size() == parents + 1 && graph.indegree.back() == parents,
                "fan-in count");
        require(graph.tasks.back().begin == tiles && graph.tasks.back().end == tiles,
                "barrier range");
        for (Id i = 0; i < parents; ++i) {
            const auto task = graph.tasks[i];
            require(task.begin == i * 8 && task.end == std::min(tiles, (i + 1) * 8), "parent range");
            require(graph.first_edge[i] == i && graph.successors[i] == parents &&
                    graph.indegree[i] == 0, "parent edge");
        }
    }
}

void check_random() {
    // A fixed seed reproduces every edge set. Independently generate a DAG
    // by allowing edges toward lower IDs only, including disconnected roots.
    std::mt19937 rng(719);
    for (int trial = 0; trial < 1000; ++trial) {
        const Id n = rng() % 32;
        Edges edges;
        Ids incoming(n);
        for (Id from = 0; from < n; ++from) {
            for (Id to = 0; to < from; ++to) {
                if (rng() % 4) continue;
                edges.emplace_back(from, to);
                ++incoming[to];
            }
        }
        const auto graph = make_graph(std::vector<TileTask>(n, {0, 0}), edges, 0);
        require(graph.indegree == incoming, "random indegrees");
        Edges actual;
        for (Id i = 0; i < n; ++i) {
            for (Id j = graph.first_edge[i]; j < graph.first_edge[i + 1]; ++j) {
                actual.emplace_back(i, graph.successors[j]);
            }
        }
        require(actual == edges, "random adjacency");
    }
}
} // namespace

int main() {
    try {
        check_validation();
        check_layout();
        check_expansion();
        check_random();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
