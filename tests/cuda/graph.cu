#include "arena.cuh"
#include "engine/fixtures.hpp"
#include "engine/task_graph.hpp"
#include "task_runtime.cuh"

#include <cstdint>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace warpdb;
using namespace warpdb::cuda;
using Edges = std::vector<std::pair<unsigned, unsigned>>;

constexpr unsigned width = 129;
constexpr GraphOptions scan_only{width, 1, 0, 1, 0, true};
constexpr GraphOptions one_slot{width, 1, 1, 1, 128, true};
constexpr GraphOptions shared{width, 8, 1, 1, 256, true};
constexpr GraphOptions sharded{width, 8, 1, 2, 512, true};
constexpr GraphOptions stealing{width, 16, 2, 4, 512, true};

TaskGraph partition(unsigned tiles, unsigned tasks, const Edges& edges) {
    std::vector<TileTask> ranges;
    for (unsigned i = 0; i < tasks; ++i) {
        ranges.push_back({i * tiles / tasks, (i + 1) * tiles / tasks});
    }
    return make_graph(std::move(ranges), edges, tiles);
}

TaskGraph random_graph(unsigned tiles, unsigned seed) {
    std::mt19937 rng(seed);
    const unsigned count = 2 + static_cast<unsigned>(rng() % (tiles + 4));
    // Shuffle the topological order independently of the output order. A scan
    // biased toward low IDs must still discover a producer near the end.
    std::vector<unsigned> order(count);
    std::iota(order.begin(), order.end(), 0u);
    for (unsigned n = count; n > 1; --n) std::swap(order[n - 1], order[rng() % n]);
    Edges edges;
    for (unsigned i = 0; i < count; ++i) {
        for (unsigned j = i + 1; j < count; ++j) {
            if (rng() % 7 == 0) edges.emplace_back(order[i], order[j]);
        }
    }
    return partition(tiles, count, edges);
}

Expansion prepare(const Dataset& data, const QueryResult& expected, Arena& arena, const Stream& stream) {
    const auto selected = select_trades(data.trades, {}, arena, stream);
    const auto ranges = probe_labels(data, selected, arena, stream);
    const auto groups = prepare_groups(data.labels, arena, stream);
    std::uint64_t total = 0;
    check(cudaMemcpyAsync(&total, ranges.offsets + selected.count, sizeof(total),
                          cudaMemcpyDeviceToHost, stream.get()), "read expansion size");
    stream.wait();
    if (total != expected.pairs.size()) throw std::runtime_error("incorrect probe total");
    return {selected, ranges, groups, total, arena.allocate<Pair>(total)};
}

void verify(const Expansion& work, const QueryResult& expected, const TaskGraph& graph,
            const GraphOptions& options, Arena& scratch, const Stream& stream) {
    // Reuse the same immutable inputs, but never let a prior successful run
    // conceal missing writes, duplicate contributions or stale task state.
    scratch.reset(stream);
    const auto bytes = work.total * sizeof(Pair);
    check(cudaMemsetAsync(work.pairs, 0xa5, bytes, stream.get()), "poison pair slots");
    for (auto* group : {work.groups.sums, work.groups.matches}) {
        check(cudaMemsetAsync(group, 0, work.groups.size * sizeof(*group), stream.get()),
              "clear aggregate");
    }
    const auto stats = run_graph(work, graph, options, scratch, stream);
    // Steals and missed hints depend on timing. Completion and ownership do not.
    if (stats.completed != graph.tasks.size() || stats.tiles != 1 + (work.total - 1) / width) {
        throw std::runtime_error("wrong completed task or tile count");
    }
    std::vector<Pair> actual(work.total);
    check(cudaMemcpyAsync(actual.data(), work.pairs, bytes, cudaMemcpyDeviceToHost,
                          stream.get()), "read graph pairs");
    stream.wait();
    if (actual != expected.pairs) throw std::runtime_error("pair slot mismatch");
    if (finish_groups(work.groups, 10, scratch, stream) != expected.rows) {
        throw std::runtime_error("grouped result mismatch");
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) {
        std::cerr << "usage: " << argv[0] << " [--quick]\n";
        return 1;
    }
    std::string scenario = "empty";
    try {
        Stream stream;
        Arena inputs(32 << 20), scratch(32 << 20);
        const auto empty = run_graph({}, make_graph({}, {}, 0), scan_only, scratch, stream);
        if (empty.completed || empty.tiles) throw std::runtime_error("nonempty run");

        scenario = "zero-width barriers";
        const auto barriers = make_graph({{0, 0}, {0, 0}}, {{0, 1}}, 0);
        if (run_graph({}, barriers, shared, scratch, stream).completed != 2) {
            throw std::runtime_error("skipped barrier");
        }
        // A graph can be mutated after validation. Corrupt metadata must fail
        // before any worker can dereference it or wait for an impossible edge.
        for (int fault = 0; fault < 3; ++fault) {
            auto invalid = barriers;
            if (fault == 0) invalid.first_edge.front() = 1;
            if (fault == 1) invalid.successors.front() = 2;
            if (fault == 2) invalid.indegree.back() = 2;
            try {
                (void)run_graph({}, invalid, shared, scratch, stream);
            } catch (const std::invalid_argument&) {
                continue;
            }
            throw std::runtime_error("invalid graph accepted");
        }
        scenario = "prepare";
        auto data = trades_small();
        const unsigned tiles = quick ? 16 : 128;
        // Six original pairs plus two matches per appended label leave the
        // final tile ten matches short and split each long run across tasks.
        const auto extra = (tiles * width - 10 - 6) / 2;
        data.labels.symbol_id.insert(data.labels.symbol_id.end(), extra, 10);
        data.labels.portfolio_id.insert(data.labels.portfolio_id.end(), extra, 7);
        const auto expected = execute(data, {}, JoinStrategy::NestedLoop, true);
        const auto work = prepare(data, expected, inputs, stream);
        auto run = [&](const TaskGraph& graph, const GraphOptions& options) {
            verify(work, expected, graph, options, scratch, stream);
        };

        Edges chain, fan_in;
        for (unsigned i = 1; i < tiles; ++i) {
            chain.emplace_back(i, i - 1);
            fan_in.emplace_back(i, 0);
        }
        scenario = "reverse chain";
        run(partition(tiles, tiles, chain), scan_only);
        scenario = "diamond";
        run(partition(tiles, 4, {{0, 1}, {0, 2}, {1, 3}, {2, 3}}), one_slot);
        scenario = "fan-in";
        run(partition(tiles, tiles, fan_in), shared);
        scenario = "single parent";
        run(partition(tiles, 1, {}), sharded);
        scenario = "split parents and empty barrier";
        run(expansion_graph(tiles), stealing);

        constexpr GraphOptions configs[] = {scan_only, one_slot, shared, sharded, stealing};
        for (unsigned seed = 0; seed < (quick ? 2u : 100u); ++seed) {
            scenario = "random seed=" + std::to_string(seed);
            run(random_graph(tiles, seed), configs[seed % std::size(configs)]);
        }
    } catch (const std::exception& e) {
        std::cerr << "device=0 query=task-graph case=" << scenario << " error=" << e.what() << '\n';
        return 1;
    }
}
