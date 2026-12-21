#include "common.hpp"
#include "scaled.hpp"
#include "task_runtime.cuh"

#include <iomanip>
#include <iostream>
#include <string_view>

namespace warpdb::bench {
namespace {

struct Config {
    const char* mode;
    const char* grid;
    cuda::GraphOptions options;
};

TaskGraph layered(std::uint64_t tiles) {
    // Each of three layers owns disjoint tile ranges. Two predecessor edges
    // per non-root task exercise publication and a final barrier joins all leaves.
    constexpr unsigned width = 16;
    constexpr unsigned leaves_end = 3 * width;
    std::vector<TileTask> tasks;
    std::vector<std::pair<unsigned, unsigned>> edges;
    for (unsigned i = 0; i < leaves_end; ++i) {
        tasks.push_back({i * tiles / leaves_end, (i + 1) * tiles / leaves_end});
        if (i >= width) {
            edges.emplace_back(i - width, i);
            edges.emplace_back((i / width - 1) * width + (i + 1) % width, i);
        }
        if (i >= 2 * width) edges.emplace_back(i, leaves_end);
    }
    tasks.push_back({tiles, tiles});
    return make_graph(std::move(tasks), edges, tiles);
}

std::vector<Config> configs(unsigned threads, unsigned tile, bool full, bool quick) {
    const auto active = cuda::graph_occupancy(threads);
    std::vector<Config> runs;
    auto add = [&](const char* grid, unsigned workers) {
        // Equal total hint capacity isolates the effect of splitting the ring.
        runs.push_back({"counter", grid, {tile, workers, 0, 1, 0, quick, threads, true}});
        runs.push_back({"hints", grid, {tile, workers, 32, 1, 0, quick, threads, false}});
        runs.push_back({"stealing", grid, {tile, workers, 8, 4, 0, quick, threads, false}});
    };
    if (full || quick) add("one", 1);
    add("occupancy", active);
    if (full) add("over", 2 * active);
    return runs;
}

Expansion resident(const Dataset& data, const QueryResult& expected, Arena& arena, const Stream& stream) {
    const auto selected = select_trades(data.trades, {}, arena, stream);
    const auto ranges = probe_labels(data, selected, arena, stream);
    const auto groups = prepare_groups(data.labels, arena, stream);
    if (selected.count != expected.selected.size() || groups.size != portfolios ||
        expected.rows.size() != portfolios || expected.offsets.back() != data.labels.size()) {
        throw std::runtime_error("invalid scaled join cardinalities");
    }
    std::vector<std::uint64_t> offsets(selected.count + 1);
    std::array<std::int32_t, portfolios> keys;
    check(cudaMemcpyAsync(offsets.data(), ranges.offsets, offsets.size() * sizeof(offsets[0]),
                          cudaMemcpyDeviceToHost, stream.get()), "read DAG offsets");
    check(cudaMemcpyAsync(keys.data(), groups.keys, sizeof(keys), cudaMemcpyDeviceToHost,
                          stream.get()), "read DAG group keys");
    stream.wait();
    // E1 gives every group the same turnover. The CPU tie-breaker therefore
    // puts all reference rows in dictionary order, independent of input order.
    if (offsets != expected.offsets) throw std::runtime_error("DAG fanout differs from CPU");
    for (std::size_t i = 0; i < portfolios; ++i) {
        if (keys[i] != expected.rows[i].portfolio_id) throw std::runtime_error("wrong group key");
    }
    return {selected, ranges, groups, offsets.back()};
}

void verify_groups(const Groups& groups, const QueryResult& expected, const Stream& stream) {
    std::array<unsigned long long, portfolios> sums, counts;
    check(cudaMemcpyAsync(sums.data(), groups.sums, sizeof(sums), cudaMemcpyDeviceToHost,
                          stream.get()), "read DAG sums");
    check(cudaMemcpyAsync(counts.data(), groups.matches, sizeof(counts), cudaMemcpyDeviceToHost,
                          stream.get()), "read DAG counts");
    stream.wait();
    for (std::size_t i = 0; i < portfolios; ++i) {
        if (counts[i] != expected.rows[i].matches ||
            sums[i] != static_cast<unsigned long long>(expected.rows[i].turnover)) {
            throw std::runtime_error("DAG aggregate mismatch");
        }
    }
}

void benchmark_dag(unsigned scale, bool shuffled, bool quick) {
    const auto data = scaled_input(scale, shuffled);
    const auto checksum = input_checksum(data);
    const auto expected = execute(data, {100, 110, portfolios});
    Stream stream;
    std::size_t free, total;
    check(cudaMemGetInfo(&free, &total), "query DAG memory");
    constexpr std::size_t scratch_bytes = 4u << 20;
    const auto budget = cuda::default_device_budget(free);
    if (budget <= scratch_bytes) throw std::length_error("insufficient graph scratch");
    Arena inputs(std::min<std::size_t>(budget - scratch_bytes, scale * (256u << 20)));
    Arena scratch(scratch_bytes);
    const auto work = resident(data, expected, inputs, stream);
    const auto run_seed = shuffled ? held_out_seed : seed;
    std::mt19937_64 random(run_seed);
    // Vary geometry only on the ordered reference input. Fix it before
    // observing other scales or the independently shuffled probe order.
    const bool full = scale == 1 && !shuffled && !quick;
    for (auto threads : {128u, 256u}) {
        for (auto tile : {256u, 1024u, 4096u, 16384u}) {
            if (!full && (threads != (quick ? 256u : 128u) || tile != 4096)) continue;
            const auto graph = layered(work.total / tile);
            auto runs = configs(threads, tile, full, quick);
            for (int iteration = quick ? -1 : -warmups; iteration < (quick ? 0 : samples); ++iteration) {
                // Pair the modes on the same graph, randomizing order each
                // round so one scheduler does not always inherit a cold cache.
                std::shuffle(runs.begin(), runs.end(), random);
                for (const auto& run : runs) {
                    for (auto* buffer : {work.groups.sums, work.groups.matches}) {
                        check(cudaMemsetAsync(buffer, 0, portfolios * sizeof(*buffer), stream.get()),
                              "reset DAG aggregates");
                    }
                    scratch.reset(stream);
                    float ms = 0;
                    // Stage time includes validation, graph setup and counter
                    // download. Device events bracket just the worker launch.
                    const auto begin = Clock::now();
                    const auto stats = run_graph(work, graph, run.options, scratch, stream, &ms);
                    const std::chrono::duration<double, std::milli> elapsed = Clock::now() - begin;
                    verify_groups(work.groups, expected, stream);
                    if (iteration < 0) continue;
                    if (!std::isfinite(ms) || ms <= 0) throw std::runtime_error("invalid DAG timing");
                    std::cout << "{\"mode\":\"" << run.mode << "\",\"distribution\":\"concentrated\""
                              << ",\"scale\":" << scale << ",\"shuffled\":" << shuffled
                              << ",\"seed\":" << run_seed << ",\"input_checksum\":\"" << checksum
                              << "\",\"threads\":" << threads << ",\"tile_size\":" << tile
                              << ",\"grid\":\"" << run.grid << "\",\"workers\":" << run.options.workers
                              << ",\"iteration\":" << iteration << ",\"matches\":" << work.total
                              << ",\"device_ms\":" << ms << ",\"stage_ms\":" << elapsed.count()
                              << ",\"tasks\":" << stats.completed << ",\"tiles\":" << stats.tiles
                              << ",\"scans\":" << stats.scans << ",\"steals\":" << stats.steals
                              << ",\"misses\":" << stats.misses << ",\"claims\":" << stats.claims
                              << ",\"peak_device_bytes\":" << inputs.used_bytes() + scratch.used_bytes()
                              << ",\"verified\":true}\n";
                }
            }
        }
    }
}
} // namespace
} // namespace warpdb::bench

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) {
        std::cerr << "usage: dag_bench [--quick]\n";
        return 1;
    }
    std::cout << std::boolalpha << std::setprecision(9);
    for (bool shuffled : {false, true}) {
        for (auto scale : {1u, 2u, 4u}) {
            try {
                warpdb::bench::benchmark_dag(scale, shuffled, quick);
                if (quick) return 0;
            } catch (const std::exception& error) {
                std::cerr << "device=0 query=E2 stage=DAG scale=" << scale << " shuffled=" << shuffled
                          << " error=" << error.what() << '\n';
                return 1;
            }
        }
    }
}
