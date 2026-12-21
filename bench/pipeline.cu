#include "arena.cuh"
#include "pipeline.cuh"
#include "scaled.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <string_view>

namespace warpdb::pipeline {
using cuda::Arena;
using cuda::Stream;
using Clock = std::chrono::steady_clock;
constexpr int warmups = 5;
constexpr int samples = 30;

struct Input {
    unsigned scale;
    Distribution distribution;
    bool held_out;
};

std::vector<Run> configurations(Row matches, unsigned scale, bool quick) {
    std::vector<Run> runs;
    for (unsigned threads : {128u, 256u}) {
        const unsigned grid = occupancy_grid(threads);
        for (unsigned width : {256u, 1024u, 4096u, 16384u}) {
            // Sweep geometry at reference size. Larger inputs retain the same
            // reference geometry to bound the cost of the one-worker baseline.
            if (quick && (threads != 128 || width != 256)) continue;
            if (scale > 1 && (threads != 128 || width != 4096)) continue;
            const auto blocks = static_cast<unsigned>((matches + width - 1) / width);
            for (auto policy : {Policy::Fused, Policy::Separate, Policy::Combined}) {
                if (policy != Policy::Combined) {
                    runs.push_back({threads, width, blocks, "tiles", policy, false});
                }
                runs.push_back({threads, width, 1, "one", policy, true});
                runs.push_back({threads, width, grid, "occupancy", policy, true});
            }
        }
    }
    return runs;
}

template <class T>
void read(std::vector<T>& host, const T* device, const Stream& stream) {
    check(cudaMemcpyAsync(host.data(), device, host.size() * sizeof(T), cudaMemcpyDeviceToHost,
                          stream.get()), "read E2 results");
}

Job prepare(const Dataset& data, const QueryResult& reference, Arena& arena, const Stream& stream) {
    const auto selected = cuda::select_trades(data.trades, {}, arena, stream);
    const auto ranges = cuda::probe_labels(data, selected, arena, stream);
    const auto groups = cuda::prepare_groups(data.labels, arena, stream);
    if (selected.count != data.trades.size() || groups.size != reference.rows.size()) {
        throw std::runtime_error("unexpected E2 input shape");
    }
    std::vector<Row> ids(selected.count), offsets(selected.count + 1);
    std::vector<std::int32_t> keys(groups.size);
    read(ids, selected.rows, stream);
    read(offsets, ranges.offsets, stream);
    read(keys, groups.keys, stream);
    stream.wait();
    // Dense group IDs and identity selection let the materialized consumer
    // address exactly the same turnover and dictionary entries as fusion.
    if (ids != reference.selected || offsets != reference.offsets) {
        throw std::runtime_error("unexpected E2 probe layout");
    }
    for (std::size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] != static_cast<std::int32_t>(i)) throw std::runtime_error("group dictionary");
    }
    const auto matches = offsets.back();
    return {{selected, ranges, groups, matches}, arena.allocate<Pair>(matches),
            arena.allocate<Cursor>(2)};
}

void record(const Input& input, const std::string& digest, const Run& run, const Job& job,
            int iteration, double host_ms, float device_ms, std::size_t peak) {
    const auto policy = run.policy == Policy::Fused ? "fused" :
                        run.policy == Policy::Separate ? "separate" : "combined";
    const auto skew = input.distribution == Distribution::Uniform ? "uniform" : "concentrated";
    std::cout << "{\"scale\":" << input.scale << ",\"distribution\":\"" << skew
              << "\",\"shuffled\":" << input.held_out << ",\"held_out\":" << input.held_out
              << ",\"seed\":" << (input.held_out ? bench::held_out_seed : 42)
              << ",\"input_checksum\":\"" << digest << "\",\"backend\":\""
              << (run.persistent ? "persistent" : "direct") << "\",\"policy\":\"" << policy
              << "\",\"grid\":\"" << run.grid << "\",\"workers\":" << run.workers
              << ",\"threads\":" << run.threads << ",\"tile_size\":" << run.width
              << ",\"matches\":" << job.work.total << ",\"iteration\":" << iteration
              << ",\"device_ms\":" << device_ms << ",\"host_ms\":" << host_ms
              << ",\"peak_device_bytes\":" << peak << ",\"verified\":true}\n";
}

void benchmark(const Input& input, bool quick) {
    auto data = bench::scaled_input(input.scale, input.held_out, input.distribution);
    if (quick) {
        // Retain all group keys but force a short final tile under sanitizer.
        data.labels.symbol_id.resize(1043);
        data.labels.portfolio_id.resize(1043);
    }
    const auto digest = bench::input_checksum(data);
    const auto reference = execute(data, {100, 110, 1024}, JoinStrategy::Indexed, true);
    Stream stream;
    std::size_t free_bytes, total;
    check(cudaMemGetInfo(&free_bytes, &total), "read E2 device memory");
    Arena arena(std::min<std::size_t>(cuda::default_device_budget(free_bytes), 768u << 20));
    const auto job = prepare(data, reference, arena, stream);
    const auto& groups = job.work.groups;
    std::vector<Cursor> counts(groups.size), sums(groups.size);
    std::vector<Pair> pairs(job.work.total);
    auto runs = configurations(job.work.total, input.scale, quick);
    std::mt19937_64 random(input.held_out ? bench::held_out_seed : 42);
    cuda::Event start, stop;
    // Randomize the complete grid each round to distribute thermal drift.
    // First-use and pair-validation costs stay in the five warmup rounds.
    for (int iteration = -warmups; iteration < (quick ? 1 - warmups : samples); ++iteration) {
        std::shuffle(runs.begin(), runs.end(), random);
        for (const auto& run : runs) {
            for (auto* buffer : {groups.sums, groups.matches}) {
                check(cudaMemsetAsync(buffer, 0, groups.size * sizeof(Cursor), stream.get()),
                      "clear E2 aggregates");
            }
            const bool check_pairs = iteration == -warmups && run.policy != Policy::Fused;
            if (check_pairs) {
                check(cudaMemsetAsync(job.pairs, 0, pairs.size() * sizeof(Pair), stream.get()),
                      "clear E2 pairs");
            }
            stream.wait();
            const auto before = Clock::now();
            start.record(stream);
            if (run.persistent) launch<true>(job, run, stream.get());
            else launch<false>(job, run, stream.get());
            stop.record(stream);
            stream.wait();
            const auto host = std::chrono::duration<double, std::milli>(Clock::now() - before);
            const float ms = stop.elapsed_since(start);
            read(counts, groups.matches, stream);
            read(sums, groups.sums, stream);
            if (check_pairs) read(pairs, job.pairs, stream);
            stream.wait();
            if (check_pairs && pairs != reference.pairs) throw std::runtime_error("E2 pair mismatch");
            for (const auto& row : reference.rows) {
                const auto id = row.portfolio_id;
                if (counts[id] != row.matches || sums[id] != static_cast<Cursor>(row.turnover)) {
                    throw std::runtime_error("E2 aggregate mismatch");
                }
            }
            if (iteration < 0) continue;
            if (!std::isfinite(ms) || ms <= 0) throw std::runtime_error("invalid E2 time");
            record(input, digest, run, job, iteration, host.count(), ms, arena.peak_bytes());
        }
    }
}
} // namespace warpdb::pipeline

int main(int argc, char** argv) {
    using warpdb::Distribution;
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) return 1;
    std::cout << std::boolalpha << std::setprecision(9);
    try {
        for (auto scale : {1u, 2u, 4u}) {
            warpdb::pipeline::benchmark({scale, Distribution::Uniform, false}, quick);
            if (quick) return 0;
            warpdb::pipeline::benchmark({scale, Distribution::Concentrated, false}, false);
            warpdb::pipeline::benchmark({scale, Distribution::Concentrated, true}, false);
        }
    } catch (const std::exception& error) {
        std::cerr << "device=0 query=E2 stage=pipeline error=" << error.what() << '\n';
        return 1;
    }
}
