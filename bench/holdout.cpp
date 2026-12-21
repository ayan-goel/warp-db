#include "engine/gpu.hpp"
#include "scaled.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string_view>

namespace {
using namespace warpdb;
using namespace warpdb::bench;
using Clock = std::chrono::steady_clock;

struct ModeSpec {
    Mode mode;
    const char* name;
};

constexpr ModeSpec modes[] = {
    {Mode::Rows, "rows"}, {Mode::Tiles, "tiles"}, {Mode::Graph, "graph"},
    {Mode::GridStride, "grid-stride"}, {Mode::Persistent, "persistent"}, {Mode::Tasks, "tasks"}
};

struct Workload {
    Distribution distribution;
    const char* name;
    unsigned scale;
};

void benchmark(Workload input, bool quick) {
    const auto data = scaled_input(input.scale, true, input.distribution);
    const auto hash = input_checksum(data);
    const auto reference = execute(data);
    if (reference.stats.matches != data.labels.size() || reference.stats.groups != 1024 ||
        reference.rows.size() != 10) throw std::runtime_error("unexpected reference cardinality");

    auto order = std::to_array(modes);
    std::mt19937_64 random(held_out_seed);
    auto round = [&](const char* phase, int iteration, bool publish) {
        // Keep the geometry fixed. Interleaving modes spreads first-use and
        // thermal effects across a matched set of trials for each input.
        std::shuffle(order.begin(), order.end(), random);
        for (auto [mode, name] : order) {
            const GpuOptions options{.mode = mode, .tile_size = 4096, .threads = 128};
            // Use host-resident inputs through host-readable rows, including
            // allocation, transfers and graph capture. Check results afterwards.
            const auto begin = Clock::now();
            const auto result = execute_gpu(data, {}, options);
            const std::chrono::duration<double, std::milli> elapsed = Clock::now() - begin;
            const auto& stats = result.stats;
            const bool verified = result.rows == reference.rows &&
                                  stats.selected == reference.stats.selected &&
                                  stats.matches == reference.stats.matches &&
                                  stats.groups == reference.stats.groups;
            if (publish || !verified) {
                std::cout << "{\"query_id\":\"E1\",\"distribution\":\"" << input.name
                          << "\",\"scale\":" << input.scale << ",\"shuffled\":true,\"seed\":" << held_out_seed
                          << ",\"input_checksum\":\"" << hash << "\",\"input_rows\":" << data.trades.size()
                          << ",\"build_rows\":" << data.labels.size() << ",\"matches\":" << stats.matches
                          << ",\"mode\":\"" << name << "\",\"threads\":" << options.threads
                          << ",\"tile_size\":" << options.tile_size << ",\"phase\":\"" << phase
                          << "\",\"iteration\":" << iteration << ",\"end_to_end_ms\":" << elapsed.count()
                          << ",\"peak_device_bytes\":" << stats.peak_bytes
                          << ",\"verified\":" << verified << ",\"status\":\""
                          << (verified ? "ok" : "failed") << "\"}\n";
            }
            if (!verified) throw std::runtime_error(std::string(name) + " disagrees with CPU");
        }
    };
    if (quick) {
        round("smoke", 0, false);
        return;
    }
    // Separate the first call per configuration and exclude all five warmups
    // from the steady-state statistics used in the routing decision.
    round("cold", -1, true);
    for (int i = 0; i < 5; ++i) round("warmup", i, false);
    for (int i = 0; i < 30; ++i) round("measured", i, true);
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) {
        std::cerr << "usage: holdout_bench [--quick]\n";
        return 1;
    }
    std::cout << std::boolalpha << std::setprecision(12);
    constexpr Workload inputs[] = {
        {Distribution::Concentrated, "concentrated", 1},
        {Distribution::Uniform, "uniform", 1},
        {Distribution::SingleKey, "single-key", 1},
        {Distribution::Uniform, "uniform", 2},
        {Distribution::Concentrated, "concentrated", 2},
        {Distribution::Uniform, "uniform", 4},
        {Distribution::Concentrated, "concentrated", 4}
    };
    for (const auto& input : inputs) {
        try {
            benchmark(input, quick);
            if (quick) break;
        } catch (const std::exception& error) {
            std::cerr << "device=0 query=E1 stage=holdout distribution=" << input.name
                      << " scale=" << input.scale << " error=" << error.what() << '\n';
            return 1;
        }
    }
}
