#include "engine/fixtures.hpp"
#include "engine/gpu.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>

namespace {
using namespace warpdb;

void report(const char* mode, double wall, const ExecutionStats& stats, const Profile& p) {
    std::cout << R"({"verified":true,"mode":")" << mode << R"(","wall_ms":)" << wall
              << R"(,"selected":)" << stats.selected << R"(,"matches":)" << stats.matches
              << R"(,"groups":)" << stats.groups << R"(,"peak_bytes":)" << stats.peak_bytes
              << R"(,"requested_bytes":)" << stats.requested_bytes
              << R"(,"reserved_bytes":)" << stats.reserved_bytes
              << R"(,"tasks":)" << p.tasks << R"(,"tiles":)" << p.tiles
              << R"(,"scans":)" << p.scans << R"(,"steals":)" << p.steals
              << R"(,"misses":)" << p.misses << R"(,"phases":[)";
    for (const auto& phase : p.phases) {
        if (&phase != &p.phases.front()) std::cout << ',';
        std::cout << R"({"name":")" << phase.name << R"(","stream_ms":)" << phase.stream_ms
                  << R"(,"host_ms":)" << phase.host_ms << R"(,"live_bytes":)" << phase.live_bytes << '}';
    }
    std::cout << "]}\n";
}
} // namespace

int main() {
    using Clock = std::chrono::steady_clock;
    const auto data = join_skew(Distribution::Concentrated);
    const auto expected = execute(data);
    for (auto [mode, name] : {std::pair{Mode::Tiles, "direct"}, {Mode::Graph, "graph"},
                              {Mode::Persistent, "persistent"}, {Mode::Tasks, "tasks"}}) {
        // Check the same query before and after instrumentation. This single
        // diagnostic sample cannot establish a speedup over another backend.
        GpuOptions options{.mode = mode};
        if (execute_gpu(data, {}, options).rows != expected.rows) {
            throw std::runtime_error("warmup disagrees with CPU");
        }
        Profile profile;
        options.profile = &profile;
        const auto start = Clock::now();
        const auto result = execute_gpu(data, {}, options);
        std::chrono::duration<double, std::milli> wall = Clock::now() - start;
        const auto& s = result.stats;
        if (result.rows != expected.rows || s.selected != expected.stats.selected ||
            s.matches != expected.stats.matches || s.groups != expected.stats.groups ||
            s.requested_bytes > s.peak_bytes || s.peak_bytes > s.reserved_bytes ||
            profile.phases.size() != 7 || (mode == Mode::Tasks && profile.tiles != 256)) {
            throw std::runtime_error("invalid instrumented execution");
        }
        report(name, wall.count(), s, profile);
    }
}
