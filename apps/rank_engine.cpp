#include "engine/cpu.hpp"
#include "engine/fixtures.hpp"
#include "rank_io.hpp"
#include "rows.hpp"

#ifdef WARPDB_CUDA
#include "engine/gpu.hpp"
#include "engine/partition.hpp"
#endif

#include <array>
#include <iostream>
#include <limits>
#include <string_view>

namespace {
using namespace warpdb;
constexpr unsigned world = 2;

Dataset fixture(std::string_view name) {
    if (name == "trades-small") return trades_small();
    if (name == "uniform") return join_skew(Distribution::Uniform);
    if (name == "concentrated") return join_skew(Distribution::Concentrated);
    if (name == "single-key") return join_skew(Distribution::SingleKey);
    throw std::invalid_argument("unknown rank fixture");
}

unsigned owner(std::int32_t key) {
    // Both relations and every transport must agree on unsigned 32-bit wraparound.
    return ((static_cast<std::uint32_t>(key) ^ 42u) * 2654435761u) % world;
}

std::array<Dataset, world> partition(const Dataset& data, std::string_view backend) {
#ifdef WARPDB_CUDA
    if (backend == "direct") return partition_gpu(data);
#endif
    if (backend != "cpu") throw std::invalid_argument("unsupported partition backend");
    std::array<Dataset, world> parts;
    const auto& [t, l] = data;
    for (std::uint64_t i = 0; i < t.size(); ++i) {
        auto& out = parts[owner(t.symbol_id[i])].trades;
        out.trade_id.push_back(t.trade_id[i]);
        out.symbol_id.push_back(t.symbol_id[i]);
        out.ts.push_back(t.ts[i]);
        out.price_ticks.push_back(t.price_ticks[i]);
        out.qty.push_back(t.qty[i]);
    }
    for (std::uint64_t i = 0; i < l.size(); ++i) {
        auto& out = parts[owner(l.symbol_id[i])].labels;
        out.symbol_id.push_back(l.symbol_id[i]);
        out.portfolio_id.push_back(l.portfolio_id[i]);
    }
    return parts;
}

QueryResult query(const Dataset& data, std::string_view backend) {
    // All local groups must reach the global merge. A locally low-ranked
    // portfolio can become the largest after its partials are combined.
    TurnoverPlan plan;
    plan.limit = std::numeric_limits<std::uint64_t>::max();
    if (backend == "cpu") return execute(data, plan);
#ifdef WARPDB_CUDA
    if (backend == "direct") return execute_gpu(data, plan, GpuOptions{.mode = Mode::Tiles});
#endif
    throw std::invalid_argument("unsupported query backend");
}

void check_world(std::string_view value) {
    // The rank map and the device partition output both have exactly two slots.
    if (value != "2") throw std::invalid_argument("expected world size 2");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view command = argc > 1 ? argv[1] : "";
        if (command == "shard" && argc == 6) {
            check_world(argv[4]);
            const std::string_view rank = argv[3];
            if (rank != "0" && rank != "1") throw std::invalid_argument("expected rank 0 or 1");
            std::filesystem::create_directories(argv[5]);
            rank_io::save(fixture(argv[2]), argv[5], ".bin", rank == "1" ? 1u : 0u, world);
        } else if (command == "query" && argc == 4) {
            print_rows(query(rank_io::load(argv[3]), argv[2]).rows);
        } else if (command == "partition" && argc == 5) {
            check_world(argv[3]);
            const auto data = rank_io::load(argv[4]);
            const auto parts = partition(data, argv[2]);
            if (parts[0].trades.size() + parts[1].trades.size() != data.trades.size() ||
                parts[0].labels.size() + parts[1].labels.size() != data.labels.size()) {
                throw std::runtime_error("partition lost or duplicated rows");
            }
            for (unsigned rank = 0; rank < world; ++rank) {
                rank_io::save(parts[rank], argv[4], "." + std::to_string(rank) + ".bin");
            }
        } else {
            throw std::invalid_argument("expected shard FIXTURE RANK WORLD DIR, "
                                        "partition BACKEND WORLD DIR or query BACKEND DIR");
        }
    } catch (const std::exception& error) {
        std::cerr << "rank_engine: " << error.what() << '\n';
        return 1;
    }
}
