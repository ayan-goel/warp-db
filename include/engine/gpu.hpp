#pragma once

#include "engine/cpu.hpp"

#include <cstddef>

namespace warpdb {

// Only expansion changes backend. Selection, probe, and finalization remain direct.
enum class Mode { Rows, Tiles, Graph, Persistent, GridStride, Tasks };

struct GpuOptions {
    Mode mode = Mode::Tiles;
    unsigned tile_size = 4096;
    std::size_t budget_bytes = 0;
    bool diagnostics = false;
    unsigned workers = 0;
    unsigned threads = 128;
    Profile* profile = nullptr;
};

[[nodiscard]] QueryResult execute_gpu(const Dataset&, const TurnoverPlan&, const GpuOptions&);

// Batch-local row IDs never escape a streaming query. Only the global rows
// and accounting are returned after every partition has been merged.
[[nodiscard]] QueryResult execute_streamed(const Dataset&, const TurnoverPlan&, const GpuOptions&);

} // namespace warpdb
