#pragma once

#include "engine/gpu.hpp"
#include "expand.cuh"
#include "resources.cuh"

namespace warpdb::cuda {

// The caller owns the stream and all device buffers through the last launch.
// Rebuild after a shape or pointer change and clear aggregates before each submit.
class Schedule {
public:
    Schedule(const Expansion& work, const GpuOptions& options, Arena& arena, const Stream& stream);
    ~Schedule();
    Schedule(const Schedule&) = delete;
    Schedule& operator=(const Schedule&) = delete;

    void submit(const Stream& stream);

private:
    Expansion work_;
    Mode mode_;
    unsigned tile_size_;
    unsigned workers_;
    unsigned threads_;
    std::uint64_t tiles_{};
    unsigned long long* cursor_{};
    cudaGraphExec_t graph_{};
    cudaStream_t stream_;
};

} // namespace warpdb::cuda
