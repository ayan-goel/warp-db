#pragma once

#include "fast_tape.hpp"
#include "resources.cuh"

namespace warpdb::analytics {

// Each snapshot owns stable device and pinned addresses. Capture only the
// rank-local work so all peers still enter NCCL in the same host order.
class RankGraph {
public:
    template<class Source>
    explicit RankGraph(Source& tape) : stream_(tape.stream()) {
        cudaGraph_t graph{};
        cuda::check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal),
                    "begin rank capture");
        try {
            tape.enqueue();
        } catch (...) {
            // End invalidated captures before the tape drains its streams.
            cudaStreamEndCapture(stream_, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        cuda::check(cudaStreamEndCapture(stream_, &graph), "join rank upload and compute");
        const auto status = cudaGraphInstantiateWithFlags(&exec_, graph, 0);
        cudaGraphDestroy(graph);
        cuda::check(status, "instantiate rank graph");
    }
    RankGraph(const RankGraph&) = delete;
    RankGraph& operator=(const RankGraph&) = delete;
    ~RankGraph() { cudaGraphExecDestroy(exec_); }

    void launch() const {
        cuda::check(cudaGraphLaunch(exec_, stream_), "submit rank graph");
    }

private:
    cudaStream_t stream_;
    cudaGraphExec_t exec_{};
};

} // namespace warpdb::analytics
