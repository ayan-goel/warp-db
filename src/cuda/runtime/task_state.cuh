#pragma once

#include "task_runtime.cuh"
#include "hints.cuh"

namespace warpdb::cuda {

enum Phase : unsigned { Waiting, Ready, Running, Split, Done };

struct TaskState {
    unsigned state, pending;
    unsigned long long next, left;
    unsigned completions, marker;
};

struct Counters {
    GraphStats stats;
    unsigned unfinished, error;
    unsigned long long ticket = 0;
};

struct GraphView {
    GraphOptions options;
    unsigned count;
    TileTask* tasks;
    TaskState* states;
    unsigned *first_edge, *successors;
    unsigned *first_parent, *parents;
    HintRing* rings;
    Counters* counters;
};

// Nonzero completion payload lets audit consumers verify predecessor visibility.
constexpr unsigned published_marker = 0x51afe123u;
void launch_graph(const Expansion&, GraphView, const Stream&);

} // namespace warpdb::cuda
