#pragma once

#include "prepared.hpp"

namespace warpdb::analytics {

// A local top ten can discard a global winner. Export every portfolio in
// key order, including empty slots, and return the number of slots.
Plan prepare_host_rank(const Tape&, bool resident);
Plan prepare_packed_rank(const Tape&, bool resident);

class FastTape;
class RankGraph;

// The dense rank owns both the graph and its captured buffers. A bank
// borrows them only while the caller retains exclusive use of that rank.
struct BankSource {
    FastTape* tape{};
    RankGraph* graph{};
    unsigned groups{};
};

BankSource bank_source(Prepared* plan);

} // namespace warpdb::analytics
