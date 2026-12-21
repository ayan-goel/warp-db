#pragma once

#include "prepared.hpp"

struct CUstream_st;

namespace warpdb::analytics {

// A local top ten can discard a global winner. Export every portfolio in
// key order, including empty slots, and return the number of slots.
Plan prepare_host_rank(const Tape&, bool resident);
Plan prepare_packed_rank(const Tape&, bool resident);

// Optional statistics describe the complete image and the selected prefix.
Plan prepare_window_rank(const Tape&, bool resident, bool prune, bool direct,
                         std::size_t* sizes = nullptr);

Plan prepare_price_rank(const Tape&, bool resident, bool direct, std::size_t* sizes = nullptr);

Plan prepare_market_rank(const Tape&, bool resident, std::size_t* sizes = nullptr, bool force_sort = false);

class RankGraph;

// The dense rank owns both the graph and its captured buffers. A bank
// borrows them only while the caller retains exclusive use of that rank.
struct BankSource {
    CUstream_st* stream{};
    unsigned long long* totals{};
    RankGraph* graph{};
    unsigned groups{};
};

BankSource bank_source(Prepared* plan);

} // namespace warpdb::analytics
