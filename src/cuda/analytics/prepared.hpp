#pragma once

#include "engine/analytics.hpp"
#include "engine/tape.hpp"

#include <memory>

namespace warpdb::analytics {

// A plan owns a snapshot of its inputs. Run and destroy it on the creating
// CUDA device. One caller at a time owns its scratch arena and stream.
class Prepared {
public:
    virtual ~Prepared() = default;
    virtual int execute(void* output, std::size_t bytes) = 0;
};

using Plan = std::unique_ptr<Prepared>;
Plan prepare_grouped_tape(const Tape&, bool resident);
Plan prepare_grouped_orders(Customers, Orders, LineItems, bool resident);
Plan prepare_fast_scan(LineItems, bool resident);
Plan prepare_fast_orders(Customers, Orders, LineItems, bool resident);
Plan prepare_fast_tape(const Tape&, bool resident);
#ifdef WARPDB_NCCL
Plan prepare_collective(const Tape&, int ranks, bool resident, bool grouped = false, bool partition = false);
void replay_collective(Prepared&, bool);
void audit_collective(Prepared&, std::uint64_t*, std::size_t, float*, int);
#endif
Plan prepare_compact(LineItems);
Plan prepare_q6(LineItems, bool resident);
Plan prepare_q3(Customers, Orders, LineItems, bool resident);
Plan prepare_tape(const Tape&, bool resident);
Plan prepare_partials(const Tape&, bool resident, int device);
} // namespace warpdb::analytics

extern "C" {
int prepare_compact_scan(warpdb::LineItems, warpdb::analytics::Prepared**) noexcept;
int prepare_scan(warpdb::LineItems, bool, warpdb::analytics::Prepared**) noexcept;
int prepare_orders(warpdb::Customers, warpdb::Orders, warpdb::LineItems, bool,
                   warpdb::analytics::Prepared**) noexcept;
int prepare_turnover(const warpdb::Tape*, bool, warpdb::analytics::Prepared**) noexcept;
int prepare_shard(const warpdb::Tape*, bool, int, warpdb::analytics::Prepared**) noexcept;
int execute_prepared(warpdb::analytics::Prepared*, void*, std::size_t) noexcept;
void release_prepared(warpdb::analytics::Prepared*) noexcept;
}
