#include "prepared.hpp"
#include "host_rank.hpp"
#include "host_bank.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <stdexcept>

namespace {
// Python's ctypes view uses the native 64-bit ABI. Reject a build that
// would silently produce different strides for the returned rows.
static_assert(sizeof(warpdb::Revenue) == 24 && offsetof(warpdb::Revenue, revenue) == 16);
static_assert(sizeof(warpdb::Customers) == 16 && sizeof(warpdb::Orders) == 32 &&
              sizeof(warpdb::LineItems) == 48);

thread_local char error[512];

template <class F>
int invoke(F run) noexcept {
    // Exceptions cannot cross a C boundary. Use fixed storage so reporting
    // an allocation failure does not require another allocation.
    error[0] = '\0';
    try {
        return run();
    } catch (const std::exception& e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
    } catch (...) {
        std::snprintf(error, sizeof(error), "unknown analytics failure");
    }
    return -1;
}
} // namespace

extern "C" int warpdb_q6(warpdb::LineItems lines, std::int64_t* out) noexcept {
    return invoke([&] {
        if (!out) throw std::invalid_argument("missing Q6 output");
        *out = warpdb::q6(lines);
        return 1;
    });
}

extern "C" int warpdb_q3(warpdb::Customers customers, warpdb::Orders orders,
                         warpdb::LineItems lines, warpdb::Revenue* out) noexcept {
    return invoke([&] {
        if (!out) throw std::invalid_argument("missing Q3 output");
        const auto rows = warpdb::q3(customers, orders, lines);
        std::copy(rows.begin(), rows.end(), out);
        return static_cast<int>(rows.size());
    });
}

extern "C" const char* warpdb_error() noexcept {
    return error;
}

using warpdb::analytics::Prepared;

extern "C" int prepare_compact_scan(warpdb::LineItems lines, Prepared** out) noexcept {
    return invoke([&] {
        if (!out) throw std::invalid_argument("missing compact handle");
        *out = warpdb::analytics::prepare_compact(lines).release();
        return 0;
    });
}

extern "C" int prepare_scan(warpdb::LineItems lines, bool resident, Prepared** out) noexcept {
    return invoke([&] {
        if (!out) throw std::invalid_argument("missing scan handle");
        *out = warpdb::analytics::prepare_q6(lines, resident).release();
        return 0;
    });
}

extern "C" int prepare_orders(warpdb::Customers buyers, warpdb::Orders orders, warpdb::LineItems lines,
                              bool resident, Prepared** out) noexcept {
    return invoke([&] {
        if (!out) throw std::invalid_argument("missing order handle");
        *out = warpdb::analytics::prepare_q3(buyers, orders, lines, resident).release();
        return 0;
    });
}

extern "C" int prepare_turnover(const warpdb::Tape* tape, bool resident, Prepared** out) noexcept {
    return invoke([&] {
        if (!out || !tape) throw std::invalid_argument("missing trade handle");
        *out = warpdb::analytics::prepare_tape(*tape, resident).release();
        return 0;
    });
}

extern "C" int prepare_shard(const warpdb::Tape* tape, bool resident, int device,
                             Prepared** out) noexcept {
    return invoke([&] {
        if (!out || !tape) throw std::invalid_argument("missing shard handle");
        *out = warpdb::analytics::prepare_partials(*tape, resident, device).release();
        return 0;
    });
}

extern "C" int execute_prepared(Prepared* plan, void* out, std::size_t bytes) noexcept {
    return invoke([&] {
        if (!plan) throw std::invalid_argument("missing plan");
        return plan->execute(out, bytes);
    });
}

extern "C" void release_prepared(Prepared* plan) noexcept { delete plan; }

extern "C" int grouped_orders(warpdb::Customers customers, warpdb::Orders orders,
                              warpdb::LineItems lines, bool resident, Prepared** out) noexcept {
    return invoke([&] {
        if (!out) throw std::invalid_argument("missing grouped order handle");
        *out = warpdb::analytics::prepare_grouped_orders(customers, orders, lines, resident).release();
        return 0;
    });
}

extern "C" int grouped_tape(const warpdb::Tape* tape, bool resident, Prepared** out) noexcept {
    return invoke([&] {
        if (!out || !tape) throw std::invalid_argument("missing grouped trade handle");
        *out = warpdb::analytics::prepare_grouped_tape(*tape, resident).release();
        return 0;
    });
}

extern "C" int fast_scan(warpdb::LineItems lines, bool resident, Prepared** out) noexcept {
    return invoke([&] {
        if (!out) throw std::invalid_argument("missing scan handle");
        *out = warpdb::analytics::prepare_fast_scan(lines, resident).release();
        return 0;
    });
}

extern "C" int fast_orders(warpdb::Customers customers, warpdb::Orders orders,
                           warpdb::LineItems lines, bool resident, Prepared** out) noexcept {
    return invoke([&] {
        if (!out) throw std::invalid_argument("missing orders handle");
        *out = warpdb::analytics::prepare_fast_orders(customers, orders, lines, resident).release();
        return 0;
    });
}

extern "C" int prepare_blocks(Prepared* const* plans, unsigned count, bool packed, Prepared** out) noexcept {
    return invoke([&] {
        if (!out) throw std::invalid_argument("missing block plan handle");
        *out = warpdb::analytics::prepare_bank(plans, count, packed).release();
        return 0;
    });
}

extern "C" int prepare_market(const warpdb::Tape* tape, bool resident, Prepared** out,
                              std::size_t* sizes, std::size_t capacity) noexcept {
    return invoke([&] {
        if (!out || !tape || !sizes || capacity < 2) throw std::invalid_argument("invalid market arguments");
        *out = warpdb::analytics::prepare_market_rank(*tape, resident, sizes).release();
        return 0;
    });
}

extern "C" int prepare_sorted_market(const warpdb::Tape* tape, bool resident, Prepared** out,
                                     std::size_t* sizes, std::size_t capacity) noexcept {
    return invoke([&] {
        if (!out || !tape || !sizes || capacity < 2) throw std::invalid_argument("invalid market arguments");
        *out = warpdb::analytics::prepare_market_rank(*tape, resident, sizes, true).release();
        return 0;
    });
}

extern "C" int prepare_window(const warpdb::Tape* tape, bool resident, bool prune, bool direct, bool prices,
                              Prepared** out, std::size_t* sizes, std::size_t capacity) noexcept {
    return invoke([&] {
        if (!out || !tape || !sizes || capacity < 2) throw std::invalid_argument("invalid window arguments");
        auto plan = prices ? warpdb::analytics::prepare_price_rank(*tape, resident, direct, sizes)
                           : warpdb::analytics::prepare_window_rank(*tape, resident, prune, direct, sizes);
        *out = plan.release();
        return 0;
    });
}

extern "C" int prepare_host(const warpdb::Tape* tape, bool resident, bool packed,
                            Prepared** out) noexcept {
    return invoke([&] {
        if (!out || !tape) throw std::invalid_argument("missing host rank handle");
        auto prepare = packed ? warpdb::analytics::prepare_packed_rank : warpdb::analytics::prepare_host_rank;
        *out = prepare(*tape, resident).release();
        return 0;
    });
}

extern "C" int fast_tape(const warpdb::Tape* tape, bool resident, Prepared** out) noexcept {
    return invoke([&] {
        if (!out || !tape) throw std::invalid_argument("missing tape handle");
        *out = warpdb::analytics::prepare_fast_tape(*tape, resident).release();
        return 0;
    });
}

#ifdef WARPDB_NCCL
extern "C" int prepare_team(const warpdb::Tape* tape, int ranks, bool resident, Prepared** out) noexcept {
    return invoke([&] {
        if (!out || !tape) throw std::invalid_argument("missing collective handle");
        *out = warpdb::analytics::prepare_collective(*tape, ranks, resident).release();
        return 0;
    });
}

extern "C" int prepare_grouped_team(const warpdb::Tape* tape, int ranks, Prepared** out) noexcept {
    return invoke([&] {
        if (!out || !tape) throw std::invalid_argument("missing grouped team handle");
        *out = warpdb::analytics::prepare_collective(*tape, ranks, true, true).release();
        return 0;
    });
}

extern "C" int prepare_symbol_team(const warpdb::Tape* tape, int ranks, bool resident,
                                   bool grouped, Prepared** out) noexcept {
    return invoke([&] {
        if (!out || !tape) throw std::invalid_argument("missing symbol team handle");
        *out = warpdb::analytics::prepare_collective(*tape, ranks, resident, grouped, true).release();
        return 0;
    });
}

extern "C" int replay_team(Prepared* plan, bool enabled) noexcept {
    return invoke([&] {
        if (!plan) throw std::invalid_argument("missing plan");
        warpdb::analytics::replay_collective(*plan, enabled);
        return 0;
    });
}

extern "C" int audit_team(Prepared* plan, std::uint64_t* out, std::size_t words,
                          float* ms, int count) noexcept {
    return invoke([&] {
        if (!plan) throw std::invalid_argument("missing plan");
        warpdb::analytics::audit_collective(*plan, out, words, ms, count);
        return 0;
    });
}
#endif
