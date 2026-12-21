#pragma once

#include <cstdint>
#include <vector>

namespace warpdb {

// Borrow contiguous host columns for one synchronous call. Customer and
// order keys are zero-based row indices. Dates are YYYYMMDD integers.
struct Customers {
    std::uint64_t size;
    const std::int32_t* segment;
};

struct Orders {
    std::uint64_t size;
    const std::int32_t *customer_id, *order_date, *priority;
};

struct LineItems {
    std::uint64_t size;
    const std::int32_t *order_id, *ship_date, *price_cents, *discount_pct, *quantity;
};

struct Revenue {
    std::int32_t order_id, order_date, priority;
    std::int64_t revenue;
    bool operator==(const Revenue&) const = default;
};

// Both derived queries return cents times percentage points without rounding.
[[nodiscard]] std::int64_t q6(LineItems lines);
[[nodiscard]] std::vector<Revenue> q3(Customers customers, Orders orders, LineItems lines);

} // namespace warpdb

// Callers provide one Q6 scalar or ten Q3 row slots. A negative return
// indicates failure. The error string lasts until this thread's next call.
extern "C" int warpdb_q6(warpdb::LineItems lines, std::int64_t* out) noexcept;
extern "C" int warpdb_q3(warpdb::Customers customers, warpdb::Orders orders,
                         warpdb::LineItems lines, warpdb::Revenue* out) noexcept;
extern "C" const char* warpdb_error() noexcept;
