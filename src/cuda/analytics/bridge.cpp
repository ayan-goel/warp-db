#include "engine/analytics.hpp"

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
