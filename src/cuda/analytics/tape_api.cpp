#include "engine/gpu.hpp"
#include "engine/tape.hpp"

#include <algorithm>
#include <numeric>
#include <string>
#include <utility>

namespace {
using namespace warpdb;
thread_local std::string failure;

struct Columns {
    std::uint64_t rows;
    const std::int32_t* symbol;
    const std::int64_t* ts;
    const std::int64_t* price;
    const std::int32_t* qty;
    std::uint64_t labels;
    const std::int32_t* build;
    const std::int32_t* portfolio;
};

template<class T>
std::vector<T> owned(const T* column, std::uint64_t rows) {
    if (!column || !rows || rows > INT32_MAX) throw std::invalid_argument("invalid tape column");
    return {column, column + rows};
}
} // namespace

extern "C" const char* tape_error() noexcept { return failure.c_str(); }

extern "C" Tape* tape_bind(Columns c, unsigned symbols, unsigned portfolios) noexcept {
    try {
        // Register a private host snapshot once, just as DuckDB registers
        // its read-only host columns. No GPU work or filtering occurs here.
        Dataset input;
        auto& [t, l] = input;
        t.symbol_id = owned(c.symbol, c.rows);
        t.ts = owned(c.ts, c.rows);
        t.price_ticks = owned(c.price, c.rows);
        t.qty = owned(c.qty, c.rows);
        t.trade_id.resize(c.rows);
        std::iota(t.trade_id.begin(), t.trade_id.end(), 0LL);
        l.symbol_id = owned(c.build, c.labels);
        l.portfolio_id = owned(c.portfolio, c.labels);
        return new Tape(std::move(input), symbols, portfolios);
    } catch (const std::exception& e) {
        failure = e.what();
        return nullptr;
    }
}

extern "C" void tape_free(Tape* tape) noexcept { delete tape; }

extern "C" int tape_run(const Tape* tape, int device, int mode, Group* output, unsigned limit) noexcept {
    try {
        if (!tape || !output || !limit) throw std::invalid_argument("invalid tape output");
        TurnoverPlan plan{100, 110, limit};
        if (mode < 0 || mode > 2) throw std::invalid_argument("unknown tape mode");
        if (!mode && device != 0) throw std::invalid_argument("direct baseline requires GPU 0");
        const auto rows = mode ? aggregate_tape(*tape, plan, device, mode == 2)
                               : execute_gpu(tape->data(), plan, {}).rows;
        std::copy(rows.begin(), rows.end(), output);
        return static_cast<int>(rows.size());
    } catch (const std::exception& e) {
        failure = e.what();
        return -1;
    }
}
