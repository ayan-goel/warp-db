#pragma once

#include "prepared.hpp"

struct CUstream_st;

namespace warpdb::analytics {
enum class WindowLayout { time, price, market, sorted_market };

class WindowTape {
public:
    WindowTape(const Tape&, bool resident, bool prune, bool direct, std::size_t* sizes,
               WindowLayout layout = WindowLayout::time);
    ~WindowTape();
    CUstream_st* stream() const;
    unsigned long long* totals() const;
    void enqueue();

private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace warpdb::analytics
