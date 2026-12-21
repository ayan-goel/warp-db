#pragma once

#include "prepared.hpp"

struct CUstream_st;

namespace warpdb::analytics {

// A single caller owns the plan on its creating GPU. Collectives may
// reduce the sums then counts in place on stream() before finish().
class FastTape final : public Prepared {
public:
    FastTape(const Tape&, bool resident, bool grouped = false);
    ~FastTape() override;
    void enqueue();
    CUstream_st* stream() const;
    unsigned long long* totals() const;
    int finish(Group* out);
    int execute(void* output, std::size_t bytes) override;

private:
    struct State;
    std::unique_ptr<State> state_;
};

Plan prepare_fast_tape(const Tape&, bool resident);
Plan prepare_grouped_tape(const Tape&, bool resident);
} // namespace warpdb::analytics
