#pragma once

#include "engine/cpu.hpp"

#include <cstddef>
#include <cstdint>

// A packed bank contains 4,096 low-45-bit sums with counts in the upper bits.
// Return 1,089 words for a summary, or -1 on invalid input.
extern "C" int summarize_rank(const std::uint64_t* row, std::size_t words,
                              std::uint64_t* out, std::size_t capacity) noexcept;

// Only a return of ten publishes results. Zero requires a full merge of
// the original packed ranks. Reject invalid messages on -1.
extern "C" int certify_ranks(const std::uint64_t* rows, std::size_t words, unsigned ranks,
                            warpdb::Group* out, std::size_t capacity) noexcept;
