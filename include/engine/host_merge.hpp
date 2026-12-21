#pragma once

#include "engine/cpu.hpp"

#include <cstddef>

// Rank-major input has one sum array followed by one count array per rank.
// Packed input stores the count in the upper 16 bits of each sum word.
// Return up to ten ordered groups, or -1 without publishing on failure.
extern "C" int merge_host_ranks(const std::uint64_t* rows, std::size_t words, unsigned ranks,
                                unsigned groups, bool packed, warpdb::Group* out,
                                std::size_t capacity) noexcept;

extern "C" int merge_block_ranks(const std::uint64_t* rows, std::size_t words, unsigned ranks,
                                 unsigned groups, bool packed, warpdb::Group* out,
                                 std::size_t capacity) noexcept;
