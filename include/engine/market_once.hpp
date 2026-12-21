#pragma once

#include <cstdint>

// Borrow n immutable rows through this synchronous call. On success publish
// twelve afternoon sums followed by twelve counts. Return -1 without writing
// any result for invalid inputs, overflowing sums or thread creation failure.
extern "C" int warpdb_market_cpu(std::uint64_t n, const std::int32_t* symbol,
                                 const std::int64_t* ms, const std::int64_t* price,
                                 const std::int32_t* qty, std::uint64_t* out,
                                 unsigned threads) noexcept;
