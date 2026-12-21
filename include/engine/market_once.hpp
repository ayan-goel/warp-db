#pragma once

#include <cstdint>

// Borrow n immutable rows for one call. Pair IDs are 0..11, timestamps are
// UTC milliseconds within a day, prices fit 30 bits, and quantities are
// nonnegative. Supply 24 words for the twelve afternoon sums and counts.
// Return 12 on success or -1 without publishing a partial result.
extern "C" int warpdb_market_cpu(std::uint64_t n, const std::int32_t* symbol,
                                 const std::int64_t* ms, const std::int64_t* price,
                                 const std::int32_t* qty, std::uint64_t* out,
                                 unsigned threads) noexcept;

// Available in warpdb_analytics. The host retains ownership of the input
// and output buffers until the synchronous GPU reduction returns.
extern "C" int warpdb_market_gpu(std::uint64_t n, const std::int32_t* symbol,
                                 const std::int64_t* ms, const std::int64_t* price,
                                 const std::int32_t* qty, std::uint64_t* out) noexcept;
