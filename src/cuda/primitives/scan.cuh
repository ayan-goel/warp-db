#pragma once

#include <cstddef>
#include <cstdint>

namespace warpdb::cuda {

class Arena;
class Stream;

[[nodiscard]] std::size_t scan_scratch_bytes(std::uint64_t count);

// The caller must bound the sum by UINT64_MAX and reserve count + 1 outputs.
// Keep both buffers and the arena live until the stream completes the sentinel.
void exclusive_scan(const std::uint64_t* input, std::uint64_t* offsets, std::uint64_t count,
                    Arena& arena, const Stream& stream);

} // namespace warpdb::cuda
