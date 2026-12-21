#include "arena.cuh"

#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
using namespace warpdb::cuda;

void check_arena() {
    Stream stream;
    Arena empty(0);
    if (empty.allocate<int>(0) != nullptr) throw std::runtime_error("nonempty zero allocation");

    Arena arena(136);
    auto* first = arena.allocate<std::uint8_t>(1);
    auto* second = arena.allocate<std::uint64_t>(1);
    if (reinterpret_cast<std::uintptr_t>(first) % 128 ||
        reinterpret_cast<std::uintptr_t>(second) % 128 ||
        arena.capacity_bytes() != 136 || arena.used_bytes() != 136 ||
        arena.requested_bytes() != 9) {
        throw std::runtime_error("incorrect arena alignment or accounting");
    }

    // Different byte patterns expose overlapping allocations. Each reset
    // must finish the reads before a new stage borrows the same addresses.
    std::uint8_t byte = 0;
    std::uint64_t word = 0;
    check(cudaMemsetAsync(first, 0x2a, sizeof(byte), stream.get()), "initialize byte");
    check(cudaMemsetAsync(second, 0xab, sizeof(word), stream.get()), "initialize word");
    check(cudaMemcpyAsync(&byte, first, sizeof(byte), cudaMemcpyDeviceToHost, stream.get()),
          "read byte");
    check(cudaMemcpyAsync(&word, second, sizeof(word), cudaMemcpyDeviceToHost, stream.get()),
          "read word");
    arena.reset(stream);
    check(cudaStreamQuery(stream.get()), "check stream after arena reset");
    if (byte != 0x2a || word != 0xababababababababULL) {
        throw std::runtime_error("overlapping arena allocations");
    }
    if (arena.used_bytes() != 0 || arena.peak_bytes() != 136 ||
        arena.allocate<std::uint8_t>(136) != first) {
        throw std::runtime_error("stage reset failed to release storage");
    }
}
} // namespace

int main() {
    try {
        warpdb::cuda::check(cudaSetDevice(0), "select device");
        check_arena();
    } catch (const std::exception& e) {
        std::cerr << "device=0 query=arena stage=storage error=" << e.what() << '\n';
        return 1;
    }
}
