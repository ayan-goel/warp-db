#include "hints.cuh"
#include "arena.cuh"
#include "resources.cuh"

namespace warpdb::cuda {
namespace {

__global__ void initialize(HintRing ring) {
    const auto index = blockIdx.x * blockDim.x + threadIdx.x;
    // The first producer of slot i expects ticket i, so zeroing every slot
    // would disable progress after the first push on multi-slot rings.
    if (index < ring.capacity) ring.slots[index].sequence = 2ULL * index;
    if (index == 0) *ring.cursors = {};
}

} // namespace

HintRing make_ring(unsigned capacity, Arena& arena, const Stream& stream) {
    if (!capacity) return {};
    HintRing ring{arena.allocate<HintRing::Slot>(capacity), arena.allocate<HintRing::Cursors>(1),
                  capacity};
    // Stream order publishes the initial generations before any worker can claim them.
    constexpr unsigned threads = 128;
    const auto blocks = 1 + (capacity - 1) / threads;
    initialize<<<blocks, threads, 0, stream.get()>>>(ring);
    check(cudaGetLastError(), "initialize ready-hint ring");
    return ring;
}

} // namespace warpdb::cuda
