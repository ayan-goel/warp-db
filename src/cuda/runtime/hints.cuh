#pragma once

#ifdef __CUDACC__
#include <cuda/atomic>
#include <cuda/std/atomic>
#endif

namespace warpdb::cuda {

class Arena;
class Stream;

// Hints are advisory. A failed operation must fall back to task-state scanning,
// and a successful pop still requires a claim on the referenced task.
struct HintRing {
    using Word = unsigned long long;
    struct Slot {
        Word sequence;
        unsigned id;
    };
    struct Cursors {
        Word producer;
        Word consumer;
    };

    Slot* slots;
    Cursors* cursors;
    unsigned capacity;

#ifdef __CUDACC__
    using Atomic = ::cuda::atomic_ref<Word, ::cuda::thread_scope_device>;

    __device__ bool push(unsigned id) const {
        if (!capacity) return false;
        Atomic tail(cursors->producer);
        Word pos = tail.load(::cuda::std::memory_order_relaxed);
        // Stop accepting hints before the consumer's next free sequence wraps.
        // Reusing a generation could let a delayed producer claim a newer slot.
        if (pos > (~0ULL >> 1) - capacity) return false;
        auto& slot = slots[pos % capacity];
        Atomic sequence(slot.sequence);

        // INVARIANT: 2p is free for producer p, 2p+1 is ready for consumer p.
        // Distinct phases keep a full single-slot ring from appearing free.
        if (sequence.load(::cuda::std::memory_order_acquire) != 2 * pos) return false;
        if (!tail.compare_exchange_strong(pos, pos + 1, ::cuda::std::memory_order_relaxed)) {
            return false;
        }
        slot.id = id;
        sequence.store(2 * pos + 1, ::cuda::std::memory_order_release);
        return true;
    }

    __device__ bool pop(unsigned& id) const {
        if (!capacity) return false;
        Atomic head(cursors->consumer);
        Word pos = head.load(::cuda::std::memory_order_relaxed);
        auto& slot = slots[pos % capacity];
        Atomic sequence(slot.sequence);

        // Only the winning consumer may read the payload. The release after
        // that read prevents the next producer from overwriting it too early.
        if (sequence.load(::cuda::std::memory_order_acquire) != 2 * pos + 1) return false;
        if (!head.compare_exchange_strong(pos, pos + 1, ::cuda::std::memory_order_relaxed)) {
            return false;
        }
        id = slot.id;
        sequence.store(2 * (pos + capacity), ::cuda::std::memory_order_release);
        return true;
    }
#endif
};

[[nodiscard]] HintRing make_ring(unsigned capacity, Arena& arena, const Stream& stream);

} // namespace warpdb::cuda
