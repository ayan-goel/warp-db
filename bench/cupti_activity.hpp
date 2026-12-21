#pragma once

#include <cupti.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace warpdb::trace {

struct Event {
    const char* kind;
    std::string name;
    std::uint64_t start, end;
    std::uint32_t device, stream, correlation;
    std::uint64_t bytes = 0;
    int grid_x = 0, block_x = 0, registers = 0;
};

// CUPTI owns the callback threads. Keep their state alive across query
// unwinding, and copy every borrowed string before returning a buffer.
inline std::mutex lock;
inline std::vector<Event> events;
inline std::atomic_bool failed{false};
inline std::atomic_size_t dropped{0};

inline void save(const CUpti_Activity* activity) {
    switch (activity->kind) {
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
        const auto& k = *reinterpret_cast<const CUpti_ActivityKernel9*>(activity);
        events.push_back({"kernel", k.name ? k.name : "", k.start, k.end, k.deviceId,
                          k.streamId, k.correlationId, 0, k.gridX, k.blockX, k.registersPerThread});
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY: {
        const auto& m = *reinterpret_cast<const CUpti_ActivityMemcpy6*>(activity);
        const char* direction = m.copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD ? "HtoD" :
                                m.copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOH ? "DtoH" : "other";
        events.push_back({"memcpy", direction, m.start, m.end, m.deviceId,
                          m.streamId, m.correlationId, m.bytes});
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMSET: {
        const auto& m = *reinterpret_cast<const CUpti_ActivityMemset4*>(activity);
        events.push_back({"memset", "memset", m.start, m.end, m.deviceId,
                          m.streamId, m.correlationId, m.bytes});
        break;
    }
    default:
        break;
    }
}

inline void CUPTIAPI request(std::uint8_t** buffer, std::size_t* bytes,
                             std::size_t* max_records) noexcept {
    // Allow CUPTI to fill the entire buffer. Allocation failure invalidates
    // this diagnostic even if later requests succeed.
    *max_records = 0;
    *bytes = 1 << 20;
    *buffer = static_cast<std::uint8_t*>(std::malloc(*bytes));
    if (!*buffer) {
        *bytes = 0;
        failed = true;
    }
}

inline void CUPTIAPI complete(CUcontext context, std::uint32_t stream, std::uint8_t* buffer,
                              std::size_t, std::size_t valid) noexcept {
    try {
        std::size_t lost = 0;
        if (cuptiActivityGetNumDroppedRecords(context, stream, &lost) != CUPTI_SUCCESS) {
            failed = true;
        }
        dropped += lost;
        std::lock_guard guard(lock);
        CUpti_Activity* record = nullptr;
        while (valid) {
            const auto status = cuptiActivityGetNextRecord(buffer, valid, &record);
            if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
            if (status != CUPTI_SUCCESS || !record) {
                failed = true;
                break;
            }
            save(record);
        }
    } catch (...) {
        // Never propagate C++ allocation failures through a CUPTI callback.
        failed = true;
    }
    std::free(buffer);
}

} // namespace warpdb::trace
