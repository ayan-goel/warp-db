#include "cupti_activity.hpp"
#include "engine/fixtures.hpp"
#include "engine/gpu.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace warpdb;

bool success(CUptiResult status, const char* operation) {
    if (status == CUPTI_SUCCESS) return true;
    const char* message = nullptr;
    cuptiGetResultString(status, &message);
    std::cerr << operation << " failed (" << status << ") "
              << (message ? message : "unknown CUPTI error") << '\n';
    return false;
}

bool publish(bool ready, bool verified) {
    std::lock_guard guard(trace::lock);
    // CUPTI may deliver buffers out of order. Preserve absolute timestamps
    // and correlation IDs for inspection of transfers and scheduling gaps.
    std::sort(trace::events.begin(), trace::events.end(),
              [](const auto& a, const auto& b) { return a.start < b.start; });
    bool upload = false, download = false, workers = false, reset = false;
    std::size_t invalid = 0;
    for (const auto& event : trace::events) {
        if (!event.start || event.end < event.start || event.name.empty() ||
            event.name.find_first_of("\r\n\t") != std::string::npos) {
            ++invalid;
            continue;
        }
        upload |= event.name == "HtoD";
        download |= event.name == "DtoH";
        reset |= event.name == "memset";
        workers |= event.name.find("workers") != std::string::npos;
        std::cout << "{\"kind\":\"" << event.kind << "\",\"name\":" << std::quoted(event.name)
                  << ",\"device\":" << event.device << ",\"stream\":" << event.stream
                  << ",\"correlation_id\":" << event.correlation << ",\"start_ns\":" << event.start
                  << ",\"end_ns\":" << event.end << ",\"bytes\":" << event.bytes
                  << ",\"grid_x\":" << event.grid_x << ",\"block_x\":" << event.block_x
                  << ",\"registers_per_thread\":" << event.registers << "}\n";
    }
    // A correct result alone cannot establish that the worker kernel,
    // resets and both transfer directions were actually captured.
    const bool captured = ready && verified && !trace::failed && !trace::dropped && !invalid &&
                          workers && upload && download && reset;
    std::cout << std::boolalpha
              << "{\"kind\":\"status\",\"distribution\":\"concentrated\",\"mode\":\"persistent\""
              << ",\"captured\":" << captured << ",\"verified\":" << verified
              << ",\"events\":" << trace::events.size() - invalid << ",\"invalid\":" << invalid
              << ",\"dropped\":" << trace::dropped.load() << ",\"callback_error\":" << trace::failed.load()
              << ",\"workers\":" << workers << ",\"upload\":" << upload
              << ",\"download\":" << download << ",\"memset\":" << reset << "}\n" << std::flush;
    if (!captured || !std::cout) std::cerr << "incomplete CUPTI capture\n";
    return captured && std::cout.good();
}
} // namespace

int main() {
    constexpr std::array kinds{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                               CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET};
    const bool registered = success(cuptiActivityRegisterCallbacks(trace::request, trace::complete),
                                    "register activity buffers");
    std::size_t enabled = 0;
    while (registered && enabled < kinds.size() &&
           success(cuptiActivityEnable(kinds[enabled]), "enable activity")) {
        ++enabled;
    }

    bool ready = enabled == kinds.size();
    bool verified = false;
    try {
        const auto data = join_skew(Distribution::Concentrated);
        const auto expected = execute(data);
        const auto actual = execute_gpu(data, {}, GpuOptions{.mode = Mode::Persistent});
        // Flush only after device completion. A forced CUPTI flush can otherwise
        // return incomplete records with missing end timestamps.
        const auto status = cudaDeviceSynchronize();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        if (expected.offsets.back() != 1'048'576 || expected.rows.size() != 10 ||
            actual.rows != expected.rows) throw std::runtime_error("E1 query verification failed");
        verified = true;
    } catch (const std::exception& error) {
        std::cerr << "device=0 query=E1 mode=persistent error=" << error.what() << '\n';
    }
    if (registered) {
        ready &= success(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "flush activities");
        while (enabled) ready &= success(cuptiActivityDisable(kinds[--enabled]), "disable activity");
    }
    const bool captured = publish(ready, verified);
    if (!verified) return 1;
    return captured ? 0 : 2;
}
