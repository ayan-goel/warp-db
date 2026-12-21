#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace warpdb::cuda {

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

// Each handle has one owner. Report asynchronous failures at an explicit
// wait before reading results, since destructors cannot propagate them.
class Stream {
public:
    Stream() {
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create stream");
    }
    ~Stream() { cudaStreamDestroy(stream_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    cudaStream_t get() const { return stream_; }
    void wait() const { check(cudaStreamSynchronize(stream_), "synchronize stream"); }

private:
    cudaStream_t stream_{};
};

class Event {
public:
    Event() { check(cudaEventCreate(&event_), "create event"); }
    ~Event() { cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t get() const { return event_; }

    void record(const Stream& stream) { record(stream.get()); }

    void record(cudaStream_t stream) {
        check(cudaEventRecord(event_, stream), "record event");
    }

    float elapsed_since(const Event& start) const {
        float ms;
        check(cudaEventElapsedTime(&ms, start.event_, event_), "measure elapsed time");
        return ms;
    }

private:
    cudaEvent_t event_{};
};

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        // A wrapped size would allocate less than the kernel's element range.
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("device allocation size overflow");
        }
        bytes_ = count * sizeof(T);
        if (bytes_) check(cudaMalloc(&data_, bytes_), "allocate buffer");
    }
    ~DeviceBuffer() {
        if (data_) cudaFree(data_);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* data() { return data_; }
    std::size_t bytes() const { return bytes_; }

private:
    T* data_ = nullptr;
    std::size_t bytes_ = 0;
};

} // namespace warpdb::cuda
