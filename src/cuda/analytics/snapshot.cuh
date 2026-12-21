#pragma once

#include "prepared.hpp"
#include "columns.cuh"

#include <cstring>
#include <functional>

namespace warpdb::analytics {

class Snapshot final : public Prepared {
public:
    Snapshot(std::size_t input_bytes, std::size_t scratch_bytes, bool resident)
        : columns(budget(input_bytes, 0)), scratch(budget(scratch_bytes, 0)) {
        if (!resident) {
            // Bound page-locked memory per plan. Silent pageable fallback
            // would make the pinned measurements impossible to interpret.
            if (input_bytes > (256ull << 20)) throw std::length_error("pinned input over 256 MiB");
            check(cudaMallocHost(&pinned, input_bytes), "allocate pinned snapshot");
        }
    }

    ~Snapshot() override {
        cudaStreamSynchronize(stream.get());
        if (pinned) cudaFreeHost(pinned);
    }

    template<class T>
    const T* add(const T* source, std::size_t count) {
        if (!count) return nullptr;
        const auto bytes = count * sizeof(T);
        if (!source || used % alignof(T) || bytes > columns.bytes() - used) {
            throw std::invalid_argument("invalid snapshot layout");
        }
        auto* dest = columns.data() + used;
        if (pinned) {
            std::memcpy(pinned + used, source, bytes);
        } else {
            // Complete registration before borrowed host columns can expire.
            check(cudaMemcpyAsync(dest, source, bytes, cudaMemcpyHostToDevice, stream.get()),
                  "load resident column");
        }
        used += bytes;
        return reinterpret_cast<const T*>(dest);
    }

    template<class T, class F>
    const T* encode(std::size_t count, F encode_row) {
        // Write the entire transfer directly into locked storage. A second
        // staging array would double peak host memory for this snapshot.
        if (!pinned || used || count != columns.bytes() / sizeof(T) || columns.bytes() % sizeof(T)) {
            throw std::invalid_argument("invalid packed snapshot layout");
        }
        auto* rows = reinterpret_cast<T*>(pinned);
        for (std::size_t i = 0; i < count; ++i) rows[i] = encode_row(i);
        used = columns.bytes();
        return reinterpret_cast<const T*>(columns.data());
    }

    template<class T, class F>
    void bind(std::size_t count, F operation) {
        if (used != columns.bytes()) throw std::logic_error("incomplete snapshot");
        stream.wait();
        required = count * sizeof(T);
        compute = [this, op = std::move(operation)](void* out) {
            return op(scratch, stream, static_cast<T*>(out));
        };
    }

    int execute(void* output, std::size_t bytes) override {
        if (!output || bytes < required || !compute) throw std::invalid_argument("invalid output");
        // Only immutable input survives across calls. Wait for the prior
        // query before recycling the arena, including after a failed launch.
        scratch.reset(stream);
        if (pinned) {
            check(cudaMemcpyAsync(columns.data(), pinned, used, cudaMemcpyHostToDevice, stream.get()),
                  "upload pinned columns");
        }
        return compute(output);
    }

private:
    Stream stream;
    cuda::DeviceBuffer<std::uint8_t> columns;
    Arena scratch;
    std::uint8_t* pinned{};
    std::size_t used{}, required{};
    std::function<int(void*)> compute;
};
} // namespace warpdb::analytics
