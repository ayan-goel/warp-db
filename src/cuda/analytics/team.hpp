#pragma once

#include "resources.cuh"

#include <nccl.h>

#include <array>
#include <memory>
#include <stdexcept>

namespace warpdb::analytics {

inline void checked_nccl(ncclResult_t status) {
    if (status != ncclSuccess) throw std::runtime_error(ncclGetErrorString(status));
}

// Communicators belong to one host thread and an ordered device prefix.
// Only sequential, synchronous plans on that thread may reuse the group.
struct Team {
    explicit Team(int count) : size(count) {
        if (size > 1) checked_nccl(ncclCommInitAll(comms.data(), size, nullptr));
    }
    Team(const Team&) = delete;
    ~Team() {
        for (auto comm : comms) {
            if (!comm) continue;
            if (failed) ncclCommAbort(comm);
            else ncclCommDestroy(comm);
        }
    }

    int size;
    bool failed{};
    std::array<ncclComm_t, 8> comms{};
};

inline std::shared_ptr<Team> team_for(int count) {
    if (count < 1 || count > 8) throw std::invalid_argument("expected 1 to 8 devices");
    int available{};
    cuda::check(cudaGetDeviceCount(&available), "count collective devices");
    if (available < count) throw std::invalid_argument("insufficient devices");
    thread_local std::array<std::weak_ptr<Team>, 9> cache;
    auto team = cache[count].lock();
    if (!team || team->failed) {
        team = std::make_shared<Team>(count);
        cache[count] = team;
    }
    return team;
}
} // namespace warpdb::analytics
