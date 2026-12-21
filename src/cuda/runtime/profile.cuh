#pragma once

#include "arena.cuh"
#include "engine/profile.hpp"

#include <array>
#include <chrono>
#include <optional>

namespace warpdb::cuda {

class Timeline {
    using Clock = std::chrono::steady_clock;
    static constexpr std::size_t boundaries = 8;
    struct Mark {
        Event event;
        Clock::time_point host;
        const char* name;
        std::size_t live;
    };
    std::optional<std::array<Mark, boundaries>> marks_;
    std::size_t count_{};
    Profile* profile_;
    const Stream& stream_;
    const Arena& arena_;

public:
    Timeline(Profile* output, const Stream& stream, const Arena& arena)
        : profile_(output), stream_(stream), arena_(arena) {
        // Normal benchmarks create no events and collect no host timestamps.
        if (profile_) {
            *profile_ = {};
            marks_.emplace();
            mark("start");
        }
    }

    void mark(const char* name) {
        if (!profile_) return;
        auto& m = marks_->at(count_++);
        m.name = name;
        m.live = arena_.used_bytes();
        m.event.record(stream_);
        m.host = Clock::now();
    }

    void finish() {
        if (!profile_) return;
        // Drain once at the end. Synchronizing every boundary would distort
        // launch gaps and change the schedule under observation.
        stream_.wait();
        for (std::size_t i = 1; i < count_; ++i) {
            const auto& a = (*marks_)[i - 1];
            const auto& b = (*marks_)[i];
            std::chrono::duration<double, std::milli> elapsed = b.host - a.host;
            profile_->phases.push_back({b.name, b.event.elapsed_since(a.event),
                                        elapsed.count(), b.live});
        }
    }
};

} // namespace warpdb
