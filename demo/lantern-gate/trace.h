// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string_view>
#include <vector>

namespace xllama::lantern_gate {

// One trace per run. Only the scene thread appends. Serialize after the
// window loop so a slow disk cannot change the measured frame intervals.
class Trace {
  public:
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    explicit Trace(Time start, std::size_t capacity = 120000) : start_(start), capacity_(capacity) {
        rows_.reserve(capacity);
    }

    void mark(Time now, const char* event, uint64_t turn = 0, int64_t value = 0) {
        if (rows_.size() == capacity_) {
            ++dropped_;
            return;
        }
        if (std::string_view(event) == "cancel")
            pending_cancel_ = turn;
        rows_.push_back({micros(now - start_), event, turn, value});
    }

    void pause(Time now) {
        if (previous_)
            mark(now, "pause");
        previous_.reset();
    }

    void drawn(Time now, uint64_t generated) {
        if (previous_)
            mark(now, "frame_us", 0, micros(now - *previous_));
        else
            mark(now, "resume");
        previous_ = now;
        if (pending_cancel_ && generated != pending_cancel_) {
            mark(now, "cancel_hidden", pending_cancel_);
            pending_cancel_ = 0;
        }
        if (visible_ && visible_ != generated)
            mark(now, "hidden", visible_);
        if (generated && generated != visible_)
            mark(now, "first_visible", generated);
        visible_ = generated;
    }

    void write(std::ostream& out, uint64_t run, Time end, std::size_t peak_mb) const {
        out << "run,time_us,event,turn,value\n";
        for (const auto& row : rows_)
            out << run << ',' << row.us << ',' << row.event << ',' << row.turn << ',' << row.value
                << '\n';
        out << run << ',' << micros(end - start_) << ",dropped,0," << dropped_ << '\n';
        out << run << ',' << micros(end - start_) << ",exit_peak_mb,0," << peak_mb << '\n';
    }

  private:
    static int64_t micros(Clock::duration d) {
        return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
    }
    struct Row {
        int64_t us;
        const char* event;
        uint64_t turn;
        int64_t value;
    };
    Time start_;
    std::size_t capacity_;
    std::vector<Row> rows_;
    std::size_t dropped_ = 0;
    std::optional<Time> previous_;
    uint64_t visible_ = 0;
    uint64_t pending_cancel_ = 0;
};
} // namespace xllama::lantern_gate
