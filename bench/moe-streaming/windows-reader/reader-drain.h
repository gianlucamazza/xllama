// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "uwp/windows_held_reader.h"
#ifdef XLLAMA_READER_PROBE
    #include "xllama/platform.h"
#endif
#include <thread>
#include <utility>

namespace xllama::uwp {

// Synchronous probe worker only. Keep the final drain capability across
// exceptions. A timeout cannot release the stage or the worker's job slot.
class ReaderDrain {
    std::shared_ptr<WindowsInputControl> control_;
    bool done_ = false;

  public:
    explicit ReaderDrain(std::shared_ptr<WindowsInputControl> control)
        : control_(std::move(control)) {}
    ReaderDrain(const ReaderDrain&) = delete;
    ReaderDrain& operator=(const ReaderDrain&) = delete;

    bool finish() noexcept {
        const auto until = Clock::now() + std::chrono::seconds(2);
        while (!done_ && Clock::now() < until)
            done_ = control_->drain_to_terminal();
        return done_;
    }

    bool renew(uint64_t turn, Clock::time_point deadline) {
        if (!done_ || !control_->renew(turn, deadline))
            return false;
        done_ = false;
        return true;
    }

    ~ReaderDrain() {
        if (finish())
            return;
#ifdef XLLAMA_READER_PROBE
        xllama::log_output("[moe-reader] waiting for terminal I/O\n");
#endif
        while (!finish())
            std::this_thread::yield();
    }
};

} // namespace xllama::uwp
