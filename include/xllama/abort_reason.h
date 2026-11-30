// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Why a generation was aborted, and the one text that says so.
//
// abort_flag is one bit. llama.cpp reports an abort it was asked for as
// GGML_STATUS_ABORTED (llama_decode returns 2) and logs it in the words of a
// failure, so xllama.log needs a line of its own that says whether somebody
// asked: the caller that owns the flag states what setting it means, the stall
// watchdog names itself, and an abort status with neither is a backend failure
// (#826).
#pragma once

#include <string>
#include <string_view>

namespace xllama {

enum class AbortReason {
    None,             // no abort was requested
    Requested,        // abort_flag set by a caller that did not say why (CLI, bench)
    UserStop,         // GUI: Stop
    ClientDisconnect, // LAN API: the client left the stream
    StallWatchdog,    // inference_progress.h: no progress for stall_timeout_s
};

/// The message for each reason, written out in full: console gates grep these
/// exact texts in xllama.log (scripts/validate-api.sh disconnect), and
/// check-coherence.py requires a grepped text to exist in the sources. Empty
/// for None.
inline const char* abort_message(AbortReason reason) {
    switch (reason) {
    case AbortReason::Requested:
        return "aborted (stop requested)";
    case AbortReason::UserStop:
        return "aborted (user stop)";
    case AbortReason::ClientDisconnect:
        return "aborted (client disconnected)";
    case AbortReason::StallWatchdog:
        return "aborted (stall watchdog)";
    case AbortReason::None:
        break;
    }
    return "";
}

/// The reason an abort was requested for this run, or None when nobody asked.
/// |caller| is what the owner of abort_flag means by setting it
/// (InferenceParams::abort_reason, GenerateParams::abort_reason). A fired
/// watchdog also sets the caller's flag, so it is checked first.
inline AbortReason resolve_abort_reason(bool stalled, bool abort_requested, AbortReason caller) {
    if (stalled)
        return AbortReason::StallWatchdog;
    if (!abort_requested)
        return AbortReason::None;
    // Only the watchdog may claim a stall; a caller's flag is a request.
    return caller == AbortReason::None || caller == AbortReason::StallWatchdog
               ? AbortReason::Requested
               : caller;
}

/// abort_message, or with |detail| "aborted (stall watchdog): <detail>". Empty
/// for None.
inline std::string format_abort_error(AbortReason reason, std::string_view detail = {}) {
    std::string out = abort_message(reason);
    if (!out.empty() && !detail.empty())
        out.append(": ").append(detail);
    return out;
}

} // namespace xllama
