// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/abort_reason.h"

#include <doctest/doctest.h>

using namespace xllama;

// scripts/validate-api.sh greps the ClientDisconnect line in the console log.
TEST_CASE("abort reason: each reason has one stable message") {
    CHECK(format_abort_error(AbortReason::ClientDisconnect) == "aborted (client disconnected)");
    CHECK(format_abort_error(AbortReason::UserStop) == "aborted (user stop)");
    CHECK(format_abort_error(AbortReason::Requested) == "aborted (stop requested)");
    CHECK(format_abort_error(AbortReason::StallWatchdog) == "aborted (stall watchdog)");
    CHECK(format_abort_error(AbortReason::StallWatchdog, "inference stalled: phase=prefill") ==
          "aborted (stall watchdog): inference stalled: phase=prefill");
    CHECK(format_abort_error(AbortReason::None).empty());
    CHECK(format_abort_error(AbortReason::None, "detail").empty());
}

TEST_CASE("abort reason: nobody asked means no reason, whatever the caller would have meant") {
    for (AbortReason caller : {AbortReason::Requested, AbortReason::UserStop,
                               AbortReason::ClientDisconnect, AbortReason::None})
        CHECK(resolve_abort_reason(false, false, caller) == AbortReason::None);
}

TEST_CASE("abort reason: a set flag carries what its owner means by it") {
    CHECK(resolve_abort_reason(false, true, AbortReason::ClientDisconnect) ==
          AbortReason::ClientDisconnect);
    CHECK(resolve_abort_reason(false, true, AbortReason::UserStop) == AbortReason::UserStop);
    CHECK(resolve_abort_reason(false, true, AbortReason::Requested) == AbortReason::Requested);
    // A caller cannot claim a stall, and a request is never reported as None.
    CHECK(resolve_abort_reason(false, true, AbortReason::StallWatchdog) == AbortReason::Requested);
    CHECK(resolve_abort_reason(false, true, AbortReason::None) == AbortReason::Requested);
}

TEST_CASE("abort reason: a fired watchdog wins over the flag it set") {
    CHECK(resolve_abort_reason(true, true, AbortReason::ClientDisconnect) ==
          AbortReason::StallWatchdog);
    CHECK(resolve_abort_reason(true, false, AbortReason::UserStop) == AbortReason::StallWatchdog);
}
