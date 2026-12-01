// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// D3D12 queue probe (d3d12queues.flag, docs/gguf-gpu-decode.md, #941): one
// named sequence of command-queue creations and releases per process launch,
// on a device the probe creates itself, and the rule that reads the six
// receipts together. On the Series S under the Game designation the old
// capability capture's COPY CreateCommandQueue returned E_OUTOFMEMORY and the
// device was then removed; the sequences separate the four explanations in the
// table at classify_d3d12_queue_receipts. Device removal is sticky for the
// process, so a sequence never shares a launch with another.
//
// The probe registers no GGML backend and loads no model.
//
// Two campaigns share the probe, each with its own sequence table and its own
// classifier: the queue campaign (kD3d12QueueSequences, the first experiment)
// varies only the queues; the state campaign (kD3d12QueueStateSequences, the
// second) gives the device backend-like state before it creates the COPY
// queue, one kind of state per launch.
//
// This header is D3D12-free: the sequence table, the receipt and the
// classification are host-tested.
#pragma once

#include "xllama/local_knob.h"

#include <cstddef>
#include <cstdint>
#include <istream>
#include <optional>
#include <string>
#include <vector>

namespace xllama {

// 2: every step has `state` and `failed_call` (state steps). Schema 1 receipts,
// the first campaign's, have neither and are read as queue steps.
inline constexpr int kD3d12QueueProbeSchema = 2;

// The sequence tables: their one home. `steps` is a space-separated list, run
// left to right on one device:
//   +direct | +compute | +copy   create a queue of that type and keep it
//   -N                           release the queue step N created (0-based)
//   =<state>                     build that state (kD3d12QueueStates) and keep it
// scripts/verify-d3d12-queues.py reads these rows from this file.
struct D3d12QueueSequence {
    const char* name;
    const char* steps;
};
inline constexpr D3d12QueueSequence kD3d12QueueSequences[] = {
    {"copy-only", "+copy"},
    {"copy-first", "+copy +direct +compute"},
    {"default-order", "+direct +compute -1 +copy"}, // the old capability capture
    {"compute-held", "+direct +compute +copy"},
    {"third-direct", "+direct +compute +direct"},
    {"third-compute", "+direct +compute +compute"},
};
inline constexpr std::size_t kD3d12QueueSequenceCount =
    sizeof(kD3d12QueueSequences) / sizeof(kD3d12QueueSequences[0]);

// The state a `=<state>` step builds on the probe's device, modelled on what
// the d3d12 backend holds once its selftest has run (docs/gguf-gpu-decode.md,
// "Second experiment"). Every object stays alive until the process exits.
//   executed    a DIRECT queue that executed one command list (a UAV barrier)
//               and was waited on with a fence
//   timestamps  the backend's two timestamp query heaps with their readback
//               resolve buffers: 2 queries / 256 bytes, and the dispatch
//               timing's 256 queries / 2048 bytes
//   pipeline    the backend's root signature (four parameters, no ROPE) and
//               its first compute pipeline, the q4_0 64-thread MMV kernel
//   commands    a DIRECT allocator and list as the backend holds them while
//               it records: created, closed, then both reset, left open
//   buffers     a committed DEFAULT buffer the size of the selftest's first
//               weight tensor and the backend's mapped UPLOAD staging ring
// In the order #941 lists them.
inline constexpr const char* kD3d12QueueStates[] = {"executed", "timestamps", "pipeline",
                                                    "commands", "buffers"};
inline constexpr std::size_t kD3d12QueueStateCount =
    sizeof(kD3d12QueueStates) / sizeof(kD3d12QueueStates[0]);
// The buffers state: q4_0 8192 x 2048 (524288 blocks of 18 bytes), the
// selftest's first case, and kStagingBytes of the backend.
inline constexpr std::uint64_t kD3d12QueueStateDefaultBytes = 9437184;
inline constexpr std::uint64_t kD3d12QueueStateUploadBytes = 8ull << 20;

// The state campaign: each kind of state alone, then all of them, each
// followed by one COPY create, the observation.
inline constexpr D3d12QueueSequence kD3d12QueueStateSequences[] = {
    {"state-executed", "=executed +copy"},
    {"state-timestamps", "=timestamps +copy"},
    {"state-pipeline", "=pipeline +copy"},
    {"state-commands", "=commands +copy"},
    {"state-buffers", "=buffers +copy"},
    {"state-all", "=executed =timestamps =pipeline =commands =buffers +copy"},
};
inline constexpr std::size_t kD3d12QueueStateSequenceCount =
    sizeof(kD3d12QueueStateSequences) / sizeof(kD3d12QueueStateSequences[0]);

// What the device reports between steps.
struct D3d12QueueDeviceState {
    std::uint32_t device_removed_reason_hresult = 0; // GetDeviceRemovedReason
    // DXGI local segment (QueryVideoMemoryInfo). The byte fields are zero
    // when memory_queried is false.
    bool memory_queried = false;
    std::uint64_t local_budget_bytes = 0;
    std::uint64_t local_usage_bytes = 0;
};

struct D3d12QueueStep {
    std::string kind; // "create" | "release" | "state"
    // "direct" | "compute" | "copy": the queue created or released; empty for
    // a state step.
    std::string queue_type;
    // The step that creates the queue this step acts on: its own index for a
    // create or a state step, the N of "-N" for a release.
    int queue_step = 0;
    std::string state; // state step: the state it builds; empty otherwise
    // create: CreateCommandQueue. state: the HRESULT of failed_call, or E_FAIL
    // (0x80004005) when that failure has none (a fence that did not complete).
    // 0 for a release.
    std::uint32_t create_hresult = 0;
    // create: the call succeeded and returned a queue. state: every object of
    // the state was built.
    bool created = false;
    bool released = false;       // release: there was a queue to release
    std::string failed_call;     // state: the first call that failed; empty when built
    D3d12QueueDeviceState after; // right after the step
};

struct D3d12QueueProbeResult {
    std::string host; // declared_benchmark_host(): an operator statement, not detection
    std::string sequence;
    // 1024 under App, 5120 under Game: the designation of this launch.
    std::uint64_t app_memory_limit_mb = 0;
    D3d12QueueDeviceState before; // device created, no queue yet
    // Every step of the sequence, in order. A step after a failed create or a
    // removed device is still attempted: its result is data. Empty when
    // `error` is set.
    std::vector<D3d12QueueStep> steps;
    std::string error; // why no step ran: unknown sequence, no device
};

// The steps of a named sequence, from either table, with their result fields
// unset; nullopt for a name neither table holds.
std::optional<std::vector<D3d12QueueStep>> d3d12_queue_sequence_steps(const std::string& name);

// d3d12queues-result.json.
std::string format_d3d12_queue_probe_json(const D3d12QueueProbeResult& result);

enum class D3d12QueueClassification {
    h1_type,
    h2_count,
    h3_order,
    h4_memory_or_other,
    copy_available,
    inconclusive,
};
// "H1_type", "H2_count", "H3_order", "H4_memory_or_other", "copy_available", "inconclusive".
const char* d3d12_queue_classification_text(D3d12QueueClassification classification);

struct D3d12QueueVerdict {
    D3d12QueueClassification classification = D3d12QueueClassification::inconclusive;
    std::string reason; // one line
};

// The decision rule over the six receipts of one console under one
// designation. Preregistered in docs/gguf-gpu-decode.md before any console run.
//
// Hypotheses for the refused COPY queue (#941):
//   H1 type   no COPY engine is exposed: COPY fails whatever the order
//   H2 count  a third queue is refused whatever its type
//   H3 order  the failure follows the release of the temporary COMPUTE queue
//   H4 memory the create needs memory the partition does not have, or
//             something else no row below describes
//
// One observation per sequence: Y the queue was created, N it was refused.
// For the four COPY sequences it is the COPY create; for third-direct and
// third-compute it is the third create. `*` is either.
//
//   copy-  copy-  default-  compute-  third-  third-
//   only   first  order     held      direct  compute   classification
//   N      N      N         N         Y       Y         H1_type
//   Y      Y      N         N         N       N         H2_count
//   Y      Y      N         Y         Y       Y         H3_order
//   Y      Y      Y         Y         *       *         copy_available
//   N      N      N         N         not Y Y           inconclusive
//   Y      Y      N         N         not N N           inconclusive
//   Y      Y      N         Y         not Y Y           inconclusive
//   any other mix of Y and N in the four COPY columns   H4_memory_or_other
//
// Every hypothesis has to explain the failure that was observed, so each of
// H1, H2 and H3 predicts N for default-order. H2 reads the released COMPUTE
// queue as still counted there. The three inconclusive rows are a COPY
// pattern one hypothesis predicts with third-queue results it does not. H4 has
// no rule of its own: it is a COPY column that neither H2 nor H3 predicts,
// and whether it follows the recorded budget and usage is read from the
// receipts by a person.
//
// Also inconclusive, before the table is read: a receipt for a name the table
// does not hold, two receipts for one sequence, a missing sequence, receipts
// that declare different hosts or memory limits, and a receipt that has an
// error, whose device was removed before its first step, whose steps differ
// from the table, or in which a create other than the observed one was
// refused (no hypothesis predicts that).
D3d12QueueVerdict classify_d3d12_queue_receipts(const std::vector<D3d12QueueProbeResult>& receipts);

enum class D3d12QueueStateClassification {
    cause,
    any_state,
    combination,
    not_in_listed_state,
    inconclusive,
};

struct D3d12QueueStateVerdict {
    D3d12QueueStateClassification classification = D3d12QueueStateClassification::inconclusive;
    std::string state;  // cause: the state that names it; empty otherwise
    std::string reason; // one line
};
// "cause:<state>", "any_state", "combination", "not_in_listed_state", "inconclusive".
std::string d3d12_queue_state_verdict_text(const D3d12QueueStateVerdict& verdict);

// The decision rule over the six receipts of the state campaign, one console,
// one designation. Preregistered in docs/gguf-gpu-decode.md ("Second
// experiment") before any console run.
//
// One observation per sequence: Y the COPY queue was created, N refused.
// Columns are the kD3d12QueueStateSequences rows in order; `*` is either.
//
//   exec- time-   pipe-  com-   buf-  all
//   uted  stamps  line   mands  fers         classification
//   exactly one N         N                  cause:<the state of that N>
//   two or more N         N                  any_state
//   Y     Y       Y      Y      Y     N      combination
//   Y     Y       Y      Y      Y     Y      not_in_listed_state
//   at least one N        Y                  inconclusive
//
// cause: that state alone is enough to have the COPY queue refused. any_state:
// several states are each enough; the reason names them in the table's order,
// and which of them is the smallest is read by a person, not ranked here.
// combination: no state alone, all of them
// together. not_in_listed_state: the refusal needs something this list does
// not hold, and the next step is bisecting the backend's own init. The
// inconclusive row is a state that is enough alone but not together with the
// others, which no prediction covers.
//
// Also inconclusive, before the table is read, as for the queue campaign: a
// receipt for a name this table does not hold (a queue campaign receipt
// included), two receipts for one sequence, a missing sequence, receipts that
// declare different hosts or memory limits, and a receipt that has an error,
// whose device was removed before its first step, or whose steps differ from
// the table. And for this campaign: a state that was not built, and a device
// removed before the COPY create, since the create then did not follow the
// listed state on a live device.
D3d12QueueStateVerdict
classify_d3d12_queue_state_receipts(const std::vector<D3d12QueueProbeResult>& receipts);

// d3d12queues.flag, at most 64 bytes:
//   line 1  the hardware declaration, as in d3d12fault.flag and d3d12be.flag:
//           xbox-series-s, xbox-series-x, or empty
//   line 2  the sequence name, from either table
// Line endings may be LF or CRLF and the last one is optional. An oversized
// flag or a third line gives two empty strings, so the receipt records an
// unknown sequence instead of running a default.
struct D3d12QueueFlag {
    std::string hardware;
    std::string sequence;
};
inline D3d12QueueFlag read_d3d12_queue_flag(std::istream& flag) {
    char bytes[64];
    flag.read(bytes, sizeof(bytes));
    if (!flag.eof() || flag.bad())
        return {};
    const std::string text = normalize_knob_text({bytes, static_cast<std::size_t>(flag.gcount())});
    const std::size_t split = text.find('\n');
    if (split == std::string::npos)
        return {text, {}};
    if (text.find('\n', split + 1) != std::string::npos)
        return {};
    return {text.substr(0, split), text.substr(split + 1)};
}

// Run one sequence. `host` goes into the receipt unchanged. An unknown
// `sequence` is the error "unknown sequence '<name>'" on every platform.
// Windows: creates its own device and runs the steps. Non-Windows: error
// "d3d12 unavailable on this platform".
D3d12QueueProbeResult run_d3d12_queue_probe(const std::string& host, const std::string& sequence);

} // namespace xllama
