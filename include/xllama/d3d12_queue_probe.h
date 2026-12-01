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
// The probe loads no model. Only the init, capture and isolate campaigns touch
// the GGML backend.
//
// Five campaigns share the probe, each with its own sequence table and its
// own classifier: the queue campaign (kD3d12QueueSequences, the first
// experiment) varies only the queues; the state campaign
// (kD3d12QueueStateSequences, the second) gives a probe-owned device
// backend-like state before it creates the COPY queue, one kind of state per
// launch; the init campaign (kD3d12QueueInitSequences, the third) runs the d3d12
// backend's own init on the backend's own device up to one stage per launch,
// then creates the COPY queue on that device; the capture campaign
// (kD3d12QueueCaptureSequences, the fourth) runs that init, then the old
// capability capture's order on the backend's device: a COMPUTE queue created
// and released, then the COPY create; the isolate campaign
// (kD3d12QueueIsolateSequences, the fifth) runs the whole selftest, then
// COMPUTE and DIRECT queues created, kept or released, each sequence several
// times, and is read by which sequences ever hang the device.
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

// 3: every step has `stage_reached` (init steps). Schema 2 receipts, the state
// campaign's, lack it; schema 1 receipts, the first campaign's, also lack
// `state` and `failed_call`. Both are still read.
inline constexpr int kD3d12QueueProbeSchema = 3;

// The sequence tables: their one home. `steps` is a space-separated list, run
// left to right on one device:
//   +direct | +compute | +copy   create a queue of that type and keep it
//   -N                           release the queue step N created (0-based,
//                                counting an @ step: it is step 0)
//   =<state>                     build that state (kD3d12QueueStates) and keep it
//   @<stage>                     run the d3d12 backend's init through that stage
//                                (kD3d12InitStages); its device is the one the
//                                later steps use. Only as the first step.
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

// The d3d12 backend's init, in the order it runs (docs/gguf-gpu-decode.md,
// "Third experiment"). Each stage includes every stage before it. The first
// kD3d12InitGpuStageCount are init_gpu's in src/bridge/ggml_d3d12_init.cpp, which
// marks the end of each with stop_after(g, D3d12InitStage::<stage>);
// tests/test_d3d12_queues.py holds those marks to this order. The rest are the
// calls the headless selftest makes once init_gpu has run.
//   device          the backend's device (d3d12c::create_device), its LUID, the
//                   shader-model and ARCHITECTURE1 queries, the cache-coherent
//                   UMA and cs_6_4 checks
//   queue           the DIRECT queue and its fence
//   list            the DIRECT allocator and list, created and closed
//   root            the root signature (with ROPE only when d3d12-rope.txt asks)
//   pipelines_mmv   the twelve MMV pipelines: six weight types, 64 and 128 threads
//   pipelines_other the Q6_K GET_ROWS pipeline, and the four-column prefill, bias
//                   ADD and ROPE pipelines when their knobs ask (none without)
//   timestamps      the 2-query timestamp heap and its 256-byte readback buffer
//   staging         the 8 MiB UPLOAD staging and READBACK rings, mapped: init_gpu
//                   is complete
//   backend         ggml_d3d12_register and one ggml backend handle, freed again
//                   as the selftest frees its own
//   first_dispatch  a backend handle and the selftest's first matmul case
//                   (q4_0 8192 x 2048, one column: warm-up, five timed runs,
//                   readback)
//   selftest        the whole selftest, run_d3d12_selftest: the work done before
//                   the recorded refusals. It replaces first_dispatch, whose case
//                   is its first matmul, rather than running that case twice.
enum class D3d12InitStage : std::size_t {
    device,
    queue,
    list,
    root,
    pipelines_mmv,
    pipelines_other,
    timestamps,
    staging,
    backend,
    first_dispatch,
    selftest,
};
inline constexpr const char* kD3d12InitStages[] = {
    "device",     "queue",   "list",    "root",           "pipelines_mmv", "pipelines_other",
    "timestamps", "staging", "backend", "first_dispatch", "selftest"};
inline constexpr std::size_t kD3d12InitStageCount =
    sizeof(kD3d12InitStages) / sizeof(kD3d12InitStages[0]);
static_assert(kD3d12InitStageCount == static_cast<std::size_t>(D3d12InitStage::selftest) + 1,
              "one name per D3d12InitStage");
inline constexpr std::size_t kD3d12InitGpuStageCount =
    static_cast<std::size_t>(D3d12InitStage::staging) + 1;

// The stage a name gives, from kD3d12InitStages; nullopt for any other name.
std::optional<D3d12InitStage> d3d12_init_stage(const std::string& name);

// The init campaign: the backend's init through each stage, one per launch,
// each followed by one COPY create on the backend's device, the observation.
inline constexpr D3d12QueueSequence kD3d12QueueInitSequences[] = {
    {"init-device", "@device +copy"},
    {"init-queue", "@queue +copy"},
    {"init-list", "@list +copy"},
    {"init-root", "@root +copy"},
    {"init-pipelines_mmv", "@pipelines_mmv +copy"},
    {"init-pipelines_other", "@pipelines_other +copy"},
    {"init-timestamps", "@timestamps +copy"},
    {"init-staging", "@staging +copy"},
    {"init-backend", "@backend +copy"},
    {"init-first_dispatch", "@first_dispatch +copy"},
    {"init-selftest", "@selftest +copy"},
};
inline constexpr std::size_t kD3d12QueueInitSequenceCount =
    sizeof(kD3d12QueueInitSequences) / sizeof(kD3d12QueueInitSequences[0]);

// The capture campaign (docs/gguf-gpu-decode.md, "Fourth experiment"): the
// old capability capture's own order on the backend's device, after the
// backend's init through a stage. The capture created a COMPUTE queue,
// released it, then created the COPY queue, the observation. The init step is
// step 0, so `-1` releases the COMPUTE queue step 1 created and `-2` the one
// step 2 created.
//   capture-backend          after the whole init, before any selftest case:
//                            where the #829 capture ran
//   capture-selftest         after the whole selftest: where the recorded
//                            refusals happened
//   capture-selftest-direct  after the whole selftest, the first experiment's
//                            default-order shape: a DIRECT queue beside the
//                            backend's own, then COMPUTE, released, then COPY
inline constexpr D3d12QueueSequence kD3d12QueueCaptureSequences[] = {
    {"capture-backend", "@backend +compute -1 +copy"},
    {"capture-selftest", "@selftest +compute -1 +copy"},
    {"capture-selftest-direct", "@selftest +direct +compute -2 +copy"},
};
inline constexpr std::size_t kD3d12QueueCaptureSequenceCount =
    sizeof(kD3d12QueueCaptureSequences) / sizeof(kD3d12QueueCaptureSequences[0]);

// The isolate campaign (docs/gguf-gpu-decode.md, "Fifth experiment"): after
// the whole selftest, on the backend's device. The fourth run's device hung
// (DXGI_ERROR_DEVICE_HUNG) right after a COMPUTE release twice in four
// launches, once with an extra DIRECT queue and once without, so the hang is
// intermittent. Each row is run kD3d12QueueIsolateRepeats times, round-robin,
// one launch each. As in the capture campaign the init step is step 0.
//   isolate-compute-release         COMPUTE created, released, then COPY: the
//                                   control without a DIRECT (capture-selftest)
//   isolate-compute-held            COMPUTE created and kept, then COPY
//   isolate-direct-compute-release  DIRECT, COMPUTE, the COMPUTE released, then
//                                   COPY (capture-selftest-direct)
//   isolate-direct-compute-held     DIRECT and COMPUTE kept, then COPY
//   isolate-direct                  DIRECT, then COPY
//   isolate-direct-release          DIRECT created, released, then COPY
inline constexpr D3d12QueueSequence kD3d12QueueIsolateSequences[] = {
    {"isolate-compute-release", "@selftest +compute -1 +copy"},
    {"isolate-compute-held", "@selftest +compute +copy"},
    {"isolate-direct-compute-release", "@selftest +direct +compute -2 +copy"},
    {"isolate-direct-compute-held", "@selftest +direct +compute +copy"},
    {"isolate-direct", "@selftest +direct +copy"},
    {"isolate-direct-release", "@selftest +direct -1 +copy"},
};
inline constexpr std::size_t kD3d12QueueIsolateSequenceCount =
    sizeof(kD3d12QueueIsolateSequences) / sizeof(kD3d12QueueIsolateSequences[0]);
// Launches per isolate sequence; scripts/bench-d3d12-queues.sh --repeat and
// scripts/verify-d3d12-queues.py --repeat default to it.
inline constexpr std::size_t kD3d12QueueIsolateRepeats = 3;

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
    std::string kind; // "create" | "release" | "state" | "init"
    // "direct" | "compute" | "copy": the queue created or released; empty for
    // a state or an init step.
    std::string queue_type;
    // The step that creates the queue this step acts on: its own index for a
    // create, a state or an init step, the N of "-N" for a release.
    int queue_step = 0;
    // state step: the state it builds. init step: the last stage it asks the
    // backend's init to run. Empty otherwise.
    std::string state;
    // create: CreateCommandQueue. state, init: the HRESULT of failed_call, or
    // E_FAIL (0x80004005) when that failure has none (a fence that did not
    // complete, a selftest case that did not run). 0 for a release.
    std::uint32_t create_hresult = 0;
    // create: the call succeeded and returned a queue. state: every object of
    // the state was built. init: the init reached `state`.
    bool created = false;
    bool released = false;   // release: there was a queue to release
    std::string failed_call; // state, init: the first call that failed; empty when built
    // init: the last stage that completed, from kD3d12InitStages; empty when
    // none did, and for every other kind of step.
    std::string stage_reached;
    D3d12QueueDeviceState after; // right after the step
};

struct D3d12QueueProbeResult {
    std::string host; // declared_benchmark_host(): an operator statement, not detection
    std::string sequence;
    // 1024 under App, 5120 under Game: the designation of this launch.
    std::uint64_t app_memory_limit_mb = 0;
    // Device created, no queue yet. Empty (memory_queried false) for an init
    // sequence: its device is the backend's, acquired by the init step.
    D3d12QueueDeviceState before;
    // Every step of the sequence, in order. A step after a failed create or a
    // removed device is still attempted: its result is data. Empty when
    // `error` is set.
    std::vector<D3d12QueueStep> steps;
    std::string error; // why no step ran: unknown sequence, no device
};

// The steps of a named sequence, from any of the five tables, with their result fields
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

enum class D3d12QueueInitClassification {
    first_refusal_after,
    never_refused,
    non_monotonic,
    inconclusive,
};

struct D3d12QueueInitVerdict {
    D3d12QueueInitClassification classification = D3d12QueueInitClassification::inconclusive;
    std::string stage;  // first_refusal_after: the first stage refused; empty otherwise
    std::string reason; // one line
};
// "first_refusal_after:<stage>", "never_refused", "non_monotonic", "inconclusive".
std::string d3d12_queue_init_verdict_text(const D3d12QueueInitVerdict& verdict);

// The decision rule over the eleven receipts of the init campaign, one
// console, one designation. Preregistered in docs/gguf-gpu-decode.md ("Third
// experiment") before any console run.
//
// One observation per sequence: Y the COPY queue was created on the backend's
// device after its init through that stage, N refused. Columns are the
// kD3d12QueueInitSequences rows, in stage order.
//
//   pattern                       classification
//   Y ... Y  N ... N  (k Y, k<11) first_refusal_after:<stage k>
//   Y ... Y           (all Y)     never_refused
//   any N followed by a Y         non_monotonic
//
// first_refusal_after:<stage>: COPY is created through the stage before it and
// refused from that stage on, so what that stage adds to the device is enough;
// for device, the first stage, the backend's device refuses COPY from the
// start. never_refused: COPY is created after the whole selftest, so the
// refusal needs something neither the init nor the selftest does, such as the
// capture's own COMPUTE create and release before the COPY. non_monotonic: a
// refusal that a later stage does not keep, which no single cause explains;
// the reason names where COPY was refused and where it was created again.
//
// Also inconclusive, before the table is read, as for the other campaigns: a
// receipt for a name this table does not hold, two receipts for one sequence,
// a missing sequence, receipts that declare different hosts or memory limits,
// and a receipt that has an error, whose device was removed before its first
// step, or whose steps differ from the table. And for this campaign: an init
// that did not reach its stage, and a device removed by the init, before the
// COPY create, since the create then did not follow that stage on a live
// device.
D3d12QueueInitVerdict
classify_d3d12_queue_init_receipts(const std::vector<D3d12QueueProbeResult>& receipts);

enum class D3d12QueueCaptureClassification {
    reproduced,
    not_reproducible,
    inconclusive,
};

struct D3d12QueueCaptureVerdict {
    D3d12QueueCaptureClassification classification = D3d12QueueCaptureClassification::inconclusive;
    // reproduced: the sequences whose COPY create was refused, in table order;
    // empty otherwise.
    std::vector<std::string> sequences;
    std::string reason; // one line
};
// "reproduced:<sequence>[,<sequence>...]", "not_reproducible", "inconclusive".
std::string d3d12_queue_capture_verdict_text(const D3d12QueueCaptureVerdict& verdict);

// The decision rule over the three receipts of the capture campaign, one
// console, one designation. Preregistered in docs/gguf-gpu-decode.md ("Fourth
// experiment") before any console run.
//
// One observation per sequence: Y the COPY queue was created on the backend's
// device after the COMPUTE queue was created and released, N refused. Columns
// are the kD3d12QueueCaptureSequences rows in order.
//
//   capture-  capture-  capture-
//   backend   selftest  selftest-direct   classification
//   Y         Y         Y                 not_reproducible
//   any N in at least one column          reproduced:<the N sequences, in table order>
//
// reproduced: the capture's own order on the backend's device is enough for
// the refusal; the refusing sequences name what it needs (after the init
// alone, after the selftest, with or without a second DIRECT queue).
// not_reproducible: with the first three campaigns, every difference between
// the probe and the recorded refusals has been run without a refusal, so the
// refusal does not reproduce on this build and firmware.
//
// Also inconclusive, before the table is read, as for the other campaigns: a
// receipt for a name this table does not hold, two receipts for one sequence,
// a missing sequence, receipts that declare different hosts or memory limits,
// and a receipt that has an error, whose device was removed before its first
// step, or whose steps differ from the table. And for this campaign, since the
// COPY create then did not follow the capture's order on a live device: an
// init that did not reach its stage, a COMPUTE (or DIRECT) create that was
// refused, a release that found no queue, and a device removed after any step
// before the COPY create.
D3d12QueueCaptureVerdict
classify_d3d12_queue_capture_receipts(const std::vector<D3d12QueueProbeResult>& receipts);

enum class D3d12QueueIsolateClassification {
    no_hang,
    compute_release,
    compute_queue,
    any_queue,
    unclassified,
    inconclusive,
};
// "no_hang", "compute_release", "compute_queue", "any_queue", "unclassified",
// "inconclusive".
const char* d3d12_queue_isolate_classification_text(D3d12QueueIsolateClassification c);

// What one isolate launch shows: where the device first reported a removal,
// and what the COPY create returned.
struct D3d12QueueIsolateObservation {
    std::string sequence;
    // The first step after which GetDeviceRemovedReason was not S_OK, and that
    // reason; -1 and 0 when the device was never removed in the launch.
    int removed_after_step = -1;
    std::uint32_t removed_reason_hresult = 0;
    std::uint32_t copy_create_hresult = 0; // 0 when the COPY queue was created
};

struct D3d12QueueIsolateVerdict {
    D3d12QueueIsolateClassification classification = D3d12QueueIsolateClassification::inconclusive;
    // Per sequence in table order: Y when any of its launches removed the
    // device, N otherwise; and how many did. Empty when inconclusive.
    std::string pattern;
    std::vector<int> hangs;
    // One per receipt, in the order the receipts came; empty when inconclusive.
    std::vector<D3d12QueueIsolateObservation> observations;
    // One line: the reading, then every sequence's hangs/repeats with the
    // step, the step's action and the reason of each removal, then any COPY
    // refused on a device that was still there.
    std::string reason;
};

// The decision rule over the receipts of the isolate campaign: `repeats`
// launches of each sequence, one console, one designation. Preregistered in
// docs/gguf-gpu-decode.md ("Fifth experiment") before any console run.
//
// One observation per sequence: Y when any of its launches removed the device
// (GetDeviceRemovedReason not S_OK after any step, the COPY create included),
// N when none did. The sequences fall in three groups:
//   R  release a COMPUTE queue: isolate-compute-release,
//      isolate-direct-compute-release
//   H  keep a COMPUTE queue: isolate-compute-held, isolate-direct-compute-held
//   D  DIRECT only: isolate-direct, isolate-direct-release
//
//   R          H          D          classification
//   all N      all N      all N      no_hang
//   any Y      all N      all N      compute_release, when every removal in
//                                    them first appeared right after the
//                                    release step; unclassified otherwise
//   any        any Y      all N      compute_queue
//   any Y in R or H       any Y      any_queue
//   all N      all N      any Y      unclassified
//
// The 64 patterns: 1 no_hang, 3 compute_release (or unclassified by the step
// condition), 12 compute_queue, 45 any_queue, 3 unclassified. An unclassified
// reason starts with "hang pattern <pattern>". A COPY refused on a device
// that was still there is recorded in the reason, not counted as a hang.
//
// Also inconclusive, before the table is read: a receipt for a name this
// table does not hold, a sequence without exactly `repeats` receipts,
// receipts that declare different hosts or memory limits, and a receipt that
// has an error, whose device was removed before its first step, or whose
// steps differ from the table. And for this campaign, since the queue steps
// then did not run as listed on a live device: an init that did not reach its
// stage, a device removed by the init, and, before the first removal, a DIRECT
// or COMPUTE create that was refused or a release that found no queue.
D3d12QueueIsolateVerdict
classify_d3d12_queue_isolate_receipts(const std::vector<D3d12QueueProbeResult>& receipts,
                                      std::size_t repeats = kD3d12QueueIsolateRepeats);

// d3d12queues.flag, at most 64 bytes:
//   line 1  the hardware declaration, as in d3d12fault.flag and d3d12be.flag:
//           xbox-series-s, xbox-series-x, or empty
//   line 2  the sequence name, from any of the five tables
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
// Windows: creates its own device and runs the steps; an init sequence takes
// the backend's device from its init step instead. Non-Windows: error
// "d3d12 unavailable on this platform".
D3d12QueueProbeResult run_d3d12_queue_probe(const std::string& host, const std::string& sequence);

} // namespace xllama
