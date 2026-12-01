# D3D12 submission protocol: one implementation, injectable device and queue

**Status.** Design for stage 1 of the D3D12 architecture program. Not a plan of record. The design owner for the backend stays [gguf-gpu-decode.md](../../gguf-gpu-decode.md); each PR below moves the part it settles into that document.

**Baseline.** `origin/main` at `12770124` (30 November 2026). Line numbers below are from that revision, and "today" under Intent describes that revision.

**Progress (30 November 2026).** Merged: S1-1 [#877](https://github.com/gianlucamazza/xllama/pull/877), S1-2 [#887](https://github.com/gianlucamazza/xllama/pull/887), S1-3 [#888](https://github.com/gianlucamazza/xllama/pull/888), S1-4 [#889](https://github.com/gianlucamazza/xllama/pull/889), S1-5 [#891](https://github.com/gianlucamazza/xllama/pull/891), S1-6 [#897](https://github.com/gianlucamazza/xllama/pull/897), S1-7 [#908](https://github.com/gianlucamazza/xllama/pull/908) and S1-8 [#900](https://github.com/gianlucamazza/xllama/pull/900): every row of stage 1. The fault probe's Series S receipt passed (`GATE=PASS`, [2026-11-30-d3d12-fault](../../../bench/results/2026-11-30-d3d12-fault/README.md)); the ADR 0010 control of LFM2.5-1.2B was rerun byte-identical ([evidence](../../research/evidence/2026-11-30-adr0010-control-lfm25-1.2b-rerun/README.md)), and #714 is closed. Follow-ups: #882 (memory next to a CPU reload) and #941 (why the console refuses a COPY queue). The slicer, the `#include "ggml_d3d12.cpp"` in `graph.cpp` and the `create_device=` definitions described under Intent are gone.

## Intent

Every D3D12 submission in this repository answers the same question after `ExecuteCommandLists`: did the GPU finish, was the device removed, or is the work still outstanding. The answer decides whether the caller may read a result and whether the resources the GPU was given may be released.

Two implementations answer it today and share no code:

- The probes (`gpubw`, `gpugemv`, `gpustep`) use `ProbeMarker`, `ProbeSlot` and `QueueFence::retire_probe` in [d3d12_compute.h](../../../src/bridge/d3d12_compute.h) and [d3d12_compute.cpp](../../../src/bridge/d3d12_compute.cpp).
- The GGML backend uses `poll_submission`, `wait_submission` and `run_now` in [ggml_d3d12.cpp](https://github.com/gianlucamazza/xllama/blob/127701240ad4d5443f6e3708189869375e754105/src/bridge/ggml_d3d12.cpp#L1345-L1457) (lines 1345-1457), with its own fence, target counter and `marker_accepted` flag on `struct Gpu`.

They already disagree. When `Signal` is rejected, the backend calls `GetDeviceRemovedReason()` to tell a live queue from a removed device; `ProbeMarker::retire` only looks for a fence value of `UINT64_MAX`.

The backend also has no way to be given a device or a queue. Tests therefore reach it through its text:

- `tests/d3d12_weight_transfer_source.py` (removed in S1-4; a copy is kept with [the evidence it served](../../research/evidence/2026-11-28-d3d12-rejected-signal/d3d12_weight_transfer_source.py)) cut function bodies out of `ggml_d3d12.cpp` by signature string and by the comment `// Record into the shared list`, and the Linux test compiles the result against a queue double.
- [graph.cpp](../../../tests/windows/d3d12-graph-ownership/graph.cpp) does `#include "ggml_d3d12.cpp"` to gate the backend's queue and read `Gpu` fields. (Since stage 3 it includes `ggml_d3d12_internal.h`; `ggml_d3d12.cpp` no longer exists.)
- Three harnesses rename `create_device` with a compile definition to substitute a WARP device.

Stage 1 leaves one implementation of the protocol, used by both owners, and gives tests a real seam. It is the backend half of [#714](https://github.com/gianlucamazza/xllama/issues/714).

## Goals

1. One type decides complete, removed, pending and rejected for every submission, with one wait limit.
2. The backend takes its device and queue from a caller when one is supplied.
3. The Linux failure-path test compiles headers, not sliced source. No harness includes a `.cpp` or renames a function with a macro.
4. A deterministic failure-path test on the real code shows that submitted resources outlive GGML teardown and are released only on completion or removal.

## Non-goals

- Changing a wait policy. Graph submissions keep spinning; weight copies keep the 200 µs spin followed by 1 ms sleeps; probes keep their event wait.
- Batching or asynchronous submission. That is M2 ([#753](https://github.com/gianlucamazza/xllama/issues/753)) and needs its own preregistration.
- Re-enabling the backend after a late retirement.
- Splitting `ggml_d3d12.cpp` by concern or regrouping `struct Gpu`. That is stage 3.
- Moving `gpubw` onto the shared device, root-signature and buffer helpers. Stage 3.

## Anti-goals

- A measurable change in per-submission cost on the Series S. The decode path makes a few hundred submissions per token ([gguf-gpu-decode.md](../../gguf-gpu-decode.md) records the overhead), so the wait loop must make the same native calls in the same order, with no allocation, virtual call or `std::function` on it.
- A changed log line. `scripts/parse_d3d12_layer_log.py`, `scripts/verify-d3d12-selftest.py` and `scripts/console_run_log.py` parse them.
- A test seam that changes the chat or LAN process. Nothing read from LocalState or received over the LAN API may alter how a resident session submits work. A headless diagnostic that replaces the UI process and is compiled out of the Store SKU, like the existing probe flags, is allowed.

## Constraints

- The protocol type must compile on Linux, where the host suite runs. It cannot name a D3D12 type.
- `llama.cpp/` is not edited. GGML's `set_tensor` / `get_tensor` callbacks return `void`, so transfer failures keep flowing through `ggml_transfer_failures` ([ggml_transfer.h](../../../src/bridge/ggml_transfer.h)).
- The historical evidence in [2026-11-28-d3d12-rejected-signal](../../research/evidence/2026-11-28-d3d12-rejected-signal/README.md) must stay replayable. Its `replay.py` reads sources from a pinned commit but imports `function_body` and `checked_source` from `tests/` and compiles against `tests/d3d12_queue_double.h`.
- `uwp/` and the Windows branches of `src/bridge/` do not compile on Linux. `scripts/check-win-syntax.sh`, the `build-uwp` jobs and the WARP workflows are the checks. The WARP path filters were widened first ([#858](https://github.com/gianlucamazza/xllama/pull/858)) so that new files start them.

## Approaches

**A. One protocol type, two owners (chosen).** A portable `Submission` holds the marker, the target counter, the wait limit and the unresolved flag. `ProbeCommands` and `Gpu` each contain one and keep their own retained resources and their own behaviour after a fault. The owner approved this shape with the program plan.

**B. One owner type for backend and probes.** Rejected. The two owners differ for reasons that are not accidental:

|               | Backend                                                                                     | Probes                                                                                                                 |
| ------------- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Retained set  | `BoundResource{resource, host, bytes}`, deduplicated while recording, cleared at retirement | A pre-built vector swapped in and back by `ProbeRecording::run`, so a repeated dispatch touches no COM reference count |
| After a fault | Disabled for the process: live GGML buffers reference the device                            | The campaign is kept by `ProbeSlot`; a later probe starts a new one once the old marker retires                        |
| Locking       | Caller holds `Gpu::mu`                                                                      | `ProbeSlot` uses `try_lock`                                                                                            |

**C. Keep both and add a cross-check test.** Rejected. It leaves two places to change for the next fence rule and does nothing for the test seam.

### Change from the approved program plan

The plan sketched `template <class Pin> Submission` owning the retained resources. Reading `ProbeRecording::run` shows why that does not fit: the probe swaps its vector back after completion to reuse it, while the backend clears. A type that clears on retirement breaks the probe's no-refcount property; a type that does not clear makes the backend clear by hand anyway. `Submission` therefore does not hold resources. Each owner releases or reuses its own set when `pending()` becomes false, and that rule is tested per owner.

## Design

### `include/xllama/d3d12_submission.h` (portable, header-only)

Moved unchanged from `d3d12_compute.h` lines 16-124: `FenceResult`, `fence_result`, `wait_accepted_fence_until`, `ProbeSlot`. `ProbeMarker` is renamed `SubmissionMarker`.

New:

```cpp
enum class WaitPolicy { event, spin, spin_then_sleep };

constexpr std::chrono::seconds kSubmissionWaitLimit{5};

class Submission {
  public:
    bool pending() const;     // executed, not yet known complete or removed
    bool unresolved() const;  // a wait gave up with the marker still pending (atomic)
    std::uint64_t target() const;

    // False when a marker is pending or the counter would reach the removal sentinel.
    template <typename Execute> bool submit(Execute execute);
    // One look at the fence. Signals first if the marker is not yet accepted.
    template <typename Native> FenceResult poll(Native& native);
    // poll() until terminal or kSubmissionWaitLimit has passed.
    template <typename Native> FenceResult wait(Native& native, WaitPolicy policy);
};
```

`Native` is a template parameter supplied by the caller, never a base class. It provides `signal(target)`, `completed()`, `device_removed()`, `arm(target)`, `wait_event(ms)`, `yield()`, `sleep_1ms()` and `now()`. The host tests supply a fake with a manual clock, so a stall test does not wait five real seconds.

Rules, each of which is a host test:

- A marker that the queue did not accept never establishes completion.
- **Rejected signal.** The device is removed if the fence reads `UINT64_MAX` **or** `device_removed()` is true; otherwise the result is `signal_rejected` and the marker stays pending. This union is the one deliberate change in semantics: each side gains the other's check, only on the failure path.
- A completed value of `UINT64_MAX` is removal, including after an accepted signal.
- `complete` and `removed` return the marker to idle and clear `unresolved`. `pending` and `signal_rejected` from `wait` set it.
- `spin` yields every iteration; `spin_then_sleep` yields for 200 µs and then sleeps 1 ms; `event` arms once and waits in slices of at most 100 ms, falling back to 1 ms sleeps if arming fails. These are today's three behaviours.
- The deadline is taken once, on entry to `wait`.

### `d3d12c::CommandContext` (`src/bridge/d3d12_compute.{h,cpp}`)

A base struct holding device, queue, allocator, list and a `QueueFence`. `init_queue(err, queue_hr)` creates a DIRECT queue unless the caller already set one, then the fence; `queue_hr` feeds the capability receipt, which records the backend's queue creation result. `init_list(err)` creates one allocator and one list, left open as `CreateCommandList` returns it. `ProbeCommands` derives from it, and `Gpu` will, so every `device->` and `cl->` in the probes and the backend stays as written.

It replaces the creation code in `gpubw.cpp`, `gpugemv.cpp` and the probe-ownership harness (S1-3) and in `ggml_d3d12.cpp` (S1-5). `gpustep` uses `init_queue` only: its `Recorder` creates every allocator and list it needs.

In the backend this is not a pure move. On two failure paths its text changes to name the call that failed: an allocator failure is reported today as `CreateCommandList`, and the fence as `CreateFence(submissions)`. Both appear only in the `backend unavailable:` log line, and both change in S1-5, when the backend adopts the context; adopting it earlier would leave the backend with two fences for two PRs. The probe CSV `error_msg` strings are kept.

`QueueFence` keeps `init` and gains `native(queue)`, the `Native` a `Submission` needs for a real queue. `signal_and_wait` is deleted: its only callers were [fence.cpp](../../../tests/windows/d3d12-fence/fence.cpp) and [bias.cpp](../../../tests/windows/d3d12-bias/bias.cpp), which use `Submission`.

The backend gets an event handle it does not use. That is one kernel object per process and keeps one fence type.

### Probes

`ProbeCommands` derives from `CommandContext`, holds a `Submission`, and keeps `retained_`. `execute_lists` becomes `submit` followed by `wait(native, spin ? spin : event)`; `try_retire` becomes `poll`. Error strings are unchanged. `ProbeRecording` and `ProbeSlot` are unchanged.

### Backend

`Gpu` derives from `CommandContext` and holds a `Submission`. It loses `submission_fence`, `submitted`, `submission_target` and `marker_accepted`, and the functions `poll_submission`, `wait_submission` and `retire_submission`. `bound_resources` stays and is cleared where `retire_submission` cleared it. The namespace-scope `unresolved_submission` atomic is replaced by `Submission::unresolved()`.

Behaviour that must not change:

- `run_now` records, closes, executes and waits under `Gpu::mu`; graphs with `spin`, weight copies with `spin_then_sleep`. The two timestamps that feed `record_ms` and `exec_wait_ms` stay where they are.
- Any result other than `complete` disables the backend for the process and logs the same lines, including the retained buffer count and bytes.
- `gpu()` skips `~Gpu` while a submission is pending.
- `pending_host_access` keeps its lock-free early exit and refuses host reads and writes that overlap a pinned mapped buffer.
- `poll_ggml_submission_retirement` polls once and returns early when nothing is unresolved.

### Transfer code as a real header

The code the slicer cut is `template <class B> struct D3d12Transfer` in `src/bridge/ggml_d3d12_transfer.h`, a header that compiles on its own. Its static members are the bodies that were in `ggml_d3d12.cpp`: `run_now`, `log_device_removed_once`, `retain_resource`, `buf_base`, `buf_free`, `tensor_offset`, `weights_write` / `weights_set` / `weights_get`, `bind_tensor`, `dispatch_weight`, `bind_dispatch`, `struct Op`, `pending_host_access`, the five `host_*` callbacks, `poll_submission_retirement` and `take_phase_stats`. In S1-4 it also carries `SubmissionCompletion`, `poll_submission`, `wait_submission`, `retire_submission`, `kSubmissionWaitLimit` and the `unresolved_submission` flag unchanged; S1-5 deletes them.

`B` is a backend description. It names the state type, the buffer context, the command-list, submitted-list, resource and GPU-address types, the native status type with its success value and failure test, the staging size, and the `gpu()`, `yield()` and `log()` calls. The header's own comment lists what each must provide.

`ggml_d3d12_gpu.h` (`ggml_d3d12.cpp` until the [stage 3 split](2026-12-01-d3d12-stage3-split.md)) defines `NativeBackend` with the D3D12 types and uses `Transfer = D3d12Transfer<NativeBackend>`; the static members are ordinary functions, so GGML's buffer interface tables take their addresses directly. The two public entry points, `ggml_d3d12_take_stats` and `poll_ggml_submission_retirement`, call into it. `tests/d3d12_queue_double.h` defines `QueueDoubleBackend` over its synthetic queue, fence, device and buffers, and the test runs the same code.

A fragment included textually by both sides was built first and withdrawn: it was not a header, and its dependencies were whatever names happened to be in scope.

No fake `d3d12.h` is introduced.

### Injection

`src/bridge/ggml_d3d12_internal.h`, Windows-only and not installed with the SDK headers:

```cpp
struct BackendDevice {
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;  // null: the backend creates one
};
// Before the first use of the backend. False once the backend has initialised.
bool ggml_d3d12_set_device(BackendDevice device);

struct BackendSnapshot {  // for harnesses and the fault probe; read under Gpu::mu
    bool disabled, pending, accepted, unresolved;
    bool bias_add, dispatch_timing;
    std::uint64_t target, completed, submissions;
    std::size_t pinned;
    std::uint64_t pinned_bytes;
};
BackendSnapshot ggml_d3d12_snapshot();
ID3D12Resource* ggml_d3d12_buffer_resource(ggml_backend_buffer_t buffer);
// A reference to every resource the unresolved submission pins.
std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> ggml_d3d12_pinned();
```

`init_gpu` uses the supplied device instead of `d3d12c::create_device` and passes the supplied queue to `CommandContext::init`.

The harness in `graph.cpp` then owns the queue it gates and the device whose debug messages it reads, and asserts through the snapshot instead of `Gpu` fields. It keeps every assertion it makes today: that the marker was accepted and is still pending, that both knobs are on, and that the two retained entries are the weight and host buffers it allocated, from which it takes its late-readback reference only after the lifetime tags prove they survived teardown. The internal header deliberately does not export `struct Gpu`: stage 3 regroups it, and a harness bound to its layout would have to follow.

One WARP device helper, `tests/windows/common/warp_device.{h,cpp}`, replaces the copies in `d3d12-cache` and `d3d12-graph-ownership`.

### Evidence replay

`replay.py` reads the backend sources from a pinned commit, but takes three things from `tests/` in the current checkout: `function_body` and `checked_source` from the slicer, the queue double, and, in its `--ggml-build` mode, `test_d3d12_weight_transfer.cpp` itself.

The evidence directory takes its own copies of the slicer, the double and the fixture as they are at the last commit before S1-4, and `replay.py` reads those. Its base mode and `--ggml-build` then replay exactly as recorded. `--checked` compiled the current checkout's transfer functions through the slicer; that mode is removed and the README points to `test-d3d12-weight-transfer`, which is the same check on the real header. The live fixture and double are then free to drop the branches that only the replay used.

### Fault probe

`d3d12fault.flag` is a headless flag in the Developer Mode package, registered with the others in [architecture.md](../../architecture.md) and absent from the Store SKU. It replaces the UI process, like `d3d12be.flag`. The process:

1. creates a device and a DIRECT queue and hands both to the backend with `ggml_d3d12_set_device`;
2. runs one small graph to completion as a control;
3. blocks the queue with `ID3D12CommandQueue::Wait` on a fence it owns, and runs the graph again;
4. records the status, the elapsed time, the snapshot (`pending`, `accepted`, `pinned`, `pinned_bytes`) and the working set, then frees every GGML object and records the snapshot and working set again;
5. signals its fence, polls until the snapshot shows no pins, and records the time that took;
6. loads the default chat model with GPU layers requested and decodes a short fixed prompt, which must run on the CPU because the backend is disabled.

It writes `d3d12fault-result.json` and a `.done` marker. `scripts/bench-d3d12-fault.sh` drives it and `scripts/verify-d3d12-fault.py` checks the receipt: the control matches the CPU within the selftest tolerance; the blocked graph fails after 5 to 20 seconds with an accepted, pending marker below the fence target and exactly two pinned buffers; the pins survive GGML teardown; they are released within 10 seconds of the signal, with the fence at exactly that marker and the backend still disabled; the CPU request returns tokens. The probe stalls a default-path Q4_0 `MUL_MAT`; the WARP harness stalls an in-place `ADD`, so the console run is the first time a stalled matmul runs on a real device.

The flag is the one caller of `ggml_d3d12_set_device` inside the package.

## Sequence

One PR per row, each opened after CI on the previous one. S1-0 is [#858](https://github.com/gianlucamazza/xllama/pull/858), merged. S1-8 is the hub reload (decision 2 below). #714 closes when S1-7's fault probe has recorded the failure and the request after it on the console: that receipt is the last item of the issue's acceptance list, and S1-8 is what makes the request after a fault succeed.

| PR   | Kind   | Scope                                                                                                                                                                                                                                                                                                                                                                                                                      | Console   |
| ---- | ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| S1-1 | move   | Portable half of `d3d12_compute.h` into `include/xllama/d3d12_submission.h`; `ProbeMarker` renamed; marker, slot and fence-wait cases move from `tests/test_gpubw.cpp` and `tests/test_gpustep.cpp` to `tests/test_d3d12_submission.cpp`                                                                                                                                                                                   | no        |
| S1-2 | change | `Submission` (built on `SubmissionMarker` and `wait_accepted_fence_until`), `WaitPolicy`, the union rule; probes adopt it through `QueueFence::native()`; `signal_and_wait` removed; `fence.cpp` and `bias.cpp` use `Submission`                                                                                                                                                                                           | no        |
| S1-3 | change | `CommandContext` as the probes' base: `init_queue`, `init_list`; gpubw, gpugemv and the probe-ownership harness use both, gpustep the queue                                                                                                                                                                                                                                                                                | no        |
| S1-4 | move   | `D3d12Transfer<B>` in `ggml_d3d12_transfer.h`; slicer, `production.inc`, its custom command and the `XLLAMA_CHECKED_WEIGHTS` branches removed; `wait_accepted_fence` removed; evidence replay made self-contained                                                                                                                                                                                                          | with S1-5 |
| S1-5 | change | Backend adopts `CommandContext` and `Submission`; its two failure-path strings change                                                                                                                                                                                                                                                                                                                                      | **yes**   |
| S1-6 | change | `ggml_d3d12_internal.h`, injection, common WARP helper; `graph.cpp` stops including the backend source; the three `create_device=` definitions removed                                                                                                                                                                                                                                                                     | no        |
| S1-7 | add    | Failure-path host test on the real header; `d3d12fault.flag` with its driver and verifier                                                                                                                                                                                                                                                                                                                                  | **yes**   |
| S1-8 | change | The hub reloads a session whose backend is disabled: one predicate in `session_spec.h` used by `SessionHub::ensure_locked` and the GUI fast path; a refusal message that says to load again; ADR 0007 amendment; the graph-ownership WARP harness asserts `ggml_d3d12_disabled()`. The memory cost of a reload while buffers are still pinned is not measured ([#882](https://github.com/gianlucamazza/xllama/issues/882)) | no        |

### Verification

Every PR: the Linux test build, `ctest`, `scripts/check-win-syntax.sh`, `python3 scripts/check-coherence.py`, the `build (…)` UWP jobs, and the WARP workflows its files start.

S1-5 on the Series S, preregistered in [gguf-gpu-decode.md](../../gguf-gpu-decode.md) before the run. Two packages, the commit before S1-4 and S1-5, in ABBA order:

- `scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities`: every case passes and the GB/s floors hold.
- `scripts/bench-xbox-ort.sh --gpu-layers` on LFM2.5-1.2B: decode and prefill tok/s within the margins already used for paired runs.
- From `scripts/parse_d3d12_layer_log.py --phase-summary`: `(record_ms + exec_wait_ms − gpu_ms) / submissions` per arm, with identical `submissions` and `dispatches` counts.

`scripts/bench-paired-knob.sh` pairs knob arms inside one package and cannot be used for this comparison.

S1-4 and S1-5 are in the candidate package together and neither merges before the run. If the run fails, a third package at S1-4 alone says which of the two is responsible; that one is reworked and the run repeated.

S1-7 on the Series S: `scripts/bench-d3d12-fault.sh` on the exact package, verified as described under Fault probe.

## Decisions the owner made

All four were put to the owner on 30 November 2026; the first option of each is what was chosen. The S1-5 threshold is as stated in decision 4.

1. **Injection seam.** Recommended: the setter above, compiled into the package, where the fault probe is its one caller. Alternative: a one-function translation unit that returns the device, which each harness replaces at link time; nothing extra ships, but every harness and the UWP project carry one more source file.
2. **When #714 closes.** Its third acceptance item asks for a fresh request after a fault on the Xbox. Today the hub keeps reusing the disabled session, because `same_load` compares requested values, so that request fails until the hub reloads on CPU (program item S2-1). Recommended: pull S2-1 forward to follow S1-7 and close #714 there. The console receipt comes from the fault probe, which is its own process; the hub reload is verified on the host and on WARP, because a fault cannot be injected into the chat process on the console without the switch the anti-goals rule out. Alternative: close the backend half at S1-7 and track the hub in a new issue.
3. **Extent of the templates.** Recommended: everything the slicer cuts today, as listed. Alternative: only the weight transfer and host-access functions, leaving `bind_dispatch` and `Op` covered by the WARP harness alone, which drops the Linux graph-recording fault cases.

4. **Pass threshold for S1-5.** The per-submission overhead has no agreed margin. Recommended, to be written into the preregistration: the candidate fails if its mean over the two arms exceeds the base mean by more than 2 % and by more than the difference between the two base arms. Token rates use the margins already applied to paired runs.

## Left to the builder

- Whether `Submission` stores the unresolved flag as `std::atomic<bool>` or the owner mirrors it.
- The exact shape of the fake clock in the host tests.
- How the two-package comparison is tabulated, if `scripts/paired-bench-summary.py` does not accept it.

## Documents each PR updates

- [architecture.md](../../architecture.md): the header table and Unit test map (S1-1, S1-4, S1-7), the `d3d12_compute` description (S1-3), the headless flag registry (S1-7).
- [gguf-gpu-decode.md](../../gguf-gpu-decode.md): a "Submission and ownership contract" section (S1-2, completed in S1-5), the S1-5 preregistration and result, the Windows WARP section (S1-6).
- [ROADMAP.md](../../../ROADMAP.md) M1 row and `CHANGELOG.md` when #714 closes.
