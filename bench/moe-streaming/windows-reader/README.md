# Isolated Windows Reader verification

This review harness for [#481](https://github.com/gianlucamazza/xllama/issues/481)
uses [Vetax's MIT-licensed candidate](https://github.com/vetax-by/xllama/commit/4e7e71ba970cb810f0d9f3ba54c57a5515e184f5).
The [workflow](../../../.github/workflows/moe-reader-proof.yml) stages the original
adapter, header, staged core, desktop smoke test and license under
`build/reader-candidate`. The cache interface and ggml headers come from xllama.
No application project, package, customer model or console credentials are involved.

The workflow also compiles the adapter and the held-file CPU provider in a separate WindowsStore static library using SDK 22621. The translation unit rejects the desktop API partition at preprocessing
time. This checks compilation only. It does not link, package or run xllama.

## Coverage

- `contributor-smoke` runs the contributor's original three-byte test.
- `reader-lifetime` uses a temporary disk file for held identity, an offset read,
  denial of write and delete access, independent control lifetime and final release.
- The same executable exercises the private WindowsIo adapter and staged core
  on a local byte pipe. The test substitutes a successful identity check because
  the pipe has no disk identity. An empty pipe makes the overlapped read wait
  for data. Stop follows submission. The test requires an aborted terminal
  result and an untouched destination. One variant deliberately defers polling
  beyond the grace period to check renewal while pinned. A one-byte write into
  a three-byte read tests rejection of a short transfer.
- The worker drops the reader and its original control while polling is deferred.
  The same `ReaderDrain` used by the manual console profiles retains the final
  control during exception unwinding. Check exactly one terminal observation,
  file release and an unchanged destination for both an empty pipe and a
  buffered full transfer. The guard waits on the worker until terminal I/O.
  An interactive owner must keep this wait off the UI thread and outside the
  hub mutex.

The pipe test controls when the program observes completion. It cannot
establish disk cancellation latency or console drain behaviour. It does not
resolve the [outstanding ownership questions](https://github.com/gianlucamazza/xllama/issues/481#issuecomment-8165723644).
Keep the signed UWP and Series S gates separate.

## Reproduce

On a Windows MSVC host with the repository submodule initialized, stage the
files with the two checkout steps in the workflow, then run from the root. The static library requires the UWP workload and CMake 3.27 or newer for SDK selection:

```powershell
cmake -S bench/moe-streaming/windows-reader -B build/reader-proof -A x64
cmake --build build/reader-proof --config Release
ctest --test-dir build/reader-proof -C Release --no-tests=error --verbose
bash scripts/apply-llama-patches.sh
bash scripts/apply-moe-patches.sh
cmake -S bench/moe-streaming/windows-reader -B build/reader-app -G "Visual Studio 17 2022" -A "x64,version=10.0.22621.0" "-DCMAKE_SYSTEM_NAME=WindowsStore" "-DCMAKE_SYSTEM_VERSION=10.0"
cmake --build build/reader-app --target reader-app --config Release
```

## Console

Only the manual `build-uwp.yml` dispatch with `reader_probe=true` builds
`xllama-appx-reader-probe`. Use the unified Developer Mode package for an
in-place test. Ordinary builds and the Store SKU omit the adapter and flag.
The candidate revision is the same as the desktop test. The app never
accepts a path or digest from the flag.

1. With the app stopped, record the installed package and preserve LocalState.
   Check that the normal catalogue GGUF is present for `lfm25-350m`, or stage
   exactly one corresponding full checkpoint from the four-thread declarations
   in `LocalState/reader-probe/`. Use the original filename.
2. Remove only stale test receipts. Write exactly `350m`, `8b` or `24b` in
   `LocalState/moe-reader.flag` and launch. The headless path consumes the
   flag first. Check for a fresh `moe-reader.txt.done`, the matching profile
   in `moe-reader.txt`, the headless exit line and process termination.
3. The probe verifies the whole file, compares offset reads with the held
   synchronous handle, stops before a read, drains, renews and checks the
   last block. It then releases the owners and verifies the file again on
   reopen. Timings are nanoseconds. The workspace sample is not a peak.
4. Save the receipt with the exact MSIX identity. Clean up only the probe's
   own files and restore the ordinary unified package with a newer revision.

The three reads check file access, including large offsets on the full
checkpoints. They do not execute the expert kernels, simulate pending disk
cancellation or establish a session memory budget.

## CPU inference smoke

The same manual package also accepts `cpu-8b-2`, `cpu-8b-512`, `cpu-24b-2`
and `cpu-24b-512`. Stage one corresponding Q4_K_M file as above. Each launch
uses a fresh process, verifies the file, binds all routed weights to the
streaming CPU provider and compares three greedy tokens from the `code-en`
prompt with the matching [four-worker reference](../../../docs/research/evidence/2026-12-30-moe-four-worker-parity/README.md).
The suffix selects the number of cache slots. Require a fresh matching PASS
receipt, nonzero logical reads matching the Reader ledger, the headless exit
line and process termination. On failure collect the log and confirm exit
before removing the test file. No other session runs in the probe process.

These fixed profiles use four threads, context 512, batch and microbatch
64, and CPU execution with flash attention off. The experimental ceiling is
3584 MiB including a 256 MiB reserve, also capped by the live app quota.
The projection uses test allowances in MiB of 800 for resident weights
(both pinned non-routed payloads are below 651 MiB), 128 for context, 256 for
workspace, 16 for output and 256 for metadata. Staging uses the adapter's
limit. The provider derives cache bytes and independently caps them at
1536 MiB. The probe samples app usage at load boundaries and during graph
execution and aborts on pressure or expiry. These allowances are specific
to the smoke test. They do not establish production bounds.

The receipt reports bytes and token IDs. Sampled app usage can miss peaks.
This check covers a short continuation, without testing full logit parity,
throughput, interactive cancellation, cross-turn reuse or hub replacement.

### Resident GPU operator check

In the same isolated Developer Mode package, write `gpu-experts` to
`moe-reader.flag` and launch once. This profile needs no staged GGUF.
The ordinary and Store packages omit this handler and the backend extension.

The probe generates four synthetic experts with seed 481. For each of the
two LFM2.5 expert widths (1792 and 1536), it checks a Q4_K projection from
2048 with a shared input and Q4_K and Q6_K projections back to 2048 with
per-slot inputs. Routes are 3, 0, 2, 3, 1, -1. Require six completed cases,
one end-of-graph submission with five D3D12 dispatches per case, finite outputs, an exactly zero skipped
slot and maximum per-slot relative L2 error at most 1e-5 against native
single-thread CPU `MUL_MAT_ID`. Replay each shape with all IDs set to -1.
Require zero outputs, dispatches, submissions and flush counters on replay.
A failed submission fails the probe.

Only canonical single-token tensors with resident D3D12 weights and
host-readable IDs and activations qualify. The backend drains producers,
packs Q8_K activations on CPU, then submits the selected dense views together
and waits before returning. Unsupported layouts stay outside device support.
Invalid IDs fail before submission. This measures operator correctness only.
Streaming, model logits, route stability and performance require separate runs.

## Turn lifecycle

Use the CPU smoke package and files with `turns-8b-2`, `turns-8b-512`,
`turns-24b-2` or `turns-24b-512`. Allow twelve minutes per launch.
The worker reserves the SessionHub slot and keeps one context and reader.
It asks “Reply with only the digit 7.” and then “Repeat the digit.” using
ChatML, carrying the first generated end token into the second prefill.
The 8B generates its reasoning. The 24B prefill includes the reasoning
budget close. Each response must produce the digit and a native end token
within 190 generated tokens. These fixtures test continuity, not speed.

Between turns a separate thread requests Stop during a staged read attempt.
Check the receipt for submission, commit and cancellation counts. A Stop
before submission or after commit proves only that the next read is refused.
A cancellation request alone does not establish an OS abort. The probe
checks that a stopped read leaves the destination unchanged, drains before
renewal, rejects the old turn and ignores a stale Stop after renewal.
This does not exercise a GUI Stop during graph execution or idle residency.

## 8B prefix comparison

Use `trace-8b-2` or `trace-8b-512` for the two-turn protocol with the
diagnostic Stop. The matching `control-8b-2` and `control-8b-512` profiles
drain and renew directly, skipping the intervening read and Stop. These
profiles accept only the fixed 8B fixture. Allow 200 MB for the trace.

Remove previous probe outputs before launch. After a successful receipt
and process exit, fetch `moe-reader.txt` and `moe-reader.f32` together.
The four lines after the summary contain incremental prompt IDs and greedy
IDs for each turn. The binary contains one little-endian float32 vocabulary
row per generated ID in turn order, including both end tokens. Check the
exact byte count, finite values and first maximum of every row. Discard
partial files from failed runs. Remove both outputs and the done marker
before another launch.

Compare the prompt and all preceding generated IDs before comparing
logits. The first differing greedy choice still uses a shared prefix.
Later rows need a replay with the same input IDs. These instrumented runs
are unsuitable for speed measurements.

## 8B first prefill

Run `layers-8b-2` and `layers-8b-512` with the same manual package and
checkpoint. Each evaluates only the first 17-token batch of the prefix
comparison. The CPU scheduler callback records initial activations through
the first block, each block output, router logits, biased scores, sorted
expert indices and the output vocabulary row. The first four indices of
each argsort row select the experts. The final block processes only the
last token. The payload is capped at 32 MiB.

Fetch `moe-reader.layers` alongside the successful receipt after exit.
Each record has one ASCII line with space-separated name, operation, type
(`f32` or `i32`) and four ggml extents, followed immediately by the product
of those extents in little-endian 32-bit values. The first dimension varies
fastest. Preserve order and duplicate names. Remove the outputs before the
next launch. Reject missing or truncated records and failed runs.

The callback splits graph execution. Before interpreting the trace, compare
the prompt IDs and the entire `result_output` row against row one of the
same platform's uninstrumented graph. Reject a mismatch. For Linux,
attach [the same callback](layer-trace.h) to the context before creation,
keep its state alive past context destruction and call `finish()` after the
single decode. Compare resident and streamed arms independently.

## 8B decode and recovery

Use the same manual package and 8B file. Run one profile per launch.

- `decode-8b-2` and `decode-8b-512` start from the fixed first prompt and
  generate ten greedy tokens. In `moe-reader.layers`, the first eight
  `result_output` records are controls. For steps nine and ten the callback
  also writes named contiguous float32 nodes without spaces in their names
  and the expert rankings. The payload is capped at 96 MiB. Check the ten
  complete output rows against the corresponding run without the callback.
  Keep duplicate names in execution order. This captures recurrent inputs
  visible to the graph, not a serialized cache.
- `late-8b-2` and `late-8b-512` use the same free-generation fixture and
  payload cap. Save the first 56 output rows as controls, then capture
  steps 57 and 58. Compare all 58 rows with the uninstrumented run on each
  platform before comparing the two graphs across platforms. The wider
  exponential is a Linux-only diagnostic. Keep the aligned baseline too.
- `recover-8b` runs three independent opens in one process. It injects
  Stop at the 350th CPU graph abort poll during prefill with two slots.
  After teardown it opens with 512 slots and injects insufficient headroom
  at the same poll by lowering the effective limit for that check. The
  real quota check stays active. Both calls must return the native abort
  status after expert reads, drain to terminal I/O and release the hub,
  writer and compute permits. The stopped reader must reject another read.
  A two-slot retry must pass the original three-token CPU smoke. This
  profile writes only the text receipt and marker. Allow five minutes per
  open. The receipt includes milliseconds from injection through slot
  release and a sample of app memory after teardown.

- `recover-decode-8b` runs the same sequence but arms each injection after
  prefill has produced the expected first greedy ID. The next one-token
  graph must issue more expert requests before the abort. Compare
  `prefill_requests` with `requests` for both injected turns. The retry
  remains the original uninterrupted smoke.

Both recovery profiles exercise the CPU abort callback and full retirement
with deterministic faults. A user pressing Stop during pending I/O, an
actual OS low-memory event and interactive idle ownership remain separate
checks. A successful retry always uses a new graph and verified file.
