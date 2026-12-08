# ADR 0008: Process-wide compute-job admission

Status: Accepted (2026-11-30); amended 2026-11-30 (pre-load retry, below);
amended 2026-12-08 (bounded API wait and `Retry-After`, below; #1168). The
permit shipped in `include/xllama/compute_admission.h` while this record was
still proposed; acceptance records the decision the code already follows.

Resolves audit finding F08 and records Proposal C
([adr-proposals.md](../audit/excellence/adr-proposals.md)).

## Context

The SessionHub mutex protects the resident model and serializes its use, but it
does not cover expensive work that does not use a Session. GUI diffusion could
run while an API chat request acquired the SessionHub and started inference.
Diffusion also reads and writes shared LocalState files. Device training frees
the resident Session before running and therefore could similarly overlap with
API work.

## Decision

Add a process-wide, single-slot RAII permit in
`include/xllama/compute_admission.h`. Chat, embeddings, diffusion, device
training, startup pre-load, and the model load after an API pull acquire the
permit before touching the SessionHub or shared diffusion inputs. API compute
requests return the existing 503 `busy` response when another admitted job is
active. API requests and the first GUI send may wait up to 15 seconds while the
startup pre-load is active, preserving the first-request behavior. A streamed
`/v1/chat/completions` reply keeps the permit until the last SSE event is
written. The LAN listener must dispatch each connection off
`ConnectionReceived` (a bounded thread-pool work item in
`include/xllama/api_connection.h`) so a second request can run the busy check
while the first still holds the permit. A client disconnect mid-SSE aborts
generation; the stack-owned permit then releases. A non-streaming pull that
has finished downloading but cannot acquire the permit returns 503; a
streaming pull emits its existing NDJSON error record.

The permit is a shared RAII handle so ownership may safely span worker threads
and UI dispatcher callbacks. Releasing the final handle ends the lease, even
when its destructor runs on a different thread. `SessionHub::mtx` remains
responsible for resident-session identity and access. The lock order is always
compute permit, then SessionHub mutex; never acquire a permit while holding the
SessionHub mutex.

A background session pre-load that finds the permit occupied neither waits nor
gives up: it logs the skip and registers one callback with
`ComputeJobAdmission::on_next_release` (`include/xllama/session_preload.h`,
#850). The permit runs that callback on the releasing thread after the slot is
free; it must only schedule work elsewhere, and it receives no permit, so the
retried pre-load competes for admission like any other job.

### Amendment 2026-12-08: bounded API wait and `Retry-After` (#1168)

An API compute request that finds the permit held by another admitted job,
other than the startup pre-load, which keeps its own wait, may wait for it, up
to a fixed budget, before answering 503 `busy`. Every API 503 `busy` then tells
the client when to retry.

- `kApiBusyWaitMs = 15000`. It is the same budget as the pre-load wait, so a
  client sees one wait limit whatever holds the permit. It is below the default
  request timeout of common HTTP clients (60 s and up), so a waiting client gets
  its 503 before it times out.
- `kApiBusyMaxWaiters = 3`. A waiter keeps one of the
  `kApiMaxInFlightConnections` (8) slots. The holder plus three waiters is half
  of them, which leaves four for `/health`, `/api/ps` and probes while every
  waiter is parked.

Both are design limits, not measurements. A change to either is an amendment
here, not an implementation detail.

The waiter polls `try_acquire` at the existing pre-load wait slice, before any
response head is written, so a streamed reply opens only after admission. A
request past the waiter cap gets 503 at once. A busy 503 carries
`Retry-After: <seconds>`, with seconds = `ceil(kApiBusyWaitMs / 1000)` and a
minimum of 1. That covers the compute-busy reply, the hub-busy reply,
`/api/ps` busy and the non-streamed pull busy reply. A streamed pull keeps its
NDJSON error record, which has no header. The `server stopped` and
`out of memory` 503s get no `Retry-After`.

Waiters do not use `on_next_release`: its single slot belongs to the pre-load
(#850). GUI admission does not wait. The lock order (permit, then SessionHub)
does not change. The busy count rises once per final 503, not per poll. There is
no queue and no FIFO fairness: the next request to poll after a release wins.

Model downloads and preference writes are not compute jobs and keep their
existing writer and file-append policies. API pull acquires compute admission
only for the post-download Session invalidation and model load.

## Consequences

GUI and API jobs now share one resource policy, including image generation and
training. A busy API pull can finish its download but receive 503 before the
resident Session is swapped; the caller can retry the load request. GUI actions
that lose the admission race report a busy status without changing shared job
inputs. The host test covers exclusivity, opposite entry order, cancellation,
release on error, streamed-handle lifetime, the preload wait, and two
overlapping API compute admits (one 200 and one 503). Console validation
must still exercise both GUI/API overlap directions, LAN/LAN overlap while
an SSE reply is in flight, training overlap, cancellation, and exceptional
exits before release.

## Alternatives

- Checking GUI running flags from API handlers retains races and couples the
  transport layer to UI lifetime.
- Holding `SessionHub::mtx` through every job conflates resident-session
  ownership with compute admission and risks cross-thread mutex release.
