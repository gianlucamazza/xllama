# ADR 0020 — Ownership of a streamed CPU session

**Status:** Proposed for [#481](https://github.com/gianlucamazza/xllama/issues/481)

## Context

An idle streamed model keeps its verified file open and owns a cache and a
resident part of the model between turns. The [compute permit](0008-process-compute-admission.md)
ends with a job. Using it to reserve a loaded model would keep ordinary
loads busy between turns. A second owner outside the hub could put two
models in memory during a switch.

This proposal follows [Vetax's design](https://github.com/gianlucamazza/xllama/issues/481#issuecomment-8161091283)
and the [maintainer's review](https://github.com/gianlucamazza/xllama/issues/481#issuecomment-8164203123).
The first streamed caller is an explicit Developer Mode CPU path. The
ordinary GUI, preload and API callers still share one slot with it.

## Decision

[SessionHub](../../include/xllama/session_hub.h) owns the only slot. A
streamed session owns its reader, verified file, cache, model and context.
Its owner thread runs open, decode and destruction. The hub records the
session and its state under `mtx`. No caller can obtain a raw session pointer
during an owner transition.

- **Open.** Take the existing compute permit without queueing. Under the hub
  lock check preload, model writer and slot state. Claim the slot before
  unlocking. Retire any previous owner before allocating its replacement.
  Recheck selection and writer ownership, sample live app usage and quota,
  and apply the [process projection](../architecture.md#streamed-cpu-memory-admission)
  for this context and cache profile. Refuse missing bounds or insufficient
  headroom. Never fall back to a resident load after a streamed refusal.
- **Reuse.** Extend [load identity](0007-session-spec.md) with the execution
  path, verified file binding and cache profile. Require a usable session and
  a terminal previous turn. New chat clears conversation state. A reused
  owner retains the verified handle. Reopening verifies the file again.
  Keep the existing GUI and API lease rules.
- **Stop.** Target the active turn only. Stop submissions, cancel outstanding
  work and wait for terminal completion outside `mtx`. A timeout retains the
  slot and buffers. Refuse reuse, replacement and file mutation until the
  owner confirms terminal I/O and return of all graph and cache leases.
  Reuse after cancellation also requires a known clean context, no partial
  commit and a valid binding. Otherwise retire the session.
- **Replace or invalidate.** An idle stream is replaceable. Mark the slot
  retiring under the lock, invalidate reuse and advance the generation.
  Release the lock before waiting for the owner. Free context and model
  before the provider, cache and file. Under the lock publish the empty
  slot only for the matching transition. A failed new open leaves the slot
  empty after safe teardown. A stale completion cannot publish over a newer
  selection. Recheck the latest selection before publishing a new session.
- **Write.** Coordinate with [model writer ownership](0001-model-download-writer.md).
  Block new opens of the target before retiring its owner. Confirm release
  of both held handles before replacing or deleting any file. Invalidation
  after writing alone cannot satisfy Windows sharing rules.

Keep the permit across the transition. A conflicting job, transition or
unconfirmed drain follows the existing busy path (HTTP 503 for API compute
admission). The owning worker must be able to finish teardown without
acquiring a lock held by its waiter. Existing synchronous reset callers
must explicitly handle a pending retirement before streaming is enabled.

## Implemented subset

The [manual CPU probe](../../bench/moe-streaming/windows-reader/README.md#turn-lifecycle)
reserves the slot for one synchronous job. Its worker keeps the compute and
writer permits across both test turns and the intervening Stop. It does not park a session.

The host tests also exercise an idle handoff with a test session.
A worker supplies a verified `StreamedLoad` to `StreamedJob` and checks
`session()` for reuse before calling `open(factory)` once. The factory
must perform live admission, verify the held binding and build the session
on that worker. Only a usable owner reporting a clean, terminal turn via
`ready()` can return to the hub through `park(owner)`. Borrowed session
pointers expire at handoff. The matching worker must check the owner out
again to run another turn. An invalidation prevents publication or reuse.
Changing the cache profile, binding or load retires the previous session
outside the hub mutex before the new factory can run.

A job without a load retires the idle stream. Run that transition on the
same persistent worker before retiring the thread or destroying the hub.
Thread IDs can be recycled. The job drops writer and compute permits
between turns. Synchronous reset only requests retirement of a stream.
It cannot certify that file handles or memory are free. Before activation,
route writers, transient jobs, ordinary switches and shutdown through the
worker and wait for confirmed retirement. The shipping front ends do not
yet create or park a streamed session.

The [manual recovery profile](../../bench/moe-streaming/windows-reader/README.md#8b-decode-and-recovery)
retires the entire job on an injected graph abort. It releases the old slot
after drain and destruction, then repeats admission and file verification
on the same process. It never resumes the interrupted context.

## Verification before activation

Exercise ordinary to streamed and streamed to ordinary replacement, same
model with another cache profile, stale selection, preload and API races,
writer exclusion, failed admission, Stop with a delayed completion and a
successful subsequent turn. Assert one owner throughout and check generation
changes against cached conversation state. Verify no open, write or second
allocation during an unconfirmed drain.

[Reported Series S shutdown](https://github.com/gianlucamazza/xllama/issues/481#issuecomment-8183895444)
took 147–161 ms from Quit to owner close on 24B. Replacement under the hub
has no measurement yet. Record elapsed request to release, time waiting for
the mutex and time holding it separately for each switch direction and
cache profile. Record application shutdown separately. The
[isolated Reader runs](../research/evidence/2026-12-30-moe-reader-series-s/README.md)
do not exercise hub replacement.
