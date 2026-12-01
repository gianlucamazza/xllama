# ADR 0007: One resolved session specification for GUI and API

Status: Accepted (2026-10-14); amended 2026-11-30 (a disabled backend ends reuse, below)

Accepted by the owner's delegation. Promotes audit Proposal A
([adr-proposals.md](../audit/excellence/adr-proposals.md)) for finding F03.

## Context

The GUI (`MainPageController::EnsureSession`), LAN chat, embeddings and pull each
turned a catalogue entry into `SessionParams` themselves. Only the GUI resolved
the catalogue `lora`. The hub reused the resident session by model id (plus GPU
layers), and the GUI short-circuited on the id alone. So the first surface to
load a model decided whether its adapter was applied. On the audit's Series S
fixture the same request returned the LoRA marker after a GUI-first load and a
generic answer after an API-first one.

## Decision

`include/xllama/session_spec.h` (WinRT-free, host tested) holds
`resolve_session_params`, the one resolver from catalogue fields to load
parameters:

- catalogue `n_ctx` through `resolve_n_ctx`;
- backend from the catalogue kind;
- GGUF GPU layers through `resolve_gguf_gpu_layers` and the operator knob;
- the adapter path resolved against the model directory, and its scale.

It also holds `same_load`, the load identity: model, backend, context, GPU
layers, adapter path and scale, and the q8 KV flag. Threads, batch sizes and
sampling are not part of it.

Every surface builds its parameters with `CatalogueSessionParams` (uwp, next to
the manifest loader). `SessionHub::ensure_locked` reuses the resident session
only when `same_load` holds; anything else reloads, freeing the old session
first. A different embedding `num_ctx` therefore reloads through the same rule,
not a special case.

A pull of the resident model invalidates it (`invalidate_locked`), since its
files may have changed under the same parameters. Personalize promotion and
training already reset the hub.

## Consequences

The adapter is applied whichever surface loads the model first. Some reuses that
used to be silent become reloads: a GUI turn after an API request with a
different context, and a pull of the model in use. The GUI parses the catalogue
on every turn instead of only on a model switch. That is a small file read,
negligible next to a turn.

## Alternatives

- Copy the GUI's LoRA lines into the API: a smaller patch, but it keeps four
  resolvers and reuse by id only.
- Always reload: correct, but it gives up the resident-session reuse that
  multi-turn latency depends on.

## Amendment, 2026-11-30: a disabled backend ends reuse

Reuse was decided by `same_load` alone: the same requested load meant the same
resident session. That holds only while the session can run. The d3d12 backend
switches itself off for the process after a failed or timed-out submission
([#714](https://github.com/gianlucamazza/xllama/issues/714)), and a session
whose weights sit on it then refuses every request. The hub kept handing that
session back, because the request that came next was identical.

The rule is now `reusable_load` (`include/xllama/session_spec.h`): the
requested loads match **and** the resident session reports `usable()`. The
hub's `reusable_locked` is the one place that applies it, for `ensure_locked`
and for the GUI's fast path. An unusable session is released and the model is
loaded again; the load falls back to the CPU, because the backend no longer
registers.

Identity stays the requested specification. The hub does not record that the
reload landed on the CPU: a later request with the same specification matches
the new session and reuses it. Whether a session is usable is a fact about the
moment, never part of the comparison.

While a stalled submission is still outstanding, the backend keeps the
buffers that submission bound, which for a model graph includes the weights.
The reload then loads the model on the CPU next to them. The Series S counts
those buffers in the process working set, which memory admission charges: a
512 MiB pinned weight adds 509 MB on upload and leaves 512 MB on release, a
128 MiB one 125 and 128 MB
([receipts](../../bench/results/2026-12-01-d3d12-fault-large/README.md),
[#882](https://github.com/gianlucamazza/xllama/issues/882)). So admission
refuses a reload that would not fit next to them, and needs no separate charge
for them.
