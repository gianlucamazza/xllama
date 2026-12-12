# lfm25-1.2b-instruct at n_ctx 4096 — Series S probe (2026-12-12)

Written before the measurement; not changed afterwards.

Package: GianlucaMazza.xllama_1.14.0.3993 (installed). Method as lfm3-1.7b's n_ctx 4096 probe:
LocalState manifest override with the full catalogue entry plus "n_ctx": 4096, app restarted
(clean process peak), LAN API requests, then the override restored byte-identical.

## Pass criteria (all)

1. `/v1/models` reports `n_ctx` 4096 for lfm25-1.2b-instruct; the load log says `n_ctx=4096`.
2. A 3-turn conversation whose prompt exceeds 2048 tokens (turn 1 alone > 2500 prompt tokens)
   completes every turn with HTTP 200 and `finish_reason` stop or length, no context error.
3. Turn 3 answers a question whose answer appears only in turn 1's user message (history kept),
   checked by a fixed code word in the reply.
4. Peak working set (`peak_ws_mb` of every request of the run, after a fresh app start) ≤ 3584 MiB
   (docs/uwp-constraints.md §14b).

Recorded, not gated: prefill ms and tokens per turn, cached/reused tokens, decode tok/s.

## Owner files

`owner.sh before` (45 files) and `owner.sh after` must be identical, manifest.json included
(it holds another session's E17 override, kept as is).
