# 2026-12-12-lfm25-1.2b-ctx4096-series-s

`lfm25-1.2b-instruct` at `n_ctx` 4096 on Series S, probed before the catalogue entry changes from the
default 2048.

## Why

At the default 2048 the LAN API leaves about 1536 prompt tokens after its 512-token reply reserve. A
tool client spends half of that on the tool schemas. On 2026-12-12 an xlr session with `-t all` and
web search dropped its older turns and stubbed its search results by the fourth turn, and a page
read with `web_fetch` did not fit. The model is trained at 128000 tokens, and its hybrid cache costs
25 MB at 2048.

## Method

- Package `GianlucaMazza.xllama_1.14.0.3993` (installed, v1.14).
- A LocalState `manifest.json` override held the catalogue entry of `main` (1db5dd8c) with `"n_ctx": 4096`. Entries replace by name, so the override carried the whole entry.
- The app was restarted for a fresh process peak.
- `probe.py` asked for `/v1/models` and then ran three turns over the LAN API (`max_tokens` 256, not streamed).
  - Turn 1 sends a 36-section report with a code word in its first line.
  - Turn 3 asks for that code word.
- Afterwards the owner's `manifest.json` was restored and the app restarted. A recursive LocalState walk and the sha256 of 45 owner files were identical before and after.

The criteria in [`criteria.md`](criteria.md) were written before the run and not changed.

## Result: PASS

| Criterion                                  | Required      | Measured                                                              |
| ------------------------------------------ | ------------- | --------------------------------------------------------------------- |
| `/v1/models` `n_ctx`, load log             | 4096          | 4096; `memory estimate n_ctx=4096 … context 49` MB (25 MB at 2048)    |
| 3 turns over 2048 tokens, no context error | HTTP 200 each | 200, 200, 200; `prompt_tokens` 2685, 2771, 2850; `finish_reason` stop |
| History kept to turn 3                     | code word     | turn 3 replied `GIRASOLE-42`                                          |
| Peak working set (§14b gate 3584 MiB)      | ≤ 3584 MiB    | **925 MiB** (catalogue `measured.peak_mib` at 2048: 861)              |

Recorded, not gated:

| Turn | Prompt tokens | Cached (API) | Prefill          | Time to answer |
| ---: | ------------: | -----------: | :--------------- | -------------: |
|    1 |          2685 |            0 | 2685 tok, 11.9 s |         16.0 s |
|    2 |          2771 |         2745 | 26 tok, 0.77 s   |          1.9 s |
|    3 |          2850 |         2817 | 33 tok, 1.0 s    |          1.2 s |

The prompt grew by appending, so turns 2 and 3 reused the cached prefix (hybrid cache: the KV prefix
snapshot). A cold prompt costs about 4.4 s per 1000 tokens at this prefill rate, so the longest cold
prompt at 4096 (about 3584 tokens) takes about 16 s.

## Files

- [`criteria.md`](criteria.md): the pass criteria, written first
- [`probe.py`](probe.py): the requests
- [`probe.json`](probe.json): responses and usage, with the console address redacted
- [`console-log-excerpt.txt`](console-log-excerpt.txt): `xllama.log` from the 4096 load to the third reply
