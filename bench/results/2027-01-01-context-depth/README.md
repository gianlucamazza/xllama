# 2027-01-01-context-depth

Recall against prompt depth for `lfm3-1.7b`, on the Linux host and on Series S (Refs #816, #815,
#999). Measurement only: this directory changes no catalogue entry.

## Result

The model passes at 4096 and at 8192 on both machines. Its useful context on Series S, among the
windows tested, is 8192. 16384 has no Series S run, and its host run is incomplete.

| Machine    | Window | Prompt tokens | Literal | Per depth (0.1 to 0.9) | Indirect | Verdict        |
| ---------- | -----: | ------------: | ------: | ---------------------- | -------: | -------------- |
| Linux host |   4096 |          2302 |  90/100 | 18 15 17 20 20         |   78/100 | pass           |
| Linux host |   8192 |          6399 |  98/100 | 19 20 20 20 19         |   74/100 | pass           |
| Linux host |  16384 |         14587 |   14/15 | 3 3 2 3 3              |     9/14 | **incomplete** |
| Series S   |   4096 |          2302 |  94/100 | 19 16 19 20 20         |        — | pass           |
| Series S   |   8192 |          6399 | 100/100 | 20 20 20 20 20         |        — | pass           |

- A cell passes with at least 80 of 100 literal answers and 12 of 20 at every depth. The rule was
  fixed before the first run ([design](../../../docs/superpowers/specs/2026-12-31-context-depth-eval-design.md)).
- Prompt tokens are the largest in the cell. The 1793-token reply reserve takes the rest of the
  window.
- Every one of the six misses at 4096 on Series S is a reply cut at the 1792-token limit while still
  reasoning. None is a wrong code.
- The larger window does not show better recall as such. It scored higher here, but the texts differ
  in length and the 4096 misses are cut replies.
- The ten cold repeats per completed host cell changed no verdict.
- Indirect questions were asked on the host only and do not decide the verdict. Their short, absent
  and single-fact controls were not run, so the indirect scores have no baseline.
- The host runs at 16384 were stopped for time after 29 questions. They support no conclusion.

## Setup

- **Model:** LFM3-1.7B QAD Q4_0, thinking on, `n_predict` 1792, greedy.
- **Host:** `llama-server` from the pinned llama.cpp, CPU only. Host times are not reported.
- **Series S:** package 1.17.0.4164, Developer Mode, d3d12 offload as in the catalogue. The 100
  literal questions went through the LAN API. A temporary LocalState `manifest.json` held the
  catalogue entry with only `n_ctx` changed. The hardware label is an operator statement.
- Afterwards the original `manifest.json` was restored and the downloaded model removed. The names in
  LocalState and the sha256 of 44 owner files matched the state before the run.

## Memory and time on Series S

| Check (#815, #999)                       | Bar       |                       4096 |                       8192 |
| ---------------------------------------- | --------- | -------------------------: | -------------------------: |
| Peak working set, all runs               | ≤ 4352 MB |                    1383 MB |                    1507 MB |
| Prefill of an almost full window         | ≤ 120 s   | 25.3 s (3707 tokens, 91 %) | 63.3 s (7907 tokens, 97 %) |
| 170-token prompt, client time to the end | no worse  |                     1.21 s |                     1.17 s |
| Host memory estimate                     | see below |                    1230 MB |                    1334 MB |
| Working set after the context            | —         |                    1333 MB |               1421–1443 MB |

**The estimate bar is not met as written.** #815 asks for a host estimate at or above the working
set after the context. It is about 100 MB below it at both windows, including the shipped 4096. The
admission check adds the memory already in use (156 to 159 MB) before it compares with the limit, and
that sum is above the measurement: 1490 MB at 8192.

Time for one question, from request to the end of the answer, reasoning included:

| Window | First question on a text (median of 20) | Later questions (median of 80) | Slowest |
| -----: | --------------------------------------: | -----------------------------: | ------: |
|   4096 |                                  21.1 s |                          9.2 s |  76.7 s |
|   8192 |                                  53.8 s |                         27.2 s |  84.4 s |

Later questions on the same text resume from the checkpoint at 2048 or 4096 tokens and read the rest
again.

## A chat that outgrows the window

The `longchat` gate **fails at both windows**, and the shipped 4096 is one of them. The gate requires
a context shift. `lfm3-1.7b` has sliding-window layers (`n_swa` 256), and xllama does not shift those
(`include/xllama/context_shift.h`), so the log says `can_shift=0`. Every turn still
finished: the session read the trimmed history again.

| Window | Follow-ups that read the history again | Prefill for each      |
| -----: | -------------------------------------: | --------------------- |
|   4096 |                                 3 of 5 | 26.2, 25.7 and 13.1 s |
|   8192 |                                 3 of 5 | 62.3, 62.9 and 62.5 s |

The gate's own chat is sized for a 2048 window. This run used a temporary copy of it with 48 messages
at 4096 and 112 at 8192; the follow-up questions and the log checks were unchanged.

`kvsnap` was not run: the app skips KV snapshots for thinking models.

## Files

- `host/`, `series-s/*.jsonl`: one row per question, from `scripts/eval-context-depth.py`
- `series-s/sweep-cells.csv`: `scripts/measure-nctx-sweep.sh`, 8-token replies
- `series-s/log-excerpt-4096.txt`, `series-s/log-excerpt-8192.txt`: memory, prefill and reuse lines of
  `xllama.log` from the sweep and the long chat
- `series-s/log-excerpt-recall.txt`: memory and generation lines of the sweep and of the 200 recall
  questions; the peak there is 1379 MB at 4096 and 1451 MB at 8192

The prompts hold SciFact text and stay outside the repository. `fixture_sha256` in each row
identifies them.
