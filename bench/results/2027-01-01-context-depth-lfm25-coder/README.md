# 2027-01-01-context-depth-lfm25-coder

Recall against prompt depth on Series S for `qwen25-coder-1.5b`, `lfm25-350m` and
`lfm25-1.2b-instruct`, and the long-chat gates for `qwen25-coder-1.5b` at 8192 (Refs #816, #815,
#999). Measurement only: this directory changes no catalogue entry. The `lfm3-1.7b` record is
[`2027-01-01-context-depth`](../2027-01-01-context-depth/README.md).

## Result

| Model                 | Catalogue window | Window | Backend | Prompt tokens | Literal | Per depth (0.1 to 0.9) | Verdict  |
| --------------------- | ---------------: | -----: | ------- | ------------: | ------: | ---------------------- | -------- |
| `qwen25-coder-1.5b`   |             4096 |   4096 | CPU     |          3844 | 100/100 | 20 20 20 20 20         | pass     |
| `qwen25-coder-1.5b`   |             4096 |   8192 | CPU     |          7941 |  97/100 | 20 19 18 20 20         | pass     |
| `lfm25-350m`          |             2048 |   2048 | CPU     |          1797 |  96/100 | 19 20 19 18 20         | pass     |
| `lfm25-350m`          |             2048 |   4096 | CPU     |          3844 |  79/100 | 9 20 20 10 20          | **fail** |
| `lfm25-1.2b-instruct` |             4096 |   2048 | d3d12   |          1797 |  84/100 | 20 18 13 15 18         | pass     |
| `lfm25-1.2b-instruct` |             4096 |   4096 | d3d12   |          3844 |  62/100 | 20 16 12 9 5           | **fail** |
| `lfm25-1.2b-instruct` |             4096 |   4096 | CPU     |          3844 |  63/100 | 20 16 12 9 6           | **fail** |

- A cell passes with at least 80 of 100 literal answers and 12 of 20 at every depth. The rule was
  fixed before the first run ([design](../../../docs/superpowers/specs/2026-12-31-context-depth-eval-design.md)).
- Useful context, among the windows tested: **8192** for `qwen25-coder-1.5b`, **2048** for both
  LFM2.5 models. The LFM2.5 models were not asked at 8192, because they fail at 4096. The coder was
  not asked at 2048.
- Of the 119 misses in the table, 118 are the code of another archive in the same text. The models
  confuse similar facts; they do not say that a fact is missing.
- `lfm25-1.2b-instruct` ships at 4096 and fails there. That window was chosen for tool clients, whose
  history did not fit at 2048
  ([`2026-12-12-lfm25-1.2b-ctx4096-series-s`](../2026-12-12-lfm25-1.2b-ctx4096-series-s/README.md)).
  This test does not measure that use.

## Is the 1.2B failure ours?

Its wrong codes nearly always came from an archive higher up in the text. The questions were asked in
text order, so state left over from an earlier question would look the same. Two checks say it is the
model:

- **Order.** The same 100 questions asked deepest first gave the same 100 answers, word for word.
- **Backend.** On the console's CPU, 96 of 100 answers are the same text as on the GPU. One verdict
  changed, from wrong to right.

## What was not done

- **No host screen.** The design runs each cell on the Linux host first and takes only passing cells
  to the console. This run went straight to the console. So there are no indirect questions, no cold
  repeats, and no short, absent or single-fact controls for these models.
- No window above 8192.

## Memory and time for `qwen25-coder-1.5b`

| Check (#815, #999)                       | Bar        |            4096 |                         8192 |
| ---------------------------------------- | ---------- | --------------: | ---------------------------: |
| Peak working set, all runs               | ≤ 4352 MB  |         1264 MB |                      1563 MB |
| Prefill of an almost full window         | ≤ 120 s    |               — |  106.1 s (7897 tokens, 96 %) |
| Host memory estimate                     | ≥ next row |         1363 MB |                      1479 MB |
| Working set after the context            | —          |    1192–1193 MB |                 1303–1336 MB |
| 183-token prompt, client time to the end | no worse   | 1.60 s (4 of 4) | 1.60–1.64 s (3 of 4), 4.72 s |

- The first 8192 run of the 183-token prompt took 4.72 s. Three repeats at each window did not show it
  again. The app log gives 1.74 s to the prefill of that run; the rest is not explained.
- The 8192 peak is from `kvsnap`, while a snapshot was saved and restored. Before any snapshot
  the peak is 1418 MB.

Time for one recall question, from request to the end of the answer:

| Model                 | Window | Backend | First question on a text (median of 20) | Later questions (median of 80) |
| --------------------- | -----: | ------- | --------------------------------------: | -----------------------------: |
| `qwen25-coder-1.5b`   |   4096 | CPU     |                                  43.0 s |                          0.8 s |
| `qwen25-coder-1.5b`   |   8192 | CPU     |                                 107.2 s |                          1.6 s |
| `lfm25-350m`          |   2048 | CPU     |                                   5.1 s |                          0.8 s |
| `lfm25-350m`          |   4096 | CPU     |                                  12.0 s |                          6.3 s |
| `lfm25-1.2b-instruct` |   2048 | d3d12   |                                   7.4 s |                          1.2 s |
| `lfm25-1.2b-instruct` |   4096 | d3d12   |                                  18.2 s |                          9.7 s |
| `lfm25-1.2b-instruct` |   4096 | CPU     |                                  38.0 s |                         18.9 s |

## Long-chat gates for `qwen25-coder-1.5b` at 8192

| Gate         | Result                 | What it showed                                                                                   |
| ------------ | ---------------------- | ------------------------------------------------------------------------------------------------ |
| `longchat`   | PASS                   | One context shift (4089 tokens evicted). The five later turns read 16 to 82 tokens, 0.6 to 2.4 s |
| `kvsnap`     | PASS                   | Cold prefill 5386 tokens; back from another chat, 20 tokens. Snapshot 147.4 MB                   |
| `coderpaste` | PASS on the second run | 6393 tokens of source answered, prefill 80.4 s. 19411 tokens refused, and the app stayed open    |

- The first `coderpaste` run failed because the payload was sized wrong. The app keeps at least 251
  tokens for the reply, more than the 128 its message names, so 7941 is the longest prompt at 8192.
  The payload had 7989 and was refused. The second run used 16,000 characters instead of 20,000. The
  check did not change.
- **Snapshots stop at about 7,000 tokens.** A snapshot takes 28 KiB per token, and the app refuses one
  over 192 MB. Coming back to a longer chat should read it all again. This is calculated, not run.
- The gates in the repository are sized for a 2048 window, and `coderpaste` for the 0.5B coder at 4096. This run used a temporary copy sized for 8192: 112 seed messages for `longchat`, 170 for
  `kvsnap`, 16,000 and 48,000 characters for `coderpaste`, which also had to prefill more than 4096
  tokens. The other log checks were unchanged.

## Setup

- Package 1.17.0.4164, Developer Mode. The literal questions went through the LAN API: greedy,
  32-token replies, thinking off.
- A temporary LocalState `manifest.json` held the catalogue entry with only `n_ctx` changed, and
  `gpu_layers` 0 for the CPU run of the 1.2B. The hardware label is an operator statement.
- Afterwards the original files were restored. The names in LocalState and the sha256 of 44 owner
  files matched the state before the run.

## Files

- `series-s/*-served.jsonl`: one row per question, from `scripts/eval-context-depth.py`
- `series-s/lfm25-1.2b-instruct-off-4096-gpu-reversed.jsonl`: the reversed order, from a one-off script
  that used the same fixture and prompts
- `series-s/sweep-cells.csv`, `series-s/short-prompt-repeats.csv`: `scripts/measure-nctx-sweep.sh`
- `series-s/log-excerpt-sweep.txt`, `series-s/log-excerpt-gates-8192.txt`: memory, prefill, reuse,
  shift and snapshot lines of `xllama.log`

The prompts hold SciFact text and stay outside the repository. `fixture_sha256` in each row
identifies them.
