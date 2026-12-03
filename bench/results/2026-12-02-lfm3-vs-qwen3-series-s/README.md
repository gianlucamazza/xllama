# LFM3-1.7B against qwen3-1.7b on Series S: time-to-answer at equal accuracy (#522, #981)

The console bench that decides whether LFM3-1.7B enters the catalogue as the reasoning tier. The rule is the owner's #981 decision: LFM3 enters only if it beats `qwen3-1.7b` on Series S time-to-answer at equal accuracy. The criteria were [preregistered on #522](https://github.com/gianlucamazza/xllama/issues/522#issuecomment-7360541840) before the run; the [receipt](https://github.com/gianlucamazza/xllama/issues/522#issuecomment-7361594169) reports the outcome.

## Setup

- **Package:** 1.12.0.3592 (no install), llama.cpp v0.8.0 `8642541`, with the reasoning budget (#680, #1099).
- **Models:**
  - `qwen3-1.7b`, the catalogue `Qwen3-1.7B-Q4_K_M.gguf`, pulled by the slot and removed afterwards.
  - LFM3-1.7B: `LiquidAI/LFM3-1.7B-GGUF` at revision `cd0c74c575b5c416f3011b5b4c298077f26ca8c2`, `LFM3-1.7B-QAD-Q4_0.gguf`, 1,049,615,680 B, sha256 `43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452`. It was uploaded under a LocalState manifest override (`override-manifest.json`) and removed afterwards.
- **Requests:**
  - Both models: LAN API `/v1/chat/completions`, streamed, with thinking on (`chat_template_kwargs.enable_thinking: true`).
  - `max_tokens` 1024, `temperature` 0, `seed` 42, `n_ctx` 2048.
  - `reasoning_budget_tokens`: 512 for `qwen3-1.7b`, 768 for LFM3 (the #981 budgets).
- **Workload:**
  - The first 50 of the frozen 100 GSM8K items (`bench/eval/standard-generative.json`), using the prompt and scorer of `eval-standard-generative.py`.
  - Five blocks of 10. In each block `qwen3-1.7b` runs first, then LFM3, on the same items.
  - One untimed warm-up follows every model switch.
- **Time-to-answer:** wall time on the operator host from sending the request to the last streamed token. Decode tok/s is (completion tokens − 1) divided by the time from the first to the last token. Peak WorkingSet was sampled every second over the Device Portal inside each model's timed requests (`samples.tsv`, `windows.txt`).

## Results

| Model                               |   Correct | Cut at 1024 | Errors | Median time-to-answer |    p90 | Median time to first token | Decode tok/s | Peak WorkingSet |
| ----------------------------------- | --------: | ----------: | -----: | --------------------: | -----: | -------------------------: | -----------: | --------------: |
| `qwen3-1.7b` (thinking, budget 512) |     42/50 |           2 |      0 |                28.3 s | 37.2 s |                      0.8 s |         22.3 |        1439 MiB |
| LFM3-1.7B (thinking, budget 768)    | **44/50** |       **6** |      0 |            **20.1 s** | 40.1 s |                      1.4 s |     **26.9** |    **1221 MiB** |

| Preregistered rule                                 | Verdict                  |
| -------------------------------------------------- | ------------------------ |
| All 100 timed requests 200, no stream error        | PASS                     |
| LFM3 median time-to-answer ≤ 0.85 × `qwen3-1.7b`'s | **PASS** (ratio 0.71)    |
| LFM3 correct ≥ `qwen3-1.7b` correct − 3            | **PASS** (44 against 42) |
| LFM3 peak WorkingSet ≤ 3584 MiB                    | **PASS** (1221 MiB)      |

**Decision: ENTER.** The console was left as found: owner files identical by sha256, LocalState walk identical, no new crash dump, `/health` 200 (`localstate-summary.txt`, `dumps-summary.txt`).

### LFM3 hits the 1024 cap more often

- **Truncations.** 6 of the 50 LFM3 replies ended on the 1024-token cap, against 2 for `qwen3-1.7b`. Because of this, LFM3's p90 time-to-answer (40.1 s) is about the same as `qwen3-1.7b`'s (37.2 s), even though its median is 29 % lower.
- **Where the cut falls.** All six cut replies are budget-closed. The reasoning stopped at 768 tokens plus the injected line (791 reasoning tokens in total). The step-by-step answer after it then ran out of the remaining 233 tokens; it did not loop. Five of the six were scored wrong.
- **How often the budget fired.** It closed the reasoning on 14 LFM3 items, and 9 of those passed.
- **Replies that were not cut.** They used at most 970 completion tokens. In the replies that finished, the answer after the reasoning used at most 342 tokens.

These figures are measurements at `max_tokens` 1024 with a 768 budget. The configuration that ships is different and was measured separately (below).

## The shipped configuration: no budget, `n_predict` 1792 (#1124)

The GUI default is no reasoning budget, so after the A/B the configuration LFM3 ships with was measured on its own: the same 50 items, order and blocks, thinking on, **no `reasoning_budget_tokens`**, one reply limit per run. Bars were [preregistered on #1124](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7364388431) before each run: all 50 requests 200 with no stream error, correct ≥ 41/50 (the A/B's 44 minus 3), cuts ≤ 6/50. One further reply limit was allowed if the first failed.

| Run (package)                                  | Reply limit | Correct | Cut at the limit | Median / p90 time-to-answer | Peak WorkingSet | Decode tok/s | Verdict                                                                                         |
| ---------------------------------------------- | ----------: | ------: | ---------------: | --------------------------: | --------------: | -----------: | ----------------------------------------------------------------------------------------------- |
| `nobudget-1280/` (1.12.0.3610)                 |        1280 |   40/50 |               10 |               20.1 / 50.4 s |        1212 MiB |         26.9 | **FAIL** ([receipt](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7364844749)) |
| `nobudget-1792/` (1.12.0.3615): **what ships** |        1792 |   43/50 |                6 |               20.1 / 70.9 s |        1212 MiB |         26.9 | **PASS** ([receipt](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7365406147)) |

- **Cuts.** At 1280 the cut items were 51, 54, 93, 255, 407, 505, 538, 546, 552 and 563, which include all six of the A/B's. At 1792 the cut items were 93, 255, 407, 546, 552 and 563.
- **Long tail.** At 1792, 10 of the 50 items took 51–72 s; 6 of those ended at the cap without an answer. The median is unchanged at 20.1 s. Completion tokens: p50 about 507, max 1792.
- **A forced budget does not help.** The [`/api/pull` check](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7363175287) re-ran the six items the A/B cut, at `max_tokens` 1280 with the 768 budget. 5 of 6 still ran to the cap: after the forced `</think>`, LFM3 kept reasoning inside the answer. That is why the catalogue sets no budget.
- **Console state, both runs.** The owner files were identical by sha256, the walk was identical, there was no crash dump, and the override and the model were removed (`console-summary.txt` in each folder).
- **`decision.json` in these folders** is the A/B script's table run on one model. Its two-model rule does not apply there; the bars above are the preregistered ones.

## Final slot on the PR package: `/api/pull` and `n_ctx` 4096 (#1124)

Package 1.12.0.3634, the PR head with `n_predict` 1792. The probe bars were [preregistered on #1124](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7365486831); the [receipt](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7365885289) reports the outcome. Files are in `final-slot-3634/`.

- **`/api/pull`.**
  - The pull succeeded, and the GGUF and LICENSE landed at their manifest sizes.
  - `/v1/models` reports `reasoning`, `reasoning_control` and `reasoning_budget` all true.
  - A chat completion with no reasoning field returned `reasoning_content`, which confirms thinking is on by default.
- **Why `n_ctx` changes.** `fit_prompt` reserves `n_predict` + 1 = 1793 tokens for the reply. At the catalogue default of 2048 that leaves 255 tokens for the prompt.
- **Control at `n_ctx` 2048, reported only.** A 3-turn conversation at `max_tokens` 1792 with no budget dropped its history. `prompt_tokens` were 110, 43 and 65, and the console log gained 2 `api: dropped … oldest message(s)` lines. With the history gone, turns 2 and 3 reasoned to the cap.
- **Probe at `n_ctx` 4096.** It ran through a LocalState override of the same entry on the same build. All bars passed:
  - **Peak WorkingSet 1300 MiB** (bar ≤ 3584 MiB), against 1243 MiB with the model loaded and idle.
  - Every request returned 200. The long reply (GSM8K item 93, no budget) ran to the 1792 cap in about 71 s.
  - The 3-turn conversation kept its history: `prompt_tokens` were 110, 485 and 804, and both earlier answers were in turn 3's prompt. Turns 1 and 2 ended on `stop`. Turn 3, a one-sentence follow-up, reasoned to the 1792 cap and ended on `length`, which the bars allow as long as it is reported.
  - No new `api: dropped` line appeared, and there was no crash dump.
- **Console state:** the owner files were identical by sha256, the walk was identical, and the pulled model and the override were removed (`console-summary.txt`).

So the catalogue entry sets `n_ctx` 4096. This is a data-only change probed on the same app build, so it needs no second console run.

## Files

- **Scripts, as run:** `slot.sh`, `slot_helpers.py`, `walk.py`. The owner set was widened to `api-port.txt` and `*-out.*` before the run.
- `slot.log`: the run log.
- `decision.json`: the per-model figures and the rule's verdict.
- `results/`: one result per timed item (`NN-<model>-<key>.result.json`, with status, timings, usage, the content and the score), plus the two thinking probes. Requests and the items file are not committed, because they carry the dataset's question text.
- `samples.tsv`, `windows.txt`: WorkingSet samples and the timed windows.
- `health-start.json`, `health-final.json`, `model-dir.json`, `override-manifest.json`.
- `localstate-summary.txt`, `dumps-summary.txt`: summaries only; the owner listings and file copies stay on the operator host.
- `final-slot-3634/`: the final slot's script and helper as run, `slot.log`, the control and probe summaries (`control-2048.json`, `probe-4096.json`), the response bodies (requests are not kept, because they carry dataset text), the override, WorkingSet samples, `/health` readings and `console-summary.txt`.
- `nobudget-1280/`, `nobudget-1792/`: the two no-budget runs, with the same kinds of files (scripts as run, `slot.log`, per-item `results/`, WorkingSet samples and windows, `/health` before and after, `console-summary.txt`).

These are Series S figures from the LAN API path. They are not a bench-harness row, so `docs/benchmarks.md` does not carry them, and the catalogue entry has no `measured` block until a `bench.flag` run produces one.
