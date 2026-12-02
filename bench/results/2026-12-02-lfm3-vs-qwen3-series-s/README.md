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

These figures size the catalogue `n_predict` (see [model-matrix.md](../../../docs/model-matrix.md)). They are measurements at `max_tokens` 1024; any other reply limit lies outside them.

## Files

- **Scripts, as run:** `slot.sh`, `slot_helpers.py`, `walk.py`. The owner set was widened to `api-port.txt` and `*-out.*` before the run.
- `slot.log`: the run log.
- `decision.json`: the per-model figures and the rule's verdict.
- `results/`: one result per timed item (`NN-<model>-<key>.result.json`, with status, timings, usage, the content and the score), plus the two thinking probes. Requests and the items file are not committed, because they carry the dataset's question text.
- `samples.tsv`, `windows.txt`: WorkingSet samples and the timed windows.
- `health-start.json`, `health-final.json`, `model-dir.json`, `override-manifest.json`.
- `localstate-summary.txt`, `dumps-summary.txt`: summaries only; the owner listings and file copies stay on the operator host.

These are Series S figures from the LAN API path. They are not a bench-harness row, so `docs/benchmarks.md` does not carry them, and the catalogue entry has no `measured` block until a `bench.flag` run produces one.
