# Reasoning budget through xllama's own decode loop: host GSM8K (#680)

Does xllama's reasoning budget (#680) reproduce what llama-server's `--reasoning-budget` gave in [`2026-12-02-reasoning-tier-gsm8k`](../2026-12-02-reasoning-tier-gsm8k/)? Same model, same 100 items, same 1024-token cap and 512-token reasoning budget, but the generation runs through xllama's `decode_loop` and its `ReasoningBudgetMeter` instead of llama.cpp's sampler.

## Setup

- **Items:** the frozen 100 (`bench/eval/standard-generative.json`, task `gsm8k`, spec sha256 `5dc884ee…`), seed 42, `max_tokens` 1024.
- **Model:** `Qwen3-1.7B-Q4_K_M.gguf` (catalogue, sha256 `b139949c…`), thinking on.
- **Path:** `xllama-cli` (linux-release, branch `feat/reasoning-budget`) per item: `--chat --think --greedy -n 1024 -c 4096 -t 1 --reasoning-budget 512`. `--chat` renders the catalogue chat format with the default system prompt, as the LAN API does for a request without one. Prompt and scoring are `scripts/eval-standard-generative.py` (its `--cli` transport); the items ran in three parallel single-thread processes because the shared host was oversubscribed.
- **Injected close:** `\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>` (`include/xllama/reasoning_budget.h`). The llama-server run used the same message.
- **Hardware:** shared Linux host (`linux-host-declared`). Accuracy only; no throughput is claimed.

## Results

| Run                                      | Reasoning cap |     Passed | Stderr | Errors | Cut by the cap | Budget fired |
| ---------------------------------------- | ------------: | ---------: | -----: | -----: | -------------: | -----------: |
| xllama `decode_loop` (this run)          |           512 | **86/100** |   3.49 |      0 |              3 |           54 |
| llama-server `--reasoning-budget` (#981) |           512 |     85/100 |   3.59 |      0 |              4 |            — |
| llama-server, no reasoning budget (#981) |             — |     44/100 |   4.99 |      3 |             53 |            — |

- Per item, the two budgeted runs agree on 93 of 100 (4 passed only here, 3 only on llama-server): within the stderr of either.
- The budget fired on 54 items; 41 of them still answered correctly. The 3 cut replies are all budget-closed answers that ran out of the remaining ~480 tokens.
- Median completion: 622 tokens; the cap of 1024 was reached 3 times.

Raw rows and the summary: `qwen3-1.7b-think-rb512.gsm8k.jsonl` (last line is the summary; `reasoning_budget_closed` per row).

## Reading

xllama's budget matches llama-server's on this task: a 512-token reasoning cap inside 1024 lifts `qwen3-1.7b` thinking from 44 to 85–86, as #981 found upstream. This is host evidence for the mechanism, not a Series S result. The #680 acceptance (the 8B with `tool_choice: required`, empty `length` steps at the same `max_tokens`, and a valid call after a forced `</think>`) still needs the console.
