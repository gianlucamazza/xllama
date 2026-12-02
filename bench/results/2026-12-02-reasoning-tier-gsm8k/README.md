# Reasoning tier: host GSM8K at one budget and at a split budget (#981)

The evidence for retiring `lfm25-1.2b-thinking` from the catalogue. #981 asked whether a thinking model earns a reasoning tier once it is not starved of tokens, and whether llama.cpp's reasoning budget makes one fit inside the product cap of 1024 tokens.

## Setup

- **Items:** the frozen 100 (`scripts/eval-standard-generative.py --tasks gsm8k`), seed 42.
- **Server:** llama-server at the llama.cpp pin `8642541b` (v0.8.0), `-t 4 -c 4096 --jinja --reasoning-format deepseek`, on a shared Linux host (`linux-host-declared`), one model at a time.
- **`qwen3-1.7b`** ran with reasoning on (`--chat-template-kwargs '{"enable_thinking":true}'`). The catalogue runs it no-think; that score (85/100, 0 cut) is in [`2026-12-01-r1-distill-gsm8k`](../2026-12-01-r1-distill-gsm8k/).
- **One total budget:** `max_tokens` 1024 uses `bench/eval/standard-generative.json` (spec sha256 `5dc884ee…`). The 2048 runs use a copy of that spec with only the GSM8K `max_tokens` changed to 2048 (spec sha256 `bdff225b…`, recorded in each summary row).
- **Split budget:** `max_tokens` 1024 with `--reasoning-budget N --reasoning-budget-message "Considering the limited time by the user, I have to give the solution based on the thinking directly now."`. The sampler forces `</think>` after N reasoning tokens; the rest of the 1024 is left for the answer.

| File                                               | sha256 prefix |
| -------------------------------------------------- | ------------- |
| `LFM2.5-1.2B-Thinking-Q4_K_M.gguf` (catalogue pin) | `7223a220…`   |
| `Qwen3-1.7B-Q4_K_M.gguf` (catalogue)               | `b139949c…`   |
| `LFM3-1.7B-QAD-Q4_0.gguf` (#522 candidate)         | `43a7d09a…`   |

## Results

| Run                         | Budget              |     Passed | Stderr | Errors | Cut by the cap |
| --------------------------- | ------------------- | ---------: | -----: | -----: | -------------: |
| `qwen3-1.7b-think-1024`     | 1024                |     44/100 |   4.99 |      3 |             53 |
| `qwen3-1.7b-think-2048`     | 2048                |     71/100 |   4.56 |      0 |             25 |
| `lfm25-1.2b-thinking-2048`  | 2048                |     73/100 |   4.46 |      6 |             57 |
| `lfm3-1.7b-thinking-2048`   | 2048                |     83/100 |   3.78 |      1 |             14 |
| `lfm25-1.2b-thinking-rb768` | 1024, reasoning 768 |     68/100 |   4.69 |      0 |             81 |
| `lfm25-1.2b-thinking-rb512` | 1024, reasoning 512 |     70/100 |   4.61 |      0 |             87 |
| `qwen3-1.7b-think-rb512`    | 1024, reasoning 512 | **85/100** |   3.59 |      0 |              4 |
| `lfm3-1.7b-thinking-rb768`  | 1024, reasoning 768 | **85/100** |   3.59 |      0 |             12 |

"Cut by the cap" counts `length_stops`: answers that ended on the token limit. With a reasoning budget, a reasoning phase cut by the sampler is not counted; only the total cap is.

Earlier at 1024 with no reasoning budget, `lfm25-1.2b-thinking` scored 45/100 with 80 cut (`2026-12-01-r1-distill-gsm8k`).

Raw rows and summaries: the eight `*.gsm8k.jsonl` files. Each file's last line is the summary.

## Verdict

**Retire `lfm25-1.2b-thinking` from the catalogue.**

- At 2048 tokens it reaches 73/100, but 57 answers still hit the cap. With a reasoning budget inside 1024 it stays at 68 to 70, with more than 80 answers cut. Every cut answer contains the budget message and `</think>`: the sampler fired, and the answer after it ran out of tokens.
- `qwen3-1.7b`, already in the catalogue, scores 85/100 no-think at 1024 and 85/100 with a 512-token reasoning budget.
- Reasoning control belongs to a per-request reasoning budget (#680), not to a separate catalogue model.
- LFM3 1.7B (85/100 at a 768 reasoning budget) enters only through the #522 ladder, if it wins Series S time-to-answer.

These are host scores. A Linux tok/s figure is not a Series S result, and no throughput is claimed here.
