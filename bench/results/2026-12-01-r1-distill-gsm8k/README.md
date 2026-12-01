# DeepSeek-R1-Distill-Qwen-1.5B: host GSM8K and Series S bench (#903)

The verdict on whether R1-Distill-Qwen-1.5B enters the reasoning tier. #903 requires it to beat the shipping reasoning model (`lfm25-1.2b-thinking`) and the general peer (`qwen3-1.7b`) at the same budget, Q4_K_M and Q8_0.

## Host GSM8K

- **Items:** the frozen 100 (`scripts/eval-standard-generative.py --tasks gsm8k`), seed 42.
- **Budget:** `max_tokens` 1024, the product `n_predict` for thinking models.
- **Server:** llama-server at pin `d812350`, `-t 4 -c 4096 --jinja --reasoning-format deepseek`, on a shared Linux host (`linux-host-declared`).
- **`qwen3-1.7b`** ran as the catalogue runs it, no-think (`enable_thinking: false`).

| Model                                  | File (sha256)                          |     Passed | Stderr | Errors | Cut by the 1024 cap |
| -------------------------------------- | -------------------------------------- | ---------: | -----: | -----: | ------------------: |
| `qwen3-1.7b` (catalogue)               | `Qwen3-1.7B-Q4_K_M.gguf` (`b139949c…`) | **85/100** |   3.59 |      — |                   0 |
| `deepseek-r1-distill-qwen-1.5b` Q4_K_M | `unsloth` @ `3cb4d155`                 |     75/100 |   4.35 |      2 |                  16 |
| `deepseek-r1-distill-qwen-1.5b` Q8_0   | `unsloth` @ `3cb4d155` (`068a721e…`)   |     75/100 |   4.35 |      — |                  17 |
| `lfm25-1.2b-thinking` (catalogue)      | `LFM2.5-1.2B-Thinking-Q4_K_M.gguf`     |     45/100 |   5.00 |     13 |                  80 |

Raw rows and summaries: the four `*.gsm8k.jsonl` files.

## Series S bench

[`series-s-bench.csv`](series-s-bench.csv): R1-Distill Q4_K_M on package 1.12.0.2988, CPU, 6 threads, `n_ctx` 2048, 263-token prompt, 512 generated tokens.

| Metric  | Value      |
| ------- | ---------- |
| Decode  | 25.7 tok/s |
| Prefill | 103 tok/s  |
| TTFT    | 2.55 s     |
| Peak    | 1241 MiB   |

The shipping `lfm25-1.2b-thinking` measured 35.9 tok/s and 815 MiB on the same day.

## Verdict

**Reject (`docs/model-matrix.md` §F).**

- R1-Distill beats the shipping reasoning model by 30 points, mostly because that model runs out of tokens: 80 of its 100 answers hit the cap.
- It loses to `qwen3-1.7b` by 10 points. That model is already shipped and answers without a reasoning phase.
- Q8_0 scores the same as Q4_K_M, so quantisation is not the cause.

Adding it would ship a slower, heavier model that answers worse than an existing entry. The R1 chat format (#905) stays: it renders a user-provided R1 GGUF correctly.

The reasoning tier's own score is a separate finding: 45/100 with 80 answers cut at the product budget.
