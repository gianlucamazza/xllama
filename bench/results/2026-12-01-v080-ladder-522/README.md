# The #522 models on llama.cpp v0.8.0: Series S T3 and host GSM8K

#741 moved `main` to llama.cpp v0.8.0 (`8642541b`), which loads the three #522 models. This directory holds the measurements behind each verdict.

| Item    | Value                                                                                                                                                                                                                                                 |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Package | `GianlucaMazza.xllama_1.12.0.3248_x64__pj67f1fcj4n14` ([package.txt](package.txt)): a PR build of `main` (`38badf48`) plus #1008, llama.cpp v0.8.0. It predates #1002 (the LFM3 chat format), so both T3 rows use the raw prompt, not a chat template |
| T3      | `bench-xbox-ort.sh <id> --hardware xbox-series-s --runs 4 --n-predict 96 --ignore-eog`: CPU, 6 threads, `n_ctx` 2048, `standard-512` prompt, three recorded runs after a warmup                                                                       |
| Models  | Hash-checked on the host before a Device Portal upload; loaded through a LocalState `manifest.json` override; deleted after the slot, and the override removed                                                                                        |
| GSM8K   | `scripts/eval-standard-generative.py --tasks gsm8k`: frozen 100 items, `max_tokens` 1024 (the thinking models' product `n_predict`), llama-server v0.8.0 on a shared Linux host (`linux-host-declared`)                                               |

| Model                | File (SHA-256)                                         | Decode tok/s | Prefill tok/s |   TTFT | Peak MiB | GSM8K                     |
| -------------------- | ------------------------------------------------------ | -----------: | ------------: | -----: | -------: | ------------------------- |
| K2-Horizon-3.7B      | `K2-Horizon-4B-Q4_K_M.gguf` @ `839b82cd` (`07773aed…`) |         9.85 |          37.1 | 7.50 s |     3451 | —                         |
| LFM3-1.7B (thinking) | `LFM3-1.7B-QAD-Q4_0.gguf` @ `cd0c74c5` (`43a7d09a…`)   |         27.2 |          76.7 | 3.57 s |     1177 | 64/100, 36 cut by the cap |

Files: [`t3-k2-horizon-3.7b.csv`](t3-k2-horizon-3.7b.csv), [`t3-lfm3-1.7b-thinking.csv`](t3-lfm3-1.7b-thinking.csv), [`lfm3-1.7b-thinking.gsm8k.jsonl`](lfm3-1.7b-thinking.gsm8k.jsonl).

## Verdicts

- **K2-Horizon-3.7B: reject.** The peak fits (3451 ≤ 3584 MiB), but at 9.85 tok/s it decodes below 0.9× of every 3B-class catalogue model: `granite42-3b` 12.2, `llama32-3b` 14.1, `lfm2-2.6b` 18.1. So no H9 score can pass the ladder rule, and its template, which uses its own tokens, gets no renderer.
- **LFM3-1.7B: pending the reasoning-tier decision (#981).** Its chat format shipped in #1002. Its no-think mode is inconsistent on the host, so the candidate is the thinking id. Against the current reasoning model `lfm25-1.2b-thinking` (GSM8K 45/100 with 80 answers cut; 36.7 tok/s, 811 MiB), LFM3 answers more (64/100) at 0.74× the decode and +366 MiB. Against `qwen3-1.7b` no-think (85/100), it answers fewer. #981 measures the 2048-token budget and reasoning on `qwen3-1.7b` before the tier is kept, replaced or retired.
- **EmbeddingGemma 2: no entry without a retrieval reason.** On the host (`xllama-cli --embed`, `n_ctx` 512) it gives 768 normalised dimensions, cosine 1.000000 on identical inputs and a 502 MB working set. The catalogue already has `embed-nomic-v2-moe` with the same dimensions, and neither model has a measured retrieval score (model-matrix §G).
