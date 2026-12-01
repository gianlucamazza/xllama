# Series S T3 and H9 for the 2026-12-01 ladder candidates (#957, #520, #519, #521)

The candidates that passed host T1/T2 on 2026-12-01, measured on Series S in one slot, one model on the console at a time.

| Item          | Value                                                                                                                                                                                                                                                        |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Package       | `GianlucaMazza.xllama_1.12.0.3180_x64__pj67f1fcj4n14` ([package.txt](package.txt)), build-uwp main run 3180 (`53b64e79`, includes the Granite 4.2 format #978)                                                                                               |
| llama.cpp pin | **`d8123504` (v0.6.0)**. #741 moved `main` to v0.8.0 after this slot. On the host, v0.8.0 left 14 of 15 catalogue models byte-identical (`../2026-12-01-llama-v080-series-s/`). A catalogue entry resting on these rows reruns T3 on a v0.8.0 package first. |
| T3            | `bench-xbox-ort.sh <id> --hardware xbox-series-s --runs 4 --n-predict 96 --ignore-eog`: CPU, 6 threads, `n_ctx` 2048, `standard-512` prompt, three recorded runs after a warmup (`t3-*.csv`)                                                                 |
| H9            | `eval-xbox-models.sh --models <id>` through the LAN API (`h9-*.jsonl`); N/A for a thinking model                                                                                                                                                             |
| Models        | Hash-checked on the host before upload; loaded through the LocalState override [`manifest.override.json`](manifest.override.json), removed after the slot                                                                                                    |

| Candidate                    | Quant    | Decode tok/s | Prefill tok/s |   TTFT | Peak MiB | H9  |
| ---------------------------- | -------- | -----------: | ------------: | -----: | -------: | --- |
| `granite40-h-350m` (#957)    | Q4_0     |         78.4 |           318 | 0.84 s |      320 | 4/8 |
| `granite40-h-1b` (#957)      | Q4_0     |         25.5 |          75.5 | 3.55 s |      999 | 5/8 |
| `minicpm5-2b` (#520)         | Q8_0     |         12.6 |          35.7 | 7.48 s |     2740 | 7/8 |
| `granite42-3b` (#521)        | Q4_K_M   |         12.2 |          44.3 | 6.22 s |     2405 | 6/8 |
| `lfm25-2.6b-thinking` (#519) | QAD Q4_0 |         18.4 |          46.0 | 5.98 s |     1694 | N/A |

## Verdicts

The generic rule (`docs/phase16-model-scouting.md`): peak ≤ 3584, and either H9 ≥ the incumbent with decode ≥ 0.9× its decode, or decode ≥ 1.3× with H9 ≥ the incumbent − 1. Incumbent figures come from `docs/benchmarks.md` and `docs/model-matrix.md` §A1.

| Candidate             | Incumbent                                                                      | Verdict                                                                                                                                                                                                                                                                                                                |
| --------------------- | ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `granite40-h-350m`    | `lfm25-350m`: 4/8, 98.3 tok/s                                                  | **Reject.** Same H9; decode is 0.80×                                                                                                                                                                                                                                                                                   |
| `granite40-h-1b`      | `lfm25-1.2b-instruct`: 6/8, 39.8 tok/s on CPU (74.4 on the GPU default)        | **Reject.** H9 is lower and decode is 0.64×                                                                                                                                                                                                                                                                            |
| `minicpm5-2b`         | `lfm2-2.6b`: 7/8, 18.1 tok/s                                                   | **Reject.** Same H9; decode is 0.70×. Its Q4_K_M breaks on a code prompt in no-think mode (#520), so Q8_0 is the only usable quant                                                                                                                                                                                     |
| `lfm25-2.6b-thinking` | `lfm25-1.2b-thinking`: 36.7 tok/s, 811 MiB                                     | **Reject.** Host GSM8K at the product budget (1024 tokens) scores 45/100, the same as the incumbent's 45 ([`lfm25-2.6b-thinking.gsm8k.jsonl`](lfm25-2.6b-thinking.gsm8k.jsonl), 52 answers cut by the budget), at half the decode and double the peak. The reasoning-tier budget is #981                               |
| `granite42-3b`        | `lfm2-2.6b` 7/8, 18.1; `llama32-3b` 5/8, 14.1; `phi4-mini` 6/8, 11.2, 2765 MiB | Fails against `lfm2-2.6b` (H9) and `llama32-3b` (decode 0.86×). **Passes against `phi4-mini`**: same H9, 1.09× decode, 360 MiB less peak, plus per-request reasoning control. The owner decided (2026-12-01) that it replaces `phi4-mini`, after a T3 rerun on a v0.8.0 package at `n_ctx` 4096, `phi4-mini`'s context |
