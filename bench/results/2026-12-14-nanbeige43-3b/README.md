# Nanbeige4.3-3B: Series S T3 (#1263)

Nanbeige4.3-3B is the one model of the December scan (#1262) that went to the ladder. Its criteria were preregistered on #1263 before the measurement.

| Item     | Value                                                                                                                                                                                                                                                                                                                                                             |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Package  | `GianlucaMazza.xllama_1.15.0.4014_x64__pj67f1fcj4n14` ([package.txt](package.txt)), the v1.15.0.0 release package, llama.cpp v0.8.0 (`8642541b`). It has no Nanbeige chat format; with `--ignore-eog` the bench decodes a fixed length, so the template does not change the speed                                                                                 |
| Model    | `Nanbeige4.3-3B-Q4_K_M.gguf` from `Nanbeige/Nanbeige4.3-3B-GGUF` @ `fe50591c`: 2,793,675,360 B, SHA-256 `13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8`. Checked on the host before a Device Portal upload, loaded through a LocalState `manifest.json` override ([manifest.override.json](manifest.override.json)) and deleted after the slot |
| Hardware | Xbox Series S, Developer Mode, Game designation, CPU only, 6 threads                                                                                                                                                                                                                                                                                              |
| Date     | 2026-12-14, one slot                                                                                                                                                                                                                                                                                                                                              |

## Commands

```bash
source ~/.config/xllama/xbox-env
./scripts/bench-xbox-ort.sh nanbeige43-3b --hardware xbox-series-s --runs 4 --n-predict 96 \
  --ignore-eog --ctx 4096 --out t3-nanbeige43-3b-ctx4096.csv
./scripts/bench-xbox-ort.sh nanbeige43-3b --hardware xbox-series-s --runs 4 --n-predict 96 \
  --ignore-eog --ctx 2048 --out t3-nanbeige43-3b-ctx2048.csv
```

`--runs 4` drops the first run as warmup and records three. The prompt is `bench/prompts/standard-512.txt` (270 tokens with this model's tokenizer).

## Results

| File                                                           | `n_ctx` | Decode tok/s | Prefill tok/s |   TTFT | Peak MiB |
| -------------------------------------------------------------- | ------: | -----------: | ------------: | -----: | -------: |
| [`t3-nanbeige43-3b-ctx4096.csv`](t3-nanbeige43-3b-ctx4096.csv) |    4096 |    6.49–6.50 |          21.0 | 12.8 s |     3500 |
| [`t3-nanbeige43-3b-ctx2048.csv`](t3-nanbeige43-3b-ctx2048.csv) |    2048 |    6.49–6.50 |          21.0 | 12.8 s |     3148 |

## Verdict: reject

The incumbent is `granite42-3b` ([2026-12-01 rows](../2026-12-01-granite42-v080/README.md)): 12.2 tok/s decode, 44.7 tok/s prefill, 2567 MiB at `n_ctx` 4096, H9 6/8. Both branches of the preregistered rule need a decode of at least 11.0 tok/s (0.9× the incumbent). Nanbeige decodes at 6.5 tok/s, 0.53× the incumbent, so no H9 score can pass and H9 was not run. The peak fits the [§14b](../../../docs/uwp-constraints.md) gate at both contexts, with little room at 4096.

The cost follows from the architecture: the model runs its 22 layers twice per token (`num_loops: 2`), so a 3B-parameter file does the work of a twice-deeper network. On the host (T1/T2) it answered three fixed prompts coherently, with Q4_K_M and Q8_0 equivalent and greedy runs identical, and decoded at 0.46× `granite42-3b` in an interleaved A/B. The Series S result matches that ratio.
