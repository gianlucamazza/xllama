# Granite 4.2 3B on llama.cpp v0.8.0: Series S T3 and H9 (#521)

This is the rerun the catalogue entry rests on. The first T3/H9 run of 2026-12-01 ([`../2026-12-01-ladder-series-s/`](../2026-12-01-ladder-series-s/)) was on the previous pin. #741 then moved `main` to v0.8.0. On 2026-12-01 the owner decided that `granite42-3b` replaces `phi4-mini`, with these rows as the evidence.

| Item      | Value                                                                                                                                                                                                                                                                                                                                                                |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Package   | `GianlucaMazza.xllama_1.12.0.3222_x64__pj67f1fcj4n14` ([package.txt](package.txt)): build-uwp main push run 3222 (`d2edbcc4`), `xllama_1.12.0.3222_x64.msix` SHA-256 `5f549179e0c8d822592ae2efc0f88b0bc1e68651d10fe1527400a7574e7db7e4`, installed in place over 1.12.0.3219                                                                                         |
| llama.cpp | v0.8.0, `8642541b255bfb5dc39cd351a178be09013a55d6`                                                                                                                                                                                                                                                                                                                   |
| Model     | `granite-4.2-3b-Q4_K_M.gguf` from `ibm-granite/granite-4.2-3b-GGUF` @ `c40945d7`: 2,244,011,552 B, SHA-256 `e0406663965846ae22a403456eb826ccce5f450840491f71952f18a7cb78e7d5`. Checked on the host before a Device Portal upload, loaded through a LocalState `manifest.json` override (the [ladder override](../2026-12-01-ladder-series-s/manifest.override.json)) |
| Hardware  | Xbox Series S, Developer Mode, Game designation, CPU only, 6 threads                                                                                                                                                                                                                                                                                                 |
| Date      | 2026-12-01, one slot                                                                                                                                                                                                                                                                                                                                                 |

## Commands

These run from a worktree on `main` (harness `d2edbcc4`), one model at a time:

```bash
source ~/.config/xllama/xbox-env
./scripts/bench-xbox-ort.sh granite42-3b --hardware xbox-series-s --runs 4 --n-predict 96 \
  --ignore-eog --out t3-granite42-3b.csv
./scripts/bench-xbox-ort.sh granite42-3b --hardware xbox-series-s --runs 4 --n-predict 96 \
  --ignore-eog --ctx 4096 --out t3-granite42-3b-ctx4096.csv
./scripts/eval-xbox-models.sh --models granite42-3b --out h9-granite42-3b.jsonl
```

`--runs 4` drops the first run as warmup and records three. The prompt is `bench/prompts/standard-512.txt` (275 tokens with this model's tokenizer, `n_prompt_tok` in the CSVs), and `--ignore-eog` decodes exactly 96 tokens. H9 runs through the LAN API with the app's default (no-think) chat format.

## Results

| File                                                         | `n_ctx` | Decode tok/s | Prefill tok/s |   TTFT | Peak MiB | H9  |
| ------------------------------------------------------------ | ------: | -----------: | ------------: | -----: | -------: | --- |
| [`t3-granite42-3b.csv`](t3-granite42-3b.csv)                 |    2048 |  12.17–12.19 |          44.7 | 6.16 s |     2407 | —   |
| [`t3-granite42-3b-ctx4096.csv`](t3-granite42-3b-ctx4096.csv) |    4096 |  12.18–12.19 |          44.7 | 6.16 s |     2567 | —   |
| [`h9-granite42-3b.jsonl`](h9-granite42-3b.jsonl)             |       — |            — |             — |      — |        — | 6/8 |

These match the previous pin's rows (12.2 tok/s, 2405 MiB, 6/8). The 4096 peak includes the whole KV cache, which llama.cpp allocates up front.

Against `phi4-mini` (2026-09-30, [`2026-09-30-catalogue-gates.csv`](../2026-09-30-catalogue-gates.csv), `n_ctx` 2048: H9 6/8, 11.2 tok/s, 2765 MiB), the generic rule in `docs/phase16-model-scouting.md` passes. At the same `n_ctx` 2048, Granite 4.2 has the same H9, decode at 1.08× (12.2 against 11.2 tok/s, means of three runs) and a peak of 2407 against 2765 MiB. Phi-4-mini has no Series S T3 receipt at 4096. The verdict and the swap are in [`docs/model-matrix.md`](../../../docs/model-matrix.md) §A1.

**Tool proposals over the LAN API: PASS** ([`tools-api.txt`](tools-api.txt)). `TOOLS_MODEL=granite42-3b ./scripts/validate-api.sh tools` ran the same day on 1.12.0.3248 (main plus #1008, v0.8.0), with the same GGUF and override, which were removed afterwards. It covered:

- the forced `get_weather` proposal;
- answering a returned tool result;
- `tools` + `functions` refused with 400;
- `tool_choice: none` answered as plain chat;
- oversized tools refused with `context_length_exceeded` (stream and non-stream);
- the SSE proposal and its follow-up.

Check E is ORT-only and was skipped.

**Not measured here:** long-context recall at 4096.

## Cleanup

After the runs the GGUF and its `.complete` were deleted, and the console listing confirmed it. The LocalState override was removed, and no other model was touched. The app was relaunched with `api.flag`, and `/health` answered `1.12.0.3222`.
