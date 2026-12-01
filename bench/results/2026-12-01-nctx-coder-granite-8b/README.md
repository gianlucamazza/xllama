# n_ctx sweeps for qwen25-coder-1.5b, granite40-h-tiny and lfm25-8b-a1b (#999, #1000)

Series S (`xbox-series-s`, operator-declared), Developer Mode, package
**1.12.0.3230** (llama.cpp `8642541`). Driver: `scripts/measure-nctx-sweep.sh`,
same method as [`2026-11-25-nctx-train-bound`](../2026-11-25-nctx-train-bound/)
and [`2026-11-27-lfm25-8b-nctx`](../2026-11-27-lfm25-8b-nctx/):

- A temporary LocalState `manifest.json` override changes only the entry's `n_ctx`.
- One short turn loads the model, then one streamed request of about the target
  prompt length (`max_tokens` 8).
- At the end the override was removed (no `manifest.json`, as before), and
  `model.txt`, `settings.json` and `api.flag` were as found.

Peak memory is the maximum PrivateWorkingSet sampled from the Device Portal, in
MiB (`max_private_ws_mb`). Times are client-side and include the network and
HTTP.

## Results

| Model               | n_ctx | Admission estimate (host)              | Prompt processed   | WS after context (app log) | Max PrivateWorkingSet | `done_ms` (client) |
| ------------------- | ----- | -------------------------------------- | ------------------ | -------------------------- | --------------------- | ------------------ |
| `qwen25-coder-1.5b` | 8192  | 1479 MB (w 935, ctx 224, compute 320)  | — (400, see below) | 1305 MB                    | 1240 MiB              | —                  |
| `qwen25-coder-1.5b` | 8192  | 1479 MB (w 935, ctx 224, compute 320)  | 7681 tokens        | 1305 MB                    | 1306 MiB              | 102 651            |
| `granite40-h-tiny`  | 4096  | 3222 MB (w 2918, ctx 88, compute 216)  | 3147 tokens        | 3129 MB                    | 3174 MiB              | 49 453             |
| `granite40-h-tiny`  | 4096  | 3222 MB (w 2918, ctx 88, compute 216)  | 3823 tokens        | 3129 MB                    | 3175 MiB              | 59 488             |
| `granite40-h-tiny`  | 8192  | 3258 MB (w 2918, ctx 120, compute 220) | 6222 tokens        | 3161 MB                    | 3211 MiB              | 97 616             |
| `granite40-h-tiny`  | 8192  | 3258 MB (w 2918, ctx 120, compute 220) | 7638 tokens        | 3161 MB                    | 3211 MiB              | 120 954            |
| `lfm25-8b-a1b`      | 2048  | 3696 MB (w 3398, ctx 25, compute 273)  | 1559 tokens        | 3574 MB                    | 3565 MiB              | 22 663             |
| `lfm25-8b-a1b`      | 3072  | 3709 MB (w 3398, ctx 37, compute 274)  | 2748 tokens        | 3586 MB                    | 3580 MiB              | 40 335             |
| `lfm25-8b-a1b`      | 6144  | 3748 MB (w 3398, ctx 73, compute 277)  | 5825 tokens        | 3622 MB                    | 3621 MiB              | 88 866             |
| `lfm25-8b-a1b`      | 8192  | 3774 MB (w 3398, ctx 97, compute 279)  | 7809 tokens        | 3646 MB                    | 3646 MiB              | 122 853            |

- **The first coder cell sent no prompt.** Its target overshot: the prompt
  needed 9515 tokens plus the reply reserve against an 8192 window, and
  `fit_prompt` refused it (`prompt too long … n_ctx is 8192`). The load peak is
  still recorded. The second cell used a shorter target.
- **Two granite cells are not in `cells.csv`.** A first pass returned 404 for
  `granite40-h-tiny` because its model files were not on the console; those
  rows measured nothing. The model was then provisioned (sha256 matching the
  catalogue), the cells were rerun, and the provisioned files were removed
  afterwards.
- **lfm25-8b-a1b.** The 8192 peak, 3646 MiB, matches the 3647 MB recorded on
  package 1.10.0.2117 in `2026-11-27-lfm25-8b-nctx`. Weights alone load at
  3547–3548 MB. Against the 3584 MiB product gate in #1000, only the 2048 cell
  is under it on both readings; at 3072 the app log reads 3586 MB.
- **Not a decode measurement.** `max_tokens` is 8. lfm25-8b-a1b is a thinking
  model and spent those tokens on reasoning ("no content delta before
  [DONE]"), so no decode figure came out. Answer quality at long context is not
  measured here.

## Files

- `cells.csv`: one row per cell, the schema of `scripts/measure-nctx-sweep.sh`.
- `<cell>.log`: the cell's `xllama.log` lines.
- `<cell>.ttfb.json`: client timing; the console address reads `console`.
