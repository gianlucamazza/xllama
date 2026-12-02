# rerank-bge-v2-m3: Series S probe for the catalogue entry

This is the Series S step of the model ladder for the first reranker ([#558](https://github.com/gianlucamazza/xllama/issues/558)). It ran against the criteria preregistered on [#1111](https://github.com/gianlucamazza/xllama/pull/1111#issuecomment-7356698313) before the run. The model is the pin conversion of `BAAI/bge-reranker-v2-m3` @ `953dc6f6` to Q8_0 (models-v1 `rerank-bge-v2-m3_bge-reranker-v2-m3-Q8_0.gguf`, sha256 `6f92f018…`). The host step is [`2026-12-02-reranker-host-558`](../../../docs/research/evidence/2026-12-02-reranker-host-558/README.md).

## Probe: package 1.12.0.3583 (head `49ac08f5`), 2026-12-02

The driver is `probe/slot.sh` with `probe/slot_helpers.py`. Before the catalogue entry existed, the model came in through a LocalState override (`probe/manifest.json`) and an upload of the three files (`probe/model-dir.json`). Each fixture run sends the 48 pairs of `tests/fixtures/rerank/bge-reranker-v2-m3-558.json` as six `POST /v1/rerank` requests. The Device Portal process list was sampled every second (`probe/samples.tsv`: time, WorkingSet MiB, PrivateWorkingSet MiB).

| Criterion                                         | Result   | Detail                                                                                                                                           |
| ------------------------------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1. Peak with the reranker ≤ 3584 MiB              | **PASS** | 1201 MiB, an increase of +886; every request 200 (see "The alone run" below)                                                                     |
| 2. Headroom next to `lfm25-350m` / `granite42-3b` | **PASS** | +887 / +888 MiB, so `headroom_mb` **900**; all 48 scores, no memory refusal. Peak next to `granite42-3b`: 3150 MiB                               |
| 3. Top-1 6/6 against the host reference           | **PASS** | 6/6 in all three runs; max logit error 0.174 (host 0.178); token counts identical to the reference (`probe/check-*.json`)                        |
| 4. pairs/s (reported only)                        | —        | 128 tokens: 0.93/s · 256: 0.57/s · 512: 0.33/s, each request including the model load (3.8 s median); net of the load 1.66 / 0.78 / 0.39 pairs/s |
| 5. Two restarts, no new dump                      | **PASS** | `/health` 200 with `capabilities.rerank: true` after each restart; the dump list did not change                                                  |

**Release or keep.** `transient_job.h` predicted keep for every call next to both neighbours, and every call kept the chat model. The predictions came from each call's inputs: headroom 850 (the provisional override value), working set 312–2263 MiB, App limit 5120 MiB. After each call the model was still in `/api/ps`, and no release line was logged (`probe/calls.tsv`, 12 calls, 0 mismatches).

**The alone run was not alone.** The driver removed `model.txt` so that the console app would preload no model. The app still had `lfm25-350m`, its selected chat model, resident before the first request, so every "alone" call ran next to that 313 MiB model.

- Criterion 1 was therefore measured with a chat model resident. That is a stricter condition than the one preregistered, and the reranker's own increase (+886) is the same as in the two neighbour runs.
- The `observed` column of the alone rows in `probe/calls.tsv` reads "release" because of a driver bug: it compared the resident model against the absent neighbour "none". The log line and `/api/ps` show that every alone call kept the model, as predicted.

**Console state.** The recursive LocalState walk and the sha256 of the owner files (chats, `index.json`, `training\samples.jsonl`, `settings.json`, `model.txt`, `api.flag`, `prompt.txt`, `diffuse-out.png`) were identical before and after. The override, the uploaded files and the `granite42-3b` download the run made were all removed. The owner files themselves are not part of this record.

## Follow-up: package 1.12.0.3587 (head `72e88870`, main merged), 2026-12-02

`followup/followup.sh` ran on the package of the merged head, with `training\job.json` added to the owner set.

| Check                                                     | Result   |
| --------------------------------------------------------- | -------- |
| One rerank call (`en-panda`): host top-1, 8 scores        | **PASS** |
| `scripts/validate-api.sh discovery`, `embed` and `compat` | **PASS** |
| No new dump; owner sha256 and walk identical              | **PASS** |
| LocalState restored; reranker files removed; app running  | **PASS** |

Two earlier attempts left no record here. The first failed `discovery` because the temporary override named the model "bge-reranker-v2-m3" while its display began "BGE reranker". The gate requires `display` to start with `model_name`, and the catalogue entry follows that rule ("BGE Reranker v2 m3"). The second attempt stopped at the driver's revision guard before changing anything.

## Files

- `probe/`
  - The driver: `slot.sh`, `slot_helpers.py` and `walk.py`.
  - The run: its log (`slot.log`), per-call outcomes (`calls.tsv`), WorkingSet samples (`samples.tsv`) and pairs/s (`throughput.tsv`).
  - The top-1 checks (`check-*.json`) and the responses per run (`fixture-*/`).
  - Every request and response, with HTTP status, timing and the console log lines of each rerank call (`req/`).
- `followup/`
  - The driver, its log, the compat log, and the one rerank request and response.
