# LAN API: models

The catalogue, downloads, the resident model, removal and the Ollama connection
checks.
Setup, security, discovery, the route table and concurrency are in
[api-endpoint.md](api-endpoint.md).

## Catalogue (`/api/catalog`)

`/v1/models` and `/api/catalog` answer two different questions, and neither
replaces the other:

- `/v1/models` is **servable**: the models on the console now, any of which a
  chat request may name. OpenAI clients such as Open WebUI list it, so it never
  shows a model that is not installed.
- `/api/catalog` is **downloadable**: every entry of the catalogue bundled in
  the installed package, the same list `POST /api/pull` downloads from
  (`LoadModelManifest(&trust, false)`), installed or not. A LocalState catalogue
  override is not in it. Withdrawn ids (`include/xllama/withdrawn_models.h`) and
  diffusion assets are left out (`catalog_lists_entry` in
  `include/xllama/api_discovery.h`).

A client that suggests downloads reads `/api/catalog` instead of keeping its
own copy of `uwp/models/manifest.json`. On a server whose `/health` has no
`capabilities.catalog`, the route does not exist (404): the client should show
no suggestions and say the server is too old for them.

The `measured` object in the example below is a 2026-12-08 Series S Developer
Mode (Game designation) snapshot: decode 75.0, prefill 261.0, peak 861
([`bench/results/2026-12-08-v1130-remeasure/lfm25-1.2b-qad-q40-d3d12-g99-eog.csv`](../bench/results/2026-12-08-v1130-remeasure/lfm25-1.2b-qad-q40-d3d12-g99-eog.csv)).
Later remeasures live in [benchmarks.md](benchmarks.md). Store (App-mode)
speeds are not measured ([editions.md](editions.md)).

```json
{
  "object": "list",
  "data": [
    {
      "id": "lfm25-1.2b-instruct",
      "display": "LFM2.5 1.2B Instruct (GGUF · GPU · balanced · QAD)",
      "kind": "gguf",
      "role": "",
      "n_ctx": 2048,
      "size_bytes": 695766084,
      "installed": false,
      "pullable": true,
      "recommended": false,
      "sampling": {
        "temperature": 0.1,
        "top_p": 0.9,
        "top_k": 50,
        "repetition_penalty": 1.05,
        "source": {
          "temperature": "model",
          "top_p": "default",
          "top_k": "model",
          "repetition_penalty": "model"
        }
      },
      "measured": {
        "hardware": "xbox-series-s",
        "decode_tps": 75.0,
        "prefill_tps": 261.0,
        "peak_mib": 861
      },
      "capabilities": {
        "reasoning": false,
        "embedding": false,
        "rerank": false
      }
    }
  ]
}
```

| Field           | Meaning                                                                                                                                                               |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `id`            | Catalogue id: the `model` of `POST /api/pull`, and of chat once installed                                                                                             |
| `display`       | Catalogue display name                                                                                                                                                |
| `model_name`    | The model as its card names it, without the packaging details `display` carries; absent when the catalogue does not state it                                          |
| `maker`         | Who trained the model, from its card; absent when the catalogue does not state it                                                                                     |
| `kind`          | `gguf` or `ort-genai`                                                                                                                                                 |
| `role`          | Catalogue role: `""`, `coding`, `embedding`, `transcription` (speech-to-text, not a chat model; ADR 0016), or `rerank` (#558)                                         |
| `n_ctx`         | Context a session of this entry opens with (`catalogue_n_ctx`, the rule `/v1/models` uses for a model that is not resident)                                           |
| `size_bytes`    | Sum of the entry's `files[].approx_bytes`: the approximate download, `0` when the catalogue gives no size                                                             |
| `installed`     | `true` when `/v1/models` lists the id                                                                                                                                 |
| `pullable`      | `true` when `POST /api/pull` would pass its catalogue checks now: HTTPS source, SHA-256 pins, chat, embedding, transcription or rerank, Store signature, no override  |
| `recommended`   | `true` on the one chat model the catalogue recommends (`recommended` in the manifest); the app preselects it in the model choice, and nothing downloads it on its own |
| `suggested_for` | Optional picker suggestion. Values are `balanced_chat`, `larger_chat` and `coding`. Unknown values are ignored.                                                       |
| `measured`      | Series S figures copied from the entry's row in `docs/benchmarks.md` (`decode_tps`, `prefill_tps`, `peak_mib`); absent when the catalogue has none                    |
| `sampling`      | Chat models only (absent for `embedding`): the `/v1/models` `sampling` object, from the bundled entry                                                                 |
| `capabilities`  | What is known without the file: `reasoning` and `embedding`. `tools` is not here: it reads the GGUF's chat template, so only `/v1/models` has it                      |

`pullable` comes from the same descriptor and admission `POST /api/pull` builds
(`api_pull_model_allowed` in `include/xllama/api_pull_policy.h`), so it is
`false` on a Store build whose catalogue signature does not verify, and on an
entry a LocalState override shadows. It does not cover a busy pull gate or a
full volume; those are answered by the pull itself. `installed` and `pullable`
are independent: an installed entry keeps the `pullable` its catalogue checks
give.

## Model download (`POST /api/pull`)

The request is `{"model":"<catalogue-id-or-alias>","stream":true}`; `stream` defaults to
true. Pulls use only HTTPS entries bundled in the installed package with valid SHA-256 pins.
LocalState catalogue overrides, diffusion assets, arbitrary URLs, and unknown models are
rejected. Ollama embedding aliases (`bge-m3`, `nomic-embed-text-v2-moe`,
`qwen3-embedding:4b`) resolve to their catalogue IDs when those models are included.
A transcription model (role `transcription`, ADR 0016) is downloaded and not
loaded: its pull ends with `{"status":"success"}` after the download, without the
`loading model` record, and the resident chat model stays loaded.

Streaming returns chunked `application/x-ndjson`: status records report download bytes, then
model loading, followed by `{"status":"success"}`. A failure after streaming starts is an
NDJSON `{"error":"..."}` record. When the files to fetch do not fit on the LocalState
volume, that record is `Not enough storage for this model: needs N MB, M MB available`
and no bytes are downloaded. Each file gets three tries
(`download_retry.h`, #1192): a network error, a 429 or 5xx status, a SHA-256
mismatch, or no data for 60 s fetches it again after a 1 s, then 2 s, pause. The
record after the last try names the cause, for example
`Download stalled on <file>: no data for 60 s`. With `stream:false`, the endpoint waits and returns one
JSON result. The API pull gate spans transfer and model loading. A simultaneous
API pull receives HTTP 409 when its handler overlaps; the WinRT listener may
otherwise dispatch the handlers sequentially. GUI downloads, USB import and explicit
rollback share one downloader-wide writer permit. A competing writer is rejected
before any file or marker changes: non-streaming pulls return HTTP 409, streaming
pulls emit an error record, and the GUI reports a download-busy error. The permit
is released before completion callbacks that may chain provisioning. Existing
inference may finish during the download. After verification, the pull must
acquire process-wide compute admission before replacing/loading the resident
model. If another compute job is still active, the download may already be
complete when the API returns HTTP 503 (or a streaming error record); retry after
the active job finishes.

```bash
curl -N http://<ip-xbox>:11434/api/pull \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm25-350m"}'

curl -s http://<ip-xbox>:11434/api/pull \
  -H 'Content-Type: application/json' \
  -d '{"model":"bge-m3","stream":false}'
```

## Model residency (`keep_alive`, `/api/ps`)

The [headless CPU probe](architecture.md#streamed-cpu-memory-admission)
reserves the same hub slot while it runs. That process starts no LAN server.
The [idle stream handoff](adr/0020-streamed-session-ownership.md#implemented-subset)
is exercised only in host tests. The API has no streamed MoE model selector.

The console app wins. `SessionHub` records who loaded or last used the
resident session, the console app (GUI) or the LAN API, and the decision of what
a `keep_alive` may do is `keep_alive_action` in
`include/xllama/session_residency.h`:

| `keep_alive` on `/api/chat` or `/api/generate` | Session loaded by the API, unused by the GUI since | Session the GUI loaded or used                     |
| ---------------------------------------------- | -------------------------------------------------- | -------------------------------------------------- |
| omitted or `null`                              | stays resident, no expiry                          | stays resident, no expiry                          |
| negative                                       | stays resident, no expiry                          | stays resident, no expiry                          |
| positive (`30`, `"5m"`, `"1h30m"`, `"750ms"`)  | released that long after the reply ends            | stays resident, no expiry                          |
| `0`                                            | released when the reply ends                       | 409 `model is in use by the console app`, no reply |

- **No expiry by default.** Ollama unloads an idle model after five minutes
  when a request omits `keep_alive`; xllama does not. The model stays until a
  request, the GUI or a `keep_alive` replaces or releases it, as on every other
  route. Every request without `keep_alive` (OpenAI chat included) ends any
  lease on the session it used.
- **A GUI turn takes the session over.** A GUI turn or preload that uses the
  resident model cancels its lease and makes the session the console app's;
  from then on no client `keep_alive` expires or unloads it. A GUI model
  selection releases the resident session as before and loads the GUI's model
  as the console app's. A lease that falls due while a request, a GUI turn or
  another job holds the console waits for it and is re-checked first.
- An empty request (`messages: []` or no `prompt`) loads the model and returns
  `done_reason: "load"`, with the lease its `keep_alive` asks for. The same
  empty request with `keep_alive: 0` unloads it (`done_reason: "unload"`,
  idempotent when the model is not resident), or answers 409 when the console
  app holds it. A generation with `keep_alive: 0` on the console app's session
  is refused with 409 before it generates.
- `keep_alive` is seconds as a number or a Go duration string; anything else is
  400 before admission.
- `GET /api/ps` lists the resident model: `name`, `model`, `context_length`
  (the loaded context), `owner` (`console` or `api`, an xllama field) and, only
  while a lease runs, `expires_at`. It is `{"models":[]}` with nothing resident
  and 503 `busy` while a turn holds the session.
- A lease is in memory: stopping the LAN API leaves it running, and restarting
  the app drops it.

## Model removal (`DELETE /api/delete`)

Ollama's delete, for models trained on this console only: a model in
`LocalState\trained\<id>\` (`origin: "trained"` in `/v1/models`). The request is
`{"model":"<id>"}`, the field `POST /api/pull` reads; a body without `model` is 400. Neither the resident model nor the app's selected model can go, the same rule
Settings applies (`trained_model_in_use`). Every catalogue download and every model of the operator's LocalState
`manifest.json` override is refused: they were not trained here. The decision
is `include/xllama/api_delete.h`, and the removal is `remove_trained_model` in
`include/xllama/trained_model.h`, the helper Settings uses as well.

| Status | Body                                           | When                                                                                                                                                                            |
| ------ | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 200    | `{"status":"success"}`                         | The model is gone: `/v1/models` and `/api/tags` no longer list it                                                                                                               |
| 400    | `{"error":"missing 'model'"}` and similar      | Malformed JSON, no `model`, a `model` that is not a string, or an id no trained model can have                                                                                  |
| 403    | `model '<id>' was not trained on this console` | The id is a catalogue or override model                                                                                                                                         |
| 404    | `model '<id>' not found`                       | No trained model of that id                                                                                                                                                     |
| 409    | `model '<id>' is loaded; …`                    | It is the resident model ([Model residency](#model-residency-keep_alive-apips)): switch away first                                                                              |
| 409    | `model '<id>' is the app's selected model; …`  | It is the model the app loads next: `settings.json` `model`, else `model.txt` (`selected_model_id`, `include/xllama/app_settings.h`). Select another model on the console first |
| 409    | `another model write is in progress`           | A download, USB import or a training run's publication holds the model writer permit, as for a pull                                                                             |
| 503    | `{"error":"busy"}`                             | A turn, a pre-load or another request holds the resident session                                                                                                                |
| 500    | `could not remove model '<id>': …`             | A file could not be removed. Once `.removing` is written the model is not listed, and the next removal or start finishes it                                                     |

The removal holds the session lock, so no request or GUI turn loads the model
while its files go. It writes `.removing` in the model's directory first, then
deletes `.complete`, `provenance.json` and the rest: from the first step on the
listing ignores the directory, and an interrupted removal is finished at the
next start or by the next removal of that id.

```bash
curl -s -X DELETE http://<ip-xbox>:11434/api/delete \
  -H 'Content-Type: application/json' \
  -d '{"model":"personalized"}'
```

## Ollama connection checks (`/api/version`, `/api/show`)

Some Ollama-mode clients probe these two routes before they send a request
(#1167). xllama is not affiliated with Ollama.

- `GET /api/version` returns `{"version":"1.13.0.3683"}`: xllama's package
  version, the string `/health` reports. It is never an Ollama version, and it
  has four parts, which a client that expects semver may not parse.
- `POST /api/show` takes `{"model":"<id>"}`; `name` is accepted when `model` is
  absent, and `verbose` is ignored. Invalid JSON or a missing id is `400`, an
  id `/api/tags` does not list is `404 {"error":"model '<id>' not found"}`. The
  reply has only these fields:
  - `capabilities`: `completion` (a chat model), `tools`, `thinking` (it
    reasons by default or on request) and `embedding`, each only when the
    model has it, from the same facts as `/v1/models`;
  - `details`: `{"format":"gguf"}` for a GGUF model, otherwise `{}`;
  - `model_info`, GGUF only: `general.architecture` and
    `<architecture>.context_length` (the trained context), read from the file
    header without its tensors; a key that cannot be read is left out;
  - `parameters`: `"num_ctx <n>"`, the context `/v1/models` reports as `n_ctx`.

  There is no `modelfile`, `template`, `license`, `system` or `modified_at`.
  It takes no compute permit and reads the session as the model list does.
