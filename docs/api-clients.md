# LAN API: clients and validation

Open WebUI setup, client qualification and the checks run against the console.
Setup, security, discovery, the route table and concurrency are in
[api-endpoint.md](api-endpoint.md).

## Open WebUI

Use an **OpenAI API** connection. xllama serves `/api/chat` and
`/api/generate` ([Native Ollama generation](api-chat.md#native-ollama-generation-apichat-apigenerate)),
but Open WebUI's Ollama connection also probes `/api/version` and other
model-management routes xllama does not have.

1. On the console (Developer Mode), open xllama, enable **Settings → LAN API**,
   and keep the app in the foreground. Press **Address** in the bottom toolbar
   (or **Show address** in Settings) to reveal `http://<console IP>:<port>/v1`
   in the LAN API panel (port **11434** by default). The address hides again
   after a short window, when you press **Hide**, or when focus leaves the
   button.
2. In Open WebUI, go to **Admin Settings → Connections → OpenAI API** and add a
   connection. URL `http://<console IP>:<port>/v1`. Set the API key to the
   console's token if `LocalState\api-token.txt` has one
   ([API token](api-endpoint.md#api-token-api-tokentxt)); leave it empty otherwise. If Open
   WebUI runs in Docker, use the console's LAN address, not localhost.
3. Select a tool-capable GGUF such as `lfm25-350m` for native function
   calling. For plain chat on ONNX, edit the model under **Admin → Models →
   Capabilities** and turn off **Builtin Tools**. Remove any tools attached to
   the chat as well.
4. If a GGUF runs out of context, enable fewer tool categories or try Open
   WebUI's experimental [Tool Search](https://docs.openwebui.com/features/extensibility/plugin/tools/#tool-search).
   It lets the client load larger tool definitions on demand in Native mode.
   The server validates the token budget for each request with the resident
   tokenizer.

### Client qualification

A client version qualifies only for the interactions observed on a named package and model. The following host-only Python check uses the [official SDK](https://github.com/openai/openai-python). Run from the repository root:

```bash
sdk_env=$(mktemp -d)
python3 -m venv "$sdk_env"
"$sdk_env/bin/pip" install openai==3.60.0
"$sdk_env/bin/python" tests/sdk_chat_journey.py
```

The offline test is not in the CI unittest list: it needs the pinned SDK, which CI does not install. The SDK pins (`OPENAI_PYTHON_VERSION`, `OPENAI_NODE_VERSION`) live in [`.github/tool-versions.conf`](../.github/tool-versions.conf); `scripts/check-coherence.py` fails when a version on this page differs.

The offline test uses synthetic HTTP/SSE frames to exercise SDK serialization, tool-call validation, tool-result IDs, streaming and typed HTTP errors. For a live run, keep the console in the foreground on a trusted LAN, choose an installed tool-capable GGUF and use the expected package revision from the MSIX validation receipt:

```bash
"$sdk_env/bin/python" scripts/check-sdk-chat-journey.py \
  --origin "http://${XBOX_IP}:${API_PORT:-11434}" --model lfm25-350m --package 1.10.0.2000
```

The probe discovers models, requests one harmless named function, validates its arguments, supplies a fixed result and consumes a streamed answer. It closes another stream after its first chunk, which is usually still during prefill, and requires a subsequent chat within `kClientGoneRecoveryLimit` (30 s, `include/xllama/sse.h`). Keep its JSON result alongside the package SHA-256, device/OS, model hash, UTC timestamp and gate logs. It measures client-visible recovery; the interruption gate in `scripts/validate-api.sh disconnect` separately exercises cancellation during prefill. A failed probe exits nonzero. Save the stage/error with the same inputs.

For a separate Open WebUI qualification, pin the image tag and record its digest (for example [v0.13.5](https://github.com/open-webui/open-webui/releases/tag/v0.13.5) as a candidate). Follow the connection steps above. Use a workspace model backed by the discovered GGUF and turn off its built-in tools capability so their schemas do not consume the small model's context. In a new chat select that model, ask for a long count, observe incremental text, press **Stop**, then send a short prompt and record whether it completes. With Native function calling enabled, use **More → Tools** to select only a reviewed local `get_weather(city)` fixture returning `18 C, light rain`. Ask for the weather in Paris and inspect the proposed name, arguments and displayed follow-up. Record the version/digest, connection mode, enabled tools, model, package, device, observed outcomes and redacted transcript. Mark absent or unobservable steps explicitly. SDK fixture results do not qualify Open WebUI or console execution.

## Validation

See `scripts/validate-api.sh` (`spike|discovery|chat|stream|admission|disconnect|budget|tools|framing|embed|pull|delete|prefs|train|token|settings-token|compat|all`; `all` runs every mode except `disconnect`, `delete`, `token`, `settings-token` and `compat`). Run it **from another host on the LAN**,
not from a client on the console itself — cross-device inbound needs no loopback exemption,
but a same-host localhost client would (`CheckNetIsolation`). Spike gate first (`GET /` → 200
proves the bind survives the Series S firewall/PLM), then chat / prefs / train as needed. `discovery` checks the `/health` and `/v1/models` fields and, when `/health` reports `capabilities.catalog`, the `/api/catalog` shape: every entry's fields, `sampling` with a `source` per field on chat entries, and each `installed` id present in `/v1/models`. `delete` checks [Model removal](api-models.md#model-removal-delete-apidelete): it uploads a placeholder trained model (`DELETE_TRAINED_ID`, default `xllama-delete-gate`), or uses a real one already on the console with `DELETE_TRAINED_EXISTING=1`, sees it in `/v1/models` with `origin: "trained"`, gets 403 for the catalogue id `MODEL`, 400 for a path and for a body without `model`, 409 while `model.txt` selects it (the gate writes `model.txt` for its run anyway; it skips this check when `settings.json` names a model, because it does not change the owner's choice), deletes the model (200), and then finds it gone from `/v1/models` and `/api/tags` and gets 404 for a second delete. With `DELETE_TRAINED_EXISTING=1` it first loads the model with a one-token chat and expects 409 while it is resident; a placeholder is never loaded. `tools` checks the tool-proposal contract:
a named `tool_choice` returns a `get_weather` call with JSON arguments, a `tool`
result is answered, `tools` + `functions` is `400`, `tool_choice: "none"`
stays plain chat, and an oversized `tools` array is `400` with the
`prompt too long: the request needs` prefix and `context_length_exceeded`.
The gate also checks an indexed SSE tool call and the streamed answer to its
result, including usage, finish reason and `[DONE]`.
`TOOLS_MODEL` (default `MODEL`) must be a GGUF with a chat template; set
`ORT_MODEL` to an ONNX id to also check its `400`.
`compat` runs `scripts/validate-api-compat.py` against the native Ollama routes:
NDJSON and JSON framing, the final counts, refused options and fields, `think`,
load-only requests, busy while a native stream holds the permit, a tool
proposal whose result is replayed without `tools`, a reduced `options.num_ctx`
on both protocols, and the `keep_alive` lease, expiry and unload of an
API-loaded model through `/api/ps`. Run it with the console app idle on another
model, or the residency checks see the GUI's session. `MODEL` must be a GGUF chat
model, `TOOLS_MODEL` a tool-capable GGUF, and `ORT_MODEL`, when set, an ONNX id
the native routes must refuse. `API_COMPAT_SDKS=1` also drives the installed
`openai` and `ollama` Python packages and prints their versions; record them
with the package revision from `/health`. `compat` is not part of `all`.
`all` includes pull and embeddings; provision `embed-nomic-v2-moe` first, or set
`EMBED_MODEL=embed-bge-m3`. Set `XLLAMA_API_EVIDENCE_DIR` to retain the embedding
requests and responses. The embedding gate verifies native widths, finite unit vectors,
float/base64 parity, errors, and restoration of the catalogue context. Each successful
embedding request logs `[embedding]` with model, input/token counts, width, duration,
and `peak_ws_mb` (process lifetime peak from the existing platform collector).
Restart between models when measuring separate cold peaks.

`scripts/measure-api-ttfb.py` (#421) measures timing as a LAN client sees it,
for repeated streamed `/v1/chat/completions` requests. For each attempt it
records the connection, the complete response header, the first body byte, the
first non-empty content delta and `[DONE]`, all measured from the start of the
request. It writes `xllama-api-ttfb/1` JSON. Failed attempts are kept with
their error: timeouts, non-200 status, stream error records, malformed SSE, no
content, missing or repeated `[DONE]`, or incomplete HTTP framing. A fixed-length
response ends after the declared number of body bytes. A complete chunked
response includes the final chunk and trailers. The probe waits for connection
close only when the response has neither framing header. These times include the network, HTTP handling
and any model load. They are not the in-app `ttft_ms` and not a throughput
result. The hardware label is a declaration made by the operator.

`latency_distribution.percentiles_ms` records P50, P95 and P99 for each
request milestone across the `completed_requests` successful attempts.
Sort the observations, take zero-based rank `(n - 1) * p`, and interpolate
linearly between adjacent values (R-7). Durations are in milliseconds to three
decimal places. `median_ms` exposes the same P50 as before. With one completion
all three percentiles equal the observed time. With none, each is null.
`error_rate` is the fraction of all attempted requests that failed. A run with
four completions and two HTTP 503 responses therefore records four latency
samples, six raw attempts and an error rate of 2/6. Small batches describe
their own observations. Tail-latency comparisons need repeated requests under
matched load and startup conditions. Each measured milestone belongs to a
request. Token emission intervals require per-token observations.

The loopback test exercises that mixed six-request example and recomputes the
percentiles from the raw timestamps.

```bash
python3 -m unittest tests.test_measure_api_ttfb.MeasureApiTtfbTests.test_request_quantiles_include_only_completions_and_failures_count_towards_error_rate
```

Images are not in `all` (need SD-Turbo on device; use the curl example in
[images and audio](api-media.md)). Chat round-trip:

```bash
curl -s http://<ip-xbox>:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"<catalogue-id>","messages":[{"role":"user","content":"Say hi"}]}'
```

### SDK replay of the embedding receipts

The contract each surface implements is in its own section: [Discovery](api-endpoint.md#discovery-health-and-v1models), [chat request fields](api-chat.md#chat-completions-post-v1chatcompletions), streaming and tool proposals ([ADR 0004](adr/0004-tool-proposals.md)), and [embeddings](api-embeddings.md#embeddings-apiembed-apiembeddings-v1embeddings). The [Series S v1.10.0.2000 LAN receipt](../bench/results/2026-11-27-v1100-series-s-release/receipts/validate-api.log) records which package and models those gates ran on; its results apply to the requests recorded there. That package ignored `response_format` and `stream_options`; later packages refuse an unsupported `response_format` and honour `stream_options.include_usage` (see `CHANGELOG.md`). A specific Open WebUI, SDK or agent release needs its own client run before claiming compatibility.

To replay the captured `/v1/embeddings` success responses with both official SDKs, run from the repository root on a host with Python 3 and Node.js 22 or later. The pinned clients are optional test dependencies installed outside the source tree. The SDK transports compare the serialized request against the capture, return the recorded response and check every decoded value against the on-wire data. One case sends explicit float encoding and one exercises the SDK default base64 path. The replay performs no inference or LAN I/O.

```bash
sdk_dir=$(mktemp -d)
python3 -m venv "$sdk_dir/venv"
"$sdk_dir/venv/bin/pip" install openai==3.60.0
npm install --prefix "$sdk_dir/node" --ignore-scripts --no-audit --no-fund openai@7.65.0
receipt=bench/results/2026-11-23-v180-series-s-release/receipts/api-embed-nomic-v2-moe.json
"$sdk_dir/venv/bin/python" scripts/check-sdk-embedding-receipt.py "$receipt"
NODE_PATH="$sdk_dir/node/node_modules" node scripts/check-sdk-embedding-receipt.cjs "$receipt"
```
