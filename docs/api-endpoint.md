# LAN HTTP endpoint (OpenAI and Ollama)

**Status:** v1 — spike + chat (streaming via SSE on request), native Ollama text
generation (NDJSON) + UI parity surface (#118: preferences, training status,
images). Opt-in, **default OFF**. Developer Mode / LAN research only.
Not for public inbound.

xllama can expose its inference core (`xllama::Session`) as an HTTP endpoint on the local
network, so a PC on the same LAN can run inference on the console:
`http://<ip-xbox>:<port>/v1/chat/completions`. It is another front-end on the
same `xllama::Session` abstraction used by the chat UI, bench and CLI. Since
PR #161/#164 the Session lives in `xllama::session_hub()` — ONE process-wide
resident model **shared with the chat UI** ("never 2× model in RAM" holds
process-wide). Code lives in
`uwp/api-server.{h,cpp}` (WinRT `StreamSocketListener`), entirely under `#ifdef
XLLAMA_UWP`; the Linux/CLI build is unaffected.

## Check the connection

Use the [Developer Mode edition](editions.md) on a trusted LAN. Keep xllama
in the foreground. In **Settings → LAN API**, [set a token](#api-token-api-tokentxt),
enable the listener and choose **Show address**. From a computer on the same
network, replace the example IP and port with the displayed values. Use
`/health` in place of the displayed `/v1` suffix.

```bash
curl -fsS --max-time 5 http://192.0.2.1:11434/health
```

Expect HTTP 200 and JSON with `"status": "ok"` and `"service": "xllama"`.
[Discovery](#discovery-health-and-v1models) stays open even with a token.
This checks the listener only. For inference, use the displayed client URL
and supply the token as the API key when required.

If the request times out, check the address and listener, then follow
[troubleshooting](#troubleshooting). For overlapping requests, see
[concurrency](#concurrency).

## Release compatibility

For successful requests to `POST /v1/chat/completions`, choose the response
parser from the HTTP Content-Type. With streaming disabled, both versions
return one JSON completion for either request type.

| Request with `stream: true` | v1.7.0.0 (MSIX 1.7.0.1495)           | v1.8.0.0                                                   |
| --------------------------- | ------------------------------------ | ---------------------------------------------------------- |
| Plain chat                  | SSE as token pieces become available | SSE as token pieces become available                       |
| Tool proposal               | One JSON completion after generation | SSE after the complete reply has been generated and parsed |

On v1.7.0.0, an ONNX tool proposal or an oversized tool transcript
returns HTTP 400 with `error.type` and `error.message`. Clients reading that
package must treat `error.code` and `error.param` as optional. In v1.8.0.0,
the ONNX case carries `tools_unsupported_for_model` and parameter `model`;
a tool-transcript overflow carries `context_length_exceeded`, with the
parameter present only when the server can attribute the overflow.

v1.11.0.0 keeps contract `api` 1 and adds routes and checks a client can
branch on through `/health`:

| Change in v1.11.0.0                                                 | `/health` signal                         |
| ------------------------------------------------------------------- | ---------------------------------------- |
| Native Ollama `/api/chat`, `/api/generate` and `/api/ps`            | `ollama_chat`, `ollama_keep_alive`       |
| `GET /api/catalog` lists the downloadable catalogue                 | `catalog`                                |
| `response_format` other than text is HTTP 400                       | `"response_formats":["text"]`            |
| `stream_options.include_usage` is honoured                          | none; earlier packages ignored the field |
| Per-request reasoning and `options.num_ctx`                         | `reasoning_control`, `chat_context`      |
| An OpenAI stream that fails ends with an error event, then `[DONE]` | none                                     |

A failed native Ollama stream ends with an error line and no `done:true`
(`chat_terminal_frames`, `include/xllama/sse.h`, #677, #678).

[v1.7.0.0 API contract](https://github.com/gianlucamazza/xllama/blob/v1.7.0.0/docs/api-endpoint.md) ·
[v1.8.0 release notes](releases/v1.8.0.md) ·
[v1.11.0 release notes](releases/v1.11.0.md)

## Enabling and controlling it

The normal path is **Settings → LAN API**: choose a port and toggle the endpoint
on or off. The listener starts, stops, or rebinds immediately without an app
restart, and the dialog shows its current state. The base URL is behind a
**Show address** / **Hide address** button, on its own wrapping line.

While the endpoint is on, the main screen shows a **LAN API panel** (header,
right): the on/off indicator, the base URL `http://<console IP>:<port>/v1` on
the next line only after **Address** in the bottom toolbar is pressed (enabled
while listening; it hides again on **Hide**, focus leaving the button, or when a
short reveal window ends), the in-flight request
(endpoint, model, elapsed), counters (requests, `busy` rejections), the last
request's time and tokens, and the last failed request until a later request
succeeds (at most 10 minutes). The
counters live in `xllama::api::activity()` (`include/xllama/api_activity.h`),
recorded for chat, embeddings and image requests. A pad turn that finds the
slot taken shows "Waiting for LAN API request to finish..." instead of
stalling silently.

<img src="media/xllama-lan-panel.png" alt="xllama on the TV during a LAN API chat request; the address and live token figures are redacted." width="720">

<img src="media/xllama-lan-api.gif" alt="A terminal on the local network calling the xllama LAN API with curl and receiving a reply. The host is passed in $XLR_BASE_URL, not typed." width="720">

For operator automation, `api.flag` and `api-port.txt` in `LocalState` remain the
persistent contract. `api.flag` is not consumed: `App::OnLaunched` applies it,
and the Settings toggle writes or removes it. The listener coexists with the
live XAML chat UI.

- **Port:** `LocalState\api-port.txt` if present, else **11434** (`kDefaultApiPort` in `include/xllama/api_port.h`, Ollama's default port).
  Xbox silently drops traffic for ports in **[57344, 65535]** and reserves **11443** for the
  Device Portal, so the server only honors an override in the bindable app range
  **[1025, 49151]** (and not 11443); anything else, including text that is not a whole
  number, falls back to 11434 with a log line. Settings shows that same effective port.
- **Model:** taken from the request's `"model"` field; if absent, falls back to
  `LocalState\model.txt`. The resident Session may already exist before any
  request — the GUI pre-loads it when a model becomes Ready — and it is
  swapped when a request names a different model. A swap invalidates the
  GUI's KV-reuse state (`hub.generation`): its next turn silently falls back
  to a full prefill. A model id that is neither resident nor servable (as
  [Discovery](#discovery-health-and-v1models) defines it: a loadable
  `LocalState\models\<id>` directory or a model trained on this console) gets
  **`404`** "model '<id>' is not on this console; see GET /v1/models" (chat,
  embeddings, rerank and transcriptions), before any load is attempted. The
  role is checked after that: a model that is here but not of the route's role
  gets the route's `400`. A GGUF model (or `options.num_ctx`) whose weights, context and
  compute buffers do not fit the app's memory limit gets **`400`**
  "session create failed: insufficient memory: …" with the breakdown, before
  any weight is read ([architecture](architecture.md#session-memory-admission)).
- **GGUF GPU layers:** a GGUF session gets the catalogue entry's `gpu_layers`
  (D3 default per model). `LocalState\gguf_gpu_layers.txt`, when present,
  overrides it for the GUI and this API alike; `0` forces the CPU. A change
  reloads the resident session. Gate and verdict:
  [gguf-gpu-decode.md](gguf-gpu-decode.md).
- **GGUF threads:** `LocalState\gguf_n_threads.txt`, when present and
  positive, sets llama.cpp thread count for this API and the GUI. Absent, 0,
  or an invalid value keeps auto-detect. Threads are a tuning knob, not load
  identity, so a change applies on the next session create.

The shared GGUF chat session accepts the Series S operator opt-in
`LocalState\gguf_resident_flash_kv.txt=1` for the qualified LFM2.5 context
and F16 KV layout. It requires the Flash decode pipeline selected by
`LocalState\d3d12-flash-decode.txt=1` and uses the same memory admission and
CPU KV fallback for UI and LAN requests. A changed opt-in value changes the
resident session's load identity.

**Foreground only.** The endpoint dies when the app leaves the foreground (UWP Process
Lifetime Management — no always-on system service). On Xbox this is stricter than on PC: if
the package is game-classified (Device Portal _"Treat UWP apps as games by default"_) it is
**suspended and terminated** in the background, and `ExtendedExecutionSession` does not keep
a listener alive. Keep the app foregrounded on the console while using the endpoint. Accepted:
this is Developer Mode research, not a hosted service.

> Verified against learn.microsoft.com (2024-2026): `privateNetworkClientServer` +
> `StreamSocketListener` is the documented path for LAN inbound; network isolation blocks
> only _same-host_ sockets, so no `CheckNetIsolation` loopback exemption is needed for
> requests coming **from another LAN device** (only for a localhost client on the console).

### Browser origins (`api-origins.txt`)

A web page open on any machine on the LAN can make its browser send a _simple_ cross-origin request to the console. A simple request is a POST with `Content-Type: text/plain` and no custom header, which needs no CORS preflight ([Fetch standard](https://fetch.spec.whatwg.org/#cors-safelisted-request-header)). Withholding the response does not stop the request, so inference, `/api/pull` and `/v1/preferences` would run on the page's behalf. llama-server refuses these requests for the same reason ([`server-http.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-http.cpp)).

Browsers always send `Origin` on such a request, and a page cannot set it. So the server answers **`403`** to any request whose `Origin` is not allowed, before any route runs, the preflight included ([#968](https://github.com/gianlucamazza/xllama/issues/968)). A request with no `Origin` is served as before. That covers curl, the OpenAI and Ollama SDKs, daemons, and Open WebUI's backend, which calls the console from its server.

| `LocalState\api-origins.txt` | Browser origins served                                                                                                                                                                                                    |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| absent (default)             | Editor webviews and app shells only: `vscode-webview://*`, `vscode-file://*`, `app://*`, `tauri://*` (Continue.dev runs in a VS Code webview). No `http`/`https` page, and not `null`, which a sandboxed iframe can send. |
| one entry per line           | Exactly those. `http://<lan-host>:8080` is one origin (scheme, host and port, case-insensitive). `scheme://*` allows a whole scheme. `#` starts a comment. The file replaces the default; it does not add to it.          |
| empty                        | No browser origin                                                                                                                                                                                                         |
| `*`                          | Every origin, the behaviour before #968                                                                                                                                                                                   |

The file is read when the listener starts. Turn the endpoint off and on in **Settings → LAN API** to apply a change. The log records the policy in force (`api: browser origins …`) and every refusal (`api: refused origin …`).

This blocks web pages. It does not protect the traffic itself. The endpoint is plain HTTP, and a UWP app cannot serve TLS ([`UpgradeToSslAsync`](https://learn.microsoft.com/en-us/uwp/api/windows.networking.sockets.streamsocket.upgradetosslasync) is client-only), so anyone who can watch the LAN can read prompts and replies.

### Host names (`api-hosts.txt`)

The origin check does not see DNS rebinding. A page on `http://attacker.example` can have its name repointed at the console's address. Its `fetch` calls are then same-origin, a browser sends no `Origin` on a same-origin GET ([Fetch standard](https://fetch.spec.whatwg.org/#origin-header)), and the page could read every GET route. The request still carries `Host: attacker.example`, which a page cannot change. So the server checks `Host` on every request, the preflight included, before it reads the body and before the origin and token checks ([#1273](https://github.com/gianlucamazza/xllama/issues/1273)).

| `Host` (port optional)                                                                                                              | Reply     |
| ----------------------------------------------------------------------------------------------------------------------------------- | --------- |
| an IPv4 address, or an IPv6 address in brackets                                                                                     | served    |
| `localhost`, any other name without a dot (`xbox`), or a name ending in `.local`                                                    | served    |
| a name listed in `LocalState\api-hosts.txt`                                                                                         | served    |
| any other DNS name                                                                                                                  | **`403`** |
| malformed: empty, a bad port, `user@`, a list, an IPv6 zone, a number that is not a dotted quad (`192.0.2`, `0xc000020a`)           | **`400`** |
| missing in HTTP/1.1, or sent twice ([RFC 9112 §3.2](https://www.rfc-editor.org/rfc/rfc9112#section-3.2)); HTTP/1.0 may leave it out | **`400`** |

If you reach the console through a DNS name, such as `xbox.lan` or `xbox.home.arpa` from your router, put that name in `LocalState\api-hosts.txt`: one name per line, without scheme or port, `#` for a comment. The names add to the rule above and match exactly, with no wildcards or subdomains. Case and one trailing dot do not matter. A line that is not a DNS name is ignored, and the log counts it. The file is read when the listener starts, like `api-origins.txt`. The log records the names in force (`api: hosts …`) and each refusal (`api: refused host: …`, without the text of a malformed value).

The server does not resolve names, and the port is checked for syntax only. The check is defence in depth, not authentication. A client that is not a browser can send any `Host`, and names without a dot and `.local` names are trusted because the local network resolves them. Set an [API token](#api-token-api-tokentxt) to limit which hosts can call the API.

### API token (`api-token.txt`)

Other hosts on the LAN can call every route unless a token is set ([#968](https://github.com/gianlucamazza/xllama/issues/968)). Put one in `LocalState\api-token.txt` and every route except discovery needs `Authorization: Bearer <token>`. That is the header OpenAI-compatible clients send for an API key: in Open WebUI, the OpenAI SDK or Continue.dev, set the token as the API key.

**From the pad:** **Settings → LAN API** shows whether a token is on, off or invalid, and has three buttons ([#1195](https://github.com/gianlucamazza/xllama/issues/1195)). **Make a token** (**New token** once one is set) writes a random one and applies it at once; the old token stops working with the next request. **Show token** displays it large enough to read from a couch and hides it again after 30 seconds, when the focus leaves the button, or when Settings closes. **Remove token** deletes the file and opens the API again. A made token is 160 random bits in 32 characters from `0-9 A-Z` without `I L O U`, in groups of four joined by `-` (`7K3Q-M0XA-…`). The hyphens are part of the token: send it as shown.

Making, replacing and removing a token were checked on Series S through the autopilot `api_token` op, which calls the functions behind the buttons (`validate-api.sh settings-token`; not a pad press), in [`2026-12-10-settings-token-series-s`](../bench/results/2026-12-10-settings-token-series-s/README.md).

Checked on Series S (`validate-api.sh token`) in [`2026-12-09-api-dictation-markdown-series-s`](../bench/results/2026-12-09-api-dictation-markdown-series-s/README.md).

| `LocalState\api-token.txt`         | Effect                                                                                                                 |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| absent (default)                   | No token: every route is served, as before                                                                             |
| one token                          | Routes other than discovery answer **`401`** with `WWW-Authenticate: Bearer` unless the request sends `Bearer <token>` |
| no token, two, or an invalid token | Fail closed: every route except discovery answers `401` until the file is fixed, and the log says why                  |

- The token is one line of at least 16 characters from `A-Z a-z 0-9 - . _ ~ + /`, optionally ending in `=` (RFC 6750). Lines starting with `#` and blank lines are ignored. Use a random one, for example `openssl rand -hex 32` or `python3 -c "import secrets; print(secrets.token_hex(32))"`.
- **Discovery stays open:** `GET /health` (and `/`), `GET /v1/models`, `GET /api/tags`, `GET /api/version`, and the CORS preflight. A client can find the console and read `token_required` in `/health`. Every other route needs the token, including an unknown path, so a route added later is protected too.
- The `401` body has the route family's shape: OpenAI `{"error":{…,"code":"invalid_api_key"}}`, or Ollama `{"error":"…"}` under `/api/`. The host and browser-origin checks above run first.
- The buttons in Settings apply a change at once. A file uploaded with Device Portal is read when the listener starts, and again when **Save** in Settings leaves the LAN API on; until then Settings says the file has changed. The log records the policy as `api: token on (64-character token)`, giving the length and never the token, and records each refusal as `api: refused <method> <path> (no token|wrong token|invalid token file)`.
- The token travels in the clear, like the rest of the traffic. It keeps other hosts and pages on the LAN from using the console, not someone who can watch the network.
- The token is compared in constant time for a given length.

Check it from another host with `scripts/validate-api.sh token`. It refuses to run if a token is already set.

### Open WebUI

Use an **OpenAI API** connection. xllama serves `/api/chat` and
`/api/generate` ([Native Ollama generation](#native-ollama-generation-apichat-apigenerate)),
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
   ([API token](#api-token-api-tokentxt)); leave it empty otherwise. If Open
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

#### Client qualification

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

### Troubleshooting

- `tools require a GGUF chat template` (`error.code`
  `tools_unsupported_for_model` on ONNX) means the selected model cannot
  handle this tool proposal. Select a tool-capable GGUF or follow step 3 for
  plain chat.
- `prompt too long: the request needs …` (`error.code`
  `context_length_exceeded`) means the rendered prompt and reply reserve
  exceed the context. With `error.param` set to `tools`, reduce the tool
  inventory. With `messages`, shorten the messages.
- For an empty model list or a connection error, [check the connection](#check-the-connection)
  from the Open WebUI machine.
- Every connection to the API port times out although `xllama.log` says
  `api: listening` and Device Portal (11443) answers: the same package version
  was installed again in place (#603). Install a newer package revision; see
  the [runbook](console-validation-runbook.md#troubleshooting).
- `busy` (503): another request or console chat turn is running, and it did
  not end within the server's wait. The reply's `Retry-After` header says how
  many seconds to wait before retrying.
- `out of memory` (503): the request ran the console out of memory. Use a
  smaller model, context or batch. `internal error` (500): the server failed.
  `xllama.log` (`./scripts/deploy.sh get-log`) holds an `[xllama] api: <route>
failed` line with the cause. `malformed request body` (400) means only that a
  field had the wrong type or was missing.
- Ollama connection "verify" fails with "no such endpoint": the client probes
  an Ollama management route xllama does not serve (`/api/version` and
  `/api/show` are served since #1167; `/api/create`, `/api/copy`, `/api/push`
  and blobs are not). Use the OpenAI API connection type.

## Protocol (v1)

| Method    | Path                       | Behaviour                                                                                                                                                                                              |
| --------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `GET`     | `/` or `/health`           | `200 {"status":"ok","service":"xllama",…}` plus build `version`, contract `api` and route `capabilities` ([Discovery](#discovery-health-and-v1models)).                                                |
| `GET`     | `/v1/models`               | OpenAI model discovery: every servable on-device model, with `active`, `kind`, `role`, `n_ctx` and `capabilities` ([Discovery](#discovery-health-and-v1models)).                                       |
| `GET`     | `/api/tags`                | Ollama model discovery — same list, Ollama shape.                                                                                                                                                      |
| `GET`     | `/api/version`             | `{"version":…}`: xllama's package version, the one `/health` reports, never an Ollama version ([Ollama show](#ollama-connection-checks-apiversion-apishow)).                                           |
| `POST`    | `/api/show`                | One listed model's capabilities, format, two GGUF header keys and `num_ctx`, Ollama shape ([Ollama show](#ollama-connection-checks-apiversion-apishow)).                                               |
| `POST`    | `/api/chat`                | Native Ollama chat and tool proposals on GGUF models; NDJSON, or JSON with `stream: false` ([Native Ollama](#native-ollama-generation-apichat-apigenerate)).                                           |
| `POST`    | `/api/generate`            | Native Ollama prompt completion through the model's chat template; NDJSON or JSON as `/api/chat`.                                                                                                      |
| `GET`     | `/api/ps`                  | Ollama resident-model discovery: zero or one model, its loaded context, who holds it, and the lease expiry ([Model residency](#model-residency-keep_alive-apips)).                                     |
| `GET`     | `/api/catalog`             | The downloadable catalogue: every trusted entry `/api/pull` may fetch, installed or not, with `size_bytes`, `installed` and `pullable` ([Catalogue](#catalogue-apicatalog)).                           |
| `POST`    | `/api/pull`                | Download a trusted chat, embedding, transcription or rerank model from the built-in model list (Ollama-style NDJSON progress), then load it (a transcription or rerank model loads per request).       |
| `DELETE`  | `/api/delete`              | Remove a model trained on this console, `{"model":"<id>"}`; catalogue and override ids are refused ([Model removal](#model-removal-delete-apidelete)).                                                 |
| `POST`    | `/v1/chat/completions`     | OpenAI-compatible chat completion; one JSON body, or **SSE** chunk events when `stream: true`.                                                                                                         |
| `POST`    | `/api/embed`               | Ollama-style embeddings for one string or a batch, catalogue embedding GGUF/llama.cpp only.                                                                                                            |
| `POST`    | `/api/embeddings`          | Deprecated Ollama single-prompt embeddings adapter.                                                                                                                                                    |
| `POST`    | `/v1/embeddings`           | OpenAI embeddings shape; `encoding_format` accepts `float` or `base64`.                                                                                                                                |
| `POST`    | `/v1/preferences`          | Append a preference sample (`label` + `messages[]`) to `training/samples.jsonl` — same contract as the UI rate op (#118).                                                                              |
| `GET`     | `/v1/training/status`      | `result.done` / `progress.json` / last personalized `result.json` + usable sample count (#118).                                                                                                        |
| `POST`    | `/v1/images/generations`   | SD-Turbo image gen (`prompt`, `steps` 1–4, `seed`); returns OpenAI-ish `{data:[{b64_json,path}]}` (#118). Shares process-wide compute admission with chat, embeddings and training.                    |
| `POST`    | `/v1/audio/transcriptions` | Speech-to-text, OpenAI subset: a `multipart/form-data` WAV upload, `{"text":…}` or `text/plain` ([Audio transcriptions](#audio-transcriptions-post-v1audiotranscriptions)). Shares the compute permit. |
| `POST`    | `/v1/rerank`               | Score a query against documents with a cross-encoder reranker, llama-server / Jina / Cohere shape ([Rerank](#rerank-post-v1rerank)). Shares the compute permit.                                        |
| `OPTIONS` | _any_                      | CORS preflight (`204` + `Allow-Methods/Headers`) for browser clients.                                                                                                                                  |

### Discovery (`/health` and `/v1/models`)

`GET /health` keeps its original two fields first and adds what a client needs
to branch on (`include/xllama/api_discovery.h`). The example is illustrative:
`version` and `llama_cpp` are whatever the installed build reports. The
`patches` list is kept equal to `patches/0*.patch` by `check-coherence.py`.

```json
{
  "status": "ok",
  "service": "xllama",
  "version": "1.11.0.2203",
  "api": 1,
  "capabilities": {
    "tools": true,
    "tools_stream": true,
    "embeddings": true,
    "images": true,
    "pull": true,
    "preferences": true,
    "training_status": true,
    "reasoning_content": true,
    "reasoning_tokens": true,
    "cached_tokens": true,
    "model_sampling": true,
    "ollama_chat": true,
    "ollama_keep_alive": true,
    "chat_context": true,
    "reasoning_control": true,
    "reasoning_budget": true,
    "catalog": true,
    "transcriptions": true,
    "delete": true,
    "rerank": true,
    "ollama_show": true,
    "api_token": true
  },
  "sampling": ["temperature", "top_p", "top_k", "repetition_penalty", "seed"],
  "response_formats": ["text", "json_object", "json_schema"],
  "token_required": false,
  "runtime": {
    "llama_cpp": "8642541",
    "patches": [
      "0001-uwp-appcontainer-guards",
      "0004-recurrent-state-fill-zero",
      "0005-required-tool-call-no-content-prefix",
      "0006-peg-escape-control-chars-in-tool-args",
      "0007-lfm2-undeclared-tool-calls-in-auto",
      "0008-headless-attention-profile",
      "0009-lfm2-flash-projection-order"
    ]
  }
}
```

`version` is the package identity (the CI build stamps the fourth part). `api`
is the contract version; it increases when a documented response shape or
status mapping changes in a way a client must branch on. `capabilities` lists
what the installed build serves: the llama.cpp-only package reports
`images: false`. `sampling` lists the sampling fields a chat request may set
(`include/xllama/api_sampling.h`, the table the request is validated against),
so a client sends only those instead of assuming them per version.
`model_sampling` means each chat model in `/v1/models` reports its `sampling`
and a field a request omits takes that model's value (below). `ollama_chat`
means the build serves `/api/chat` and `/api/generate` (a build with
llama.cpp); which models they accept is the per-model capability below.
`ollama_keep_alive` means native `keep_alive` and `GET /api/ps` follow
[Model residency](#model-residency-keep_alive-apips); `chat_context` means a chat
request may reduce the context with `options.num_ctx`; `reasoning_control` means
a chat request may switch reasoning where the model allows it
([Reasoning control](#reasoning-control-reasoning_effort-enable_thinking-think)); `reasoning_budget` means
a chat request may cap the reasoning with `reasoning_budget_tokens` where the model allows it
([Reasoning budget](#reasoning-budget-reasoning_budget_tokens)). `catalog` means the build
serves `GET /api/catalog` ([Catalogue](#catalogue-apicatalog)).
`transcriptions` means the build serves
[Audio transcriptions](#audio-transcriptions-post-v1audiotranscriptions)
([ADR 0016](adr/0016-speech-to-text.md)); it needs ORT GenAI, so the
llama.cpp-only bench lane reports `false`. `delete` means the build serves
[Model removal](#model-removal-delete-apidelete). `rerank` means the build
serves [Rerank](#rerank-post-v1rerank); it needs llama.cpp. `ollama_show`
means the build serves `GET /api/version` and `POST /api/show`
([Ollama connection checks](#ollama-connection-checks-apiversion-apishow)).
`response_formats` lists the chat `response_format` types the build accepts:
`text`, and `json_object` and `json_schema` in a build with llama.cpp
([Chat response format](#chat-response-format)).
`api_token` means the build enforces `LocalState\api-token.txt`, and
`token_required` says whether one is set now, so routes other than discovery
need `Authorization: Bearer <token>` ([API token](#api-token-api-tokentxt)). `runtime`
names the llama.cpp commit the build compiles (llama.cpp's own build info; the
commit only, since its build number counts the submodule history and reads 1 in
a shallow checkout) and the patches applied to it
(`include/xllama/llama_patches.h`, kept equal to `patches/` by a test), so a
client can tell whether an upstream fix is in the build it talks to. It is
absent from a build without llama.cpp.

Each `/v1/models` entry keeps OpenAI's `id`, `object`, `created` and `owned_by`
and adds non-standard fields that clients may ignore:

| Field          | Meaning                                                                                                                                                                                                                                                                                                               |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `active`       | `true` on the model the resident session holds (absent otherwise)                                                                                                                                                                                                                                                     |
| `display`      | Catalogue display name (absent for a model outside the catalogue)                                                                                                                                                                                                                                                     |
| `model_name`   | The model as its card names it, without the packaging details `display` carries; absent when the catalogue does not state it                                                                                                                                                                                          |
| `maker`        | Who trained the model, from its card; absent when the catalogue does not state it                                                                                                                                                                                                                                     |
| `kind`         | `gguf`, `ort-genai` or `diffusion`                                                                                                                                                                                                                                                                                    |
| `role`         | Catalogue role: `""`, `coding`, `embedding`, `transcription` (speech-to-text, not a chat model; ADR 0016), or `rerank` (a cross-encoder reranker, not a chat model; #558)                                                                                                                                             |
| `n_ctx`        | Context the session uses: the resident session's for the active model, else what a session of that entry opens with (`catalogue_n_ctx`: 512 floor, ONNX capped at 8192)                                                                                                                                               |
| `capabilities` | `tools` (the GGUF chat template renders a tool schema, the same check a tool proposal makes), `reasoning`, `reasoning_control`, `reasoning_budget`, `embedding`, `rerank` (`/v1/rerank` serves it), `ollama_chat` (see below), `response_format` (see below)                                                          |
| `sampling`     | Chat models only: the `temperature`, `top_p`, `top_k` and `repetition_penalty` a request that sets none of them gets, and a `source` per field (`default` or `model`)                                                                                                                                                 |
| `origin`       | Where the model comes from: `catalogue` (downloaded from the signed catalogue), `override` (the operator's LocalState `manifest.json`), `trained` (trained on this console, kept in `LocalState\trained\`), or `custom` (files the catalogue does not describe)                                                       |
| `trained`      | Trained models only: `base` (the catalogue id it was trained from, or `null` for an uploaded base file), `base_source`, `method`, `created` (UTC), `samples` and `adapter` (`true` for a LoRA adapter applied at load to its `base`, which must be downloaded for the model to be listed), from its `provenance.json` |

`tools` is read from the GGUF header's chat template without loading weights,
and cached per file, size and write time. `ollama_chat` is what the native
routes accept: a GGUF text model, not an embedding model, whose id is a plain
catalogue-style name (`ollama_chat_model`, `include/xllama/api_ollama.h`). ONNX
models report `false` and stay on `/v1/chat/completions`. `reasoning` is whether
the model reasons when a request does not say (`model_is_thinking`,
`include/xllama/chat_prompt.h`); `reasoning_control` is whether a request may
change that ([Reasoning control](#reasoning-control-reasoning_effort-enable_thinking-think)).
`reasoning_budget` is whether a request may cap that reasoning: a GGUF chat model
that reasons in `<think>` tags, by default or on request
([Reasoning budget](#reasoning-budget-reasoning_budget_tokens)).
`response_format` is whether a `json_object` or `json_schema` response format
can constrain the model's replies: a GGUF chat model that does not always reason
first ([Chat response format](#chat-response-format)).

`sampling` comes from one rule (`include/xllama/model_sampling.h`): the global
defaults, then the model's catalogue values, then the request. A model entry in
the catalogue may carry recommended values (its `sampling` object); a field it
leaves out keeps the global default and reports `"source":"default"`. A chat
request that omits a field gets the model's value, and a field it sets wins for
that request only. A client should therefore send only the values its user
chose and leave the rest to the server, rather than keep its own per-model
table:

```json
"sampling": {
  "temperature": 0.8,
  "top_p": 0.9,
  "top_k": 40,
  "repetition_penalty": 1.1,
  "source": {
    "temperature": "default",
    "top_p": "default",
    "top_k": "default",
    "repetition_penalty": "default"
  }
}
```

### Catalogue (`/api/catalog`)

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

### Ollama connection checks (`/api/version`, `/api/show`)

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

### Native Ollama generation (`/api/chat`, `/api/generate`)

Both routes translate the native body into the same chat request
`/v1/chat/completions` serves (`parse_ollama_request`,
`include/xllama/api_ollama.h`), before compute admission. The GGUF template,
context budget, catalogue sampling, stops and the tool-proposal path are the
same ones; only the reply is written as native Ollama objects.

- `/api/chat` takes `messages` (roles `system`, `user`, `assistant`, `tool`;
  string content) and optional `tools`. An assistant message replays its
  `tool_calls` with `function.arguments` as an object; each result follows as
  a `tool` message. A result binds to the oldest open call named in
  `tool_name` when it is set; otherwise to the open call whose id is
  `tool_call_id` (the id a client gave, or the one xllama assigned); otherwise
  to the oldest open call. `tool_name` and `tool_call_id` that name different
  calls, an empty `tool_call_id`, or a result with no open call left is 400.
  Results are rendered in the order the assistant made the calls. The follow-up may omit `tools`: the transcript still renders through
  the GGUF template, with no tool offered.
- `/api/generate` takes `prompt` and an optional `system`, rendered as one
  user turn through the model's chat template (there is no raw mode).
- `options` accepts `temperature`, `top_p`, `top_k`, `repeat_penalty` (or
  `repetition_penalty`), `seed`, `stop`, `num_predict` and `num_ctx`, with the
  ranges of the OpenAI fields above. `num_predict` is the reply limit; `-1`
  (Ollama's "no limit") keeps xllama's bounded default. `num_ctx` follows
  [Reduced context](#reduced-context-optionsnum_ctx). Any other option is 400
  `unsupported options.<name>`, never silently ignored. Ollama has no
  reasoning budget option, so `reasoning_budget_tokens`,
  `thinking_budget_tokens` and `max_reasoning_tokens` are 400 here
  ([Reasoning budget](#reasoning-budget-reasoning_budget_tokens)).
- `stream` defaults to `true`: `Content-Type: application/x-ndjson` over
  chunked transfer, one object per text piece
  (`{"model","created_at","message":{"role":"assistant","content":…},"done":false}`,
  or `response` for `/api/generate`), then a final object with `done: true`,
  `done_reason` (`stop` or `length`; a tool call is `stop`), `total_duration`,
  `load_duration`, `prompt_eval_count`, `prompt_eval_duration`, `eval_count`
  and `eval_duration` (nanoseconds). A long prefill gets an empty
  `done: false` object every 5 s, the NDJSON form of the SSE keepalive above.
  A failure after the head ends the stream with `{"error":"…"}`. With
  `stream: false` the reply is the final object with the whole message.
- A tool proposal buffers generation as on the OpenAI path and sends one
  object whose `message.tool_calls[]` is
  `{type:"function",function:{index,name,arguments}}`, `arguments` an object
  (a model that emits arguments that are not an object is a 500 error).
- Reasoning follows the model as on the OpenAI path: a thinking model's
  reasoning is `message.thinking` (`thinking` on `/api/generate`), and
  `content` never carries the tags.
- `think` is `true`, `false`, or a level (`"low"`, `"medium"`, `"high"`, which
  mean `true`): a boolean is read as `chat_template_kwargs.enable_thinking` and
  a level as `reasoning_effort`, so the same
  [Reasoning control](#reasoning-control-reasoning_effort-enable_thinking-think)
  rules and errors apply. Anything else is 400
  `think must be a boolean or "low", "medium" or "high"`.
- An empty `messages` (or none) on `/api/chat`, or an empty or missing
  `prompt` on `/api/generate`, loads the model and answers one JSON object
  with `done_reason: "load"`.
- `format` is `"json"` or a JSON schema object, read as `response_format`
  `{"type":"json_object"}` or `{"type":"json_schema","json_schema":{"name":"ollama_format","schema":<object>}}`,
  so the [Chat response format](#chat-response-format) rules and errors apply;
  `""` and `null` mean absent, and anything else is 400
  `format must be "json" or a JSON schema object`.
- Refused with 400 before admission: `images`,
  `raw`, `suffix`, `template`, `context`, `logprobs`, `top_logprobs`, and a
  message's `images`, when set to anything but their empty default; a `model`
  that is not a plain id. An ONNX or embedding model is 400 naming
  `/v1/chat/completions`, and an unknown model is 404.
- Errors are native: `{"error":"<text>"}` with the same status the OpenAI
  route would return, `busy` (503) included.

```bash
curl -N http://<console-ip>:11434/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm25-350m","messages":[{"role":"user","content":"Say hi"}]}'

curl -s http://<console-ip>:11434/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm25-350m","prompt":"Say hi","stream":false,"options":{"num_predict":32}}'
```

### Reasoning control (`reasoning_effort`, `enable_thinking`, `think`)

A chat request may turn reasoning off or on for that request only (#648), when
`/health` lists `reasoning_control`:

- `reasoning_effort` (OpenAI): `"none"` turns it off; `"low"`, `"medium"` and
  `"high"` turn it on. The level is not modelled: a model that reasons does so
  as its template does, whatever level is sent. Any other value (including
  `"minimal"`) or type is 400 `invalid_value`, `param: "reasoning_effort"`.
- `chat_template_kwargs.enable_thinking` (llama-server and vLLM spelling): a
  boolean. `chat_template_kwargs` must be an object whose only key is
  `enable_thinking`; another key is 400 rather than a template variable xllama
  would drop.
- Ollama `think` on `/api/chat` and `/api/generate` maps onto these (above).

`null` or an absent field leaves the model's own behaviour
(`capabilities.reasoning`). Both OpenAI fields at once must agree, or the
request is 400 `reasoning_effort and chat_template_kwargs.enable_thinking disagree`.

Which models honour a switch is `capabilities.reasoning_control` in
`/v1/models`, from one decision (`decide_reasoning`,
`include/xllama/reasoning_control.h`); a client reads it rather than keeping a
list. A value that restates what the model does is always accepted. A value that
changes it on a model with `reasoning_control: false` is 400 with
`code: "reasoning_control_unsupported"` and `param` naming the field: a model
that always reasons (its template has no off switch) cannot be turned off, and
a model without a thinking path cannot be turned on. All of this is checked
before compute admission.

The effective value is what both paths render: plain chat takes the
template's no-think prefill (off) or its thinking path (on, where a template
that opens `<think>` in the prompt is split as such), and a tool proposal
passes it as the template's `enable_thinking`. With reasoning on, the reply
carries it as `reasoning_content` (`thinking` on the native routes) and counts
it in `reasoning_tokens`, as for a model that reasons by default.

The catalogue Gemma 4 E2B IT checkpoint signals enabled reasoning with `<|think|>` in the system turn. Its generated `<|channel>thought` block is returned in the reasoning field in buffered and streamed replies. A model can answer a short question directly in either mode. The qualified GGUF is `gemma-4-E2B-it-Q3_K_S.gguf`; other Gemma checkpoints keep their existing capability response. [Pinned GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/blob/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-Q3_K_S.gguf).

### Reasoning budget (`reasoning_budget_tokens`)

A chat request may cap the tokens a model spends reasoning before it answers
(#680), when `/health` lists `reasoning_budget`. The field is llama-server's:
`reasoning_budget_tokens`, or its alias `thinking_budget_tokens` (both at once
must agree). It applies to plain chat and to a tool proposal, streamed or not.

- **Value.** An integer from 0 to 32768; `-1`, `null` or an absent field means no
  budget. Another value or type is 400 `invalid_value` naming the field.
- **Inside `max_tokens`.** The budget counts inside the reply limit
  (`max_completion_tokens` or `max_tokens`, default 512): the reasoning, the
  injected close and the answer all come out of it. A budget equal to or above
  the limit is 400 `invalid_value`, because nothing would be left for the
  answer. Size the limit as the budget plus room for the answer or the call:
  with a 512 budget, `max_tokens` 1024 leaves the answer at least 480 tokens.
- **When it runs out.** The decode loop counts the tokens generated inside
  `<think>`. When the count reaches the budget while the block is still open, it
  stops sampling and writes one line and the close tag itself:
  `\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>`
  (Qwen3's own wording). The model then generates the answer, or the tool call,
  from what is left of the limit. A budget of 0 closes the block at once. If the
  budget runs out while the model is writing its own `</think>` or a multi-byte
  character, the loop lets it finish (at most 8 tokens) rather than cut it.
- **Accounting.** The forced line and tag are reasoning tokens: they appear in
  `reasoning_content` and count in `usage.completion_tokens_details.reasoning_tokens`
  and in `completion_tokens`. `finish_reason` is `length` only when the whole
  limit is used, as without a budget.
- **Which models.** `capabilities.reasoning_budget` in `/v1/models`: a GGUF chat
  model that reasons in `<think>` tags, by default (`lfm25-8b-a1b`) or on
  request (`qwen3-1.7b` with `reasoning_effort` `"high"` or `enable_thinking`
  `true`). A budget on a model that does not reason, on the Gemma thought
  channel, on an ONNX model, or on a request that turns reasoning off is 400
  with `code: "reasoning_budget_unsupported"` and `param` naming the field.
  The value and the model are checked before compute admission; the room
  inside the reply limit and the backend are checked before the model loads,
  and the room again against the context a loaded model holds.
- **Ollama.** `/api/chat` and `/api/generate` have no budget option (Ollama
  defines none), so every spelling is 400 there; use `/v1/chat/completions`.

The rule lives in `include/xllama/reasoning_budget.h`; the request decision in
`decide_reasoning` (`include/xllama/reasoning_control.h`). The GUI applies the
same budget from Settings
([Using the app](using-the-app.md)).

```bash
curl -s http://<xbox-ip>:11434/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-1.7b","reasoning_effort":"high","reasoning_budget_tokens":512,
       "max_tokens":1024,"messages":[{"role":"user","content":"What is 17*23?"}]}'
```

### Model residency (`keep_alive`, `/api/ps`)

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

### Reduced context (`options.num_ctx`)

A chat request may load the model with a smaller context: `options.num_ctx` on
`/api/chat` and `/api/generate`, and the same object as an xllama extension on
`/v1/chat/completions` (other `options` keys are ignored there). It is a whole
number from 32 to the model's catalogue context (`catalogue_n_ctx`, the
`n_ctx` `/v1/models` reports while the model is not resident), checked before
compute admission (`validate_context_override`, `include/xllama/api_policy.h`).
It only reduces: there is no larger context than the catalogue's.

- **A different `n_ctx` reloads the model.** It is a different load
  (`same_load`, ADR 0007), so the hub releases the resident session and loads
  again. Two clients, or a client and the GUI, that alternate contexts reload
  each other on every request; the GUI's next turn loads its catalogue context
  again. Omitting `num_ctx` asks for the catalogue context.
- `/v1/models` `n_ctx` for the active model, and `/api/ps` `context_length`,
  report the loaded context, which can be the reduced one. The upper bound is
  the catalogue's, not that value; a request above it is 400 naming the limit.
- The reply limit is checked against the loaded context. Without one, a
  request gets 512 tokens, or half the context when it is 1024 or less
  (`default_max_tokens`). A context can be valid yet too small for the
  template, the prompt and the reply reserve: that request is 400
  `prompt too long`, as on any context.

### Model download (`POST /api/pull`)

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

### Model removal (`DELETE /api/delete`)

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

Discovery semantics: a model is **servable** when its `LocalState\models\<id>`
directory holds a base GGUF (any `*.gguf` except a bare runtime-LoRA
`adapter.gguf`; for a split model `<prefix>-NNNNN-of-MMMMM.gguf` the loader
opens shard 1, #883) or an ORT GenAI layout. A directory whose GGUF files are more than one model, or a split set with a shard missing, is not servable: discovery and the loader apply one rule (`pick_gguf`, `include/xllama/path_utils.h`), and a load names the files instead of picking one by name (#722) (`genai_config.json` / `model.onnx`) —
predicate `model_dir_files_ready` in `include/xllama/model_provision.h`
(host-tested). A model trained on this console is servable when its
`LocalState\trained\<id>\` is complete, and a trained LoRA adapter only while
its base's `models\<base>\` directory is. `local_model_servable`
(`include/xllama/trained_model.h`) is the one rule for the listing and for
every request that names a model. Any listed `id` is valid as the request `model`: the hub swaps
the process-wide resident Session when the requested model differs from the
loaded one (first request on a new model pays the load, and the GUI's KV-reuse
state is invalidated — see Model above).

Request body (subset): `model`, `messages[]`, optional `max_completion_tokens` /
`max_tokens` (default 512, less on a [reduced context](#reduced-context-optionsnum_ctx); the former wins — `max_tokens` is the deprecated OpenAI
alias), the sampling fields `temperature`, `top_p`, `top_k`, `repetition_penalty`
(or llama.cpp's spelling `repeat_penalty`, not both) and `seed`, and `stop` (string
or array of strings). A field of the wrong JSON type is `400` naming it, before
compute admission, and a `null` field counts as absent. Numbers are checked before the model loads, and a bad one is `400`
naming the field: the token count is a whole number from 1 to the catalogue `n_ctx`
minus 1, `temperature` is 0–2, `top_p` is 0–1, `top_k` is a whole number ≥ 0 (0
keeps every token), `repetition_penalty` is 0–2 (1 is no penalty, 0 drops the
stage), and `seed` is a whole number (a negative seed keeps the default,
llama.cpp's `-1`). An absent field takes the model's value, the `sampling` that
`/v1/models` reports ([Discovery](#discovery-health-and-v1models)); the seed's
default is `include/xllama/sampling.h`. On ORT GenAI models the same values go to its search options (`ort_sampling.h`),
whose repetition penalty covers the whole sequence rather than llama.cpp's last 64
tokens. `stream: true` answers with SSE; see the streaming
paragraph under [Protocol (v1)](#protocol-v1).

Besides `messages`, the token limits and the sampling numbers above, the server
validates these fields before compute admission, and a bad value is `400`:
`stream` (a boolean; `null` is `false`), `response_format` ([Chat response format](#chat-response-format)),
`stream_options` (only with `stream: true`; `include_usage` a boolean),
`reasoning_effort` and `chat_template_kwargs`
([Reasoning control](#reasoning-control-reasoning_effort-enable_thinking-think)),
`reasoning_budget_tokens` and `thinking_budget_tokens`
([Reasoning budget](#reasoning-budget-reasoning_budget_tokens)),
`options.num_ctx` ([Reduced context](#reduced-context-optionsnum_ctx)), and
`tools`, `functions` and `tool_choice` (below). The native Ollama routes refuse
any field or option they cannot apply
([Native Ollama](#native-ollama-generation-apichat-apigenerate)). On `/v1/chat/completions` the server accepts one choice (`n: 1`), `logprobs: false`,
`top_logprobs: 0`, `presence_penalty: 0` and `frequency_penalty: 0`.
Clients may omit these fields or send `null`. Other values and wrong JSON types
return HTTP 400 before admission or streaming, with `unsupported_openai_generation_field`
in `error.code` and the field name in `error.param`.
The proposed OpenAI-style `max_reasoning_tokens` is refused the same way for any
non-null value; the reasoning budget is `reasoning_budget_tokens`
([Reasoning budget](#reasoning-budget-reasoning_budget_tokens)).
`max_completion_tokens` bounds the whole reply, reasoning included.

Plain chat (no tool schema, `tools: []`, or `tool_choice` `"none"`) keeps
`ChatFormat::render_prompt` (`include/xllama/chat_prompt.h`). Roles are system,
developer, user, and assistant; `developer` (OpenAI's newer name for the system
role) is read as a system message, and several system or developer messages join
with a newline in order. Content is a string, null, or an array of
`{type:"text",text}` parts joined with no separator; any other part, an image
included, is `400` `unsupported message content`. Every message needs a string
`role`; `tool` and unknown roles are skipped, since plain chat has no turn for
them. The transcript must end on a user turn, else `400`. The parser is
`parse_plain_chat` (`include/xllama/tool_request.h`), with the same role and
content rules as a tool proposal. `chat_format_for(model)` selects the template
and its stops. Client `stop` values are added to those. When no system message
is sent, a default one is injected.

A non-empty `tools` array, or a legacy `functions` array on its own, is a proposal.
`functions` is translated into `tools`. Sending both is `400`
(`tools and functions cannot be combined`). `tool_choice` accepts `"auto"`,
`"none"`, `"required"`, and `{"type":"function","function":{"name":"..."}}`.
`"none"` stays on the plain path. A named choice offers only that function.
`"required"` and a named choice constrain the reply to start with the call (reasoning
first, for a thinking model): no text can come before it (`patches/0005`, #563). A reply
that reaches `max_tokens` before the call completes is `finish_reason` `length`.
Under `"required"` and a named choice the call is always to a tool the request
offered. Under `"auto"`, an LFM2/LFM2.5 model that calls a tool outside `tools`
gets that call back as it made it, rather than forced onto a declared tool or
dropped as text (`patches/0007`, #610): the client decides what to do with an
unknown name, as it would with any tool error.
`parallel_tool_calls: false` limits the reply to at most one tool call: the
template's grammar and parser are built with the flag off, and if the parser
still returns more than one complete call, only the first is sent. Absent,
`null` and `true` allow several calls in one reply. Any other type is `400`
`parallel_tool_calls must be a boolean`, with `error.code` `invalid_type` and
`error.param` `parallel_tool_calls`. A plain-chat request that carries the
field is accepted, and the field has no effect there. Native Ollama
`/api/chat` has no such field.
Whether the model reasons is decided as on plain chat (#655, #648): the
template's `enable_thinking` is the request's effective reasoning
(`decide_reasoning`, `reasoning_control.h`), which is `model_is_thinking(model)`
(`chat_prompt.h`, `capabilities.reasoning` in `/v1/models`) unless the request
switches it ([Reasoning control](#reasoning-control-reasoning_effort-enable_thinking-think)).
A Qwen3, MiniCPM5 or SmolLM3 model with reasoning off gets its template's empty
think block and answers or calls directly; a thinking model still reasons first.
A template without a thinking switch is unaffected.
Content may be a string, null, or an array of `{type:"text",text}` parts joined
with no separator. Anything else, including an image part, is `400`. A
`developer` message is a system message, as on plain chat. A `tool`
message requires `tool_call_id`. The last message must be `user` or `tool`.

A replayed transcript renders each assistant `tool_calls` entry before its `tool`
result. Some LFM2/LFM2.5 templates print only an assistant message's `content`
(llama.cpp's `LFM2.5-Instruct.jinja` and `LFM2-8B-A1B.jinja`, the `lfm2-2.6b`
GGUF), so for an LFM template whose source never names `tool_calls` xllama appends
the calls to that content in the model's own syntax (#664,
`src/bridge/tool_template.cpp`): `<|tool_call_start|>[name(arg=value, ...)]<|tool_call_end|>`.
A string value is single-quoted with `\\`, `\'`, `\n` and `\r` escaped, booleans
and null are `True`, `False` and `None`, and numbers, objects and arrays are JSON,
as the LFM2.5 GGUF templates that do render calls write them; the LFM2 parser
reads that text back to the same name and arguments. On these templates a call
whose `arguments` is not a JSON object is `400`
`tool call arguments must be a JSON object for this model`. Content that already
holds `<|tool_call_start|>` is left as sent. A template that renders `tool_calls`
itself (the `lfm25-*` GGUFs, Qwen, Llama) is unchanged.

xllama does not execute the tool, a shell, the filesystem, or the network. The
client does. One request is one generation, constrained by the template's grammar
(ADR 0005), with no hidden retry. The prompt and the parse go through the resident GGUF Jinja template
(`common_chat_templates_apply` / `common_chat_parse`). A proposal for an ONNX
model is rejected before the resident session is loaded or replaced. The API returns
`400` with `error.code` `tools_unsupported_for_model`, `error.param` `model`,
and a message beginning with `tools require a GGUF chat template`. A GGUF with no explicit chat template
returns `400` `model has no chat template`, and one that renders without the
schema returns `400` `model chat template does not render tools` (phi4-mini). That check compares the prompt rendered with and without `tools`, so replaying a call in the transcript does not trigger it. A template that raises on such a transcript (`gemma3-*`) returns `400` `model chat template failed: ...` instead. The server does not fall back to
`ChatFormat` with the schema pasted on. KV reuse stays off. Stops are the
template's additional stops plus the client's `stop`. The template's preserved tokens (LFM2's
`<|tool_call_start|>`, ...) are decoded as text so the parser sees them; every
other special token is still dropped.

xllama routes tool proposals through the GGUF template and parser. The
[catalogue's three SmolLM2 ONNX packages](../uwp/models/manifest.json) ship
without a declared chat template in the [release assets](https://github.com/gianlucamazza/xllama/releases/tag/models-v1). The original
[SmolLM2-1.7B-Instruct model](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct#function-calling)
documents function calling with a dedicated prompt and parser. The catalogue's
ONNX INT4 export remains unqualified for tool calling on Xbox.
The [ONNX Runtime GenAI C API documents guidance](https://onnxruntime.ai/docs/genai/api/c.html#ogageneratorparamssetguidance).
xllama's ONNX chat path uses plain chat formatting and its regular sampler.

`choices[0].message.tool_calls[]` is `{id, type:"function", function:{name, arguments}}`
with `arguments` a JSON string. Missing call ids become `call_1`, `call_2`, … in
parse order, counting only the empty ones. `content` is null only when there are
tool calls and no text. `finish_reason` is `tool_calls` when at least one call is
complete, even if generation hit the token cap. A call cut off by the cap is
omitted: `finish_reason` is `length` and `content` is the raw text. If the parser
rejects the output, the status is still 200 and `content` is the raw text with
`finish_reason` `stop` or `length`. `logprobs` stays null. Decision:
[ADR 0004](adr/0004-tool-proposals.md).

Measured on 1.6.0.1231 with the grammar (Series S, `temperature` 0, `max_tokens` 128,
one `get_weather` schema, named and `auto` choice; raw rows in
[api-tools-matrix-1231.json](audit/excellence/evidence/api-tools-matrix-1231.json),
before the grammar in
[api-tools-matrix-1210.json](audit/excellence/evidence/api-tools-matrix-1210.json)):

| Model                                                                                                                                                                                  | Result                                                                                                                                                                                   |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lfm25-230m`, `lfm25-350m`, `lfm25-1.2b-instruct`, `lfm2-2.6b`, `llama32-3b`, `minicpm5-1b` (rejected, [model matrix §F](model-matrix.md#f-survey-rejected--deferred-desk-2026-07-27)) | `tool_calls` `get_weather({"city":"Paris"})` for both choices                                                                                                                            |
| `qwen25-coder-0.5b`; `qwen25-coder-3b` (benchmark; model under a non-commercial research licence; not catalogued)                                                                      | Bare JSON instead of `<tool_call>` tags. The template's forced grammar allows text before the call, and the model never reaches the tag (still none at 512 tokens), so the reply is text |
| lfm25-1.2b-thinking (retired 2026-12-02)                                                                                                                                               | Still reasoning at the 128-token cap (`length`); needs a larger `max_tokens`                                                                                                             |
| `gemma3-270m`, `gemma3-1b` (rejected, [model matrix §F](model-matrix.md#f-survey-rejected--deferred-desk-2026-07-27)), phi4-mini (retired 2026-12-01)                                  | `400` `model chat template does not render tools`                                                                                                                                        |

`granite42-3b`, measured later with `validate-api.sh tools` on 1.12.0.3248 (named choice only), proposes `get_weather({"city":"Paris"})`, answers the tool result, and passes the SSE and limit checks ([receipt](../bench/results/2026-12-01-granite42-v080/tools-api.txt)).

Generation follows the template's own grammar ([ADR 0005](adr/0005-tool-proposal-grammar.md)):
lazy for `auto` (free text until the template's call marker, then only the call
and end-of-generation), full for `required` or a named function. On the ten
requests whose call was identical with and without it, total latency moved from
25.8 s to 25.9 s (+0.4%, within run-to-run noise).

**Context budget.** Plain chat is fitted with `xllama::fit_prompt`
(`include/xllama/prompt_budget.h`) and the model's own tokenizer: the **oldest**
turns are dropped until the prompt plus the reply reservation fits, and the
trailing user message is never dropped. The reservation includes one decode slot
and the larger of the requested reply and the reply floor. The floor is 250
tokens or half the loaded context, whichever is smaller. An explicit reply
limit that does not fit the protected prompt returns `400`.
A LAN tool proposal uses `fit_tool_template` in the same header, the same tokenizer,
and the same reserve. It never drops the tool schema or the final user or tool
message, and it drops an assistant message that carries `tool_calls` together
with the tool results that follow it. The selected render supplies the prompt,
grammar, stop sequences and preserved tokens together. Trimming can skip a
suffix that the template rejects. Dropped messages are
logged. When the protected tail still does not fit, the request is `400`. Plain chat says
the final user message needs the three numbers. On short contexts it also shows
the effective reserve when the floor raises it above the requested reply. A proposal keeps
`prompt too long: the request needs X tokens plus Y for the reply, but n_ctx is Z`
(Y is `n_predict`) and reports the effective reply reserve. On overflow, the server can also report the token count of
the retained transcript rendered without tools and how many tokens the tool
definitions add. The body has `error.type` `xllama_error` and `error.code`
`context_length_exceeded`. With both measurements available, `error.param`
is `tools` if only the added tokens exceed the input budget, or `messages` if
only the no-tools prompt exceeds it. The parameter is omitted when neither or
both components independently exceed the budget, the reply reserve exceeds
the context, or the baseline is unavailable.

Framing is exact ([ADR 0006](adr/0006-http-framing.md)). `Content-Length` must
be one plain decimal (repeats must agree), else `400`; any `Transfer-Encoding`
gets `411` (OpenAI SDKs send Content-Length). A body over 8 MiB is `413`, a head
over 64 KiB is `431`, and a body shorter than declared is `400` with nothing
dispatched. The head must arrive within 10 s and the body within 15 s, else `408`. Malformed JSON / wrong-typed fields get `400`, never
a dropped connection.

The reply follows the OpenAI shape: `id` (unique `chatcmpl-…`), `object: chat.completion`,
`created`, `model`, `choices[0]` (`message`, `finish_reason` — `length` only when the token
cap is hit, else `stop`; and `logprobs: null`, omitting which breaks openai-python/LangChain
Pydantic validation), and a `usage` block from `InferenceResult`: `prompt_tokens` is the prompt's length
(`n_prompt`), not the tokens prefilled after a KV prefix reuse (`n_p_eval`), and
`completion_tokens` is `n_eval`. `prompt_tokens_details.cached_tokens` (#595)
is the part of `prompt_tokens` the session did not prefill because its resident
KV already held it (#170a prefix reuse): `n_prompt - n_p_eval`, llama-server's
`timings.cache_n`. A GGUF session reuses a matching prefix on every path, tool
proposals included; an ONNX session prefills the whole prompt, so it is `0`.
`completion_tokens_details.reasoning_tokens`
(#585) is the part of `completion_tokens` generated inside the reasoning, tags
included: a token counts when any of its text lies in a block the splitter
below returns as `reasoning_content`, or in the reasoning a tool template's
parser extracted; a token that renders no text is not counted. It is always
present, `0` for a model that does not reason (OpenAI's shape). A `length` finish with `reasoning_tokens == completion_tokens`
ran out of tokens while reasoning; with fewer, the answer itself was cut off.

**Prefix reuse for clients.** Every request is a full prompt; the session keeps
the longest token prefix it shares with its resident KV and prefills the rest.
A client that sends the history unchanged (append-only: the previous request,
the assistant reply, the new turn) pays only for the new turn and the reply's
re-rendered tail. Text the client does not echo byte for byte costs one
re-prefill from that point: a `<think>` block stripped from the reply, tool
calls the template re-renders differently, or an edited earlier turn.
`cached_tokens` shows what was reused.

`stream: true` answers with Server-Sent Events instead of one JSON body: one
`chat.completion.chunk` per token piece (`choices[0].delta.content`), a final chunk carrying
`finish_reason` and `usage`, then `data: [DONE]`. The response is `Content-Type:
text/event-stream` over chunked transfer (no `Content-Length`) and the socket closes at the
end. Plain chat emits raw token pieces using `GenerateParams::on_token`. The writer
holds back any suffix that could still complete a stop sequence and drops the match.
By default xllama keeps the finish chunk with usage. With
`"stream_options":{"include_usage":true}`, every choice chunk has `"usage":null`
and a separate final chunk with `"choices":[]` carries the totals before
`[DONE]`, for plain chat and tool proposals. Explicit `false` omits usage.
An interrupted stream may end before the totals arrive. A non-null options
object requires `stream:true`; `include_usage`, when present, must be a boolean, and
other keys such as `include_obfuscation` are ignored. The option is checked before compute admission, so a malformed one is a 400 even while another job holds the console.

A GGUF decode failure returns HTTP 500 for a non-streamed chat or generation. After the OpenAI streaming head, a failure travels as an `{"error":{...}}` event. Earlier token deltas can already be visible. The server skips the finish choice and usage summary and ends the stream with `[DONE]` if the socket is writable. Native Ollama chat and generate use an `{"error":"..."}` body for HTTP errors. A native stream ends with that NDJSON error line and omits the successful `done:true` object.

A stream that has written nothing for 5 s (`kSseKeepaliveInterval`), as during a
long prefill, gets an SSE comment line, `: keepalive` (#581). Clients skip
comments. The write is how the server notices a client that left: a failed
write sets the request's abort flag, which ends the prefill inside its batch
(#580) and releases the session and the compute permit. `xllama.log` then has
`session generate: aborted (client disconnected)`. The `[llama]` line before
it (`failed to compute graph, compute status: 1`)
is llama.cpp reporting that requested abort, not a backend failure (#826;
[sdk/inference.md](sdk/inference.md#gguf-decode-outcomes)). With TCP the first
write after the peer closed usually still succeeds, so a disconnect is seen
within about two intervals. `validate-api.sh disconnect` measures it, and
requires that log line, for plain
chat and for a streamed tool proposal, against `kClientGoneRecoveryLimit`
(`include/xllama/sse.h`, 30 s: 6 keepalive intervals) against a measured
8-10 s on the console. The LAN harnesses read that limit and the default port
from the headers through `scripts/lan_api_defaults.py`.

**Reasoning (#564).** For a thinking model (`capabilities.reasoning` in
`/v1/models`), the `<think>…</think>` block is returned apart from the answer,
as llama-server's `--reasoning-format deepseek`, vLLM's reasoning parsers and
the DeepSeek API do:

- JSON replies carry it in `message.reasoning_content`, absent when the model
  wrote none.
- SSE carries it in `delta.reasoning_content` chunks, with `delta.content` for
  the answer.
- A tool proposal's message carries it in both shapes, beside `tool_calls`.

`content` never contains the tags. One splitter (`thinking_split.h`) decides
for every path and for the GUI, which shows the content and keeps the reasoning
out of the chat history. A reply cut off mid-thought has an empty `content`
and the reasoning so far. Other models' text is returned unchanged, including
a literal `<think>`. Whether to keep `reasoning_content` in the next request's
history is the client's choice; xllama renders past assistant turns through the
template as sent.

A tool proposal with `stream: true` opens the stream once the request checks
pass, before generation. The SSE head and the assistant role go out first, and
the keepalive above covers the prefill (#594). It then buffers generation,
applies the GGUF template parser, and sends a delta with the assembled content
and any indexed `delta.tool_calls[]`, the finish chunk, usage according to the selected stream options, and
`data: [DONE]`. The same raw-text fallback as the JSON path applies when parsing
fails or a tool call is cut off. Request errors are found before the head and
keep the normal HTTP JSON error response:

- bad JSON;
- an unknown model;
- `tools` + `functions`;
- a template that fails to render;
- a prompt too long.

A failure in generation or parsing comes after the head, so it travels as an
`{"error":{...}}` event, as on plain chat. Before 1.10.0 it was an HTTP `500`.

Measured for plain chat on
Series S (2026-10-16, `lfm25-1.2b-instruct`, 52-token reply): first byte at 11 ms against
1.90 s for the same completion without `stream`, both 1.90 s in total.

### Chat response format

`GET /health` lists the accepted types in `response_formats`. A build with
llama.cpp lists `["text","json_object","json_schema"]`; one without lists
`["text"]`. Earlier packages accept only text.
Checked on Series S in [`2026-12-09-api-dictation-markdown-series-s`](../bench/results/2026-12-09-api-dictation-markdown-series-s/README.md).

- **Text:** omit `response_format`, send `null` (OpenAI's "not given") or send
  `{"type":"text"}`.
- **`{"type":"json_object"}`:** the reply is one JSON object.
- **`{"type":"json_schema","json_schema":{"name":…,"schema":{…},"strict":…}}`:**
  the reply follows `schema`, which is required and must be an object. `name`
  (a string) and `strict` (a boolean) are optional, and `strict` does not change
  enforcement. Other keys of `json_schema` are ignored.

The output is constrained by a grammar derived from the schema: llama.cpp's
`json_schema_to_grammar` at the pin, used as is
([grammar notes](https://github.com/ggml-org/llama.cpp/blob/8642541/grammars/README.md)),
applied from the first token of the reply. Keywords the converter does not
support are not enforced; an unsupported `pattern`, for example, accepts any
string. The schema is not put into the prompt, so say in the messages what the
JSON should contain. The reply is the JSON text in `content`, streamed or not.
With a `max_tokens` cap the reply can end with `finish_reason: "length"` and
incomplete JSON, and a client `stop` can cut it too. Check `finish_reason` before
parsing.

Errors, all HTTP 400 before compute admission, model lookup and the SSE response
head, except the backend check, which comes before the model loads:

| Case                                                                                                                   | `error.code`                            | `error.param`                                                     |
| ---------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | ----------------------------------------------------------------- |
| Another `type`, a non-object, or an extra member next to `type` (`text`, `json_object`)                                | `unsupported_response_format`           | `response_format`                                                 |
| `json_schema` without a `json_schema` object or without a `schema` object; `name` not a string; `strict` not a boolean | `invalid_value`                         | `response_format.json_schema`, `….schema`, `….name` or `….strict` |
| A schema the converter refuses (the message is the converter's)                                                        | `invalid_json_schema`                   | `response_format`                                                 |
| Combined with a tool proposal (`response_format json_object/json_schema cannot be combined with tools`)                | `unsupported_response_format`           | `response_format`                                                 |
| The request turns reasoning on, or sets a reasoning budget (`structured output needs reasoning off`)                   | `unsupported_response_format`           | `response_format`                                                 |
| A model that always reasons first (`model '<id>' always reasons first; structured output is not available for it`)     | `unsupported_response_format`           | `response_format`                                                 |
| An ONNX model: no grammar sampler                                                                                      | `response_format_unsupported_for_model` | `model`                                                           |

`tool_choice: "none"` and `tools: []` are plain chat, so a JSON format applies
there. A model whose reasoning a request can switch is answered with reasoning
off. `/v1/models` reports `capabilities.response_format` per model. The decision
is `decide_response_format` (`include/xllama/api_policy.h`); the conversion and
the reasoning rule are in `include/xllama/response_format.h`. The JSON body is
checked first (`invalid JSON body`).

For a live response-format check, keep the app in the foreground, install
`openai==3.60.0` in a host Python environment and run
`python scripts/validate-api-response-format.py http://<console-ip>:11434/v1 lfm25-350m`.
The SDK checks default and explicit-text chat, `json_object` and `json_schema`
replies (non-streamed and streamed: `finish_reason` `stop`, the content parses,
the schema's required keys are present), and the HTTP 400 code and parameter for
malformed formats, an unconvertible schema and unsupported generation fields.

### Embeddings (`/api/embed`, `/api/embeddings`, `/v1/embeddings`)

Embedding requests use the same resident `Session` and single-slot mutex as chat. Inputs in
a batch are encoded serially, preserving order and avoiding a second model or a large
multi-sequence activation allocation. The supported inference path is GGUF via llama.cpp;
ORT GenAI sessions and ranking-only models return an explicit unsupported error. Use an
embedding model already present in `LocalState\models\<id>` or download one from the
built-in model list with `/api/pull`.

`/api/embed` accepts `input` as a string or string array (up to 128 items), optional `truncate` (default true),
`dimensions`, and an Ollama `options` object. `options.num_ctx` can lower the configured
context and may recreate the resident session when it differs from the active context; it
cannot exceed xllama's configured model limit. Omitting it restores the catalogue context,
even after a previous request lowered that context. Other sampling options have no
meaning for embeddings and are ignored. The response follows Ollama's model/embeddings and
duration/token-count fields. `/api/embeddings` adapts the legacy `prompt` string to an
`embedding` response. `/v1/embeddings` accepts the same scalar or batch `input` and returns
OpenAI `data[]`, indices, and token usage; `base64` serializes little-endian float32 values.
All returned vectors are L2-normalized after optional dimension truncation. Context overflow
with `truncate:false`, empty inputs, impossible dimensions, and unsupported backend/model
combinations return errors.

```bash
curl -s http://<ip-xbox>:11434/api/embed \
  -H 'Content-Type: application/json' \
  -d '{"model":"embed-bge-m3","input":["first document","second document"]}'

curl -s http://<ip-xbox>:11434/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"embed-nomic-v2-moe","input":"search_query: find relevant documents","encoding_format":"base64"}'
```

**Available embedding models** (catalogue ids, LAN API only):

- **embed-bge-m3**: BAAI/bge-m3 (Q8_0, 1024 dim, 8192 ctx). Dense retrieval, no required prefix. Not Matryoshka — `dimensions` must be 0 or 1024.
- **embed-nomic-v2-moe**: nomic-ai/nomic-embed-text-v2-moe (Q8_0, 768 dim, 512 ctx). Client must prepend `search_query:` or `search_document:` to inputs.
- **embed-gemma2**: google/embeddinggemma-2, text only (ggml-org Q8_0 GGUF, 768 dim, 512 ctx). Client should use the card's task prompts: `task: search result | query: …` for queries and `title: … | text: …` for documents (`title: none` without a title).

Qwen3-Embedding-4B Q4_K_M is not in the catalogue: its Release embedding smoke peaked at 4411 MiB, above the host gate (the product peak gate, [uwp-constraints.md](uwp-constraints.md) §14b). `embed-bge-m3` and `embed-nomic-v2-moe` pass host Release smoke and the Series S contract check.
BGE-M3 (`embed-bge-m3`) and Nomic Embed Text v2 MoE (`embed-nomic-v2-moe`)
passed the Series S contract check. Their host retrieval quality was measured
on 2026-12-02; Series S throughput is not yet measured.
EmbeddingGemma 2 (`embed-gemma2`) passed a Series S console bench on 2026-12-02
(peak, host parity, a retrieval spot check, restarts), not yet the
`validate-api.sh embed` contract run.
[Catalogue status](model-matrix.md#g-embedding-api-catalogue-host-and-series-s-validated) owns
the current validation evidence.

**Ollama name aliases**: The API also accepts `bge-m3` and `nomic-embed-text-v2-moe`. The `qwen3-embedding:4b` alias is reserved for a future catalogue entry.

**Model swap**: Embedding requests share the single-slot `session_hub()` with chat. An embedding call that names a different model swaps the resident chat model out. The next chat turn will prefill cleanly (KV is cleared on swap).

**Dimensions**: `dimensions=0` (the default) returns the model's native width. The catalogue BGE-M3 API accepts only 0 or 1024; other widths return 400. Nomic v2 MoE accepts reduced widths from 1 through 768 and re-normalizes the retained prefix. This API width policy is distinct from the generic SDK normalization helper.

**Context limits**: Each model opens at its catalogue `n_ctx` (BGE-M3: 8192, Nomic MoE: 512). The `options.num_ctx` field cannot exceed that limit or go below 32. The effective input limit is the smaller of the context and the logical embedding batch
(default 2048 tokens): **BGE-M3 accepts at most 2048 tokens**, including tokenizer
special tokens, despite its 8192-token catalogue context; Nomic accepts at most 512.
A smaller `options.num_ctx` reduces this limit; an omitted value restores the
catalogue context after an earlier small-context request. Non-causal sequences
run in one physical microbatch. Inputs beyond
that limit are truncated when `truncate=true` (default), or rejected with 400 when
`truncate=false`.

Embedding models retain their own pooling behavior from GGUF metadata. The API does not inject task prefixes automatically: clients must prepend the appropriate instruction strings themselves. Models can be downloaded only from the built-in model list; full Ollama model-management parity is not implemented: `/api/show` reports
what [Ollama connection checks](#ollama-connection-checks-apiversion-apishow)
lists, and `/api/create`, `/api/copy` and `/api/push` are not served.

### Preferences (`POST /v1/preferences`)

Same validation as the UI **rate** op. Appends one JSONL line to
`LocalState\training\samples.jsonl`, marked `"origin":"lan"`.

A sample sent here is whatever its sender wrote, including the `correction` text
a model would be trained on, and the route has no authentication. So **Train on
my feedback** leaves LAN samples out unless the user turns on **Also train on
samples sent over the LAN API** in Settings; no LAN route can change that
setting. A sample is stored either way. A line with no `origin` (saved before
origins were recorded) is treated as a LAN sample.

```bash
curl -s http://<ip-xbox>:11434/v1/preferences \
  -H 'Content-Type: application/json' \
  -d '{"label":"like","messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":"hello"}
      ]}'
# → {"ok":true,"label":"like","path":"training/samples.jsonl"}
```

`label` ∈ `like|dislike|correction|implicit`. For `correction`, optional
`preferred_assistant` string. Invalid label or empty messages → `400`.

### Training status (`GET /v1/training/status`)

Read-only snapshot of on-device train progress (headless or in-app):

```bash
curl -s http://<ip-xbox>:11434/v1/training/status
# → {"state":"idle"|"running"|"ok"|"fail","usable_samples":N,
#    "samples":{"gui":G,"lan":L},"lan_samples_used":false, ...}
```

`samples` counts the lines training can use (a label other than `dislike`) by
origin: `gui` for the pad, `lan` for `POST /v1/preferences` and for lines with no
recorded origin. `lan_samples_used` is the Settings choice, and `usable_samples`
is what the next in-app run would take: `gui`, plus `lan` only when
`lan_samples_used` is true.

Optional fields: `result_done`, `progress` (object from
`training/progress.json`), `result` (parsed
`training/out/personalized/result.json` when present), and `model`: the trained model the
last run published (each run publishes its own id, #1076; `training/outcome.json`
names it), while it is still on the console, as `id`, `display`, `base`
(catalogue id or `null`), `base_source`, `created` and `samples`. Does **not** start a job — use Settings / autopilot `start_train`
for that.

`progress` has `stage` (`prepare`, `retention_base`, `train`, `retention_check`,
`export_adapter`, `evaluate`), `epoch`, `epochs`, `ibatch`, `ibatch_max`, `loss`,
`fraction` (share of the whole run that is done, 0 to 1, never decreasing along
a run) and `elapsed_s` (seconds since the run started, as of the last progress
event).

After an in-app run, `outcome` is one of `published`, `retention_rejected`,
`cancelled`, `publish_failed`, `failed`, and `outcome_message` is the sentence
the app showed. Both are absent while a run is in progress and after a headless
`train.flag` run, which publishes nothing.

When the retention gate ran, `result` carries `retention_loss_base` and
`retention_loss_trained` (nats per token). A run the gate refused has
`state: "fail"` and a `result.error` that starts with `retention:`; nothing was
published. Mechanism: [training-architecture.md §10](training-architecture.md).
`result.stages` then lists `retention_base` before `train` and
`retention_check` after it. `result.aborted` is `true` when the user cancelled
the run; `state` is `"fail"` then too, and nothing was published.

`result.dataset` says what the run read and trained on: `sha256` and `bytes`
of the samples file as the run read it (once, before training), then
`samples_read`, `skipped_dislike`, `skipped_origin` (not rated on the pad, when
LAN samples are off), `duplicates_dropped`, `refused_control_tokens` (a message
that tokenizes to a control token of the model, such as a typed `<|im_end|>`),
`samples_used`, `samples_heldout` and `tokens`. `result.heldout` has the
held-out learning reading (`loss_base`, `loss_by_epoch`, `loss_trained`,
`best_epoch`, `epochs_run`), all zero and empty when the job held no sample out
(the in-app flow does not yet); a run its learning gate refused has a
`result.error` that starts with `learning:`.

### Images (`POST /v1/images/generations`)

In-process SD-Turbo with the same contract as the Image dialog
(`include/xllama/diffusion/request.h`): `steps` clamped to 1–4, `seed` any
uint32 (above it clamps; a negative seed keeps 42). The same seed reproduces the
same image from the dialog, the API and autopilot.
Shares process-wide compute admission with chat → `503` when busy.

```bash
curl -s http://<ip-xbox>:11434/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a red sports car on a mountain road","steps":1,"seed":42}'
# → {"created":…,"data":[{"b64_json":"…","path":"diffuse-out.png"}]}
```

Requires `sd-turbo-fp16` provisioned (auto-download on first UI Generate still
applies when the user opens Image; the API does not download the model for you).

### Audio transcriptions (`POST /v1/audio/transcriptions`)

[ADR 0016](adr/0016-speech-to-text.md), #555. A build serves it when
`/health` reports `capabilities.transcriptions: true`; a build without it
answers 404 like any unknown path.

It is the OpenAI subset below. The model is a catalogue id with role
`transcription`: `whisper-base-cpu-fp32` on the console CPU, or
`whisper-small-dml-fp16` on the GPU, which is the one inside the error bar
for Italian ([model matrix](model-matrix.md)). Provision it with
`POST /api/pull`; the pull ends at the download, and each transcription loads
the model and frees it.

| Field             | Rule                                                                                                                                                                                                  |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `file`            | Required. WAV: PCM 8/16/24/32-bit or 32-bit float, 1–8 channels, 8–192 kHz. Converted to 16 kHz mono on the console. Send 16 kHz mono PCM16 (30 s ≈ 0.96 MB) to save upload and work.                 |
| `model`           | Required. A `/v1/models` id with `role: "transcription"`.                                                                                                                                             |
| `language`        | Required. One of the 99 language codes of the multilingual Whisper tokenizer (`asr::whisper_languages()`): ISO 639-1 codes plus Whisper's `haw` and `jw` (Javanese). There is no auto-detection.      |
| `prompt`          | Optional vocabulary hint, passed as Whisper's previous-text prompt. No special tokens (`<\|…\|>`). Only its last 223 tokens are used (Whisper's previous-text window), as Whisper's own decoder does. |
| `response_format` | `json` (default, `{"text":"…"}`) or `text` (`text/plain`). `verbose_json`, `srt` and `vtt` are 400 `unsupported_response_format`.                                                                     |
| `temperature`     | Accepted and ignored: decoding is greedy.                                                                                                                                                             |
| `stream`          | Not supported in this version (400 when true). A later version uses OpenAI's `transcript.text.delta` / `transcript.text.done` events.                                                                 |

The request is `multipart/form-data`. Errors use the envelope every
OpenAI-compatible route uses, `{"error":{"message":…,"type":"xllama_error"}}`,
with `code` and `param` where the table lists them. Two codes are new on this
route (`audio_too_long`, `unsupported_audio_format`); the others are the ones
chat already sends.

| Status | Body                                                          | When                                                                                                                                                                     |
| ------ | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 400    | `code: audio_too_long` (new)                                  | More than 30 s of audio (one Whisper window; no long-form chunking)                                                                                                      |
| 400    | `code: invalid_value`, `param`: the field                     | Missing `file`, `model` or `language`; a `language` that is not a Whisper language code; a `prompt` holding a special token; `stream: true`                              |
| 400    | message naming the route, as for chat                         | The model is downloaded but its catalogue role is not `transcription`                                                                                                    |
| 400    | `code: unsupported_response_format`, `param: response_format` | `verbose_json`, `srt`, `vtt`                                                                                                                                             |
| 404    | message only, as for chat                                     | The model is not downloaded                                                                                                                                              |
| 413    | from the HTTP layer, as for every route                       | Body over 8 MiB (`kHttpMaxBody`)                                                                                                                                         |
| 415    | `code: unsupported_audio_format` (new)                        | Not a supported WAV; the message names the problem                                                                                                                       |
| 503    | message `busy`, as for chat                                   | The compute permit is held ([Concurrency](#concurrency))                                                                                                                 |
| 503    | `code: transcription_timeout`                                 | The run passed its 60 s budget (`asr::kTranscribeBudget`) and was ended (#1059); retry. A LocalState `asr_budget_ms.txt` (1–60000) shortens it, for a console check only |

The body cap is the server's existing 8 MiB. It fits 30 s of PCM16 up to
48 kHz stereo (5.76 MB); 30 s of 16 kHz mono PCM16 is 0.96 MB. Deeper or
wider formats reach 413 within 30 s: 48 kHz stereo is 8.64 MB at 24-bit and
11.5 MB as 32-bit float.

The `text` of a reply has no leading or trailing whitespace (Whisper's first
token carries a space, which the server removes).

A model with another role is 400, not 404, because chat answers that case the
same way: the model exists, the route is wrong. `language` is required because
there is no auto-detection and no console speech-language setting yet; when
console dictation adds that setting, omitting `language` may fall back to it
(an additive change, announced by this section).

**Silence is empty text, not an error.** Audio with no speech-level energy is
not given to the model, because Whisper invents text on silence. The reply is
`{"text":""}` for `json` and an empty `text/plain` body for `text`.

Transcription shares the compute permit with chat. It may release the
resident chat model when the two do not fit together; the next chat request
then reloads it. The audio is held in memory only: it is not written to the
console, chat history or logs. Like prompts, it crosses the LAN as plain
HTTP, so the trusted-LAN rule above applies.

```bash
curl -s http://<ip-xbox>:11434/v1/audio/transcriptions \
  -F model=whisper-small-dml-fp16 -F language=it -F file=@clip-16k.wav
# → {"text":"…"}
```

### Rerank (`POST /v1/rerank`)

#558. A build serves it when `/health` reports `capabilities.rerank: true`
(builds with llama.cpp); a build without it answers 404 like any unknown path.
The model is a `/v1/models` id with `role: "rerank"` and
`capabilities.rerank: true`: a cross-encoder GGUF that llama.cpp scores with
rank pooling. The catalogue reranker is `rerank-bge-v2-m3` (BGE Reranker v2
m3, Q8_0, multilingual, pair limit 2048 tokens), measured on Series S
([model matrix](model-matrix.md#g4-rerank-catalogue-558)). Provision it with
`POST /api/pull`; the pull ends at the download.

The request and the reply follow the shape llama-server, Jina and Cohere
share, so their clients need no adapter:

| Field              | Rule                                                                                                           |
| ------------------ | -------------------------------------------------------------------------------------------------------------- |
| `model`            | Required. A `/v1/models` id with `role: "rerank"`.                                                             |
| `query`            | Required. A non-empty string.                                                                                  |
| `documents`        | Required. A non-empty array of non-empty strings, at most 128 (`kRerankMaxDocuments`). Objects are refused.    |
| `top_n`            | Optional positive integer: how many results to return. Absent or `null` returns every document.                |
| `return_documents` | Optional boolean, default `false`: each result echoes its document as `"document":{"text":…}`.                 |
| `truncate`         | Optional boolean, default `true`: a pair over the limit loses the end of its document. `false` makes it a 400. |

```json
{
  "object": "list",
  "model": "rerank-bge-v2-m3",
  "results": [
    { "index": 1, "relevance_score": 7.84 },
    { "index": 0, "relevance_score": -3.12 }
  ],
  "usage": { "prompt_tokens": 61, "total_tokens": 61 }
}
```

- **Order.** `results` is ordered by `relevance_score`, highest first; equal
  scores keep request order. `index` is the document's position in the request.
- **Score.** `relevance_score` is the model's **raw logit**, not a
  probability, exactly as llama-server returns it. Compare scores within one
  model; apply a sigmoid on the client for a 0–1 value
  (`FlagReranker(normalize=True)` does that). The raw value is what the host
  parity check compares, and a sigmoid hides differences among the irrelevant
  documents.
- **Pair layout.** Each document is scored with the query in one forward pass,
  laid out as llama-server lays it out from the GGUF's vocabulary flags:
  `[BOS] query [EOS] [SEP] document [EOS]`. For bge-reranker-v2-m3 that is
  `<s> query </s></s> document </s>`, the reference tokenizer's pair encoding
  (`include/xllama/rerank.h`).
- **Pair limit.** A pair must fit in one physical micro-batch, because the
  model is non-causal: at most the smaller of the model's `n_ctx` and the
  logical batch (2048 tokens), special tokens included. With `truncate: true`
  the end of the document is dropped and the closing special kept; the query
  is never cut. A query that leaves no room for one document token is a 400
  either way.
- **Usage.** `prompt_tokens` counts every token scored, special tokens
  included.

Errors use the OpenAI envelope, as transcription does:

| Status | Body                                      | When                                                                                                                   |
| ------ | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| 400    | `code: invalid_value`, `param`: the field | Not a JSON object; a missing or empty `model` or `query`; a bad `documents`, `top_n`, `return_documents` or `truncate` |
| 400    | `code: invalid_value`, `param: documents` | A pair over the limit with `truncate: false`, or a query too long for one document token                               |
| 400    | message naming the route, `param: model`  | The model is downloaded but its catalogue role is not `rerank`                                                         |
| 400    | memory refusal, as for chat               | The reranker does not fit in memory even with the chat model released                                                  |
| 404    | message only, as for chat                 | The model is not downloaded                                                                                            |
| 503    | message `busy`, as for chat               | The compute permit is held ([Concurrency](#concurrency))                                                               |

**A rerank is a transient job.** Each request loads the reranker, scores the
pairs and frees it; nothing stays resident. It loads beside the resident chat
model when the catalogue `headroom_mb` of the reranker fits under the App
memory limit, and otherwise releases the chat model first, as a transcription
does (`include/xllama/transient_job.h`). An entry without `headroom_mb`
always releases it. `/api/pull` of a reranker ends at the download. Like
embeddings, documents cross the LAN as plain HTTP.

```bash
curl -s http://<ip-xbox>:11434/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"model":"rerank-bge-v2-m3","query":"what is a giant panda?","documents":["The giant panda is a bear endemic to China.","Pandas is a Python library."],"top_n":1}'
```

## Concurrency

`Session::generate()` is single-slot / non-concurrent. `ConnectionReceived`
only queues a bounded thread-pool work item (`kApiMaxInFlightConnections` in
[api_connection.h](../include/xllama/api_connection.h)); serving the socket
inline would hide the permit from every later LAN request until the current
reply ends. Compute requests first acquire the process-wide RAII permit in
[ADR 0008](adr/0008-process-compute-admission.md), then acquire
`session_hub().mtx` with `try_lock`. A request arriving while another request,
GUI turn, image generation, or device training holds the permit waits for it,
up to `kApiBusyWaitMs` (15 s), before any response head is written, so a
streamed reply opens only once the request is admitted. At most
`kApiBusyMaxWaiters` (3) requests wait at once; a waiter keeps its connection
slot, and the cap leaves slots for `/health` and probes. A request admitted
after waiting is a normal 200. A request past the cap, or still waiting when
the budget runs out, gets **HTTP 503** `{"error":{"message":"busy"}}` for
OpenAI-compatible routes and `{"error":"busy"}` for native Ollama generation
and embedding routes, with `Retry-After: 15` (`kApiBusyRetryAfterSeconds`).
A held session mutex, `/api/ps` while a turn holds the session, a full
connection gate and a non-streamed pull's load step give the same busy reply
and header; a streamed pull reports busy as an NDJSON error record, with no
header. `server stopped` and `out of memory` 503s carry no `Retry-After`. The
`busy` counter rises once per final 503. There is no queue: after a release,
the next waiter to poll wins. A GUI turn that finds the permit held is still
refused at once; only API requests wait. The constants are design limits set
in the [ADR 0008 amendment](adr/0008-process-compute-admission.md). The slot covers the
whole process, including a streamed `/v1/chat/completions` reply (the permit
stays held until the last SSE event, and is released if the client
disconnects mid-stream). Buffered chat and embedding replies release the session mutex and compute permit once their reply has been prepared, including on a failed request. The connection slot stays occupied until delivery finishes. Native `/api/embed`, `/api/embeddings`,
and `/api/pull` errors always expose a non-empty string in `error`;
`/v1/embeddings` exposes an error object with `message` and `type`. One
exception: while the session **pre-load** is active (right after a model becomes
Ready), API compute admission waits — bounded, ≤15 s, only while
`hub.preloading` is set — instead of bouncing the client's very first request.
Stopping the endpoint closes the listener only; the Session is hub-owned and is
NOT released (the chat UI may be using it). A `keep_alive` lease on an
API-loaded session still runs ([Model residency](#model-residency-keep_alive-apips)).

From a LAN host (console address is `XBOX_IP` / `API_PORT`, never hardcoded):

```bash
source ~/.config/xllama/xbox-env
# (b) a streamed reply longer than the wait: second request is 503 with
#     Retry-After, stream ends [DONE]. The stream uses ADMISSION_MODEL
#     (default llama32-3b): max_tokens fits the 2048 context, so only a slow
#     model outlasts the wait.
./scripts/validate-api.sh admission
# (a) while a GUI turn is generating, the same URL waits, then is 200 if the
#     turn ends within 15 s, else 503 with Retry-After:
curl -sS -o /tmp/xllama-gui-busy.json -w '%{http_code}\n' \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL:-lfm25-350m}\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":8}" \
  "http://${XBOX_IP}:${API_PORT:-11434}/v1/chat/completions"
```

## Not in scope / do not do

- No `internetClientServer` / public inbound — `privateNetworkClientServer` (already in the
  manifest) covers LAN only.
- No `llama.cpp/tools/server` or cpp-httplib imported into the MSIX.
- The endpoint has no accounts and no TLS. Use it on a trusted LAN. Browser pages on foreign origins are refused ([Browser origins](#browser-origins-api-originstxt)), and an optional token limits the other clients ([API token](#api-token-api-tokentxt)).
- ~~Memory note: the server's `Session` is independent of the UI's…~~ **Done
  (PR #161/#164)**: server and UI share the one `session_hub()` Session behind
  the same mutex — two loaded copies can no longer happen.

## Validation

See `scripts/validate-api.sh` (`spike|discovery|chat|stream|admission|disconnect|budget|tools|framing|embed|pull|delete|prefs|train|token|settings-token|compat|all`; `all` runs every mode except `disconnect`, `delete`, `token`, `settings-token` and `compat`). Run it **from another host on the LAN**,
not from a client on the console itself — cross-device inbound needs no loopback exemption,
but a same-host localhost client would (`CheckNetIsolation`). Spike gate first (`GET /` → 200
proves the bind survives the Series S firewall/PLM), then chat / prefs / train as needed. `discovery` checks the `/health` and `/v1/models` fields and, when `/health` reports `capabilities.catalog`, the `/api/catalog` shape: every entry's fields, `sampling` with a `source` per field on chat entries, and each `installed` id present in `/v1/models`. `delete` checks [Model removal](#model-removal-delete-apidelete): it uploads a placeholder trained model (`DELETE_TRAINED_ID`, default `xllama-delete-gate`), or uses a real one already on the console with `DELETE_TRAINED_EXISTING=1`, sees it in `/v1/models` with `origin: "trained"`, gets 403 for the catalogue id `MODEL`, 400 for a path and for a body without `model`, 409 while `model.txt` selects it (the gate writes `model.txt` for its run anyway; it skips this check when `settings.json` names a model, because it does not change the owner's choice), deletes the model (200), and then finds it gone from `/v1/models` and `/api/tags` and gets 404 for a second delete. With `DELETE_TRAINED_EXISTING=1` it first loads the model with a one-token chat and expects 409 while it is resident; a placeholder is never loaded. `tools` checks the tool-proposal contract:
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

Images are not in `all` (need SD-Turbo on device; use the curl example above). Chat round-trip:

```bash
curl -s http://<ip-xbox>:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"<catalogue-id>","messages":[{"role":"user","content":"Say hi"}]}'
```

### SDK replay of the embedding receipts

The contract each surface implements is in its own section above: [Discovery](#discovery-health-and-v1models), [chat request fields](#protocol-v1), streaming and tool proposals ([ADR 0004](adr/0004-tool-proposals.md)), and [embeddings](#embeddings-apiembed-apiembeddings-v1embeddings). The [Series S v1.10.0.2000 LAN receipt](../bench/results/2026-11-27-v1100-series-s-release/receipts/validate-api.log) records which package and models those gates ran on; its results apply to the requests recorded there. That package ignored `response_format` and `stream_options`; later packages refuse an unsupported `response_format` and honour `stream_options.include_usage` (see `CHANGELOG.md`). A specific Open WebUI, SDK or agent release needs its own client run before claiming compatibility.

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
