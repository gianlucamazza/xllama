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

Moved to [api-clients.md](api-clients.md#open-webui).

#### Client qualification

Moved to [api-clients.md](api-clients.md#client-qualification).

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

Details by topic:

| Topic                                                | Page                                   |
| ---------------------------------------------------- | -------------------------------------- |
| Chat, tools, streaming, reasoning, Ollama generation | [api-chat.md](api-chat.md)             |
| Catalogue, download, resident model, removal         | [api-models.md](api-models.md)         |
| Embeddings and rerank                                | [api-embeddings.md](api-embeddings.md) |
| Images and audio                                     | [api-media.md](api-media.md)           |
| Open WebUI, client qualification, validation         | [api-clients.md](api-clients.md)       |

| Method    | Path                       | Behaviour                                                                                                                                                                                                          |
| --------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `GET`     | `/` or `/health`           | `200 {"status":"ok","service":"xllama",…}` plus build `version`, contract `api` and route `capabilities` ([Discovery](#discovery-health-and-v1models)).                                                            |
| `GET`     | `/v1/models`               | OpenAI model discovery: every servable on-device model, with `active`, `kind`, `role`, `n_ctx` and `capabilities` ([Discovery](#discovery-health-and-v1models)).                                                   |
| `GET`     | `/api/tags`                | Ollama model discovery — same list, Ollama shape.                                                                                                                                                                  |
| `GET`     | `/api/version`             | `{"version":…}`: xllama's package version, the one `/health` reports, never an Ollama version ([Ollama show](api-models.md#ollama-connection-checks-apiversion-apishow)).                                          |
| `POST`    | `/api/show`                | One listed model's capabilities, format, two GGUF header keys and `num_ctx`, Ollama shape ([Ollama show](api-models.md#ollama-connection-checks-apiversion-apishow)).                                              |
| `POST`    | `/api/chat`                | Native Ollama chat and tool proposals on GGUF models; NDJSON, or JSON with `stream: false` ([Native Ollama](api-chat.md#native-ollama-generation-apichat-apigenerate)).                                            |
| `POST`    | `/api/generate`            | Native Ollama prompt completion through the model's chat template; NDJSON or JSON as `/api/chat`.                                                                                                                  |
| `GET`     | `/api/ps`                  | Ollama resident-model discovery: zero or one model, its loaded context, who holds it, and the lease expiry ([Model residency](api-models.md#model-residency-keep_alive-apips)).                                    |
| `GET`     | `/api/catalog`             | The downloadable catalogue: every trusted entry `/api/pull` may fetch, installed or not, with `size_bytes`, `installed` and `pullable` ([Catalogue](api-models.md#catalogue-apicatalog)).                          |
| `POST`    | `/api/pull`                | Download a trusted chat, embedding, transcription or rerank model from the built-in model list (Ollama-style NDJSON progress), then load it (a transcription or rerank model loads per request).                   |
| `DELETE`  | `/api/delete`              | Remove a model trained on this console, `{"model":"<id>"}`; catalogue and override ids are refused ([Model removal](api-models.md#model-removal-delete-apidelete)).                                                |
| `POST`    | `/v1/chat/completions`     | OpenAI-compatible chat completion; one JSON body, or **SSE** chunk events when `stream: true`.                                                                                                                     |
| `POST`    | `/api/embed`               | Ollama-style embeddings for one string or a batch, catalogue embedding GGUF/llama.cpp only.                                                                                                                        |
| `POST`    | `/api/embeddings`          | Deprecated Ollama single-prompt embeddings adapter.                                                                                                                                                                |
| `POST`    | `/v1/embeddings`           | OpenAI embeddings shape; `encoding_format` accepts `float` or `base64`.                                                                                                                                            |
| `POST`    | `/v1/preferences`          | Append a preference sample (`label` + `messages[]`) to `training/samples.jsonl` — same contract as the UI rate op (#118).                                                                                          |
| `GET`     | `/v1/training/status`      | `result.done` / `progress.json` / last personalized `result.json` + usable sample count (#118).                                                                                                                    |
| `POST`    | `/v1/images/generations`   | SD-Turbo image gen (`prompt`, `steps` 1–4, `seed`); returns OpenAI-ish `{data:[{b64_json,path}]}` (#118). Shares process-wide compute admission with chat, embeddings and training.                                |
| `POST`    | `/v1/audio/transcriptions` | Speech-to-text, OpenAI subset: a `multipart/form-data` WAV upload, `{"text":…}` or `text/plain` ([Audio transcriptions](api-media.md#audio-transcriptions-post-v1audiotranscriptions)). Shares the compute permit. |
| `POST`    | `/v1/rerank`               | Score a query against documents with a cross-encoder reranker, llama-server / Jina / Cohere shape ([Rerank](api-embeddings.md#rerank-post-v1rerank)). Shares the compute permit.                                   |
| `OPTIONS` | _any_                      | CORS preflight (`204` + `Allow-Methods/Headers`) for browser clients.                                                                                                                                              |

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
[Model residency](api-models.md#model-residency-keep_alive-apips); `chat_context` means a chat
request may reduce the context with `options.num_ctx`; `reasoning_control` means
a chat request may switch reasoning where the model allows it
([Reasoning control](api-chat.md#reasoning-control-reasoning_effort-enable_thinking-think)); `reasoning_budget` means
a chat request may cap the reasoning with `reasoning_budget_tokens` where the model allows it
([Reasoning budget](api-chat.md#reasoning-budget-reasoning_budget_tokens)). `catalog` means the build
serves `GET /api/catalog` ([Catalogue](api-models.md#catalogue-apicatalog)).
`transcriptions` means the build serves
[Audio transcriptions](api-media.md#audio-transcriptions-post-v1audiotranscriptions)
([ADR 0016](adr/0016-speech-to-text.md)); it needs ORT GenAI, so the
llama.cpp-only bench lane reports `false`. `delete` means the build serves
[Model removal](api-models.md#model-removal-delete-apidelete). `rerank` means the build
serves [Rerank](api-embeddings.md#rerank-post-v1rerank); it needs llama.cpp. `ollama_show`
means the build serves `GET /api/version` and `POST /api/show`
([Ollama connection checks](api-models.md#ollama-connection-checks-apiversion-apishow)).
`response_formats` lists the chat `response_format` types the build accepts:
`text`, and `json_object` and `json_schema` in a build with llama.cpp
([Chat response format](api-chat.md#chat-response-format)).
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
change that ([Reasoning control](api-chat.md#reasoning-control-reasoning_effort-enable_thinking-think)).
`reasoning_budget` is whether a request may cap that reasoning: a GGUF chat model
that reasons in `<think>` tags, by default or on request
([Reasoning budget](api-chat.md#reasoning-budget-reasoning_budget_tokens)).
`response_format` is whether a `json_object` or `json_schema` response format
can constrain the model's replies: a GGUF chat model that does not always reason
first ([Chat response format](api-chat.md#chat-response-format)).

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
state is invalidated).

### Catalogue (`/api/catalog`)

Moved to [api-models.md](api-models.md#catalogue-apicatalog).

### Ollama connection checks (`/api/version`, `/api/show`)

Moved to [api-models.md](api-models.md#ollama-connection-checks-apiversion-apishow).

### Native Ollama generation (`/api/chat`, `/api/generate`)

Moved to [api-chat.md](api-chat.md#native-ollama-generation-apichat-apigenerate).

### Reasoning control (`reasoning_effort`, `enable_thinking`, `think`)

Moved to [api-chat.md](api-chat.md#reasoning-control-reasoning_effort-enable_thinking-think).

### Reasoning budget (`reasoning_budget_tokens`)

Moved to [api-chat.md](api-chat.md#reasoning-budget-reasoning_budget_tokens).

### Model residency (`keep_alive`, `/api/ps`)

Moved to [api-models.md](api-models.md#model-residency-keep_alive-apips).

### Reduced context (`options.num_ctx`)

Moved to [api-chat.md](api-chat.md#reduced-context-optionsnum_ctx).

### Model download (`POST /api/pull`)

Moved to [api-models.md](api-models.md#model-download-post-apipull).

### Model removal (`DELETE /api/delete`)

Moved to [api-models.md](api-models.md#model-removal-delete-apidelete).

### Chat response format

Moved to [api-chat.md](api-chat.md#chat-response-format).

### Embeddings (`/api/embed`, `/api/embeddings`, `/v1/embeddings`)

Moved to [api-embeddings.md](api-embeddings.md#embeddings-apiembed-apiembeddings-v1embeddings).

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

Moved to [api-media.md](api-media.md#images-post-v1imagesgenerations).

### Audio transcriptions (`POST /v1/audio/transcriptions`)

Moved to [api-media.md](api-media.md#audio-transcriptions-post-v1audiotranscriptions).

### Rerank (`POST /v1/rerank`)

Moved to [api-embeddings.md](api-embeddings.md#rerank-post-v1rerank).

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
API-loaded session still runs ([Model residency](api-models.md#model-residency-keep_alive-apips)).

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

Moved to [api-clients.md](api-clients.md#validation).

### SDK replay of the embedding receipts

Moved to [api-clients.md](api-clients.md#sdk-replay-of-the-embedding-receipts).
