# LAN API: chat and generation

Chat completions, tool proposals, streaming, reasoning and the native Ollama
generation routes.
Setup, security, discovery, the route table and concurrency are in
[api-endpoint.md](api-endpoint.md).

## Chat completions (`POST /v1/chat/completions`)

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
`/v1/models` reports ([Discovery](api-endpoint.md#discovery-health-and-v1models)); the seed's
default is `include/xllama/sampling.h`. On ORT GenAI models the same values go to its search options (`ort_sampling.h`),
whose repetition penalty covers the whole sequence rather than llama.cpp's last 64
tokens. `stream: true` answers with SSE; see
[Streaming](#streaming).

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

### Plain chat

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

### Tool proposals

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

### Context budget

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

### HTTP framing

Framing is exact ([ADR 0006](adr/0006-http-framing.md)). `Content-Length` must
be one plain decimal (repeats must agree), else `400`; any `Transfer-Encoding`
gets `411` (OpenAI SDKs send Content-Length). A body over 8 MiB is `413`, a head
over 64 KiB is `431`, and a body shorter than declared is `400` with nothing
dispatched. The head must arrive within 10 s and the body within 15 s, else `408`. Malformed JSON / wrong-typed fields get `400`, never
a dropped connection.

### Reply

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

### Prefix reuse for clients

**Prefix reuse for clients.** Every request is a full prompt; the session keeps
the longest token prefix it shares with its resident KV and prefills the rest.
A client that sends the history unchanged (append-only: the previous request,
the assistant reply, the new turn) pays only for the new turn and the reply's
re-rendered tail. Text the client does not echo byte for byte costs one
re-prefill from that point: a `<think>` block stripped from the reply, tool
calls the template re-renders differently, or an edited earlier turn.
`cached_tokens` shows what was reused.

### Streaming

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

### Reasoning in the reply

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

### Streamed tool proposals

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

## Chat response format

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

## Native Ollama generation (`/api/chat`, `/api/generate`)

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

## Reasoning control (`reasoning_effort`, `enable_thinking`, `think`)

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
- Ollama `think` on `/api/chat` and `/api/generate` maps onto these.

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

## Reasoning budget (`reasoning_budget_tokens`)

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

## Reduced context (`options.num_ctx`)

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
