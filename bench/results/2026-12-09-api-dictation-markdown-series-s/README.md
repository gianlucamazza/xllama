# 2026-12-09-api-dictation-markdown-series-s

Console checks on Xbox Series S (Developer Mode), 2026-12-09, for structured
output (#1169, PR #1190), the LAN API token (#968, PR #1194), chat Markdown
rendering (#851) and the Whisper fallback on speech followed by silence
(#1093, PR #1094).

## Package

`xllama_1.13.0.3820_x64.msix`, build-uwp run 48271674034 (run number 3820),
branch `test/slot-1169-968`: main at the time plus #1190 and #1194. It was
installed in place over 1.13.0.3806. The app code of both PRs was not changed
after this run; #1194 then gained only a script fix (below) and a
whitespace-only clang-format line.

Owner LocalState files (chats, training samples and job, settings, model,
`api.flag`, `prompt.txt`, the last generated image) were identical by sha256
before and after the checks: 44 files. `api-token.txt` was absent afterwards.

## Results

| File                                                                   | Check                                                                                          | Result          |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- | --------------- |
| [`response-format.txt`](response-format.txt)                           | `validate-api-response-format.py`, openai-python 3.60.0, `lfm25-350m`                          | PASS            |
| [`compat.txt`](compat.txt)                                             | `MODEL=lfm25-350m TOOLS_MODEL=lfm25-1.2b-instruct validate-api.sh compat`                      | PASS            |
| [`token.txt`](token.txt)                                               | `MODEL=lfm25-350m validate-api.sh token`                                                       | PASS            |
| [`markdown-lfm25-1.2b-instruct.png`](markdown-lfm25-1.2b-instruct.png) | Chat reply with `**title**`, `---` and `*italic*` (prompt from the store-screenshot autopilot) | no markup shown |
| [`dictation.txt`](dictation.txt)                                       | `validate-console.sh dictation`, Italian clip padded to 29 s, `whisper-small-dml-fp16`         | PASS            |

- **Structured output (#1169).** `/health` lists `["text","json_object","json_schema"]`.
  `json_object` and `json_schema`, streamed and not, each returned one JSON
  object with the required keys (`{"city": "Rome", "country": "Italy"}`).
  Every invalid `response_format` was a 400 with its code and param,
  `invalid_json_schema` included. Ollama `format`: `"xml"` refused, `"json"`
  and a schema accepted on `/api/chat`.
- **Compat busy step.** The first compat run failed at "load and busy": the
  step expected an immediate 503 for a second request during a stream, which
  #1184's bounded wait replaced. The run here uses the fix of PR #1198, which
  accepts a 200 after the wait or a 503 with `Retry-After`.
- **API token (#968).** Discovery routes 200 without a token and `/health`
  reports `token_required` true. `GET /api/catalog` is 401 with
  `WWW-Authenticate: Bearer` without a token and with a wrong one, 200 with
  it; `POST /v1/chat/completions` 401 without, 200 with. With the file
  removed and the app restarted, the API is open again. The first run probed
  `/api/ps`, which is busy while the start-up pre-load holds the session (as
  documented); the script now probes `/api/catalog`.
- **Markdown (#851).** With `lfm25-1.2b-instruct` the reply held all three
  constructs ([chat JSON](markdown-lfm25-1.2b-instruct-chat.json)) and the
  screen shows none of the markers: bold and italic render, and a `---` under
  a text line is a setext heading, as CommonMark defines. The
  `lfm25-350m` reply ([screenshot](markdown-lfm25-350m.png),
  [chat JSON](markdown-lfm25-350m-chat.json)) wrote only bold, and its
  unbalanced `**italic****` keeps the extra `**` as text, as CommonMark does.
- **Dictation (#1093).** Clip: the 17.8 s Italian fixture of #1093 padded
  with −50 dBFS noise to 29.0 s, 48 kHz stereo (sha256
  `eda1c3fbd1f2071d86595275e4e8826f9f02646fefa512318ca2ce13b25014f7`, not
  committed). 74 tokens in 10.3 s, the expected word present. The report in
  #1093 was 444 tokens in 45.1 s for a 17.8 s recording with trailing
  silence; the unpadded fixture gives 75 tokens in 10.3 s.

[`SHA256SUMS`](SHA256SUMS) lists every file here.
