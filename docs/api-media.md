# LAN API: images and audio

Image generation and audio transcription.
Setup, security, discovery, the route table and concurrency are in
[api-endpoint.md](api-endpoint.md).

## Images (`POST /v1/images/generations`)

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

## Audio transcriptions (`POST /v1/audio/transcriptions`)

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
| 503    | message `busy`, as for chat                                   | The compute permit is held ([Concurrency](api-endpoint.md#concurrency))                                                                                                  |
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
HTTP, so use it only on a
LAN you trust.

```bash
curl -s http://<ip-xbox>:11434/v1/audio/transcriptions \
  -F model=whisper-small-dml-fp16 -F language=it -F file=@clip-16k.wav
# → {"text":"…"}
```
