# ADR 0016: Speech-to-text as a transient ORT GenAI job

Status: Accepted, 2026-12-03, on the owner's direction ("ADR 0016 →
Accepted", relayed by the merger). Proposed 2026-11-30, when the owner
approved the plan and its host phase (P1) on #555. Shipped under it: the
fit-or-release rule with `headroom_mb` (#962), `whisper-small-dml-fp16` in the
catalogue (#1061), the transcription budget (#1063), the LAN route (#1069),
microphone capture and consent (#1067), the reference decoding fallback
(#1094) and GUI dictation (#1089). Four of the five gates below are only
partly measured; each open part is a follow-up issue.

## Context

Voice input on a pad-first console needs on-device speech-to-text. #555 asked
whether a loadable model fits the existing runtime without a third inference
stack. The answer, measured on Series S with the `asr.flag` probe (#852,
package 1.11.1.2822):

- `openai/whisper-base` (Apache-2.0), exported by the vendored ORT GenAI
  0.14.1 model builder, CPU fp32, greedy: median RTF 0.111, English corpus
  WER 6.6 % on 5 LibriSpeech clips, peak working set 551 MiB, cold load
  1.6 s. The H16.6a bars (RTF ≤ 1.0, WER ≤ 15 %, peak ≤ 3584 MiB) pass.
  That peak is the export with external data. The catalogue asset
  `whisper-base-cpu-fp32` merges its weights into the `.onnx` files and
  peaks at 666 MiB (package 1.12.0.2913, #893); the fit rule below uses the
  catalogue asset's number.
- The DirectML fp16 export runs correctly on Series S, but slower than CPU,
  so whisper-base stays on CPU (#884, package 1.12.0.2948, 2026-11-30): WER
  6.62 % on both providers with word-identical transcripts, median RTF 0.152
  on DML against 0.094 on CPU. It needs GenAI's graph-capture opt-out
  (upstream #2300, #855), which the shipped GenAI DLL lacks: the
  measurement used a candidate DLL built from the unmerged #859, so it
  cannot be reproduced from `main` today. It also needs three model
  rewrites, which are workarounds for runtime defects, not fixes. Two work
  around the DML EP's MultiHeadAttention: it reads a 4D key as past, and it
  ignores `unidirectional=1` (`scripts/dml_mha_rewrite.py`, removal tracked
  by #913). The third works around GenAI misreading
  fp16 logits with an odd vocabulary on DML (`scripts/fp32_logits.py`, #898).
- Italian WER on whisper-base is 26.8 % on 5 Multilingual LibriSpeech
  clips (#555), above the 15 % bar.
- whisper-small (package 1.12.0.2975, #555, 2026-11-30) brings Italian inside
  the bar only on DML. DML fp16 with the same rewrites: Italian WER 13.4 %,
  English 6.6 %, median RTF 0.41 / 0.32, peak working set 1178 MiB plus
  1039 MiB of GPU memory, load 3.0 s. CPU fp32: Italian 15.2 % (just outside
  the bar), English 5.3 %, RTF 0.27 / 0.31, peak 1543 MiB, load 11.5 s.
- Feeding 16 kHz mono instead of 48 kHz stereo cuts GenAI's audio
  preprocessing about fivefold (host harness).

Two constraints shape the design. The process keeps one resident chat
session (`SessionHub`), and heavy jobs share one compute permit
([ADR 0008](0008-process-compute-admission.md)). Whisper also writes
plausible text when given silence or noise, and its own no-speech score is
not a reliable gate.

## Decision

1. **Runtime.** Whisper runs through the vendored ORT GenAI as a CPU
   `OgaModel` plus `OgaMultiModalProcessor`, with no new backend or
   dependency. Greedy decoding with the reference fallback (§2),
   `max_length` 448, no auto-detect. The
   language is always explicit: a LAN request must send `language`, and
   console dictation takes it from the `dictation_language` setting, which
   has no default (§7). Codes are the 99 of the multilingual Whisper tokenizer
   (`asr::whisper_languages()`), mostly ISO 639-1 plus `haw` and `jw`.
2. **One core, two surfaces.** `include/xllama/audio_pcm.h` turns a capture
   or an uploaded WAV into 16 kHz mono, measures energy and trims.
   `asr::Transcriber` (`include/xllama/asr.h`, from the #852 probe) takes
   only that prepared input, and the rules live in the core, not in its
   callers (#911):
   - `audio::AsrInput` has a private constructor: only
     `prepare_asr_input` makes one, and it refuses audio over
     `kAsrMaxSeconds` (30 s, one Whisper window), so no caller can skip the
     conversion, the energy check or the length limit.
   - `Transcriber::transcribe(input, language, hint)` builds the forced
     prompt itself. `asr::check_request` refuses an unknown language or a
     hint with a special token as a typed `RequestError`, which a caller may
     also check before loading a model. Input without speech returns empty
     text without running the model.
   - Only the hint's last `kWhisperHintTokens` (223) tokens are used,
     because Whisper sees at most that much previous text
     (`n_text_ctx / 2 - 1`) and its reference decoder keeps the most recent
     words. A client that passes the previous transcript as context
     therefore keeps working, and a long hint cannot take the transcript's
     room in `max_length`.
   - Every transcription has a time budget (`kTranscribeBudget`, 60 s,
     five times the slowest measured run). Past it, GenAI's
     `terminate_session` ends the run, and the call returns
     `Transcript::timed_out` with no text instead of hanging its caller. The
     model stays usable. This was added after a probe run on Series S stalled
     once without a trace (#1059). Dictation and the LAN route report the
     timeout as an error.
   - It decodes only the generated tokens, so a hint is never copied into
     the text, and it trims the text's outer whitespace.
   - A failed greedy decode falls back as in the reference decoder
     (openai/whisper `transcribe.py`): an attempt fails when it ends without
     end-of-text, when its text compresses better than 2.4, or when its
     average token log-probability is below −1.0, and the next temperature
     of 0.2 … 1.0 is tried (`asr::kFallbackTemperatures`), sampling the whole
     distribution with a fixed seed. The first attempt that passes is
     returned, else the best failed one (`asr::best_attempt`). GUI dictation
     on Series S had decoded 17.8 s of speech into 444 repeated tokens
     (#1093). There is no zlib in the tree, so the compression ratio is an
     LZ77 estimate (`asr::compression_ratio`) that agrees with zlib at 2.4 on
     every host transcript measured. Three deviations from the reference:
     one sample per temperature, not `best_of` 5; no no-speech probability,
     because GenAI exposes no logits at `<|startoftranscript|>` and the energy
     check (§4) covers silence; and an attempt whose text is already a loop
     at 200 bytes (`asr::is_runaway`) is ended there, so the fallback fits
     the budget: the 444-token greedy run alone took 45 s of the 60. The
     budget covers every attempt. When it ends a fallback attempt, the best
     finished attempt is returned, and only a run with no finished attempt
     comes back as `timed_out`.

   The console dictation, the LAN route and the `asr.flag` probe all call
   these; none has its own copy.

3. **Transient job, not a second resident session.** A transcription
   acquires the compute permit, so it never overlaps chat, images, training
   or another request. It loads Whisper, transcribes and frees it.
   - One fit-or-release rule for every transient job,
     `include/xllama/transient_job.h` (generalised from the image
     pipeline's). Whisper loads next to the resident chat model when the
     working set plus its catalogue `headroom_mb` fits the app limit;
     otherwise the chat model is released first and preloads again after.
     `whisper-base-cpu-fp32` carries 650 (+636 MiB measured on Series S), so
     it fits next to every catalogue chat model, `lfm25-8b-a1b` (3574 MB
     after context) included.
   - Keeping Whisper warm between dictations (saving the 1.6 s load) is a
     later decision, taken only on measured peaks and recorded here.
4. **Energy check against the clip's own background, no VAD gate.**
   Push-to-talk already marks when the user speaks. A 20 ms frame is
   active when its RMS reaches the §10d bar (1e-3) and stands 10 dB above
   the clip's background, the RMS of its 10th-percentile frame (estimated
   from 0.5 s of audio up). Audio with less than 0.1 s of active frames is
   not given to the model; the result is empty text. A VAD gate is
   rejected because published dictation studies show it drops quiet and
   whispered speech; a relative threshold keeps whispered speech in a
   quiet room. The first, absolute-only gate failed both ways on Series S
   (#916): pink noise at −45 and −35 dBFS passed and Whisper wrote
   `[Musica]`, and a 0.24 s "sì" was dropped by its 0.25 s minimum. With
   the background rule the same noise measures 0.02–0.04 s active, and
   the #555 speech clips keep about 90 % of their active frames.
   Decoding also applies the reference decoder's suppressions, which
   GenAI does not: non-speech symbols (`[`, `(`, `♪` …, ported from
   openai/whisper), the task and context special tokens and timestamps,
   plus a blank and end-of-text on the first step. Noise that reaches the
   model therefore cannot come back as an annotation such as `[Musica]`.
5. **Limits.** 30 s of audio per request (one Whisper window; long-form
   chunking is out of scope). The upload uses the server's existing 8 MiB
   body cap (`kHttpMaxBody`), which fits 30 s of PCM16 up to 48 kHz stereo;
   no second limit. Audio lives only in
   memory: it is never written to LocalState, history or logs.
6. **Contract.** The LAN route follows OpenAI's
   `POST /v1/audio/transcriptions` subset documented in
   [api-endpoint.md](../api-endpoint.md#audio-transcriptions-post-v1audiotranscriptions).
   It is discoverable through `capabilities.transcriptions` on `/health`,
   and the model appears in `/v1/models` with role `transcription`, never
   as a chat model. A model with another role is 400, as chat answers a
   transcription model; only a model that is not downloaded is 404. A client
   provisions the model with `/api/pull`, which accepts role
   `transcription` from the same change that adds the route, and console
   dictation downloads it on first use (#912). Until then `/api/pull`
   refuses it, so no client downloads a model it cannot use.
7. **Console UI.** The pad uses hold-X push-to-talk plus a Dictate button
   (A toggles, B discards). The transcript is inserted into the prompt box
   at the caret and never sent automatically. Recording, transcribing and
   every failure (no microphone, access denied, no speech, busy) are shown
   on screen as distinct states.
   - **No default language or model.** `dictation_language` and
     `dictation_model` in `settings.json` start empty. The first dictation
     opens a "Set up dictation" dialog that picks both: the 99 Whisper codes
     and the catalogue's `transcription` entries, each with its download
     size and measured `headroom_mb`. Nothing is preselected, as for the
     chat model (#1064). Settings changes them later, with the microphone
     (`dictation_device`, empty = the system default, `mic_select.h`).
   - **First use, in order.** The model is downloaded if it is not on the
     console; then, when the system has no recorded consent, the app raises
     the microphone prompt from its window (`request_mic_consent`, the
     request `mic-consent.flag` also uses). Each ends that press; the next
     one records. A recorded refusal is reported as such: in Developer Mode
     App privacy cannot change it, and reinstalling the package resets it.
   - The GUI and the LAN route share one transcription run,
     `bridge::transcribe_prepared` (`uwp/inference-bridge.h`): the
     fit-or-release rule, the load and the transcription. GUI dictation
     uses `kTranscribeBudget`; only the LAN route and the probe read the
     budget knob.

## Gates before a product surface ships

Measured on Series S, as one console slot after v1.12. Status at acceptance:

- **Met for the 12 chat models on the console: the peak with Whisper next to
  each catalogue chat model** (#1140). `whisper-base-cpu-fp32` adds
  466–607 MB, inside its `headroom_mb` of 650, and no pair releases the chat
  model
  ([receipts](../../bench/results/2027-01-02-whisper-coexistence/README.md)).
- **Partly met: 16 kHz mono against 48 kHz stereo input, and an intra-op
  thread sweep.** On Series S both inputs give the same text through the LAN
  route
  ([#1069 gate](https://github.com/gianlucamazza/xllama/pull/1069#issuecomment-7327758080)).
  The time saving is a host figure, and no thread sweep has run. Follow-up:
  #1142.
- **Met: whisper-small on the Italian and English fixtures, on CPU and on
  DML** (Context above,
  [receipts](../../bench/results/2026-12-01-whisper-small-dml/README.md)).
  Italian is inside the bar only with small on DML, which needs the GenAI
  #2300 DLL (shipping from `vendor-dlls-v2`, #859).
- **Partly met: silence, breathing and background-noise clips give no
  invented text, and single short words ("sì", "no") are transcribed.** After
  the redesign (#916), the same clips on Series S
  ([receipt](https://github.com/gianlucamazza/xllama/issues/916#issuecomment-7290607933),
  1.12.0.3049, whisper-base): silence and pink noise at −60, −45 and
  −35 dBFS give empty text, and three of the four words are right. The 0.40 s
  "sì" reads `C`. Through whisper-small all four are right, but 36 of 36
  breathing clips give invented text
  ([receipts](../../bench/results/2027-01-02-whisper-words-breathing/README.md)).
  Follow-up: #1343.
- **Met for the same 12 models: the peak of whisper-small on DML next to each
  chat model** (#1141). It adds 1073–1129 MB, inside its `headroom_mb` of 1150,
  and about 1 GB of GPU memory, 2782 MB in use at most. The fit rule needs no
  GPU term for these pairs
  ([receipts](../../bench/results/2027-01-02-whisper-coexistence/README.md)).
  Next to a chat model that is also a GenAI DirectML model it breaks the chat,
  whatever the memory (#1340).

## Alternatives

- **whisper.cpp or another runtime:** a third inference stack, rejected in
  Phase 16 and by [ADR 0011](0011-standard-first-and-upstream-first.md)
  without a measured need.
- **Windows.Media.SpeechRecognition:** it depended on Cortana services and
  is treated as unavailable on the console. It is also not measured, offline
  or under the app's control.
- **Keeping Whisper resident:** saves 1.6 s per dictation, but spends
  memory permanently against the single-session invariant. Deferred to
  measurement.
- **Streaming transcription:** at RTF 0.11 a full 30 s clip returns in
  about 3 s. Streaming (OpenAI's `transcript.text.delta`) can be added later
  under the same event names.

## Consequences

A second model type is loaded inside the app, always under the permit and
the shared fit rule. A LAN client can add speech input against the same
contract without running any model itself.
Speech-to-text runs on CPU for whisper-base. For Italian, whisper-small on
DML is the only measured configuration inside the bar (13.4 %). The GenAI DLL
it needs ships from `vendor-dlls-v2` (#859). The owner approved shipping the
model (#1061) before its peak next to the chat models was measured; the
measurement (#1141) confirmed the headroom.
On CPU, small misses the bar narrowly (15.2 %) and loads in 11.5 s. Until #898 is fixed in the
GenAI patch set, a DML Whisper export also carries the fp32 logits rewrite.

Measured on the console while the surfaces shipped:

- **Microphone consent can be stored as a refusal.** On 1.12.0.3506 the
  system returned `DeniedByUser` for the package family without showing a
  prompt. After a clean install (1.12.0.3509) the prompt appeared from the
  app window, and Allow gave `Allowed` (#1067,
  [§10d](../uwp-constraints.md#10d--audio-capture-works-under-the-appcontainer-probe-2026-08-10-pass-2026-09-30)).
- **The 444-token loop has no live repro.** It was seen once in live
  dictation (#1093). On DML the synthetic repeated-speech clips stop after
  1–5 tokens (1.12.0.3532–3533, #1094), so the fallback that cuts the loop
  is shown only on the host. #1093 stays open.
- **A muted headset microphone reads as no microphone.** It reaches the app
  as `DeviceNotAvailable`, and dictation says "No microphone found" (#1139).
  The device behaviour is correct; the message is tracked there.
