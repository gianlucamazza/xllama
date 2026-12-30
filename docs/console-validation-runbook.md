# Console validation runbook

The project runs its Developer Mode release gates on Series S. Independent contributors
have measured Series X on the packages documented below. Historical experiment
procedures and measured results live in `CHANGELOG.md` and `bench/results/`.

## Prerequisites

- Install the latest `xllama-appx` unified artifact.
- Set Device Portal credentials in `~/.config/xllama/xbox-env`.
- Confirm the package is designated **Game** in Dev Home.
- Provision models after any uninstall, because uninstall removes `LocalState`.

```bash
source ~/.config/xllama/xbox-env
./scripts/provision-models.sh --all-test
```

**After installing a NEW package identity** (first install, or an identity
rename like the 1.5.0.0 VenereLabs → GianlucaMazza migration): launch the app
once (`./scripts/deploy.sh start-app`) before provisioning. The `LocalState`
folder does not exist until first launch, and every WDP file upload fails with
`"File move failed" / "The system cannot find the path specified"` until it
does (hit during the 2026-07-25 migration).

For a controlled trial, set `XLLAMA_EXPECTED_PFN` to the installed package full
name verified against the selected CI run and commit. Console/API suites reject
a different installed package before writing test files; the benchmark runner
also checks it before every run. Keep the expected value fixed until the next
intentional deployment.

### Host side

A console driver runs on the host for as long as the console works, and a host
that kills it leaves the console half-configured: a host out-of-memory once
ended a console run mid-way, with the flag consumed, the knobs still in
LocalState and the app stopped. Before a driver starts, check `free -g` on the
host. While a driver runs, do not start a host job that needs more than 4 GB
(an evaluation server, a model conversion, a full parallel build).

## Run-scoped log evidence

The drivers that run a headless flag share `scripts/console-app-state.sh`. Such a
run replaces the app's UI process with one that exits. The helper records
whether the app was running, and whether `api.flag` was present, before the
driver stops anything; on any exit it starts the app again and, with the API
on, waits for `/health`. A console that was serving a LAN client is serving it
again when the driver returns; one that was idle stays idle.

The drivers that overwrite or delete LocalState files something else also reads
share `scripts/console-localstate-restore.sh` (#1042): `model.txt` and
`prompt.txt` (the LAN API and the next launch read them), `api.flag`, the bench
and diffuse knobs. The helper copies each file before the driver touches it, or
notes that it was absent, and on exit uploads the copies and deletes what was
not there before. When the listing cannot be read it leaves the files alone and
says so; it does not delete a file it could not see. `bench_turns.txt` is the
exception: it diverts a launch into the KV bench, so the bench drivers remove
it whatever was there before.

The helper also takes a path under LocalState (`training\samples.jsonl`), and
the autopilot drivers use it for the files their runs write (#1112):
`validate-console.sh` puts back `prompt.txt`, `diffuse-progress.txt`, and the
owner's last image, `diffuse-out.png` and `diffuse-out.png.done`. The `taesd`
gate's `generate_image` writes all four, and every run deletes the progress
file. `validate-console-training.sh rate` and `rate-stale` put back the owner's
`training\samples.jsonl`. `capture-store-screenshots.sh` puts back
`settings.json` and the four image files, and `capture-demo-video.sh` puts back
those five and `training\samples.jsonl`. `diffuse-result.csv` is left as the
run writes it: it is the measurement log the `taesd` gate reads.
`tests/test_console_localstate_restore.py` derives the files from each driver's
autopilot ops (`set_*`, `generate_image`, `rate`) and fails when a driver does
not register them. `validate-console.sh` and `validate-console-training.sh`
restore `settings.json` themselves.

The drivers that wait for a completion marker share
`scripts/console-headless-run.sh` (#930). Before a launch the helper deletes the
previous run's result and marker, lists LocalState, and refuses to launch while
one is still there: a marker left behind ends the wait at once on the previous
run's result. During the wait each fetch is cut at the time left to the
deadline. On a timeout the helper prints the last 40 log lines and stops the
app, because the headless process has not exited and nothing else ends it; a
stop that fails is reported. A driver with a `--force` rule writes its
artifacts through the helper, which keeps a file that appeared during the wait
unless `--force` was given. `bench-xbox-ort.sh` keeps its own loop, which also
watches the in-app stall marker, and builds it from the helper's bounded fetch
and stop.

Each Device Portal request of `deploy.sh` has a time limit, `WDP_CURL_MAX_TIME`
seconds (default 120), so a console that stops answering cannot hold a driver
with no bound. Raise it to fetch a very large file. Uploads are exempt.

The UI and training harnesses share `scripts/console-run-log.sh`. Each attempt
invalidates the preceding run's snapshot, including attempts that fail to stop
the app. Stops use the checked, package-encoding helper in `deploy.sh`. Before
launch they snapshot `xllama.log` after stopping the app. The harnesses **never
delete this log**: a delayed unlink can race the new process (#347). Only a
successful download or HTTP 404 establishes the baseline. Verdicts read only
new bytes beginning at one complete, exact `App::App()` entry for UI gates.
The device-training gate explicitly selects the exact `train.flag detected ->
headless device training (Lane B)` entry, because headless dispatch precedes
the XAML constructor. Neither mode accepts the other mode as a fallback. An old partial
line may precede that append boundary; historical bytes never complete a new
marker or enter the extracted output.

A missing or ambiguous new launch, failed download, or truncated/replaced
baseline fails closed. WDP file sizes, timestamps and successful DELETEs are
not atomic file-generation identities and cannot prove recreation after launch.
Even a legitimate recreation with a nonempty baseline is therefore rejected;
there is no fallback to the whole log or to a historical startup marker.
`validate-api.sh` currently checks HTTP responses, not `xllama.log`, and does
not need this helper.

Because the log is kept, it grows across harness runs. Truncate it only while
the app is stopped, using the existing `deploy.sh` operations:

```bash
source ~/.config/xllama/xbox-env
./scripts/deploy.sh stop-app
./scripts/deploy.sh delete-file "$(./scripts/deploy.sh pfn)" xllama.log
```

Device Portal can report a successful DELETE without removing the file (#347).
Confirm with `./scripts/deploy.sh get-log` or `list-localstate` while the app
is still stopped. If the file is still there, replace it by uploading an empty
file with `deploy.sh upload-file`.

### Temporary fixture cleanup

`console-temp-chats.sh` journals unique injected chat IDs **before** upload.
The gate epilogue and the common EXIT handler both attempt cleanup, including
on early return and caught HUP/INT/TERM. The TAESD VAE restore uses that same
handler rather than replacing it. Cleanup stops the app, validates the index,
removes only journaled IDs, checks file absence after DELETE and checks index
contents after POST. HTTP/transport errors and malformed JSON are never treated
as an empty index. Initial fixture injection uses the same checked index read.

A gate never lets the app pick a chat id: autopilot `new_chat` would save a
conversation no journal entry names, and every run would add one to the owner's
history (#1095). A gate that needs a fresh conversation journals an empty one
with `new_temp_chat`, uploads it and opens it with `load_chat`. That is the state
`new_chat` leaves (an id, no title, no messages), and the app adds the index
entry and the title when it saves the first turn. The same holds for
`validate-console-training.sh` (`serve`, `rate`, `lora-rt`, `inapp-train`) and
`capture-store-screenshots.sh` (#1097): both source `console-temp-chats.sh`,
remove their journaled chats in the exit handler, and on a cleanup they cannot
verify exit nonzero, keep the journal and print the `validate-console.sh cleanup`
retry below. `tests/test_console_temp_chats.py` fails on a `new_chat` in any of
the three scripts and on a `load_chat` of an id the script did not journal.
`capture-demo-video.sh` follows the same lifecycle (#1101). A demo script in
`demo/` opens a fresh conversation as `{"op": "load_chat", "id": "@temp-chat"}`.
The capture journals one empty conversation per slot and writes its id into the
uploaded copy, and it refuses a demo script that uses `new_chat`.

**Exclusive console access is required throughout validation and cleanup.** Do
not run another harness or manually launch/edit chats at the same time. A second
index read detects an intervening write, but WDP has no atomic compare-and-swap:
that check cannot exclude a writer racing the final upload. Timestamps and
repeated identical reads are not substitutes for exclusive access.

If cleanup cannot be verified, the gate exits nonzero and retains its journal
and recovery files. Once connectivity is restored, retry without running a gate:

```bash
source ~/.config/xllama/xbox-env
XLLAMA_CHAT_JOURNAL=/path/printed/by/the/failure/chat-cleanup.pending ./scripts/validate-console.sh cleanup
```

Recovery must use the original private journal from that run on the same console
and package. The journal is trusted local recovery input; do not substitute an
unrelated or edited list of chat IDs.

Physical deletion cannot be guaranteed while WDP is unavailable or holds a file
open; failure is explicit, not a false success. SIGKILL/power loss cannot run
shell traps. Recovery requires the retained journal; no unrelated chat is deleted.
The journal owns injected fixtures only, not arbitrary conversations created by
other users or unrelated clients.

Host-only regression tests (no console or credentials):

```bash
python3 -m unittest tests/test_console_run_log.py tests/test_console_temp_chats.py \
  tests/test_console_settings_restore.py tests/test_console_taesd_result.py
```

## Official automated suite

```bash
./scripts/validate-console.sh all
```

The suite drives the live UI through autopilot and fails unless all current
hardware gates pass:

- **routing** — auto A/B with the parity-validated `-v2` DML asset: the long
  (>1550 tok) turn routes to GPU, short turns to CPU (#91 lifted for that asset);
- **settings** — the `set_routing` / `set_sampling` / `set_kv_reuse` /
  `set_taesd` / `set_system_prompt` autopilot ops are dispatched and every
  resulting value is asserted against the persisted `settings.json`. The
  baseline is seeded with the opposite of each target, so an op that silently
  does nothing fails rather than inheriting a value that already matched (needs
  `smollm2-360m-cpu-int4` in LocalState; `set_taesd` / `set_system_prompt` need
  an app build >= 1.4.0.632, the rest >= 1.4.0.606). Its test values do not
  outlive the run: see [The console is left as found](#the-console-is-left-as-found);
- **GGUF chat** — the default LFM model loads through llama.cpp and generates,
  **and the conversation is read back from `chats/index.json` with a non-empty
  title**. That second half was added after the gate passed for months over a
  real defect: `NewChat()` assigns the id, so the branch that also derived the
  title could never run, and every saved conversation had `"title":""` (14 of 14
  on the console). The turn generated correctly and the log said so — what was
  wrong was the record on disk, which no gate had ever looked at;
- **longchat** (#169) — a chat whose history exceeds the trimmer ceiling is
  injected, then run with KV reuse. Trimmed rounds must stay in the reuse regime
  (prefill = the delta, not the ~1800 tokens of the whole history), and when the
  resident KV overflows `n_ctx` the session must front-drop-evict and carry on.
  Three log assertions, and two of them are negative: a `context shift — evicted`
  line must appear, and neither `retrying with full prefill` nor `context full`
  may. A continuation that silently falls back to a full re-prefill still answers
  correctly, which is why the gate reads the log rather than the reply;
- **kvsnap** (#170b) — leave a conversation, come back, and the history must not
  be re-read: the snapshot written on the way out is restored on the way back and
  the #170a prefix diff turns it into a delta. Beyond the two log lines
  (`KV state saved`, `KV snapshot restored`) the gate compares **prompt-token
  counts**: the returning turn must prefill under a quarter of the cold turn. A
  snapshot that is written, restored and then ignored passes both log checks and
  fails this one. Seed replies are one-token greedy replies to keep the saved
  prefix append-only. This measures the supported optimization, not hybrid tail
  rewind: completed/re-rendered replies can diverge inside the saved tail, where
  LFM must safely full-prefill. `validate-kv-fallback.py` forces that divergence
  and compares its output and token count with a cold session. The injected history is deliberately kept **under** the trimmer
  budget, so a trim cannot muddy the signal with #169's shift;
- **coderpaste** (#193) — a long paste on a coding session (`n_ctx` 4096), in two
  regimes and two runs, on `qwen25-coder-0.5b`. **A**: past the 2048 logical
  batch but inside `n_ctx` → the prefill must chunk and answer normally.
  **B**: past `n_ctx` → the app must refuse with `prompt too long` and stay
  alive. What this pins is an abort, not an error: `llama_decode` asserts
  `n_tokens <= n_batch` with `GGML_ABORT` in Release too, so the old failure
  killed the process. A dead app never writes `autopilot-done.txt`, so the
  missing marker is itself the assertion;
- **thinkdone** (#223) — a short prompt on `lfm25-8b-a1b` at **n_predict
  1024** (set by the gate; the model has no catalogue `n_predict`) completes
  with a non-empty answer after strip — the happy path that `thinkcut`
  deliberately does not cover. The answer is read from the gate's own
  conversation, not from the newest entry in the index. Both thinking gates ran on `lfm25-1.2b-thinking`
  until it left the catalogue (#981).
- **thinkcut** (#193) — a thinking model (`lfm25-8b-a1b`) that spends its
  whole budget reasoning postprocesses to an empty answer, and the turn used to
  vanish: nothing saved, the streamed chain of thought orphaned on screen, status
  `Done`. The gate asserts both halves — `postprocess left no answer` in the log,
  **and** the conversation on disk still ending in an assistant turn carrying the
  explicit `reasoning only` stand-in. If the reasoning block is never truncated
  the gate fails on purpose: either `n_predict` is too generous or the model
  emits no `<think>` at all, which would make the whole strip a no-op. Investigate
  it; do not relax it;
- **genroom** (#193) — a full context must still leave room for the whole reply.
  The trimmer ceiling used to reserve a flat 250 tokens while the UI default
  `n_predict` is 512, and the generation loop clamps `n_predict` to what the
  context has left, so a prompt on the old ceiling got a reply cut at ~248 tokens
  in silence. The gate asserts the **arithmetic** — `prefill + n_predict <=
n_ctx` — rather than the answer's length, which keeps the verdict independent
  of whether a small model feels talkative. Two preconditions guard against a
  vacuous pass: the `prompt budget:` line must be present (or the exact fit never
  ran) and something must actually have been dropped (or the payload never filled
  the context);
- **TAESD** — image generation completes through DirectML with the fast VAE.
  This gate swaps `vae_decoder/model.onnx` from a local cache rather than
  flipping the in-app toggle: the toggle makes the console download the asset
  from the models-v1 release, which would make the gate slower and dependent on
  console-side network. The toggle's own writer is covered by the `settings`
  gate instead. `wait_idle` (default 120 s, `XLLAMA_TAESD_READY_TIMEOUT_S`,
  250 ms poll, three consecutive idle reads of the UI/preload atomics) parks
  until session preload is done, so `generate_image` is not rejected busy at
  launch. A `diffuse-result.csv` row must identify the taesd job
  (`sd-turbo-fp16`, steps 1, seed 42) and contain a finite nonnegative VAE
  duration. Its `date` must be at or after the recorded UTC start, or a valid
  pre-run snapshot must exist and the file must have changed; a stale last
  row is a FAIL, never an `ok` number. `ok` is printed only
  when the autopilot marker is `ok`. `max_sampled_private_ws_mb` is the max of
  PrivateWorkingSet sampled every `XLLAMA_TAESD_WS_SAMPLE_S` seconds (default
  5), matched by package family from the installed PFN (or
  `XLLAMA_PACKAGE_FAMILY`); it is not a peak;
- **dictation** (ADR 0016 §7) — the GUI dictation pipeline from a recorded
  clip instead of the microphone. Not part of `all`: no speech fixture ships
  in the repo, so it needs `DICTATE_CLIP` (a PCM WAV of at most 30 s),
  `DICTATE_LANGUAGE` (the Whisper code spoken in it), `DICTATE_MODEL` (a
  transcription model already in LocalState) and `DICTATE_EXPECT` (words the
  transcript must contain). The clip is uploaded as `dictate-clip.wav`;
  `set_dictation` stores the language and model, which have no default, and
  `dictate_wav` runs the same transcription the Dictate button does and
  inserts the text at the prompt box's caret. The op fails when a message was
  sent or the transcript is empty; the gate requires the
  `dictate_wav: … nothing sent` and `dictation: text (…)` log lines and every
  expected word in the prompt box's text (`autopilot-dictation.txt`, case and punctuation
  ignored), then deletes the clip and that file. The microphone, the consent
  prompt and the setup dialog are checked by hand on the console;
- **micdictation** (ADR 0016 §7) — the two pad paths on the live microphone,
  through the members the pad itself calls. Not part of `all`: it needs a
  headset or USB microphone on the console, microphone consent already
  recorded (`scripts/mic-consent.sh`), `DICTATE_LANGUAGE` and
  `DICTATE_MODEL` (in LocalState); `MIC_HOLD_MS` (default 4000) and
  `MIC_DISCARD_MS` (default 1500) set the times. `dictate_hold` presses X
  (`OnDictationKeyDown`), waits for the recording, holds, releases
  (`OnDictationKeyUp`) and waits for the transcription: the recording must
  have lasted about the hold (so the release ended it, not the 30 s cap), the
  result must be `text` or `no speech` (nobody has to speak; a quiet room is
  `no speech`) and nothing may be sent. `dictate_discard` presses Dictate (the
  button's click handler), waits, then B (`OnCancelClick`, BackRequested's
  target): the state must be idle with no transcription, the prompt box
  unchanged and nothing sent. The gate requires the
  `dictate_hold: … stopped on release, nothing sent`, `dictation: discarded`
  and `dictate_discard: …` log lines and the two receipts
  (`autopilot-dictate-hold.txt`, `autopilot-dictate-discard.txt`), then
  deletes them. A FAIL names its cause: no microphone, no recorded consent,
  access denied, a missing model or language, or dictation itself. Its
  settings do not outlive the run;
- **API** — separate LAN gate (`scripts/validate-api.sh`):
  `spike|discovery|chat|stream|admission|disconnect|budget|tools|framing|embed|pull|delete|prefs|train|token|settings-token|compat|all` (chat, context budget,
  client-side tool proposals per [ADR 0004](adr/0004-tool-proposals.md),
  embeddings, pull, #118 preference/training-status probes). `admission` waits
  for the first SSE data chunk of a long streamed reply, then requires 503 on
  a concurrent chat. `disconnect` measures cancellation of a closed stream,
  requires `aborted (client disconnected)` in the console log, and
  `compat` checks the native Ollama routes; `delete` removes a trained model (#1075); `all` runs none of the three. Not wired into
  `validate-console.sh all` today — run it from another host on the LAN.

### The console is left as found

The gates seed `settings.json` (`routing`, `settings`) and their `set_model`,
`set_sampling` and other `set_*` autopilot ops save test values, and every
gate ends with `quit`. So for any gate or `all`, `validate-console.sh` first
records whether xllama is running, then stops it and saves the user's
`settings.json`, or notes that there was none. On exit (pass, fail or
interrupt) it stops the app and puts that file back, or deletes the gates'
copy, then relaunches the app if it was running before, so a LAN API client
gets the server back. Gates inside `all` still see each other's settings, as
before; only the end state changes. A backup it cannot read stops the run
before any gate. A restore that fails fails the run and keeps the copy in the
retained recovery directory and says how to put it back. `cleanup` does
not touch settings and does not relaunch.

Before a slot holder tells the console queue "done", the app must be running
and, with the LAN API on, answering `/health`. `deploy.sh is-running` alone
cannot say that: it counts any xllama process, so a headless probe that is
still exiting reads as running. Run the one shared step instead:

```bash
./scripts/console-ensure-running.sh
```

It waits for a headless process to exit (up to `CONSOLE_APP_EXIT_WAIT_S`,
default 60 s), starts the app if none remains, and waits for `/health` when
`api.flag` is present (`console_app_ensure_running` in
`scripts/console-app-state.sh`).

### When a gate fails, look at the screen

Verdicts come from grepping `xllama.log`, which cannot describe a failure that
never reached the log — the app dying at launch behind a system dialog being the
case that cost the most time (`dml-metacommands-runbook.md`). So every run keeps
the last two Device Portal screenshots, and a failing gate writes them out:

```text
  Screenshots of the failing run: /tmp/xllama-gate-shots/longchat-*.png
```

`-1.png` is the later frame. What they are worth depends on how the gate failed,
and the first console run of this feature corrected the original claim:

- **autopilot `error:`** — `ApRun` writes its marker _without_ exiting, so the
  app is still on screen showing the broken state. This is what the frames are
  for, and they deliver it.
- **timeout** — the app is alive and most likely stuck. Same.
- **marker `ok`, log grep rejects** — every gate script ends with `quit`, and
  that path does exit. Keeping two frames was meant to cover this; measured, it
  often does not. Polling is every 10 s and a gate can finish in ~20 s, so both
  frames can land after the app is gone — observed, both showing Dev Home. **A
  Dev Home frame is not a UI fault**; for this class the log is the evidence.

Frames are taken at every poll, except during `taesd` — the one gate that
asserts a duration (VAE decode under 1000 ms), and a screenshot is GPU work on
the same SoC. That is a list, not a sampling rate, because sampling less often
everywhere would only make the collision rarer while halving the evidence for
the nine gates that time nothing. `taesd` still gets its end-of-run frame, and
loses nothing it needed: its image-generation failure takes the autopilot
`error:` path where that frame is the right one, and its `vae_ms` failure is a
number already in the log that no screenshot improves.

`XLLAMA_GATE_SHOTS=0` disables capture entirely; `XLLAMA_GATE_SHOTS_DIR` chooses
where the frames land.

Run an individual gate while debugging:

```bash
./scripts/validate-console.sh routing
./scripts/validate-console.sh settings
./scripts/validate-console.sh gguf
./scripts/validate-console.sh longchat
./scripts/validate-console.sh kvsnap
./scripts/validate-console.sh coderpaste
./scripts/validate-console.sh thinkcut
./scripts/validate-console.sh thinkdone
./scripts/validate-console.sh genroom
./scripts/validate-console.sh taesd
./scripts/validate-api.sh all          # spike + discovery + chat + stream + admission + embed + budget + tools + framing + prefs + train + pull
./scripts/validate-api.sh disconnect   # closed stream releases the session (not in all)
./scripts/validate-api.sh compat       # native Ollama routes, num_ctx, keep_alive (not in all)
./scripts/validate-console-training.sh rate   # preference UI path
./scripts/validate-console-training.sh rate-stale   # negative control (F04)
./scripts/validate-console-training.sh device-train   # headless Lane B, retention gate set
./scripts/validate-console-training.sh inapp-train   # Phase 11 flow through autopilot
./scripts/validate-console-training.sh inapp-train-cancel   # the same flow stopped mid-training
```

### Ollama residency with the console app

`validate-api.sh compat` checks leases on a session the API loads. The console
app's side needs the pad, on the same build
([Model residency](api-endpoint.md#model-residency-keep_alive-apips)):

1. With the GUI's selected model resident after a GUI turn, `GET /api/ps`
   shows it with `owner` `console` and no `expires_at`. A native request for
   that model with `keep_alive: "10s"` is answered, and `/api/ps` still shows
   no `expires_at`; after 15 s the model is still listed.
2. An empty `/api/generate` for that model with `keep_alive: 0` is HTTP 409
   `{"error":"model is in use by the console app"}`, and `/api/ps` still lists
   it.
3. From a LAN host, load another model (`/api/generate`
   `{"model":"<other>"}`), then the GUI's selected model again with
   `{"model":"<gui-model>","keep_alive":"60s"}`: `/api/ps` shows `owner` `api`
   and `expires_at`. Within the minute, send a GUI turn without changing the
   selection. `/api/ps` then shows `owner` `console` and no `expires_at`, the
   turn did not reload the model (`xllama.log` has no new load), and after the
   minute the model is still resident.

Training gates count only what the current run created: the chat `serve`
journaled and opened for the run, exactly one new `like` carrying the run id for `rate`, and a fresh
`result.json` for `device-train` and `inapp-train`. Both training runs set the
retention gate and fail without its two readings in `result.json`. `inapp-train`
drives the Settings flow through autopilot (`rate`, `start_train`,
`train_status`) on the one sample it rates: it sets the user's `samples.jsonl`,
LocalState `manifest.json` and `training\job.json` aside and puts them back, names the run
`Gate <run id>` and removes the trained model it published under that name
(`gate-run-…`; a run never replaces another trained model, #1076), and refuses
to start when the portal cannot list the folder. It also requires the run's
`outcome` to be `published`, `training/outcome.json` to name the run's id, and
the provenance to carry that id and display name. `lora-rt` uploads the adapter
of the host job `training/jobs/qwen25-coder-0.5b-marker.json` as trained model
`lora-rt-gate` (`adapter.gguf`, a schema 2 provenance on `qwen25-coder-0.5b`,
`.complete`), selects it, and passes when the log shows the runtime LoRA
applied and a chat of this run carries the marker; the base must already be
downloaded, and the gate removes what it uploaded. The install and the removal
are `scripts/console-install-adapter.sh` (`install <dir>`, `remove <id>`). The
same script puts any other adapter on the console. It installs only on a base
that matches its catalogue pin, never over another trained model, and writes
`.complete` last. `inapp-train-cancel` stops the same flow 60 s
in (the autopilot `start_train` timeout asks for the stop that Cancel asks for)
and passes when the outcome is `cancelled`, `result.json` says `aborted`, and no
model or manifest entry was published. Each chat gate pins its starting settings
(system prompt, greedy sampling) and restores `settings.json` afterwards; a
failed upload (the portal answers a full disk with 500) stops the gate. `serve`
removes the model and manifest override it uploaded and puts back any
LocalState `manifest.json` the user had, on success and failure alike. The
`serve-stale` and `rate-stale` modes make the current run fail while history
holds successes, and pass only when the gate reports that failure. Set
`XLLAMA_EXPECTED_PFN` to refuse a different installed package before any
upload.

## Repeated hybrid context shifts (#725)

Provision `lfm25-350m` and `lfm25-1.2b-instruct` from the catalogue and set
`XLLAMA_EXPECTED_PFN` to the installed package full name from the selected build.
Use a fresh output directory under `bench/results/` for each console and package;
the gate refuses an existing one.

```bash
./scripts/validate-console.sh longchat-repeat bench/results/<date>-hybrid-shifts-series-s
```

Each arm streams the GGUF once through Device Portal to verify its catalogue
SHA-256 before launching the app. The campaign seeds the same 12 conversation
rounds as `longchat`, selects the GGUF model and sends 36 greedy follow-ups
with a 64-token generation limit. Every send must finish with one native
generation record. At least two distinct sends per model must log a recurrent
state rebuild. Failed checks return a nonzero status.

The output records the package, harness commit and Device Portal platform/OS.
Each model directory contains the observed checkpoint hash, seed and autopilot
inputs, verified model and sampling settings, completion marker, scoped log and
`shifts.json`. Every shift records the
number of surviving tokens, pinned prefix, restored prefix, evicted tokens,
new tokens, prefill duration and intervening completed sends. New tokens equal
the prefill count minus the surviving tokens replayed after prefix restoration.
Commit the directory with the package artifact digest and source CI run; only
that package-bound receipt is Series S evidence for #725.
See the [Series S results](../bench/results/2026-12-30-hybrid-shifts-series-s/README.md) for both models.
The [Linux checkpoint receipt](research/evidence/2026-11-28-hybrid-shifts/receipt.json)
covers the 128-token cold-continuation tests.

## Reduced-SKU smoke (not in `all`)

Research-stripped package: no LAN, no USB, no headless flags. Autopilot remains.
Procedure and restore: `docs/release-readiness.md` §10.

```bash
./scripts/validate-console.sh store
```

Asserts (1) first-run catalogue download of `lfm25-350m` or an already-provisioned
line after `install-latest-build.sh --store`, (2) GGUF chat saved with a title,
(3) `set_api` is rejected with `LAN API not available in Store SKU`.

## Benchmark evidence

Use `scripts/bench-xbox-ort.sh` and the fixed prompts described in
[`bench/README.md`](../bench/README.md). A comparison row must come from one
atomic CSV record; never combine the best prefill, decode and RAM values from
different runs.

**Preflight — verify the on-device config is pristine.** `--threads` swaps
`models\<name>\genai_config.json` on the device and restores it on exit, but a
crashed or pre-restore-era sweep can leave the swap in place (observed twice: a
t8 residue, and a t4 residue found 2026-07-25). The shipped
`smollm2-360m-cpu-int4` asset sets `intra_op_num_threads` to 6 since
2026-07-25 ([benchmarks.md](benchmarks.md)); any other value, or a missing key,
is drift. Before any measurement session:

```bash
./scripts/deploy.sh fetch-file "$(./scripts/deploy.sh pfn)" genai_config.json \
    /tmp/cfg.json 'models\smollm2-360m-cpu-int4'
grep -q '"intra_op_num_threads": 6' /tmp/cfg.json || echo "DRIFT: restore the pristine config first"
```

The UI process keeps one GPU engine busy while the app is idle (observed on
1.7.0.1533, #444). Stop the app before an idle check of the console; the
harness starts it again in headless bench mode.

After adding or changing committed evidence:

```bash
python3 scripts/generate-benchmark-summary.py
python3 scripts/generate-benchmark-summary.py --check
```

Record raw CSV/JSONL output under `bench/results/`, update the appropriate
research verdict or changelog entry, and let the generated summary own the
comparison table.

## Campaign T3 — new GGUF catalogue candidate

A candidate enters the manifest with status `catalogue` after host T1, then a
Series S session decides it. Use the CI MSVC unified package (`xllama-appx`) and
`xbox-env`. Do not treat host tok/s as a Series S result. Fix the PASS bar in
[model-matrix.md](model-matrix.md) before the run.

```bash
source ~/.config/xllama/xbox-env
./scripts/install-latest-build.sh --provision   # clean LocalState, no stale GGUFs
./scripts/provision-models.sh <candidate> <peer>
export XLLAMA_EXPECTED_PFN="$(./scripts/deploy.sh pfn)"
for m in <candidate> <peer>; do
  ./scripts/bench-xbox-ort.sh "$m" --hardware xbox-series-s --runs 4 --out bench/results/<date>-catalogue-gates.csv
done
# H9 goes through the LAN API: bench mode never binds the port.
./scripts/validate-api.sh spike
./scripts/eval-xbox-models.sh --models <candidate>,<peer> \
  --out bench/results/<date>-catalogue-gates-h9.jsonl
```

- `eval-xbox-models.sh` truncates `--out` before writing, so never point it at
  the canonical H9 file (`quality.source` in `bench/benchmark-summary.json`,
  currently `2026-09-30-h9-rescore.jsonl`). Only that file feeds the published
  H9 column. Append a
  shipped candidate's rows to it and add the score to `check-coherence.py`.
- Record the package next to the CSV as a JSON sidecar with `run_id`,
  `head_sha`, `sha256` and `expected_pfn` (see
  `bench/results/2026-09-30-catalogue-gates.json`).
- PASS moves the row to §A1 and adds a `bench/benchmark-summary.json` row.
  FAIL becomes `reject — measured` in §F and removes the manifest entry.
- Candidates that use a reasoning template also fail on any visible
  `<think>` / `</think>` in H9 output.

Closed 2026-09-30: `phi4-mini` PASS (#268); MiniCPM5-1B (#267) and
Gemma-3-1B (#269) rejected — measured.

## SSD MoE CPU acceptance on Series S (#481)

Run this gate on the integrated Windows Reader after [#479](https://github.com/gianlucamazza/xllama/issues/479) is accepted and the native worker and checkpoint parity gates in [#480](https://github.com/gianlucamazza/xllama/issues/480) pass for the model under test. Record a missing candidate as `BLOCKED` and the unexecuted console trials as `NOT_RUN`.

1. Obtain exclusive, authorized Device Portal access within the operator's usage budget. Use the candidate's CI MSVC unified package. Record the source commit, actual checkout (including a PR test merge), llama.cpp pin, workflow run, inner MSIX SHA-256, manifest version and existing installed identity. Use `sha256sum "$msix"` and `python3 scripts/package_identity.py identity "$msix"` on the downloaded MSIX. Install it in place, preserve LocalState, and set `XLLAMA_EXPECTED_PFN` to the verified installed package full name.
2. Record Series S device/OS evidence, foreground state, App/Game designation and app-reported memory quota. Bind checkpoint digest and length to the open Reader handle. Record the prompt, template, context, CPU kernel, workers, cache and staging budgets, admission breakdown and reserve. Keep credentials outside receipts.
3. Verify that ordinary startup leaves streaming disabled. Use the candidate PR's activation for each declared CPU profile. Keep a new run-scoped log for each attempt, including its model termination, trace completeness, logical Reader bytes and sampled working set. Preserve persistent one-shot claims. When a claim prevents a trial, record `BLOCKED` for that trial.
4. Exercise normal completion, stop during an outstanding read, and a controlled read error after dispatch. For an overlapped Reader, record the terminal status and transferred byte count for each pending request, including a completion racing cancellation. Keep the buffer, event, `OVERLAPPED` and handle alive through completion. An incomplete expert slice must never reach a worker. See Microsoft's [ReadFile](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-readfile) and [CancelIoEx](https://learn.microsoft.com/en-us/windows/win32/api/ioapiset/nf-ioapiset-cancelioex) contracts.
5. Use the candidate's controlled quota-pressure fixture during a pending read. Record the admission or stop decision, pending bytes and reserve. With a disposable checkpoint fixture, verify that the application denies writer acquisition while the Reader owns the file. A controlled path-replacement attempt must either be refused by Windows or leave the open handle serving the original bytes. Keep the operator's models intact.
6. For cancellation, pressure and read failure, retain evidence of worker drain before slot reuse, resource closure before release of the process compute permit, and subsequent writer reacquisition. Check that refusal or failure propagates to the application without falling back to a full resident load. Preserve failed attempts and partial traces.

Record the CPU verdict for that package and checkpoint in [#481](https://github.com/gianlucamazza/xllama/issues/481). The earlier [8B fork runs](research/evidence/2026-11-16-moe-8b-console/README.md#result) reached EOS with `stop_reason: error` and a partial trace. GPU execution has its own acceptance gate.

## Quant ripin regression (same catalogue id)

Changing the GGUF behind an existing id (for example the LFM2.5 QAD Q4_0 ripin,
#270) needs a no-regression run against the recorded rows in
[model-matrix.md](model-matrix.md) §A1. Fix the bar first. #270 used H9 ≥ the
old score, median decode ≥ 0.9×, and `peak_ws_mb` ≤ +10%. A FAIL reverts that
id's pin.

`provision-models.sh --force` uploads the new file but leaves the old one in
place, and the app loads the first `.gguf` in directory order. The script names
that file and does not write `.complete` while it is there. Start from a clean
install (as above), or delete the old file with
`./scripts/deploy.sh delete-file <pfn> <old>.gguf 'models\<id>'`.

`provision-models.sh` checks every file against its catalogue pin, the rule the
app itself applies (`first_unsatisfied_pin`): exact `approx_bytes`, and the
`sha256` when the entry pins one. It refuses a download that does not match,
uploads again a file whose size on the console differs, and writes `.complete`
only when every file matches (a file it found already there is fetched back and
hashed once). Host test: `tests/test_provision_models.py`. Every bench
row must report the new `quant`, and the default prompt (`n_prompt_tok` 298)
keeps runs comparable.

Closed 2026-09-30: all three LFM2.5 ids PASS on QAD Q4_0. `lfm25-230m` passed
only after the #243 scorer fix, which moved its Q4_K_M baseline from 2/8 to 1/8.

## Troubleshooting

- `./scripts/deploy.sh diagnose-startup` — process state, log and crash dumps.
- `./scripts/deploy.sh get-log` — current `xllama.log`.
- Remove a stale `bench.flag` before UI/autopilot runs. It is uploaded only when
  `install-latest-build.sh --bench` is used.
- Reinstall with a higher package revision for an in-place update; a same-version
  package with different contents is rejected.
- **LAN API unreachable although the log says `api: listening on 0.0.0.0:11434`**
  (#603). TCP connections to 11434 time out, packets dropped rather than
  refused, while Device Portal on 11443 answers. Cause: installing in place a
  package version that is already installed. Reproduced on Series S
  (OS 26100.9662) with 1.9.0.1976 and 1.9.0.1977: one such install was enough,
  whether the app was stopped first or not. Restarting the app does not help.
  Installing a newer revision in place does, and `/health` answers on the
  first launch. The likely mechanism is that re-registering the same version
  does not re-create the inbound rule the OS derives from
  `privateNetworkClientServer`. `deploy.sh` therefore skips a version that is
  already installed (it reads Name and Version from the package's manifest)
  unless given `--force-reinstall`, which reproduces the fault. To recover,
  install any newer revision.
- Detailed Device Portal behavior: [device-portal.md](device-portal.md).

## Release acceptance

A hardware-sensitive change is complete only when the relevant automated gate
passes on the target console and the package version, raw evidence and outcome
are recorded. Do not revive closed historical experiments unless new evidence
changes a documented constraint.

For a release package, also record:

- If perf-relevant PRs (decode loop, prefill or a sampler chain) merged since
  the last remeasure, run `scripts/bench-headline-remeasure.sh` on the release
  package before tagging. Protocol, output and publishing:
  [bench/README.md § Release headline remeasure](../bench/README.md#release-headline-remeasure).
- Capture the D3D12 backend selftest with
  `./scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --out <release record>/receipts/d3d12-selftest.csv`.
  Use `xbox-series-x` for Series X. The verifier requires all expected cases
  exactly once and the matching `-declared` host in every row. Bind a separate
  Device Portal `/api/os/info` receipt (Platform and OS) and exact installed
  package identity to the same console and run. Set `XLLAMA_EXPECTED_PFN` to
  the approved installed package full name. The selftest checks it before
  stopping the app and again before saving the downloaded receipts. Add `--capabilities` on a
  supporting build to collect the feature-query JSON from that run.
  The run must be under the Game designation: an App run reports
  `GATE=CORRECTNESS-PASS`, which is not a release acceptance
  ([release-readiness.md D1](release-readiness.md#d1--game-vs-app-designation)).
  Replay with `python3 scripts/verify-d3d12-selftest.py RECEIPT.csv --hardware xbox-series-s --run-log RECEIPT.log`;
  the script keeps that run's log slice beside the receipt.
  Omitting `--hardware` checks the cases without asserting a SKU, including
  historical receipts whose producer hardcoded `xbox-series-s`.
- When a change touches the D3D12 submission path, capture the fault probe with
  `./scripts/bench-d3d12-fault.sh --hardware xbox-series-s --out <record>/d3d12-fault.json`
  on a Developer Mode package with the chosen chat model provisioned. It
  needs no knob, and the script writes only the flag. `XLLAMA_EXPECTED_PFN` binds the package as for
  the selftest. Replay with
  `python3 scripts/verify-d3d12-fault.py RECEIPT.json --hardware xbox-series-s --run-log RECEIPT.log`.
  Receipt and pass rule:
  [gguf-gpu-decode.md](gguf-gpu-decode.md#console-fault-probe-d3d12faultflag).
- To record why the platform refuses a COPY command queue
  ([#941](https://github.com/gianlucamazza/xllama/issues/941)), run the queue probe with
  `./scripts/bench-d3d12-queues.sh --hardware xbox-series-s --out <record>/d3d12-queues-game`
  on a Developer Mode package. It launches the app six times, once per queue
  sequence, needs no knob and no model, and writes only the flag. Each receipt
  records `app_memory_limit_mb`; run it once under Game and once under App, into
  two directories. `XLLAMA_EXPECTED_PFN` binds the package as for the selftest.
  The result is a classification, not a pass: replay with
  `python3 scripts/verify-d3d12-queues.py <record>/d3d12-queues-game --hardware xbox-series-s`,
  which fails only when the receipts are not a trustworthy record or the
  recorded classification differs from the recomputed one. Sequences, receipt
  and decision rule:
  [gguf-gpu-decode.md](gguf-gpu-decode.md#console-queue-probe-d3d12queuesflag).
  The second experiment adds `--campaign state` to both commands, into its own
  directory: six launches that each build one kind of backend-like device
  state before the COPY create
  ([preregistration](gguf-gpu-decode.md#second-experiment-backend-like-state-before-the-copy-create)).
  The third and fourth add `--campaign init` and `--campaign capture`, each
  into its own directory with no d3d12 knob file in LocalState: the backend's
  own init through one stage per launch, then that init followed by the old
  capture's COMPUTE create and release before the COPY create
  ([init](gguf-gpu-decode.md#third-experiment-the-backends-own-init-one-stage-per-launch),
  [capture](gguf-gpu-decode.md#fourth-experiment-the-captures-own-order-on-the-backends-device)).
  The fifth adds `--campaign isolate` the same way: six sequences after the
  whole selftest, each launched `--repeat` times (default 3) round-robin, 18
  launches of about a minute each, read by which sequences ever hang the device
  ([isolate](gguf-gpu-decode.md#fifth-experiment-which-queue-steps-hang-the-device-repeated)).
  A Device Portal request that times out mid-campaign aborts the run: keep
  its partial receipts apart and run the whole campaign again.
  See the available profiles in
  [gguf-gpu-decode.md](gguf-gpu-decode.md#d2--implementation-decided-against-the-pinned-llamacpp).
- The package's build provenance: `gh attestation verify` on the exact MSIX, as
  in [install-release.md](install-release.md#4-verify-sha-256).

## Recorded 2026-09-28 validation

The [source/package-bound record](../bench/results/2026-09-28-console-api-validation.json)
separates the controlled candidate console/LAN campaign from the exact main
shipping-package smoke. Full console gates ran against production-identical
candidate sources; the main package additionally passed health/chat/pull, both
embedding contract suites and maximum BGE input. It records failed/inconclusive
trials and avoids assigning cumulative process high-water marks to one model.
Automated doc/coherence checks do not replace those runtime observations.

## Controlled model-writer and KV fallback probes

Run these against the expected CI MSVC package, with the console credentials
loaded and `XLLAMA_EXPECTED_PFN` set to its full package identity. Use a private
output directory: the harness backs up settings, conversations and KV metadata
and restores every tracked original byte before restarting the normal app.

```bash
python scripts/validate-model-writer.py --out /private/writer-proof \
  --model-backup /private/LFM2.5-350M-QAD-Q4_0.gguf \
  --embedding-backup /private/bge-m3-Q8_0.gguf
python scripts/validate-kv-fallback.py --out /private/kv-proof
```

The writer probe verifies independently pinned weight backups before deleting
console weights to force real remote transfers. Both GUI/API ownership directions
must reject the competing writer without changing its files, preserve adapters,
verify downloaded hashes and recover after completion. The reverse trial releases
the GUI selection when streamed API download progress arrives; a transfer that
finishes before admission is inconclusive, not a concurrency PASS. API/API requests
may serialize and both succeed; that result alone does not prove overlap.

The KV probe forces a divergent saved assistant reply and requires the hybrid
fallback's complete prompt count and greedy output to match a fresh cold session.
It also sends native and OpenAI embedding requests while the GUI is generating
and requires their respective 503 error envelopes. A missing overlap fails the
probe; do not reinterpret a sequential 200 response as a busy-path validation.

## Independent Series X acceptance (#374)

The owner accepted Series X support on 2026-11-15 following Joshua Henne's independent
runs. His later 1.7.0.1626 campaign has a separate device receipt, recorded routing failure
and package binding. [Support decision](positioning.md#series-x) · [Eidon Labs campaign](../bench/results/2026-11-16-series-x-422/README.md).

weiting-tw independently captured Device Portal's Series X platform and installed package
1.7.0.1495. The project verified all 23 payload digests, nine catalogue weight digests
and the release MSIX binding for that campaign.
Current-package project validation still requires the matched Series S/X matrix and console
and API gates below. [Device receipt](https://github.com/weiting-tw/xllama/blob/d42e60157d56ca2a663a70b1255ab4ffc41ce84f/bench/results/2026-11-15-series-x/device-receipt.json) · [Package provenance](https://github.com/weiting-tw/xllama/blob/d42e60157d56ca2a663a70b1255ab4ffc41ce84f/bench/results/2026-11-15-series-x/provenance.json) · [Verification and remaining gate](https://github.com/gianlucamazza/xllama/issues/422#issuecomment-7238804795).

1. Select an immutable upstream candidate SHA and its CI **MSVC unified**
   `xllama-appx`. Record CI run, package SHA-256, package full name and revision,
   submodule pin and a Device Portal OS/device-info receipt. Record the device
   family separately from any operator-declared benchmark profile. Redact
   credentials, serial numbers and network addresses; omit tester names unless
   credit was requested.
2. Follow [install-release.md](install-release.md) for Developer Mode setup and
   the prerequisites above. Back up required LocalState data before any uninstall.
   Set `XLLAMA_EXPECTED_PFN` to the verified installed package; never use a
   floating "latest" package for an acceptance receipt.
3. Run the existing console and API suites against that fixed package, capturing
   stdout/stderr and exit codes independently:

   ```bash
   source ~/.config/xllama/xbox-env
   ./scripts/validate-console.sh all
   ./scripts/validate-api.sh all
   ```

   Follow the affected training gates above if training is in the candidate's
   scope. Test default chat, model switching, CPU and supported GPU routing,
   load/reload, generated output, cancellation and GUI/API compute overlap.
   A failed or unavailable gate is FAIL/BLOCKED, never a successful partial suite.

4. Record model-file hashes, fixed prompt hashes, context/sampling settings,
   individual cold-load and warm repeats, prefill, decode, measured TTFT,
   memory scope and any crashes/hangs. Use the methodology in `bench/README.md`.
   For XAB text capture select `--profile series-x-devmode --include text`.
   The manifest and the package echo identify the operator declaration. Keep the
   observed device receipt alongside that manifest. Other XAB workloads still
   require separate Series X qualification. Interpret historical CSVs using their
   original labels and campaign receipts. [Hardware identity for text campaigns](../bench/README.md#hardware-identity-for-new-text-campaigns).
5. Submit a new campaign directory with raw results, logs, source/package/model/
   prompt hashes, observed device identity, invocation/exit records and a manifest
   of file SHA-256s. Run applicable CSV and sidecar admission checks and the
   generated claim checks. A valid schema alone does not prove a run occurred.
6. Review under #374: compare against existing gates on the same device and
   package, investigate failures and record limitations. Only then update the
   canonical model/hardware status and public wording. Do not pool Series X,
   Series S, Linux or WARP results.

## Capability discovery package

This package fills cells of the hardware capability matrix,
[uwp-constraints.md §15](uwp-constraints.md#15-hardware-capability-matrix).
**Hardware validation is open on both SKUs.** No run of this package is
committed: Series S App, Series S Game, Series X App and Series X Game are all
`NOT_RUN`. The Series S values already in the matrix come from earlier
receipts, which it cites one by one.

Run it four times, once per SKU and designation, on one fixed CI MSVC unified
`xllama-appx` package. Never pool the runs, and never fill a cell from an
external operator's run.

### Binding for every run

1. Package. Set `XLLAMA_EXPECTED_PFN` to the installed package full name and
   keep the MSIX SHA-256 and CI run, as in
   [Independent Series X acceptance](#independent-series-x-acceptance-374).
2. SKU. Keep the Device Portal platform and OS, without serial or computer
   name:

   ```bash
   source ~/.config/xllama/xbox-env
   source scripts/wdp-curl-auth.sh
   wdp_setup_curl_auth
   curl --fail "${CURL_AUTH[@]}" "$(wdp_base_url)/api/os/info" |
       python3 -c 'import json, sys; d = json.load(sys.stdin); print(json.dumps({k: d[k] for k in ("Platform", "OsVersion")}))' >os-info.json
   ```

3. Designation. Set App or Game in Dev Home (tile, View details, App type),
   start the UI process and keep its `[resources]` line. Headless probe
   processes do not print it; the D3D12 selftest logs its own
   `app_memory_limit_mb` line.

   ```bash
   ./scripts/deploy.sh start-app
   ./scripts/deploy.sh get-log | grep '\[resources\]' | tail -n 1 >resources.txt
   ```

   `app_memory_limit_mb=1024` is App and `5120` is Game
   ([uwp-constraints.md §14c](uwp-constraints.md#14c--app-versus-game-designation-gpu-budget-and-available-memory-2026-08-21)).
   Repeat this step after every probe: an install or upgrade can reset the
   designation (§5 continued).

### Probes and the cells they fill

Run from the repository root with `xbox-env` sourced. `<run>` is the campaign
directory for this SKU and designation. Pass `--hardware xbox-series-x` on a
Series X.

| Probe                                        | Command                                                                                                                                                                                                                                                                                        | Output and fields                                                                                                                                                              | Matrix cells                                                                                                                                                          |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `[resources]` line                           | Binding step 3                                                                                                                                                                                                                                                                                 | `exclusive_cpus`, `logical_cpus`, `app_memory_limit_mb`                                                                                                                        | Cores and logical processors; Capacity and process limit (Exposed by API, App / Game)                                                                                 |
| D3D12 selftest with capability report        | `./scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities --out <run>/d3d12-selftest.csv`                                                                                                                                                                                     | `<run>/d3d12-selftest.capabilities.json`: feature level, shader model, UMA and coherence, wave ops, lane counts, native 16-bit ops, queues, local-segment memory; the CSV rows | Feature level, Shader model, Binding, heap tiers and root signature, Wave ops, Wave lane count, Native 16-bit shader ops, Compute and copy queues, Cache-coherent UMA |
| Q4_K GEMV density (`gpugemv.flag`)           | `./scripts/bench-gpugemv.sh --hardware xbox-series-s --out <run>/gpugemv.csv`                                                                                                                                                                                                                  | `kernel`, `packed_gbs`, `checksum_ok`, `d3d12_ran`, `gpu_timestamp`, `host`; the `xllama.log` line `gpugemv: kernel=… WaveOps=… WaveLaneCountMin=… WaveLaneCountMax=…`         | Packed int8 dot product, Shader model (Measured); GPU read                                                                                                            |
| GPU STREAM (`gpubw.flag`)                    | `./scripts/bench-gpubw.sh --hardware xbox-series-s --out <run>/gpubw.csv`                                                                                                                                                                                                                      | `read_gbs`, `checksum_ok`, `d3d12_ran`, `host`                                                                                                                                 | GPU read (the STREAM cross-check in the §14d notes)                                                                                                                   |
| GPU decode step D1 (`gpustep.flag`)          | `./scripts/bench-gpustep.sh --hardware xbox-series-s --out <run>/gpustep.csv`                                                                                                                                                                                                                  | `kind`, `variant`, `process`, `median`, `uma`, `cc_uma`, `host`                                                                                                                | Cache-coherent UMA                                                                                                                                                    |
| CPU STREAM (`membw.flag`, no wrapper script) | `printf xbox-series-s >membw.flag`, then `./scripts/deploy.sh upload-file membw.flag "$(./scripts/deploy.sh pfn)"`, `./scripts/deploy.sh start-app`, and after `membw-result.csv.done` appears, `./scripts/deploy.sh fetch-file "$(./scripts/deploy.sh pfn)" membw-result.csv <run>/membw.csv` | Read, copy and triad GB/s at 1 thread and full width                                                                                                                           | CPU read                                                                                                                                                              |
| Heap ceiling (`ramceil.flag`)                | `./scripts/bench-ramceil.sh --hardware xbox-series-s --out <run>/ramceil.csv`                                                                                                                                                                                                                  | `committed_mb`, `working_set_mb`, `avail_phys_mb`, `gpu_budget_mb`, `host`                                                                                                     | Heap ceiling; GPU LOCAL budget; Capacity and process limit (Measured)                                                                                                 |
| NVMe read (`diskbw.flag`)                    | `./scripts/bench-diskbw.sh --hardware xbox-series-s --out <run>/diskbw.csv`                                                                                                                                                                                                                    | `pattern`, `threads`, `unbuffered`, `read_gbs_first`, `read_gbs_best`, `host`                                                                                                  | Sequential read, Random 2 MiB read                                                                                                                                    |
| CPU thread sweep                             | `./scripts/bench-xbox-ort.sh <model-dir-name> --threads N` for each N; an App run instead needs the UI process more than 20 seconds after launch (§5 continued)                                                                                                                                | One CSV row per thread count                                                                                                                                                   | Usable worker threads                                                                                                                                                 |

Replay the selftest receipt with
`python3 scripts/verify-d3d12-selftest.py <run>/d3d12-selftest.csv --hardware xbox-series-s --run-log <run>/d3d12-selftest.log --capabilities <run>/d3d12-selftest.capabilities.json`.
Under App only its correctness gates apply (`GATE=CORRECTNESS-PASS`).

These cells have no probe in the repo and stay `NOT_MEASURED` after this
package: DirectStorage, vector ISA and caches (no CPUID or cache-topology
capture), fp16 and int8 arithmetic throughput, and COMPUTE/COPY engine
overlap.

### Acceptance

- A cell changes from `NOT_MEASURED` only with a committed receipt under
  `bench/results/` that binds the package version and SHA-256, the SKU
  (`os-info.json`) and the designation (`resources.txt`, or the selftest's own
  `app_memory_limit_mb` line). A receipt missing any of the three leaves the
  App / Game cell `NOT_MEASURED`; that is why several Series S Game cells are
  `NOT_MEASURED` although a result exists.
- A bandwidth or arithmetic result goes into `bench/hardware-peaks.json`
  (§14d). The matrix names the JSON path and never restates the rate.
- The first project Series X receipt also removes Series X from
  `CAPABILITY_UNMEASURED_SKUS` in `scripts/check-coherence.py`, in the same PR.
- Run `python3 scripts/check-coherence.py` after editing the matrix: it checks
  every cell's grammar, that links resolve, and that peak rates are referenced
  through §14d only.

## Diffusion peak-memory receipt

For new packages exposing `process_peak_ws_mb` in `diffuse-result.csv`, retain
the fresh result and run-scoped launch log together with the exact package hash.
A positive value is the Windows process-lifetime peak working set, including
launch preload, measured after image encoding. Start a new process for each
trial; do not subtract a baseline or label the result as GPU memory. Zero or
a missing column does not prove a peak-memory gate. The TAESD sampler remains
separate evidence of sampled current private working set.
