# Using xllama on Xbox Series S and Series X consoles

Gamepad UI for the on-console **demo shell**. Supported on Series S and Series X. The project measures on Series S. Repairs and Series X results contributed by Eidon Labs Inc (Joshua Henne and Aletheia). Published speed figures are Developer Mode (Game designation) measurements on Series S; Store (App-mode) speeds are not measured — see [editions.md](./editions.md). The product is the local
inference stack (games and assistants), not this chat surface — see
[positioning.md](./positioning.md). For sideload steps see
[install-release.md](./install-release.md); for recommended models and settings see
[recommended-config.md](./recommended-config.md); for the engineering background see
[technical-report.md](./technical-report.md).

## First launch — choose a model

On a first launch the app shows a **Before you start** dialog. Store edition
text (verbatim):

> xllama runs language models on this device. Your prompts and replies are processed on the console and are not sent to the developer. No model comes with the app: after this notice you choose one, and the app connects to the internet to download model files from Hugging Face only when you choose a model. The download request shows your IP address and the model you chose to the service that hosts the file. If you open "Report inappropriate generated content" in Settings, your browser opens a public GitHub page, and anything you submit there is visible on GitHub. Generated text can be inaccurate, biased, or inappropriate. Independent project, not affiliated with or endorsed by Microsoft.

Developer Mode text (verbatim):

> xllama runs language and image models on this device. Your prompts and replies are processed on the console and are not sent to the developer. The app connects to the internet to download model files only when you start a download; the download request shows your IP address and the model you chose to the service that hosts the file. If you turn on the LAN API in Settings, other devices on your network can send prompts to this console and read the replies. If you open "Report inappropriate generated content" in Settings, your browser opens a public GitHub page, and anything you submit there is visible on GitHub. Generated text and images can be inaccurate, biased, or inappropriate. Independent project, not affiliated with or endorsed by Microsoft.

After you accept it, the app opens **Choose a model**.

No model comes with the app (the MSIX is ~20.5 MB) and none is downloaded on
its own. **Choose a model** lists the chat models of the catalogue
with their download size and their measured decode
speed on a Series S in Developer Mode (Game designation; see [editions.md](./editions.md)). A finished catalogue download is marked **downloaded**. The catalogue's recommended model (**LFM2.5-350M** QAD
Q4_0, ~219 MB) is preselected and marked **Recommended**. **Download** fetches
the model you picked from its source with a progress bar, writes it to
`LocalState\models\`, and opens the chat. **Later** closes the choice without
a download: the status line says no model is chosen, and **Run** opens the choice again; the
model list in **Settings** works too.

The console needs internet access for the download. After that, the app only
goes online to download a model you choose and don't have yet. The optional LAN API, off
by default, accepts connections only from your local network and needs no token unless one is set (in Settings or with `api-token.txt`). If the download
fails, the status line says why; press **Run** to try again (your prompt is
kept). Each file gets three tries, 1 s and then 2 s apart. A connection that
drops, a server that stops sending for 60 s, or a file whose SHA-256 does not
match the catalogue counts as one failed try. So a stalled download ends
within about 3 minutes with a message such as `Download stalled on
model.gguf: no data for 60 s`, instead of waiting with the progress bar stuck. A file is complete once the size the catalogue pins has arrived, even if the server keeps the connection open; its SHA-256 then decides. Provisioning via Device Portal or USB
(`E:\xllama\models\<name>`) is described in
[model-selection.md](./model-selection.md).

Models are made by their authors and used under their own licences. Most download
directly from the author's or a community quantizer's Hugging Face repository; a
few converted builds download from this repository's `models-v1` release, and
their upstream licences apply (see each model's source card). xllama doesn't
sell models or apps.

<img src="media/xllama-app-home.png" alt="xllama chat view in Developer Mode, ready for a prompt, with lfm25-350m in the header and the LAN API panel visible (address redacted)." width="720">

## Chat

Type with the on-screen keyboard (or a USB keyboard) and send. When the pad
moves focus into a text field (the prompt or a dialog field), the caret starts
at the end of its text, so what you type is appended.

<img src="media/xllama-chat-multiturn.gif" alt="A multi-turn chat in xllama on the console: a question about the capital of France, two follow-up turns about a landmark and its Italian name, then the Settings dialog with the model picker. The LAN API address and the footer figures are redacted." width="720">

Video: [`xllama-chat-multiturn.mp4`](media/xllama-chat-multiturn.mp4).

Replies are shown formatted, not as raw Markdown (#851; [console check](../bench/results/2026-12-09-api-dictation-markdown-series-s/README.md)), as they stream and in
History:

- **bold**, _italic_, ~~strikethrough~~ and `inline code` (in amber);
- headings a little larger than the text, horizontal rules as a line, bullet,
  numbered and task lists (☐ / ☑), and indented block quotes;
- fenced code and tables in a monospace pane that scrolls sideways, with the
  code exactly as the model wrote it. A reply the model fenced whole as
  `markdown` or `md` is shown formatted, with its own code blocks in panes;
- a link as its text followed by its address in parentheses, and an image as
  its description and address. Nothing in a reply is a link you can follow,
  and HTML in a reply is shown as text.

While a reply streams, markup the next words decide (an opening `**`, a
half-typed link) is held back, so no `*` or `[` appears and then vanishes.
This rendering is a default and can change. The LAN API returns the model's
text as written; only the console view formats it.

The toolbar:

- **History** — saved conversations, newest first; focus starts on the first
  row. With the pad: **A** on a row opens it, **X** on a row deletes it
  (after a **Delete** / **Cancel** confirmation), **B** closes the dialog. The
  dialog buttons are **Open** (the selected row), **Clear all** (every
  conversation, after a confirmation) and **Cancel**. Each row's **✕** deletes
  it with a pointer or touch. Start a **New conversation** from the toolbar.
  History persists in `LocalState`.
- **Settings** — see below.
- **Image** — image generation, see below.
- **Address** (eye icon, between **Image** and **Run**; Narrator name **Show
  address**) — reveals the LAN API base URL in the header panel (below).
  Enabled only while the LAN API is listening; not in the Store build.

Generation shows live tok/s; **Cancel** stops a running reply.

The header shows the **chat model** (the one the pad uses) on the left. When
the LAN API is on, a panel on the right shows what the endpoint is doing:

- `● LAN API` — on or off (green listening, amber starting, red bind error).
  The address is not shown until you press **Address** in the toolbar: the
  base URL `http://<console IP>:<port>/v1` then appears on the next line and
  the button reads **Hide** (Narrator name **Hide address**). The address
  hides again after a short while, when you press **Hide**, or when focus
  leaves the button;
- the request being served (`▶ chat · granite42-3b · 12.4s`) or `idle`;
- requests served, `busy` rejections, and the last request's time and tokens;
- the last failed request in red, until a later request succeeds or for at
  most 10 minutes.

LAN requests may load another model than the chat model; the panel shows the
model each request used. If you press **Run** while a LAN request holds the
model, the status line says **Waiting for LAN API request to finish...** (or
**Waiting for the model to be free...** for a load or snapshot save) and your
turn starts when it is done.

Gamepad: **B** discards a dictation being recorded, cancels a running reply,
and otherwise does nothing — it does **not** leave the app. Use the **Xbox
(Guide)** button to quit. **View** clears the output, **Y** jumps to the prompt
box, **hold X** to dictate ([Dictation](#dictation-hold-x)), and inside a
dialog **B** closes it.
To read a long reply, scroll the output with the **left stick** or the
**triggers** (LT up, RT down); the whole reply is reachable, back to its first
line. The D-pad moves focus between controls and does not scroll the text.

Developer Mode only: the Store build has no **Like**, **Dislike**, or **Correct**
buttons (from the Store update after 1.13; Store versions 1.12 and 1.13 still
show them). Every completed assistant response has those actions. A correction requires the preferred answer. Each response can be rated
once; the choice is stored with the conversation and appended to
`LocalState\training\samples.jsonl`. A cancelled or failed turn keeps any visible answer in history as `[incomplete]`. A turn that fails before any answer (the model cannot load, another job holds it, the message is too long) is not kept: the status line says what to do and your message goes back into the prompt box. Feedback is available only for completed replies.

## Dictation (hold X)

Developer Mode only: the Store package does not use the microphone. You need a
headset or a USB microphone on the console.

**Hold X**, speak, and release X: what you said is written into the prompt box
at the cursor. It is **never sent** on its own; read it, edit it if needed, and
press **Run**. The **Dictate** button in the footer does the same with **A**:
press it to start (the microphone on it turns red), press it again to finish. **B**
discards a recording. While you speak, the status line shows the seconds and a
level meter; a recording stops by itself at 30 seconds.

There is no default language or model. The first time you dictate, **Set up
dictation** asks for:

- the **language** you will speak (a Whisper language code, such as `en` or
  `it`): dictation does not guess it;
- a **speech-to-text model** from the catalogue, with its download size and how
  much memory it uses while it transcribes. Whisper small (GPU) is more
  accurate, and the one that passes in Italian; Whisper base (CPU) is smaller
  ([model-matrix.md](./model-matrix.md#g2-speech-to-text-catalogue-series-s-probe)).

**Save** downloads the model if it is not on the console (progress in the
status line). The next step is the system's microphone prompt, the first time
only; answer it with the pad. Then dictate again. **Later** leaves dictation
off until you press X or Dictate again. **Settings** changes the language, the
model and the microphone (**System default**, or a microphone you pick; when a
picked one is not connected, dictation uses the default and says so).

The status line names every state: listening, transcribing, **No speech
heard**, **No microphone found**, **The microphone is not available** (a
microphone is connected but does not open; a muted headset microphone does
this, so unmute it), **Microphone access was denied** (in
Developer Mode the console's App privacy cannot change it; reinstalling the app
asks again), and **Busy** when a reply, an image or a training run is using the
console. Transcribing takes the console like an image does: a large chat model
may be unloaded first and loads again with your next message.

The audio stays in memory and is discarded after the transcription; it is never
saved ([privacy.md](./privacy.md)).

## Model tiers: chat, coding, thinking

The picker highlights a starting model and alternatives for balanced chat, a larger chat model, and coding. The labels follow the [Series S benchmark guide](benchmarks.md).

The catalogue is not one model in several sizes. Three kinds behave differently
in ways you will notice, and the picker does not explain them:

- **Chat** (the recommended LFM2.5-350M, the larger LFM2.5-1.2B / LFM2-2.6B, and
  heavier peers such as Llama-3.2-3B or Granite 4.2 3B, a ~2.2 GB download) — a
  2048-token context (LFM2.5-1.2B and Granite 4.2 3B: 4096). LFM2.5-350M is the model the first-launch
  choice recommends. In a long text with several similar facts, such as a list of codes, LFM2.5-1.2B
  can give the wrong one, and more often as the text gets longer; check its answer.
- **Coding** (`qwen25-coder-1.5b`, with `qwen25-coder-0.5b` as the fast tier)
  — the same UI, but the session opens a larger context, **8192 tokens** for
  the 1.5B and **4096** for the 0.5B, because the point of the tier is pasting
  real source. A paste that fills the 1.5B's window takes up to two minutes to
  read; the messages after it start in a few seconds. That is the only difference you
  set: there is no separate mode to switch on, the model's catalogue entry
  carries it. Qwen2.5-Coder-3B is no longer in the model list because its
  licence is non-commercial.
- **Thinking** (`lfm3-1.7b`, the reasoning tier, about 1 GB; and
  `lfm25-8b-a1b`, a 3.57 GB experimental download) — reasons
  before answering, on every turn. You **see the reasoning stream on screen
  while it generates**, and the message that is kept when it finishes holds
  only the final answer. The chain of thought is not saved to the
  conversation. LFM3 1.7B answered as well as Qwen3 1.7B with reasoning on
  and about 30 % sooner on Series S (#522); selecting it sets **Max new
  tokens** to its catalogue value, 1792. Most answers arrive in about 20 s,
  but about one hard question in five takes 50–70 s, and some still end at
  that limit. Its session opens an **8192-token** context, so the long reply
  still leaves room for the conversation. When a chat fills that window, the
  model reads what still fits again before it answers, which takes about a
  minute. The smaller LFM2.5 1.2B Thinking left
  the catalogue on 2026-12-02 (#981); a copy you already downloaded still
  works.

Two consequences of the thinking tier worth knowing before you blame the app:

- If the model spends its whole token budget reasoning and never reaches an
  answer, the turn is kept and says so:
  `(reasoning only — the answer did not fit; raise "Max new tokens" in Settings)`.
  The default **Max new tokens** is 512; raise it to 1024 for a thinking
  model. Short prompts usually finish under that budget; **hard multi-step
  questions may still never close the reasoning block** even higher
  (measured on the retired LFM2.5 1.2B Thinking: the “train leaves at
  14:05…” prompt spent 768 tokens still inside `<think>`, looping the same
  arithmetic). Prefer chat or coding tiers unless you want to
  watch a model reason. Console gate `thinkdone` pins a short happy path.
  **Reasoning budget** in Settings (off by default) caps the reasoning instead:
  at the limit the app closes the reasoning for the model and it answers with
  what is left of Max new tokens (below).
- **KV-cache reuse is skipped for thinking models.** The saved conversation holds
  the stripped answer while the cache holds the full reasoning, so the two can
  never match on the way back; reusing it would be wrong rather than fast.
  Returning to a thinking conversation therefore re-reads it, and the first turn
  after a switch is slower than it would be on a chat model.

## When the context fills up

Every model has a fixed context, and a long conversation eventually exceeds it.
What happens then is deliberate, and only one half of it is visible:

- **Old turns stop being sent.** The oldest turns are dropped from what the model
  sees so the newest ones and your reply still fit. **They stay on your screen** —
  the conversation is not edited — so the model can appear to forget something you
  can still read. Starting a new conversation is the way to clear it.
- **The reply keeps its room.** The prompt is budgeted so that the answer you
  asked for still fits alongside it, rather than being cut short in silence once
  the context is nearly full.
- **A single message longer than the whole context is refused**, not truncated.
  The status line says **Message too long for this model — shorten it, or lower
  Max new tokens in Settings**, the line under the reply shows the numbers
  (`prompt too long: the final user message needs N tokens plus M for the reply,
but n_ctx is C`), and the message goes back into the prompt box so you can
  shorten it. A new chat does not help: older turns are already dropped first.
  On a coding session that ceiling is 8192 tokens with the 1.5B coder, roughly
  20 KB of dense source, and 4096 with the 0.5B, roughly 10 KB. The reply's
  tokens come out of the same window.

## Settings (`[S]`)

- **Model** — ComboBox populated from the model catalogue
  (`uwp/models/manifest.json`; overridable, see
  [model-selection.md](./model-selection.md)). Selecting an entry with a
  download URL fetches it on the spot; entries without one expect USB or
  Device Portal provisioning. Each successful on-device personalize train
  (below) adds an entry of its own, marked _trained from <base>_ — a GGUF
  merged from your preference samples. A LoRA adapter uploaded as a trained
  model is marked _LoRA adapter on <base>_; selecting it downloads its base
  if the console does not have it yet.
  The read-only **Runtime LoRA** line shows the selected entry's adapter and
  scale, or `none`. A copy already on the console is marked _downloaded_.
- **Downloaded models** — both editions. Lists catalogue-style model
  directories under `LocalState\models\` that have a `.complete` marker, with
  the space each uses, and the free space on that volume. A leftover without
  that marker (an interrupted delete, or a download that did not finish) is
  listed as **incomplete**, with the same confirmation, so you can retry the
  removal. A leftover `models\personalized` directory from older builds is
  not listed. An incomplete copy is never marked **downloaded** in **Choose a
  model**. Pick one and press **Delete downloaded model...**, then **Delete**
  in the confirmation (the button that is focused first, A on the pad, is
  **Keep it**). Settings closes when you press the button, without saving the
  other fields. A model that is loaded cannot be deleted: switch to another
  model first. In Developer Mode, a catalogue model that is the base of the
  loaded trained adapter cannot be deleted either. Chat, training and image
  generation must be idle too. If you delete the model you had selected, the
  app asks you to choose a model again, or Later. If you delete a model that
  was not selected, Settings reopens so you can pick another. Deleting is how
  that space comes back.
- **Personalize** — Developer Mode only: the Store SKU Settings dialog omits
  this block, the LAN-samples toggle, and **Train on my feedback**. The status
  line shows how many preference samples a training run would use, how many it
  leaves out, and which base GGUF will be used. The samples are in `LocalState\training\samples.jsonl`; Like and Correct
  count, Dislike is stored but not used for training. By default a run uses only
  the replies you rated on the pad. Samples sent to the console over the LAN
  API, and samples saved before the app recorded where a sample came from, are
  kept but not used until you turn on **Also train on samples sent over the LAN
  API**. Anything on your network can send those, so leave it off unless you
  know what sent them.
  **Name of the next trained model** is optional: the run is published under
  that name (its id is the name in lower case, with other characters made
  `-`), or, when the box is empty, as _Personalized <date and time> UTC_
  (`personalized-<YYYYMMDD-HHMMSS>`). Every run is a model of its own, so a new
  run never replaces an earlier one, unless you give it the name of a model
  you trained before. A name that is a catalogue model's id is refused under
  the box. The
  secondary dialog button **Train on my feedback** runs an in-process last-block
  partial fine-tune (Lane B), then switches the model picker to the new model
  when done. Requires a base GGUF:
  `LocalState\training\base-f16.gguf` (operator upload, same as the device-train
  harness) or a provisioned SmolLM2 GGUF in the catalogue. Details:
  [training-architecture.md §11](./training-architecture.md).

  While it runs, the progress bar fills and the status bar names the phase:
  _Preparing your feedback_, _Measuring the model before training_, _Training_
  (with epoch, batch, loss, time elapsed and, after the first epoch, time left),
  _Checking what the model remembers_, _Saving the personalized model_. The
  prompt box and the Like / Dislike / Correct buttons are off until it ends.
  **Cancel** shows _Stopping training_: the run stops inside the current
  optimizer step (or, while it prepares or measures the base model, when that
  step ends), then says _Training cancelled. Nothing was changed._ A Cancel at
  any point before the model is saved publishes nothing, including one during
  the last epoch.

  The run ends in one of these:
  - _Personalized model ready_, with how far the model moved from the base
    (`retention +0.15 (limit 1.5)`).
  - _Not published: the model drifted too far from what it knew_. The run
    changed the model more than the limit allows, so it was discarded and the
    model you were using is unchanged. This is not an error.
  - _Train OK but publish failed_ or _Training failed_, with the reason.

- **Models trained on this console** — Developer Mode only. Lists the trained
  models in `LocalState\trained\`: each run of **Train on my feedback**, and any
  model a training gate uploaded. To delete one, pick it, press **Delete trained model...**, and
  confirm with **Delete** in the dialog that follows (the dialog's default
  button, A on the pad, is **Keep it**). Settings closes when you press the
  button, without saving the other fields. The model you have selected, and the
  model that is loaded, cannot be deleted: select another model in Settings
  first. A model is several hundred MB, and deleting it is how that space comes
  back. The LAN API does the same with `DELETE /api/delete`
  ([api-endpoint.md](./api-endpoint.md#model-removal-delete-apidelete)).

- **Sampling** — Temperature, Top-p, Top-k, Repetition penalty, Max new tokens.
  Each of the first four shows the value a reply uses and where it comes from:
  _default_, _model's value_ (the selected model's catalogue entry), or _your
  value_ once you move the slider. Only your values are saved. A value you did
  not set follows the model, so picking another model in the same dialog
  updates it. **Use the model's sampling values** clears your values. The LAN
  API applies the same values to a request that does not set them
  ([api-endpoint.md](./api-endpoint.md#discovery-health-and-v1models)).
  Settings saved before 1.11 keep a value you had changed; a value still at the
  old default now follows the model.
- **Reasoning budget** (default off) — the most tokens a thinking model may
  spend reasoning in one reply. Turn it on and pick a value (0–2032, in steps
  of 16). When the reasoning reaches it, the app ends the reasoning with one
  line (_"Considering the limited time by the user, I have to give the solution
  based on the thinking directly now."_) and the model writes its answer. The
  budget counts inside **Max new tokens**, so keep it well below that: 512
  reasoning tokens with Max new tokens at 1024 leaves about 500 for the
  answer. A budget at or above Max new tokens never takes effect. It applies
  only to a turn that reasons on a GGUF model (`lfm3-1.7b` and `lfm25-8b-a1b`
  in the chat list); other models ignore it. Leave it off for `lfm3-1.7b`:
  after the forced close that model keeps reasoning inside its answer, and on
  Series S a 768 budget did not rescue the hard questions it cut. Saved as `sampling.reasoning_budget` in
  `settings.json` (`-1` = off). The LAN API's `reasoning_budget_tokens` is the
  same rule per request
  ([api-endpoint.md](./api-endpoint.md#reasoning-budget-reasoning_budget_tokens)).
- **KV-cache reuse** (default on) — reuses the conversation's KV cache across
  turns (large turn-2 prefill win on CPU paths; measured figures in
  [benchmarks.md](./benchmarks.md)). Leave it on unless debugging.
- **Debug dashboard** (default off) — shows a panel above the chat with the
  resident model, LAN activity (requests, connected clients), and inference
  timings. The panel stays at the top, above the chat, and shows seven
  dense rows (model, GPU layers, decode, prompt, D3D12 work, LAN, admission and
  last error); a value too long for its row is clipped. The full dashboard, one
  reading per row, is what the autopilot `dump_dashboard` action writes to
  `LocalState\debug-dashboard.txt`; the rows described below are that full text.
  `gpu layers` is what the loaded model placed on the GPU, with the
  request next to it when the two differ, and the weight bytes measured on the
  GPU after the first turn. For example `17 (requested 99), 660.8 MiB on D3D12`
  for LFM2.5-1.2B, or `0 (requested 99)` for a model that asked for the GPU and
  loaded on the CPU. `d3d12 prefill` and
  `d3d12 decode` are the GPU dispatches and submissions of the last chat turn;
  they read `unavailable` after a turn that ran on the CPU. Every figure is a live reading; if a source is missing the row says
  `unavailable`. The chat UI is unchanged while this is off. Operators can also
  drop `debug-dashboard.flag` into `LocalState` (same persistence idea as
  `api.flag`). Original idea by
  [@maxmorrison74](https://github.com/maxmorrison74).
- **EP routing (per conversation)** — Developer Mode only: the Store SKU Settings dialog omits this box (from the Store update after 1.13; Store versions 1.12 and 1.13 still show it). Routing requires a
  parity-validated DML text asset as `gpu_model` (`dml_text_model_ok`,
  #91 postmortem: the broken DML RMSNorm kernel is worked around by the
  `smollm2-360m-dml-fp16-v2` decomposed graph). With any other `gpu_model`
  every mode resolves to the CPU model, it is not auto-downloaded (#95), and a
  missing `gpu_model` never blocks a turn (#100). Diffusion (plain ORT) stays
  on GPU. Semantics (subject to `gpu_available` = provisioned `gpu_model`):
  - **CPU only (default)** — best decode throughput at 360M scale (ORT int4;
    see [benchmarks.md](./benchmarks.md)).
  - **GPU only (DML)** — prefers DirectML when `gpu_model` is provisioned (e.g.
    `smollm2-360m-dml-fp16-v2` in LocalState); if `gpu_available` is false, falls
    back to the CPU model.
  - **Auto (long first prompt → GPU)** — a long first prompt routes to GPU fp16
    when `gpu_available` is true and it exceeds the token threshold. What the GPU
    buys there is a faster **first token** on long prompts (GPU sessions warm up
    at load, so the turn runs at the warm prefill regime — §5e); it
    does **not** make the conversation faster overall — the GPU cannot reuse a KV
    cache, so from the second turn the CPU wins, and the routing choice is sticky
    per conversation (decided once, on turn 1). Short chats, or any turn with a
    missing GPU model, stay on CPU. The threshold (1550) is a product call, not
    a physical constant: the re-derivation concluded no single prompt-length
    crossover exists — see [docs/uwp-constraints.md §5d](./uwp-constraints.md).
- **LAN API** — enables or stops the OpenAI-compatible and native Ollama
  endpoint (`/api/chat`, `/api/generate`, `/api/ps`) immediately,
  without restarting the app. The port must be 1025–49151 except 11443; with
  another value **Save** keeps the dialog open, puts the focus on the port and
  says why in red under it. The message goes away as soon as the port is
  valid or the LAN API is turned off. The
  status line reports the active listener, or the bind error. The base URL is
  behind a **Show address** / **Hide address** button, on its own wrapping
  line (same reveal rules as the toolbar **Address** button); the main screen's LAN
  API panel (above) shows live activity. Besides chat, the
  endpoint can pull trusted catalogue models, return embedding vectors, record
  preferences, report training status, and generate images
  (same guardrails as the pad UI). The endpoint **shares the one loaded model
  with the chat UI**: a LAN request while you are generating on the pad gets
  a "busy" reply, and a LAN request naming a different model swaps the loaded
  model under your conversation (the next pad turn transparently re-reads the
  full context). An Ollama client's `keep_alive` never expires or unloads a
  model you are using in the app
  ([model residency](api-endpoint.md#model-residency-keep_alive-apips)). Without a token it is open
  to every device on your network: enable it only on a trusted LAN; see [api-endpoint.md](api-endpoint.md).
  Under the address, the **API token** line says whether a token is on, off, or
  invalid, and names an `api-token.txt` uploaded since the API read it, which
  **Save** applies. The panel reads the file when Settings opens: after an
  upload, open Settings again to see it. **Make a token** writes a random token and puts it in force at once;
  once one is set the button reads **New token (the old one stops working)**.
  **Show token** / **Hide token** displays it in large characters, hidden again
  after 30 seconds, when the focus leaves the button, or when Settings closes.
  Type it in your client as the API key, hyphens included. **Remove token**
  turns the token off. These buttons act at once; **Save** and **Cancel** do not
  change them ([API token](api-endpoint.md#api-token-api-tokentxt)). Open WebUI: see
  [api-endpoint.md § Open WebUI](api-endpoint.md#open-webui). Embedding models are API-only
  and do not appear in the chat picker. If another GUI/API download is writing,
  provisioning reports a busy error; retry after that download completes.
- **Dictation language**, **Dictation model**, **Dictation microphone** —
  Developer Mode only. Empty until you set up dictation
  ([Dictation](#dictation-hold-x)); the microphone list fills in a moment
  after the dialog opens.
- **Report inappropriate generated content** — opens a GitHub Issues form
  (Store policy 11.16). Present on both SKUs.

**Note for GGUF models** (`kind: "gguf"` in the catalogue): **KV-cache reuse
works** (persistent `llama_context`; measured ratios in
[benchmarks.md](benchmarks.md)). In Developer Mode, only **EP routing** is greyed out: GGUF models
are not routed per conversation. The Store build has no routing setting.

- **LFM2.5-1.2B** runs its matmuls on the GPU by default. The model list
  says "GGUF · GPU" for it. The Qwen2.5-Coder-3B GPU numbers in the
  benchmarks are an earlier measurement; that model is no longer in the
  model list.
- **Other GGUF models** run on the CPU.
- **Operator override:** `gguf_gpu_layers.txt` in LocalState overrides this
  (`0` forces the CPU; see [gguf-gpu-decode.md](gguf-gpu-decode.md)). There is
  no Settings option for it. Hybrid prefix snapshots (LFM2 API prefill reuse,
  including a turn that changes only the last few tokens of the previous
  prompt) are on by default; `hybrid-prefix-snapshots.txt` = `0` opts out.
- **Thread count:** `gguf_n_threads.txt` in LocalState sets llama.cpp threads
  for interactive GGUF chat (GUI and LAN API). Absent, `0`, an invalid
  value, or one above 512 keeps auto-detect (capped at 6 on UWP); a valid
  value is not capped at 6. This does not change
  GPU-layer placement. Headless bench still uses `bench_threads.txt`.

Settings persist to `LocalState\settings.json` and take effect on the next
inference call. A value in that file that is invalid or out of the dialog's
range falls back to its default and is noted in `xllama.log`. Exception: changing the **model** loads it eagerly as soon as
it is Ready (the session pre-loads in the background), so the first send after
a model switch pays only prompt reading + generation. If a LAN API request or
an image is running at that moment, the pre-load starts when it ends.

## Image generation (`[*]`)

Image generation uses SD-Turbo. **Powered by Stability AI.** The Image dialog
also shows that line as plain text at the bottom of its settings, above
**Generate**, whenever the image model is Stability-licensed (today the only
image model, `sd-turbo-fp16`).

The dialog shows the last generated image and seed (if any), a prompt box, a
**Steps** slider (1–4; SD-Turbo needs 1), a **Seed** field (`0` = random; on
**Generate**, a value that is not a whole number from 0 to 4294967295 keeps the
dialog open with the focus on the seed and the same red message under it as
the Settings port, cleared as soon as the value is valid), and an optional **TAESD fast VAE** toggle
(~5 MB download, targets ~4.5 s total vs ~5–7 s with the full VAE). Pressing
**Generate**:

1. validates and persists the seed preference, then writes the concrete
   prompt/steps/seed to `LocalState`,
2. runs SD-Turbo fp16 on the GPU **in-process** (~5–7 s for 512×512; progress
   appears in the status bar),
3. on completion, reopen `[*] Image` to view `diffuse-out.png`.

Plain ORT DirectML (diffusion) coexists with the XAML compositor. The D3D12
device conflict (`887A0036`, `uwp-constraints.md §7`) applies only to ORT
**GenAI** chat DML, not to this pipeline. Press **Cancel** during generation to
abort between UNet steps.

An operator can select the LCM scheduler by writing `1` to
`LocalState\diffuse-lcm.txt`. Absent, image generation keeps the Euler schedule
SD-Turbo was validated with.

The `sd-turbo-fp16` model (2.4 GB: text encoder, UNet, VAE decoder + CLIP
tokenizer) is **downloaded automatically on the first Generate** from the
model catalogue (the Developer Mode disk budget is 90 GB after raising it via Dev
Home — see [uwp-constraints.md §9](uwp-constraints.md); free space if you have
not raised it); Device Portal provisioning remains available as an
alternative ([../diffusion/README.md](../diffusion/README.md)). Each
generation writes
`diffuse-out.png`, `diffuse-result.csv` (per-stage timings) and a live
`diffuse-progress.txt`; no cleanup is needed between runs.
