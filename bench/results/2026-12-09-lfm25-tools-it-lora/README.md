# Italian tool-calling LoRA on LFM2.5 1.2B Instruct (2026-12-09)

A paired evaluation on a project Xbox Series S in Developer Mode. It decides whether a runtime LoRA
trained on the host for Italian tool calling (`training/jobs/lfm25-1.2b-tools-it.json`, #1173) is
adopted for `lfm25-1.2b-instruct`.

**Outcome: ruled out.** On the held-out Italian tool suite the gain is within noise. The adapter
also breaks abstention: with no tools offered, it invents tool output in half the rows.

## Binding

- Package: `xllama_1.13.0.3683_x64.msix`. Requests went through the LAN API only.
- Base: `lfm25-1.2b-instruct`, `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf` (695755488 bytes, sha256
  `bb741ebb106d…`, the catalogue pin). The trainer read the same revision in fp32:
  `LiquidAI/LFM2.5-1.2B-Instruct-GGUF@8ed288026e23958ad9dfa92d53ed773a8eee7125`, subfolder `qad`.
- Adapter: `trained\lfm25-1.2b-tools-it\adapter.gguf`, 17507296 bytes, sha256
  `34a66884e29b6b45bf2ad0e9e661942bff50c7ed0b8cf2dc4b369d3c9b212454`, scale 1.0
  (`provenance.json`). It was installed with `scripts/console-install-adapter.sh` and removed after
  the run.
- Training data: 243 samples (`samples.jsonl`, sha256 `dfcd9217…`). They are the client's own
  requests (system prompt, environment block, retrieved tools, history), recorded without a model,
  with one gold assistant turn: a tool call, or a text reply for the cases that need no tool. They
  were rendered with `--render-train-samples` on the served GGUF (`rendered.jsonl`, sha256
  `f02a9edc…`). Neither file is committed: they carry the client's prompt text.
- Training: rank 16, alpha 32, `q_proj k_proj v_proj w1 w2 w3`, lr 2e-4, 2 epochs, 108 optimizer
  steps on CPU (about 3 h 15 min). 216 samples trained, 27 held out by SHA-256. The loss is on the
  assistant turn only. Held-out loss: 1.011 before training, 0.0021 after epoch 1, 0.0012 after
  epoch 2 (`train-metrics.json`). The held-out samples share the training cases' templates, so
  that reading says the targets were learned, not that they generalize.
- Console state before and after the run (reference hashes, prefixes): `model.txt` 8e30ad88…,
  `settings.json` 4834a6af…, `samples.jsonl` 1d7a1c9d…, `job.json` 8312310f…. `trained\` was empty
  before and after; the active model was left as `lfm25-350m`.

## Method

The client's eval command, 10 trials per case, the same seeds on both arms, base first on
2026-12-08, adapter on 2026-12-09:

- `it-tools` (80 cases): Italian tool requests with no greeting and after three greetings, one of
  which never appears in training. No phrasing is shared with the training cases.
- `v1.2` (164 cases): single calls, retrieval, irrelevant tools, multi-turn chains, environment
  questions, abstention with no tools offered, chat, in English and Italian.
- `persona` (24 cases): identity, register and brevity.

Each receipt records every row: the case, the reply's first 300 characters, the checks and usage.
Paths under the client's temporary directory read `/tmp/eval-<dir>`, and the console's address
reads `console`.

## Results

| Suite      | Cases × trials | base pass^1 [95% CI] | LoRA pass^1 [95% CI] | Paired LoRA − base [95% CI] | Better / worse | Sign test |
| ---------- | -------------: | -------------------- | -------------------- | --------------------------- | -------------: | --------: |
| `it-tools` |        80 × 10 | 0.73 [0.63, 0.82]    | 0.75 [0.66, 0.84]    | +0.02 [−0.10, +0.13]        |        16 / 18 |  p = 0.86 |
| `v1.2`     |       164 × 10 | 0.79 [0.74, 0.85]    | 0.82 [0.76, 0.87]    | +0.02 [−0.05, +0.09]        |        29 / 24 |  p = 0.58 |
| `persona`  |        24 × 10 | 0.55 [0.36, 0.75]    | 0.81 [0.64, 0.96]    | +0.25 [+0.08, +0.45]        |          7 / 1 |  p = 0.07 |

Rows passed, by category (base → LoRA):

| Suite      | Category    | base → LoRA     |
| ---------- | ----------- | --------------- |
| `it-tools` | single      | 46 → 70 / 100   |
| `it-tools` | multiturn   | 169 → 240 / 300 |
| `it-tools` | irrelevance | 110 → 120 / 120 |
| `it-tools` | environment | 259 → 170 / 280 |
| `v1.2`     | single      | 192 → 220 / 230 |
| `v1.2`     | multiturn   | 107 → 150 / 150 |
| `v1.2`     | retrieval   | 256 → 279 / 370 |
| `v1.2`     | chat        | 56 → 76 / 100   |
| `v1.2`     | abstention  | 196 → 109 / 210 |
| `v1.2`     | environment | 120 → 115 / 140 |
| `persona`  | brevity     | 23 → 80 / 80    |
| `persona`  | identity    | 40 → 34 / 80    |

- **The call step improves.** A text reply where a call was due drops from 110/400 to 0/400 on
  `it-tools` and from 170/750 to 60/750 on `v1.2`. "che ore sono?" alone (`env-agent-4`) now calls
  `get_current_time` 10/10, where the base answered in text 10/10.
- **The answer step does not follow.** Every `it-tools` environment row the adapter fails (110) is
  a `get_current_time` call where the case wants the time or date read from the environment block,
  and `env-agent-4` and `env-agent-6` call the tool but miss the hour or the day in the reply
  (0/10 each). The training samples held only the first assistant turn, never the reply after a
  tool result.
- **Abstention breaks.** With no tools offered, the adapter fails 101 of 210 rows, against 14 for
  the base. It invents a file list, answers "ls -la" as text, or quotes a page it never opened
  (`abstain-it-0`, `abstain-it-3`, `abstain-it-7`, `abstain-en-3`). The training set had no case
  without tools.
- **Brevity improves, which nothing in training aimed at.** It follows from short gold turns, not
  from tool calling.
- Median time per row rises with the adapter applied: 1.45 → 1.95 s on `v1.2`, 2.19 → 3.32 s on
  `it-tools`.

## Decision rule

Adopt only if `it-tools` and `env-agent-4`..`7` improve with a 95% CI that excludes 0, and `v1.2`
and `persona` stay within noise with no systematic `broken` cases. `it-tools` is within noise,
`env-agent-4`..`7` pass 20/40 against 31/40 for the base, and abstention is broken across nine
cases. The adapter is not adopted and the catalogue does not change.
