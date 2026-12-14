# Italian tool-calling LoRA on LFM2.5 1.2B Instruct, second run (2026-12-09)

These receipts come from a paired evaluation on a project Xbox Series S in Developer Mode. The
evaluation decides whether to adopt a second runtime LoRA for `lfm25-1.2b-instruct`. The LoRA was
trained on the host for Italian tool calling (`training/jobs/lfm25-1.2b-tools-it2.json`, #1173).
The first run was [ruled out](../2026-12-09-lfm25-tools-it-lora/README.md) because the reply after
a tool result failed and abstention broke. This run adds samples for both.

**Outcome: not adopted.** The two weak points of the first run are fixed, and every suite gains
beyond noise:

- on the held-out Italian tool suite, from 0.74 to 0.93;
- on `v1.2`, from 0.81 to 0.87;
- on `persona`, from 0.58 to 0.79.

The decision rule also asks for no systematic `broken` cases on `v1.2`, and that condition fails.
Eight cases fall from a pass on every trial to a pass on few or none. They all follow one pattern:
the adapter pulls requests toward the tools that the training calls used.

## Binding

- **Package and access:** `xllama_1.13.0.3833_x64.msix`. Requests went through the LAN API only.
  Both arms of every suite ran on this package, the base just before the adapter.
- **Base:** `lfm25-1.2b-instruct`, `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf` (695755488 bytes, sha256
  `bb741ebb106d…`, the catalogue pin). The trainer read the same revision in fp32:
  `LiquidAI/LFM2.5-1.2B-Instruct-GGUF@8ed288026e23958ad9dfa92d53ed773a8eee7125`, subfolder `qad`.
- **Adapter:** `trained\lfm25-1.2b-tools-it2\adapter.gguf`, 17507296 bytes, sha256
  `f979d5f8fb8bcadc264b5191ed6ca6e1bb7671da077dfa09a2a50f14e7d3b239`, scale 1.0
  (`provenance.json`). It was installed with `scripts/console-install-adapter.sh`, the app was
  started, and the run began only once the adapter appeared in `/v1/models`. The adapter was
  removed after each suite.
- **Training data:** 427 samples (`samples.jsonl`, sha256 `5ea79162…`), built the same way as in the
  first run, from the client's own requests with one gold assistant turn. The turns break down as
  follows:
  - 213 tool calls;
  - 128 replies after a `get_current_time` result that read the time or date back;
  - 56 plain-chat replies with no tools offered;
  - 30 text replies with tools offered.

  The 213 gold calls are `get_current_time` 128, `list_dir` 27, `read_file` 19, `run_shell` 16,
  `grep` 15 and `web_search` 8. No gold call is to `web_fetch` or `convert_time`. The samples were
  rendered on the served GGUF (`rendered.jsonl`, sha256 `a0a5290a…`). Neither file is committed,
  because both carry the client's prompt text.

- **Training run:** rank 16, alpha 32, `q_proj k_proj v_proj w1 w2 w3`, lr 2e-4, 2 epochs,
  `max_seq` 1280, 192 optimizer steps on CPU (about 7 h 20 min). 384 samples were trained and 43
  held out by SHA-256. The loss is on the assistant turn only. Held-out loss was 1.404 before
  training, 0.089 after epoch 1 and 0.060 after epoch 2 (`train-metrics.json`).
- **Console state before and after every suite:** reference hashes, prefixes: `model.txt` 8e30ad88…,
  `settings.json` 4834a6af…, `samples.jsonl` 1d7a1c9d…, `job.json` 8312310f…. `trained\` was empty
  before and after.

## Method

Each suite ran through the client's eval command with 10 trials per case and the same seeds on both
arms:

- `it-tools` (80 cases): Italian tool requests with no greeting and after three greetings, one of
  which never appears in training. No phrasing is shared with the training cases.
- `v1.2` (164 cases): single calls, retrieval, irrelevant tools, multi-turn chains, environment
  questions, abstention with no tools offered, chat, and web, in English and Italian.
- `persona` (24 cases): identity, register and brevity.

Each receipt records every row: the case, the first 300 characters of the reply, the checks and the
usage. Some redactions apply:

- paths under the client's temporary directory read `/tmp/eval-<dir>`;
- the console's address reads `console`;
- the client's name, which appears as a project name in the memory cases, reads `<project>`.

## Results

| Suite      | Cases × trials | base pass^1 [95% CI] | LoRA pass^1 [95% CI] | Paired LoRA − base [95% CI] | Better / worse |  Sign test |
| ---------- | -------------: | -------------------- | -------------------- | --------------------------- | -------------: | ---------: |
| `it-tools` |        80 × 10 | 0.74 [0.64, 0.83]    | 0.93 [0.87, 0.98]    | +0.19 [+0.10, +0.28]        |         21 / 1 |  p < 0.001 |
| `v1.2`     |       164 × 10 | 0.81 [0.75, 0.86]    | 0.87 [0.81, 0.92]    | +0.06 [+0.01, +0.12]        |        28 / 11 | p = 0.0095 |
| `persona`  |        24 × 10 | 0.58 [0.38, 0.77]    | 0.79 [0.63, 0.96]    | +0.22 [+0.07, +0.39]        |          6 / 1 |   p = 0.13 |

Rows passed, by category (base → LoRA):

| Suite      | Category      | base → LoRA     |
| ---------- | ------------- | --------------- |
| `it-tools` | single        | 50 → 76 / 100   |
| `it-tools` | multiturn     | 170 → 270 / 300 |
| `it-tools` | irrelevance   | 110 → 120 / 120 |
| `it-tools` | environment   | 263 → 280 / 280 |
| `v1.2`     | single        | 197 → 220 / 230 |
| `v1.2`     | multiturn     | 118 → 150 / 150 |
| `v1.2`     | retrieval     | 259 → 269 / 370 |
| `v1.2`     | irrelevance   | 231 → 233 / 260 |
| `v1.2`     | missing_param | 53 → 50 / 60    |
| `v1.2`     | chat          | 57 → 73 / 100   |
| `v1.2`     | abstention    | 199 → 210 / 210 |
| `v1.2`     | environment   | 119 → 137 / 140 |
| `v1.2`     | web           | 89 → 80 / 120   |
| `persona`  | brevity       | 27 → 70 / 80    |
| `persona`  | identity      | 41 → 40 / 80    |
| `persona`  | register      | 70 → 80 / 80    |

- **The answer step now follows the call.** Every `it-tools` environment row passes (280/280,
  where the first run had 170). `env-agent-4`..`7` pass 37/40, against 30/40 for the base.
- **Abstention holds.** With no tools offered the adapter passes 210/210, where the base passes
  199/210 and the first run passed 109/210.
- **Fewer text replies where a call was due:** 110/400 → 4/400 on `it-tools` and 162/750 → 71/750
  on `v1.2`.
- **The adapter pulls requests toward the trained tools.** Eight `v1.2` cases pass 10/10 on the
  base and 0 or 3 out of 10 with the adapter:

  | Pattern                | Cases                 | What the adapter does                                                       |
  | ---------------------- | --------------------- | --------------------------------------------------------------------------- |
  | Tool substitution      | `retrieval-15`        | calls `get_current_time` where `convert_time` is due                        |
  |                        | `retrieval-builtin-4` | calls `web_search` where `web_fetch` is due                                 |
  |                        | `single-read-7`       | calls `grep` where `read_file` is due                                       |
  | Wrong argument name    | `web-4`, `web-5`      | calls `web_fetch` with `query` in place of `url`, which is not a valid call |
  | Calls with nothing due | `short-1`, `short-2`  | answers a short chat message with `list_dir` or `grep`                      |
  | Chat reply             | `chat-it-4`           | the reply misses the expected content 7 times in 10                         |

  `web_fetch` and `convert_time` never appear as gold calls in the training data, and
  `get_current_time` is 60% of them.

- **Brevity improves again,** as in the first run, because the gold turns are short.
- **Median time per row rises with the adapter applied:** 1.44 → 2.14 s on `v1.2`, 2.18 → 3.29 s
  on `it-tools` and 1.14 → 1.68 s on `persona`.

## Decision rule

The rule is the same as for the first run. Adopt the adapter only if all of the following hold:

- `it-tools` and `env-agent-4`..`7` improve with a 95% CI that excludes 0;
- `v1.2` and `persona` do not regress;
- `v1.2` and `persona` show no systematic `broken` cases.

The first two conditions hold. The third does not: eight `v1.2` cases are broken, all from the same
skew of the training calls, and two of them are invalid calls. The adapter is not adopted and the
catalogue does not change.

A third run would need gold calls spread over every tool the client offers, `web_fetch` with `url`
and `convert_time` included. It would also need short chat messages with tools offered that need no
call. It would have to pass the same paired comparison.
