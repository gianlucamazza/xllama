# Model matrix — xllama inventory

**SSOT for “what have we tested / shipped / rejected” across text models.**
Performance _numbers_ for comparison rows remain generated in
[benchmarks.md](./benchmarks.md) from `bench/results/` +
`bench/benchmark-summary.json`. This page owns **status, roles, catalogue
ids, templates, licenses, and campaign notes** — not runtime contracts.

| Concern                                                        | Home                                                         |
| -------------------------------------------------------------- | ------------------------------------------------------------ |
| Structure (`n_ctx`, `role`, ChatFormat, out-of-scope surfaces) | [architecture.md](./architecture.md)                         |
| How to add / select models                                     | [model-selection.md](./model-selection.md)                   |
| Catalogue data                                                 | [`../uwp/models/manifest.json`](../uwp/models/manifest.json) |
| Tok/s tables                                                   | [benchmarks.md](./benchmarks.md) only                        |

Last updated: **2026-12-10**. `lfm2-2.6b` and `lfm3-1.7b` run on the d3d12 GPU backend by default
(catalogue `gpu_layers` 99) after rows E12 and E14 of the [GPU acceleration report](research/gpu-acceleration-report.md#experiment-backlog)
passed their ADR 0010 controls and the paired speed rule preregistered on #704; E11 (`granite42-3b`), E13
(`qwen3-1.7b`), E15 (`qwen25-coder-1.5b`) and E16 (a Llama-3.2-3B Q4_K_M candidate) did not, and those stay
on the CPU. Earlier: LFM3-1.7B (#522) is in the catalogue as
`lfm3-1.7b`, the reasoning tier (§A1 notes, §E). Earlier: Granite-4.0-H-Tiny (#525) is the first
resident MoE to clear the #273 gate. It is in the catalogue as
`granite40-h-tiny` (§A1), by the owner's decision of 2026-12-01, after the
Series S context-shift and KV-snapshot gates passed. T3, H9 and F0 are in
§I1. The #275 new fact is in §I3.
`qwen25-coder-3b` is withdrawn from the
downloadable catalogue
([Qwen Research License (non-commercial)](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/LICENSE));
receipts stay below, labelled as a non-commercial research-licence measurement.
The coding option is `qwen25-coder-1.5b` (CPU). The catalogue GGUF GPU defaults
are `lfm25-1.2b-instruct` (D3), `lfm2-2.6b` (E12) and `lfm3-1.7b` (E14). Newest prior entries: D3 — `qwen25-coder-3b` and `lfm25-1.2b-instruct` ran on the d3d12 GPU backend by default (catalogue `gpu_layers`, [gguf-gpu-decode.md](./gguf-gpu-decode.md)), with Flash Attention kept on that path since the FA fix (decode 1.90× / 1.88× the CPU); the CPU columns here stay the CPU measurements, and the default-configuration rows are in [benchmarks.md](./benchmarks.md). Earlier: H9 re-run with the corrected
`grounded_qa` scorer (#243) and `lfm25-230m` back on QAD Q4_0; Series S catalogue gates
(`2026-09-30-catalogue-gates`): §A1 phi4-mini T3 PASS (#268; replaced by `granite42-3b` on 2026-12-01), LFM2.5 QAD
Q4_0 PASS for `lfm25-350m` / `lfm25-1.2b-instruct` (#270); §F MiniCPM5-1B (#267) and Gemma-3-1B (#269)
rejected — measured; §I arch-watch reopen gates
(#273 MoE, #274 BitNet, #275 SSM/RWKV + mm; #274 and #275 later closed, see §I), then §F MiniCPM5 renderer shipped / T3 not booked (2026-08-10), WS-E
closed (no consumer); then §A1 `lfm25-230m` shipped as the floor tier and
`gemma3-270m`'s H9 measured (2026-08-10), §A3 H2 MoE FAIL (2026-07-30), §D
per-arch `can_shift` (2026-07-29), §A2 phase14 (2026-07-27).

## How to read the columns

| Column              | Meaning                                                                                                  |
| ------------------- | -------------------------------------------------------------------------------------------------------- |
| **Catalogue**       | Id in `uwp/models/manifest.json` (`—` = not shipped)                                                     |
| **Status**          | `shipping` / `catalogue` / `campaign-only` / `host-smoke` / `rejected`                                   |
| **Console metrics** | Xbox Series S Developer Mode (no project measurements on Series X; see [benchmarks.md](./benchmarks.md)) |
| **H9**              | Deterministic 8-task suite (`2026-09-30-h9-rescore.jsonl`), temperature 0                                |
| **Template**        | `chat_format_for` selection                                                                              |
| **Role**            | Catalogue `role` (`coding` → denser token estimate + coding system default)                              |
| **n_ctx**           | Session context (0/omit → `kDefaultNCtx` 2048)                                                           |
| **Store**           | Catalogue `store: true`; listed in the Store edition ([editions.md](./editions.md))                      |

Host figures are **not comparable** to console tok/s (different CPU, build type,
and thermal). They only prove _load + generate + template_.

---

## A. Shipping / catalogue text models (console or host)

### A1. Console-validated models (Series S)

Status, H9, template, role and `n_ctx` per model. Prefill, decode and peak RAM
are published only in the generated table in [benchmarks.md](./benchmarks.md);
this file keeps no copy of them. The Evidence column names the campaign that
validated the row on the console.

| Model                 |                  Catalogue |             Params | Quant    | Backend   | H9      | Template                              | Role | n_ctx | Store | Evidence                                                                                                                                             |
| --------------------- | -------------------------: | -----------------: | -------- | --------- | ------- | ------------------------------------- | ---- | ----: | ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| LFM2.5-230M           |               `lfm25-230m` |               230M | Q4_0 QAD | llama.cpp | 1/8     | ChatML                                | —    |  2048 | yes   | `2026-11-15-remeasure-1563` · floor                                                                                                                  |
| LFM2.5-350M           |               `lfm25-350m` |               350M | Q4_0 QAD | llama.cpp | 4/8     | ChatML                                | —    |  2048 | yes   | `2026-11-15-remeasure-1563` · **recommended chat**                                                                                                   |
| Gemma-3-270M          |              `gemma3-270m` |               270M | Q4_K_M   | llama.cpp | 3/8     | Gemma                                 | —    |  2048 | —     | `2026-10-11-remeasure-1163` · H9 `2026-09-30-h9-rescore.jsonl`                                                                                       |
| SmolLM2-360M          |    `smollm2-360m-cpu-int4` |               360M | int4     | ORT CPU   | —       | ChatML                                | —    |  2048 | —     | `2026-12-02-ort-external-data-893` · external data (#893)                                                                                            |
| SmolLM2-360M          |              (same family) |               360M | Q4_K_M   | llama.cpp | —       | ChatML                                | —    |  2048 | —     | `phase35-llamacpp-scaling`                                                                                                                           |
| SmolLM2-360M DML v2   | `smollm2-360m-dml-fp16-v2` |               360M | fp16     | ORT DML   | —       | ChatML                                | —    |  2048 | —     | `2026-10-11-remeasure-1163` · #91 parity OK                                                                                                          |
| LFM2.5-1.2B Instruct  |      `lfm25-1.2b-instruct` |               1.2B | Q4_0 QAD | llama.cpp | **6/8** | ChatML                                | —    |  4096 | —     | `2026-09-30-catalogue-gates` · H1 PASS balanced · **GPU default (D3)**                                                                               |
| Qwen3.5-0.8B          |              `qwen35-0.8b` |               0.8B | Q4_K_M   | llama.cpp | —       | ChatML + no-think                     | —    |  2048 | —     | `2026-11-15-remeasure-1533`                                                                                                                          |
| SmolLM2-1.7B          |    `smollm2-1.7b-cpu-int4` |               1.7B | int4     | ORT CPU   | —       | ChatML                                | —    |  2048 | —     | `2026-11-15-remeasure-1533`                                                                                                                          |
| LFM2-2.6B             |                `lfm2-2.6b` |               2.6B | Q4_K_M   | llama.cpp | **7/8** | ChatML                                | —    |  2048 | —     | `2026-10-11-remeasure-1163` · H1 PASS quality (`-rerun` CSV) · **GPU default (E12)**                                                                 |
| Gemma-4-E2B           |               `gemma4-e2b` |            ~2B eff | Q3_K_S   | llama.cpp | 6/8     | Gemma                                 | —    |  2048 | —     | `2026-11-15-remeasure-1533`                                                                                                                          |
| Llama-3.2-3B Instruct |               `llama32-3b` |                 3B | Q3_K_S   | llama.cpp | 5/8     | Llama-3                               | —    |  2048 | —     | `2026-10-11-remeasure-1163` · H4 preferred                                                                                                           |
| Phi-3.5-mini          |                          — |               3.8B | Q3_K_S   | llama.cpp | —       | Phi-3                                 | —    |  2048 | —     | `phase7-scale` · H4 PASS, loses A/B                                                                                                                  |
| Granite 4.2 3B        |             `granite42-3b` |                 3B | Q4_K_M   | llama.cpp | **6/8** | Granite 4.2 (ChatML, thinking switch) | —    |  4096 | —     | [`2026-12-01-granite42-v080`](../bench/results/2026-12-01-granite42-v080/) · replaced phi4-mini (#521)                                               |
| Granite-4.0-H-Tiny    |         `granite40-h-tiny` | 7B (1B active) MoE | Q3_K_S   | llama.cpp | **7/8** | Granite                               | —    |  2048 | —     | `2026-11-24-granite40-h-tiny` · #273 gate PASS · `2026-12-01-granite40-h-tiny-console`                                                               |
| LFM3-1.7B             |                `lfm3-1.7b` |               1.7B | Q4_0 QAD | llama.cpp | —       | LFM3 (ChatML, thinking on by default) | —    |  8192 | —     | [`2026-12-02-lfm3-vs-qwen3-series-s`](../bench/results/2026-12-02-lfm3-vs-qwen3-series-s/) · **reasoning tier** (#522, #981) · **GPU default (E14)** |
| Gemma-4-E2B IQ2       |            (upgraded away) |            ~2B eff | IQ2_M    | llama.cpp | —       | Gemma                                 | —    |  2048 | —     | historical; EOG on long prompts                                                                                                                      |
| SmolLM2-360M DML int4 |                          — |               360M | int4     | ORT DML   | —       | ChatML                                | —    |  2048 | —     | **rejected** wrong logits / slow                                                                                                                     |

Notes:

- **LFM3-1.7B (2026-12-03, #522).** It entered by the owner's #981 rule: LFM3 enters only if it beats `qwen3-1.7b` on Series S time-to-answer at equal accuracy ([preregistered](https://github.com/gianlucamazza/xllama/issues/522#issuecomment-7360541840), [receipt](https://github.com/gianlucamazza/xllama/issues/522#issuecomment-7361594169)).
  - **Measured setup.** Both models with thinking on, LAN API, `max_tokens` 1024, reasoning budget 768 for LFM3 and 512 for `qwen3-1.7b`, on the first 50 frozen GSM8K items.
  - **Result.** LFM3 scored 44/50 against 42/50, with a median time-to-answer of 20.1 s against 28.3 s (ratio 0.71) and a peak WorkingSet of 1221 MiB.
  - **Truncations.** LFM3 hits the 1024 cap more often: **6/50 against 2/50 for `qwen3-1.7b`**. All six are budget-closed replies whose answer ran out of the remaining tokens, so LFM3's p90 time-to-answer (40.1 s) is about the same as `qwen3-1.7b`'s (37.2 s).
  - **Thinking.** The template defaults to thinking on, so `model_is_thinking` is true for LFM3. Like other thinking models, the GUI strips the reasoning and skips KV snapshots. A request may still turn reasoning off (`reasoning_control: true`).
  - **The shipped configuration differs from the A/B: no budget, catalogue `n_predict` 1792.** The A/B ran with `max_tokens` 1024 and a 768 budget. The GUI default is no budget, so that configuration was measured on its own afterwards, on the same 50 items and with preregistered bars (correct ≥ 41/50, cuts ≤ 6/50, all 200; [bars](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7364388431)). The three Series S runs:

    | Run (package)                        | Reply limit | Budget | Correct | Cut at the limit | Median / p90 time-to-answer | Verdict                                                                                     |
    | ------------------------------------ | ----------: | -----: | ------: | ---------------: | --------------------------: | ------------------------------------------------------------------------------------------- |
    | #522 A/B (1.12.0.3592)               |        1024 |    768 |   44/50 |                6 |               20.1 / 40.1 s | ENTER against `qwen3-1.7b` (42/50, 2 cut)                                                   |
    | No budget (1.12.0.3610)              |        1280 |      — |   40/50 |               10 |               20.1 / 50.4 s | FAIL ([receipt](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7364844749)) |
    | No budget, **shipped** (1.12.0.3615) |    **1792** |      — |   43/50 |                6 |               20.1 / 70.9 s | PASS ([receipt](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7365406147)) |

    Peak WorkingSet 1212–1221 MiB and decode 26.9 tok/s in all three. **Long tail:** at 1792, 10 of the 50 items took 51–72 s, and 6 of those still ended at the cap without an answer. The median reply is unaffected.

  - **A forced budget does not help LFM3.** Re-running the six items cut in the A/B at `max_tokens` 1280 with the 768 budget, 5 of 6 still ran to the cap: after the forced `</think>`, LFM3 kept reasoning inside the answer ([pull check](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7363175287)). So the catalogue sets no budget (no catalogue budget field exists), and the Settings budget (`sampling.reasoning_budget`, off by default) is not recommended for this model.
  - **`n_ctx` 4096, for the prompt's room.** `fit_prompt` reserves `n_predict` + 1 for the reply, so at the default 2048 an `n_predict` of 1792 left 255 tokens for the system prompt, the history and the new message (`tests/test_prompt_budget.cpp` pins this with LFM3's numbers). On Series S, a 3-turn conversation at 2048 dropped its history on turns 2 and 3 (`prompt_tokens` 110, 43, 65). At 4096, probed by LocalState override on build 1.12.0.3634 against [preregistered bars](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7365486831), it kept both earlier exchanges (`prompt_tokens` 110, 485, 804) with no trimming, and the peak WorkingSet was 1300 MiB, including a 1792-token reply ([receipt](https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7365885289)). The catalogue therefore opened it at 4096, until the 2027-01-01 raise to 8192 (Context depth, below).
  - **No `measured` block.** The run is an API time-to-answer measurement, not a bench-harness row, so the entry has no `measured` block until a `bench.flag` row exists.
- **2026-10-11 remeasure** (build 1.6.0.1163, 3 recorded runs): Gemma-3-270M,
  LFM2-2.6B (the `-rerun` CSV), Gemma-4-E2B Q3_K_S, Llama-3.2-3B (CSV model
  `llama32-3b`), and SmolLM2-360M DML fp16. New data points, not reproductions
  of the July rows. July single-run history stays in
  [benchmarks.md](./benchmarks.md). The six un-remeasured rows are unchanged.
- **2026-11-15 remeasure** (3 recorded runs): Qwen3.5-0.8B and SmolLM2-1.7B on
  build 1.7.0.1533, Gemma-4-E2B on build 1.7.0.1538. New data points, not reproductions of the July single-run
  rows; the old Qwen prefill figure predates the CPU repack. Details:
  [campaign README](../bench/results/2026-11-15-remeasure-1533/README.md).
- **Gemma-4-E2B template.** The prefill, decode and peak figures in
  [benchmarks.md](./benchmarks.md) are from 2026-11-15 on build 1.7.0.1538, which renders `gemma4-e2b` with the Gemma 4
  turn tokens and a system turn (`chat_format_for`). The published H9 score
  (6/8) was measured with the Gemma 3 template. A rerun with the Gemma 4
  template on build 1.7.0.1555
  ([`2026-11-15-gemma4-template-h9.jsonl`](../bench/results/2026-11-15-gemma4-template-h9.jsonl))
  is also 6/8, on a different set of tasks: `constrained_summary` now passes
  (the old reply echoed the prompt and a literal `</start_of_turn>`), and
  `json_extraction` now fails (the reply is fenced as Markdown, which the task
  forbids). `arithmetic_multistep` fails in both, and no reply contains a turn
  marker any more.

**Sampling (2026-11-27).** `lfm25-1.2b-instruct` and `lfm25-8b-a1b` carry their model
cards' sampling values in the catalogue (`sampling`). The 1.2B has temperature 0.1, top_k
50 and repetition penalty 1.05; the 8B has 0.2, 80 and 1.05. A paired eval on Series S
found no regression and no measured gain against the global defaults: +0.002 [−0.008,
+0.013] on the 1.2B and +0.016 [−0.042, +0.074] on the 8B
([`2026-11-27-lfm25-card-sampling/`](../bench/results/2026-11-27-lfm25-card-sampling/)).
`lfm25-350m` and `lfm25-230m` keep the global defaults: the same card values measured
+0.028 [−0.037, +0.096] and +0.037 [−0.037, +0.115], within noise, and lost short
messages such as "ok" or "thanks" (21 → 13 and 13 → 9 of 24)
([`2026-12-08-lfm25-small-card-sampling/`](../bench/results/2026-12-08-lfm25-small-card-sampling/)).
Other entries keep the global defaults until they are measured.

**Context (2026-12-12).** `lfm25-1.2b-instruct` opens at `n_ctx` 4096. At the default 2048
the LAN API leaves about 1536 prompt tokens after its 512-token reply reserve, and a tool
client spends about half of that on the tool schemas: an xlr `-t all` session dropped its
older turns by the fourth. Probed on Series S by LocalState override on 1.14.0.3993 against
criteria written first, a 3-turn conversation of 2685–2850 prompt tokens kept its history,
turns 2 and 3 reused the cached prefix (1.9 s and 1.2 s to the answer), and the peak
WorkingSet was 925 MiB
([`2026-12-12-lfm25-1.2b-ctx4096-series-s/`](../bench/results/2026-12-12-lfm25-1.2b-ctx4096-series-s/README.md)).

**Context depth (2027-01-01, #816).** `lfm3-1.7b` opens at `n_ctx` 8192, up from 4096. It still finds facts at every depth of an 8192
window on Series S: 100 of 100 literal questions, against 94 of 100 at 4096. Peak working set at 8192
was 1507 MB. On the host it answered 74 of 100 indirect questions at 8192. Once a chat fills the
window, the model has to read the history again, because its sliding-window layers rule out a context
shift: about 62 s at 8192 and up to 26 s at 4096
([`2027-01-01-context-depth/`](../bench/results/2027-01-01-context-depth/README.md)).

The same test on three more models, Series S only: `qwen25-coder-1.5b` passes at 4096 (100 of 100) and
at 8192 (97 of 100), and opens at `n_ctx` 8192, up from 4096. An almost full window takes 106 s to read,
against a limit of 120 s. `lfm25-350m` passes at 2048 (96 of 100) and fails at 4096 (79 of 100).
`lfm25-1.2b-instruct` passes at 2048 (84 of 100) and **fails at its catalogue window of 4096** (62 of
100): it gives the code of another archive in the same text. Question order does not change its answers,
and the CPU gives 63 of 100, so the limit is the model's. Its window stays at 4096, which tool clients
need to keep their history
([`2027-01-01-context-depth-lfm25-coder/`](../bench/results/2027-01-01-context-depth-lfm25-coder/README.md)).

### A2. Phase 14 — console-validated (Series S, 2026-07-27)

MSIX **1.5.1.737** (unified), t6, `standard-512` prompt, 2 recorded runs after
warmup. Raw runs: `bench/results/phase14-console.csv`; the published figures
for these models are in the generated [benchmarks.md](./benchmarks.md) table.

| Model                | Catalogue           | Quant  | n_ctx | Status                                                                                         |
| -------------------- | ------------------- | ------ | ----: | ---------------------------------------------------------------------------------------------- |
| Qwen2.5-Coder-0.5B   | `qwen25-coder-0.5b` | Q4_K_M |  4096 | **console PASS** · coding fast                                                                 |
| LFM2.5-1.2B-Thinking | lfm25-1.2b-thinking | Q4_K_M |  2048 | **retired 2026-12-02** (#981) · was console PASS · CoT strip · catalogue n_predict 1024 (#223) |
| Qwen2.5-Coder-1.5B   | `qwen25-coder-1.5b` | Q4_K_M |  8192 | **console PASS** · **coding option**                                                           |
| Qwen3-1.7B           | `qwen3-1.7b`        | Q4_K_M |  2048 | **console PASS** · chat upgrade                                                                |
| Qwen2.5-Coder-3B     | `qwen25-coder-3b`   | Q4_K_M |  4096 | **not catalogued** · (benchmark; model under a non-commercial research licence)                |

Host Release cross-check (`phase14-host-validation.csv`): quality PASS for the
coding tier + Qwen3-1.7B (Q3_K_M Coder-3B FAIL; **Q4 only** was catalogued).
Console peaks are the product figures (Coder-3B **2116 MiB**). The 3B is no
longer catalogued (benchmark; model under a non-commercial research licence).

**Retired 2026-12-02 (#981).** Host GSM8K, frozen 100 items: 45/100 at the 1024 product cap (80 cut), 73/100 at 2048 (57 cut), 68 and 70/100 with a 768 or 512 reasoning budget inside 1024 (81 and 87 cut); `qwen3-1.7b` no-think scores 85/100 at 1024 with none cut ([results](https://github.com/gianlucamazza/xllama/issues/981#issuecomment-7335548407), [`2026-12-02-reasoning-tier-gsm8k`](../bench/results/2026-12-02-reasoning-tier-gsm8k/)). Reasoning control moves to a per-request reasoning budget (#680). A downloaded copy stays usable as a user file. The rest of this section is the record from when it shipped.

Thinking: catalogue lfm25-1.2b-thinking with `model_is_thinking` +
`strip_thinking_blocks` in `postprocess_output` (display/persist answer only).
Selecting the model applies catalogue **`n_predict: 1024`** (UI default was 512).
Short easy prompts complete under that budget (`thinkdone` gate); multi-step
arithmetic can still exhaust CoT without closing `</think>` (reasoning-only
stand-in) — not a formatting bug (#223).
⚠️ **The `console PASS` above is a load-and-decode result, not H9 quality.**
This model is **absent from the H9 suite** (which evaluates the _instruct_
sibling). **#223 closed:** short prompts complete under catalogue **n_predict
1024** (`thinkdone` gate, Series S); multi-step arithmetic can still exhaust
CoT without closing `</think>` (measured train prompt @ 768 → reasoning-only
stand-in). Evidence: `bench/results/phase15-thinking-complete.csv`.

The phase14 tok/s were recorded on MSIX **1.5.1.737**, which predates the phase14
code. The code path itself — catalogue `n_ctx`/`role` at session open, the
Qwen2.5/Qwen3 template split, think stripping — was validated separately on
**1.5.1.759** with the console gate suite (`gguf`, `routing`, `longchat`, `kvsnap`,
`genroom`, `coderpaste`, `thinkcut`; see [architecture.md](architecture.md) for what
each asserts). Two capability figures come from that run rather than from a bench:
a coding session prefilled **3437 tokens in chunks** past the 2048 logical batch
without aborting, and a 24 KB paste was refused with `prompt too long` while the
app stayed up.

**Re-validated on the shipped package** (MSIX **1.5.2.789**, the artifact attached
to the v1.5.2.0 release, built from the tagged commit): all **eight** gates PASS,
the seven above plus `settings`. The capability figures are reproduced —
3437 tokens chunked, the 24 KB paste refused — and `genroom` measured 1535 tokens
exact after trimming with **513 left for a requested 512**, the fix for the silent
~250-token truncation. `routing` is the one worth naming: it had been green over a
dead feature because it pinned `n_predict=128`, and now runs at the shipping
default (long turn → GPU at 1769 tok, short → CPU at 23).

**Re-validated on v1.5.3.0** (MSIX **1.5.3.873**, release asset for tag `v1.5.3.0`,
Series S 2026-08-08): all **nine** console gates PASS
(`routing`, `settings`, `gguf`, `longchat`, `kvsnap`, `coderpaste`, `thinkcut`,
`genroom`, `taesd`). The `gguf` gate now also asserts a **non-empty conversation
title** on disk (empty-title fix in this cut). Capability figures from 1.5.2
still hold on this package.

**Post-1.5.3 hygiene (shipped in **v1.5.4.0**, MSIX **1.5.4.887**):** **ten**
console gates — the nine above plus **`thinkdone`** (#223). `thinkcut` +
`thinkdone` both PASS; `kvsnap` stress **6× `all` PASS** after the #216 save
race fix (PR #232). Intermediate verify on 1.5.3.881 before the 1.5.4 cut.

**Out of budget / deferred:** Qwen2.5-Coder-7B+, Qwen3-Coder MoE 30B+, Devstral 24B,
DeepSeek-Coder-V2-Lite, StarCoder2 / DS-Coder 1.3B. LFM2.5-8B-A1B was on this list
at ~5 GB (its official Q4_K_M); it moved to A3 below once the heap ceiling was
measured and a 3.57 GB quant turned out to be admissible.

### A3. Catalogued, measured, not shipping

An entry lands here when it is provisionable but is **not** part of a product tier —
the catalogue is what the app can be pointed at, not a claim that it should be. A
row keeps its measurement so the negative result is not re-derived by the next
person who wonders.

| Model         | Catalogue      | Quant    | Weights |    Est. peak | Status                                                                                                                                                                         |
| ------------- | -------------- | -------- | ------: | -----------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| LFM2.5-8B-A1B | `lfm25-8b-a1b` | UD-IQ3_S | 3571 MB | **3553 MiB** | **H2 FAIL** (2026-07-30) · 32 experts / 4 active · 14.50 tok/s = the dense 3B at +1437 MiB, and ~4× worse perceived latency · n_ctx 2048 (#1000; 8192 peaked at 3647 MB, #649) |

Why it is admissible at all: the console heap ceiling
([uwp-constraints.md](uwp-constraints.md) §14a) had been measured, and that is what decided IQ3_S over Q2 — a Q2 result
would have indicted the quantization rather than the architecture. The arch already
compiles into the UWP static lib via the `src/models/*.cpp` wildcard. Two risks are
on record before the run: the ~4.0 GB estimate **breaks the product peak gate** (uwp-constraints §14b)
even though it clears H2's 4 GB one, and the model reasons on every turn without
saying so in its name, so it is wired as a thinking model.

**Context (#649, then #1000).** The 2026-11-27 sweep catalogued the entry at `n_ctx` 8192. On Series S
the peak was 3647 MB with a 7809-token prompt, against the heap ceiling ([uwp-constraints.md](uwp-constraints.md) §14a). It
was 3593 MB at 4096 and 3508 MB at 2048. Only 2048 is under the 3584 MiB product gate (§14b), so since
2026-12-01 the entry opens at the default 2048 (#1000). The gate is not moved to fit one model. Only six of the 24
layers hold KV, at 12 KiB per token, so the window costs about 140 MB. Prefill runs at about
60 tokens/s. Decode past 2048 tokens is not measured
([`2026-11-27-lfm25-8b-nctx/`](../bench/results/2026-11-27-lfm25-8b-nctx/)).

In plain chat without tools (2026-11-27 eval,
[`2026-11-27-lfm25-card-sampling/`](../bench/results/2026-11-27-lfm25-card-sampling/)), it
passes about half the abstention cases (21/42 and 19/42). About a third of the failures write
a tool call as text, such as `[ls_files()]` or a JSON `tool_calls` object, and it often
answers Italian in English. These are traits of the model, not of its sampling.

### A4. Catalogued, console T3 pending

These ids are in [`../uwp/models/manifest.json`](../uwp/models/manifest.json)
(in-app download, Device Portal `provision-models.sh`, Ollama `POST /api/pull`)
but have **no Series S bench**. Host smoke is not a console claim. Measurement
harness: [console-validation-runbook.md](./console-validation-runbook.md)
(Campaign T3 — new GGUF catalogue candidate).

None. The 2026-09-30 gates (`2026-09-30-catalogue-gates`) closed every row:
phi4-mini moved to §A1, MiniCPM5-1B and Gemma-3-1B to §F.

---

## B. Diffusion

| Model         | Catalogue       | Role  | Console        | Notes                            |
| ------------- | --------------- | ----- | -------------- | -------------------------------- |
| SD-Turbo fp16 | `sd-turbo-fp16` | image | PASS (Phase 5) | 3-stage DirectML; optional TAESD |

Numbers: [benchmarks.md](./benchmarks.md) / `phase5-diffuse.csv`.

---

## C. Training / personalize

| Artefact                    | Catalogue                            | Status                          |
| --------------------------- | ------------------------------------ | ------------------------------- |
| Personalized adapter/merged | `personalized` (LocalState override) | Phase 11 UI + Lane B gates PASS |
| Runtime LoRA                | any `kind:gguf` + `lora` field       | Supported (llama.cpp only)      |

---

## D. Capability matrix by architecture class

`can_shift` is a **runtime** property (`llama_memory_can_shift` && `n_swa == 0`) and
the app logs it on every load (`[xllama] session: can_shift=…`), so this column is
measured per GGUF arch instead of inferred from the family name. Measured
2026-07-29 (per-arch, hence platform-independent): `lfm2` **1**, `qwen3` **1**,
`qwen35` **0**. The previous version of this table assumed Qwen3 behaved like
Qwen3.5 and said **no** for both — wrong, and it under-sold `qwen3-1.7b`, which
shifts.

| Arch class                                 | Examples in tree                                       | KV shift         | KV tail rewind | ORT     | GGUF           | Notes                  |
| ------------------------------------------ | ------------------------------------------------------ | ---------------- | -------------- | ------- | -------------- | ---------------------- |
| Dense standard (`llama`, `qwen2`, `qwen3`) | Llama-3.2, Qwen2.5-Coder, SmolLM2 GGUF, **Qwen3-1.7B** | yes\*            | yes            | if ONNX | yes            | \*if not SWA           |
| Hybrid attn+recurrent (`lfm2`)             | LFM2 / LFM2.5 / Thinking                               | yes (front-drop) | **no**         | no      | yes            | #170a degrade          |
| imrope / mrope (`qwen35`)                  | Qwen3.5                                                | **no**           | N/A            | no      | yes            | #169 fail-fast         |
| SWA                                        | some modern                                            | **no**           | careful        | —       | if arch in pin | `n_swa==0` gate        |
| MoE small active                           | `lfm25-8b-a1b` (§A3, not shipping)                     | TBD              | TBD            | no      | **H2 FAIL**    | need ≤~3.5 GB GGUF; §I |
| BitNet 1.58                                | —                                                      | —                | —              | no      | H5 desk        | not shipping; §I       |

Reopen gates for MoE, BitNet, and SSM/RWKV + small multimodal live in [§I](#i-arch-watch),
not in this capability table. Those watches do not reopen the rejected H2 / H5
models.

### D1. D3D12 eligibility by file (static, 2026-12-01)

The share of a GGUF's dense matmul bytes for which the d3d12 backend has a
kernel. This is a header-only census with an upper bound: it does not show
placement or speed. GPU status per model stays in the Evidence cells above, and
the measured rates are in [benchmarks.md](benchmarks.md).
[Census, method and limits](research/evidence/2026-12-01-d3d12-tensor-census/README.md); catalogue files it did not cover:
[2026-12-09 addendum](research/evidence/2026-12-09-d3d12-tensor-census-catalogue/README.md)

| GGUF on the ladder                                                                                              | d3d12-readable dense bytes | Not covered                                 |
| --------------------------------------------------------------------------------------------------------------- | -------------------------: | ------------------------------------------- |
| LFM2.5 350M / 1.2B / 2.6B (Q4_0, Q4_K_M)                                                                        |                       100% | —                                           |
| Qwen2.5-Coder-3B, Qwen3-1.7B, Qwen3.5-0.8B, DeepSeek-R1-Distill-Qwen-1.5B, Granite-4.2-3B, MiniCPM5-2B (Q4_K_M) |                       100% | —                                           |
| Granite-4.0-H-1B / 350M (Q4_0)                                                                                  |                       100% | —                                           |
| Gemma 4 E2B Q3_K_S                                                                                              |                     **0%** | Q3_K layers and tied Q3_K output; F32, BF16 |
| Granite-4.0-H-Tiny Q3_K_S                                                                                       |                        27% | Q3_K dense; 2475 MiB of experts             |
| LFM2.5-8B-A1B Q4_K_M                                                                                            |                        99% | 4447 MiB of experts (`MUL_MAT_ID`)          |
| LFM2.5-230M Q4_0, LFM2-2.6B Q4_K_M, LFM3-1.7B Q4_0, Qwen2.5-Coder-1.5B Q4_K_M (2026-12-09)                      |                       100% | —                                           |
| Llama-3.2-3B Q3_K_S (2026-12-09)                                                                                |                        21% | Q3_K layers; only the tied Q6_K head        |
| Qwen2.5-Coder-0.5B / Gemma 3 270M Q4_K_M (2026-12-09)                                                           |                   18% / 9% | Q5_0 layers; tied Q8_0 embedding            |
| LFM2.5-8B-A1B UD-IQ3_S, shipped file (2026-12-09)                                                               |                        71% | IQ3_S dense; 2944 MiB of experts            |
| BGE-M3 Q8_0 (2026-12-09)                                                                                        |                         0% | no Q8_0 weight kernel                       |

Requesting GPU layers for a 0% file adds a device and buffers but moves no
weight read to the GPU. Catalogue verdicts for these files are in §A and
[§F](#f-survey-rejected--deferred-desk-2026-07-27); this table says nothing
about whether a model ships.

---

## E. Product roles (picker intent)

| Role                      | Catalogue ids                                 | Product note                                                                                                                                                                                           |
| ------------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Floor (smallest shipping) | `lfm25-230m`                                  | Fastest and lightest chat (QAD Q4_0; figures in [benchmarks.md](./benchmarks.md)); H9 1/8, two tasks below `gemma3-270m`                                                                               |
| Recommended chat          | `lfm25-350m`                                  | Preselected in the first-launch choice (`recommended`); nothing downloads until the user picks a model                                                                                                 |
| Balanced / quality chat   | `lfm25-1.2b-instruct`, `lfm2-2.6b`            | H1 tiers                                                                                                                                                                                               |
| Peer dense chat           | `llama32-3b`, `gemma4-e2b`                    | Advanced / heavy                                                                                                                                                                                       |
| Coding                    | `qwen25-coder-1.5b` (option), `…-0.5b` (fast) | `role:coding`, `n_ctx` 8192 (1.5B) and 4096 (0.5B); 3B withdrawn from the catalogue (receipts only)                                                                                                    |
| Chat upgrade (Qwen3)      | `qwen3-1.7b`                                  | no-think; context shift OK (measured)                                                                                                                                                                  |
| Reasoning                 | `lfm3-1.7b`                                   | Thinking on by default, switchable; beat `qwen3-1.7b` on Series S time-to-answer at equal accuracy (§A1 notes, #522); ships with no budget at `n_predict` 1792; `lfm25-8b-a1b` also reasons every turn |
| ORT routing pair          | `smollm2-360m-cpu-int4` + `…-dml-fp16-v2`     | Auto GPU only on long first turn                                                                                                                                                                       |
| Image                     | `sd-turbo-fp16`                               | Image dialog                                                                                                                                                                                           |
| Personalized              | `personalized`                                | After on-device train                                                                                                                                                                                  |

---

## F. Survey rejected / deferred (desk 2026-07-27)

| Candidate                  | Decision           | Reason                                                                                                                                                                                                                                                |
| -------------------------- | ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Qwen3-Coder-30B-A3B GGUF   | reject for console | weight size                                                                                                                                                                                                                                           |
| Devstral Small             | reject             | weight size                                                                                                                                                                                                                                           |
| DeepSeek-Coder-V2-Lite     | reject             | weight size                                                                                                                                                                                                                                           |
| Qwen2.5-Coder-7B           | defer              | interactive decode too low                                                                                                                                                                                                                            |
| StarCoder2-3B              | defer              | weaker than Qwen2.5-Coder-3B                                                                                                                                                                                                                          |
| Phi-4-mini                 | retired 2026-12-01 | shipped from #268 (H9 6/8); replaced by `granite42-3b`, which matches its H9 with faster decode (12.2 against 11.2 tok/s) and a lower peak (2407 against 2765 MiB) at the same n_ctx 2048 (`2026-12-01-granite42-v080`, `2026-09-30-catalogue-gates`) |
| Qwen3-1.7B/4B general      | defer              | chat upgrade, not coding                                                                                                                                                                                                                              |
| Granite 3.1 2B / 4.0 micro | defer              | generalist; lower priority. Not a reject of Granite-4.0-H-Tiny (#525) or Granite 4.2-3B (#521).                                                                                                                                                       |

**Phase 16 (desk + measured, 2026-08-10)** — campaign SSOT:
[phase16-model-scouting.md](phase16-model-scouting.md).

| Candidate                                        | Decision                 | Reason                                                                                                                                                                                                                                                                                                                                                                                                             |
| ------------------------------------------------ | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Qwen3.5-2B (`unsloth` Q4_K_M)                    | reject — measured        | H16.1a FAIL on both halves: `peak_ws_mb` 1421 > 1398 and decode 19.25 < 19.6 (`phase16-gguf`)                                                                                                                                                                                                                                                                                                                      |
| Maincoder-1B (`Maincode` Q4_K_M)                 | reject — measured        | H16.1b: memory passes (843 ≤ 900) but decode 33.49 < the card's 33.9 (1.283× vs a 1.3× bar) (`phase16-gguf`)                                                                                                                                                                                                                                                                                                       |
| MiniCPM5-1B (`openbmb`)                          | reject — measured        | T3 2026-09-30 (#267): decode 39.7 ≥ 34.1 and peak 804 ≤ 811 pass, but H9 **3/8** < 6/8 (wrong answers, no `<think>` leak). Removed from the catalogue (`2026-09-30-catalogue-gates`)                                                                                                                                                                                                                               |
| DeepSeek-R1-Distill-Qwen-1.5B (`unsloth` Q4_K_M) | reject — measured        | #903, 2026-12-01: host GSM8K (100 items, 1024 tokens) 75/100 beats lfm25-1.2b-thinking (retired, #981) 45/100 but loses to the general peer `qwen3-1.7b` 85/100 (no-think, no answer cut off). Q8_0 also scores 75, so it is not the quant. Series S: decode 25.7 tok/s, peak 1241 MiB. It would add a slower, heavier reasoning model that answers worse than one already shipped (`2026-12-01-r1-distill-gsm8k`) |
| Granite-4.0-H-350M (ibm-granite Q4_0)            | reject — measured        | #957, Series S 2026-12-01: H9 4/8 = `lfm25-350m` but decode 78.4 < 0.9 × 98.3 tok/s (`2026-12-01-ladder-series-s`, pin `d8123504`)                                                                                                                                                                                                                                                                                 |
| Granite-4.0-H-1B (ibm-granite Q4_0)              | reject — measured        | #957, Series S 2026-12-01: H9 5/8 < 6/8 and decode 25.5 < 0.9 × 39.8 tok/s of `lfm25-1.2b-instruct` on CPU (`2026-12-01-ladder-series-s`)                                                                                                                                                                                                                                                                          |
| MiniCPM5-2B (`openbmb` Q8_0)                     | reject — measured        | #520, Series S 2026-12-01: H9 7/8 = `lfm2-2.6b` but decode 12.6 < 0.9 × 18.1 tok/s; Q4_K_M breaks on code in no-think mode on the host, so Q8_0 is its only usable quant (`2026-12-01-ladder-series-s`)                                                                                                                                                                                                            |
| LFM2.5-2.6B (`LiquidAI` QAD Q4_0, thinking)      | reject — measured        | #519, 2026-12-01: host GSM8K 45/100 at the product budget, the same as lfm25-1.2b-thinking (retired, #981), at half its Series S decode (18.4 vs 36.7 tok/s) and double the peak (1694 vs 811 MiB). The budget question is #981 (`2026-12-01-ladder-series-s`)                                                                                                                                                     |
| K2-Horizon-3.7B (IFM Q4_K_M)                     | reject — measured        | #522, Series S 2026-12-01 on v0.8.0: peak 3451 MiB fits, but decode 9.85 tok/s is below 0.9× of every 3B-class entry (Granite 4.2 3B, `llama32-3b`, `lfm2-2.6b`), so no H9 can pass; its own-token template gets no renderer (`2026-12-01-v080-ladder-522`)                                                                                                                                                        |
| Nanbeige4.3-3B (`Nanbeige` Q4_K_M)               | reject — measured        | #1263, Series S 2026-12-14 on v1.15.0: decode 6.5 tok/s, 0.53× `granite42-3b` (12.2), below the 11.0 both rule branches need, so no H9 can pass; peak 3500 MiB at `n_ctx` 4096 fits. It loops its 22 layers twice per token (`2026-12-14-nanbeige43-3b`)                                                                                                                                                           |
| Gemma-3-1B (ggml-org)                            | reject — measured        | T3 2026-09-30 (#269): dominated by `lfm25-1.2b-instruct`: H9 5/8, decode 35.1, peak 929 MiB (all worse than the 1.2B's 6/8 / 40.0 / 783 on that date); early EOG on the 512-token bench prompt. Removed from the catalogue                                                                                                                                                                                         |
| SmolLM3-3B GGUF (ggml-org)                       | reject — cost not bought | WS-A's ≤4 slots allocated; loses the 4th head-to-head to MiniCPM5-1B; self-set PASS bar of H9 8/8 (catalogue best is 7/8)                                                                                                                                                                                                                                                                                          |
| EmbeddingGemma-300M (ggml-org)                   | reject — licence         | Origin repo `gated: manual` (anon HEAD 401), so a console download is impossible; the ungated mirror ships no licence/notice                                                                                                                                                                                                                                                                                       |
| Supra2-100M-Instruct                             | reject — duplicate bet   | Same floor role as `lfm25-230m`; ~30 MB of projected gain needs an in-house quant, a re-host and a name-matched stop token                                                                                                                                                                                                                                                                                         |
| granite-embedding-english-r2                     | reject — duplicate bet   | Same WS-E slot as nomic-embed-text-v1.5 at +15 MB and new-renderer cost; its own FAIL branch concedes to nomic                                                                                                                                                                                                                                                                                                     |
| multilingual-e5-small                            | reject — duplicate bet   | Same WS-E slot; the multilingual axis has no named consumer, and its GGUF tokenizer is SPM over an XLM-R Unigram vocabulary                                                                                                                                                                                                                                                                                        |

**Shape gate (measured 2026-09-30)** — SSOT:
[shape-gate-plan.md](shape-gate-plan.md). Do not reopen without a new fact
(new backend, new quant, new operator).

| Candidate                                    | Decision          | Reason                                                                                                                                                                  |
| -------------------------------------------- | ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Custom `lfm2` shape at ~1.1B (depth 8–32)    | reject — measured | G1 FAIL: best iso-parameter depth decodes 1.024× the random LFM2.5-1.2B clone (bar 1.30×). Decode at ~1B is bytes-per-token bound; depth moves it ±4% (`shape-gate`)    |
| Custom `lfm2` vocabulary (32768 / 16384 ids) | reject — measured | G2 FAIL: decode 1.078× / 1.129×, but the same text needs 1.103× / 1.242× the tokens → 0.978× / 0.909× text throughput. Gain equals the bytes saved, no hidden head cost |

## G. Embedding API catalogue (host and Series S validated)

Release CPU smoke on 2026-09-23 used `xllama-cli --embed`, a retrieval-style
input, and `/proc/<pid>/status` `VmHWM` for peak RSS. All three candidates
loaded and returned finite, unit-normalized native-width vectors. Only the two
under the host gate (the product peak gate, [uwp-constraints.md](uwp-constraints.md) §14b) are catalogued. These host figures are not Series S
measurements. Series S protocol and maximum-input memory validation passed on
2026-09-28; the source/package-bound outcomes live in
[`2026-09-28-console-api-validation.json`](../bench/results/2026-09-28-console-api-validation.json).
BGE-M3 (`embed-bge-m3`) and Nomic Embed Text v2 MoE (`embed-nomic-v2-moe`)
passed the Series S contract check; their host retrieval quality is in the
table below, and Series S throughput is not yet measured. Each still passes 17 contract requests on the main MSVC
package. EmbeddingGemma 2 (`embed-gemma2`) joined the catalogue on 2026-12-02 after the
full ladder: host smoke, host retrieval eval, and a Series S console bench against
criteria posted first (see below). It is a third embedding model, next to the two,
and replaces neither. The maximum BGE input is bounded by the API logical batch, not its
larger catalogue context; see
[API limits](api-embeddings.md#embeddings-apiembed-apiembeddings-v1embeddings).
Process high-water marks do not establish a separate Nomic peak-memory bound.

| Model                   | Catalogue            | Arch             | Quant  | Pooling | n_ctx | Width | License    | Host peak RSS | Status                                                                                                                                                         |
| ----------------------- | -------------------- | ---------------- | ------ | ------- | ----: | ----: | ---------- | ------------: | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| BGE-M3                  | `embed-bge-m3`       | bert             | Q8_0   | CLS     |  8192 |  1024 | MIT        |       746 MiB | **host + Series S contract PASS** · host retrieval measured 2026-12-02 (below); Series S throughput not yet measured                                           |
| Nomic Embed Text v2 MoE | `embed-nomic-v2-moe` | nomic-bert-moe   | Q8_0   | mean    |   512 |   768 | Apache-2.0 |       632 MiB | **host + Series S contract PASS** · host retrieval measured 2026-12-02 (below); Series S throughput not yet measured · task prefixes required                  |
| EmbeddingGemma 2        | `embed-gemma2`       | gemma-embedding2 | Q8_0   | mean    |   512 |   768 | Apache-2.0 |       499 MiB | **host + Series S bench PASS** (2026-12-02) · Series S peak 550 MiB, parity cosine ≥ 0.9998 against the host, Belebele-ita top-1 50/50 · task prompts required |
| Qwen3-Embedding-4B      | —                    | qwen3            | Q4_K_M | last    |  2048 |  2560 | Apache-2.0 |      4411 MiB | **not catalogued** · exceeds 3584 MiB host gate                                                                                                                |

Model SHA-256 pins: BGE-M3 `950f4a8e5e19477a6d3c26d2f162233c20002c601f75e4b002e3239997821167`, Nomic `36c5817bc25f379e62021f49efde05b10ed3b0c93ab8059c43173a7a5de73565`, EmbeddingGemma 2 `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135` (`ggml-org/embeddinggemma-2-GGUF` at `6ea3e3a3`). EmbeddingGemma 2's host peak RSS is the `xllama-cli --embed` VmHWM of the v0.8.0 qualification (`2026-11-28-llama-v080-candidate`). Qwen candidate pin (not catalogued): `2b0cf8f17b4c723c27303015383c27ec4bf2d8314bb677d05e920dd70bb0f16b`.

### Host retrieval quality (2026-12-02)

`scripts/eval-embedding-retrieval.py` on the host, through the llama-server of the repo pin (llama.cpp v0.8.0) with the app's input rule (one input per request, cut to 512 tokens) and each model card's prefixes. SciFact is the BEIR test set over a seeded 600-document corpus; Belebele is the Italian set as retrieval. Gates were frozen first. Receipts, licence check and the paired comparison: [`2026-12-02-embedding-retrieval`](../bench/results/2026-12-02-embedding-retrieval/README.md). Throughput is from a shared, loaded host (1-minute load 10–20) and only ranks the models roughly; it is not a Series S figure.

| Model                | Status                            | GGUF size | SciFact-600 nDCG@10 / recall@10 | Belebele-ita nDCG@10 / recall@10 | Host corpus tok/s (SciFact) | Host peak RSS |
| -------------------- | --------------------------------- | --------: | ------------------------------- | -------------------------------- | --------------------------: | ------------: |
| `embed-gemma2`       | catalogue since 2026-12-02 (#522) |   296 MiB | **0.942** / **0.980**           | **0.942** / 0.974                |                          71 |       477 MiB |
| `embed-nomic-v2-moe` | catalogue                         |   489 MiB | 0.860 / 0.927                   | 0.939 / 0.980                    |                          83 |       656 MiB |
| `embed-bge-m3`       | catalogue                         |   605 MiB | 0.807 / 0.897                   | 0.939 / **0.981**                |                          76 |       773 MiB |

Paired against `embed-nomic-v2-moe` (per-query nDCG@10, 95% bootstrap): EmbeddingGemma 2 is +0.082 [+0.053, +0.112] on SciFact, +0.003 [−0.006, +0.012] on Belebele and +0.023 [+0.013, +0.032] pooled, so it passes the declared gate (pooled above zero, no task below). `embed-bge-m3` is −0.053 [−0.074, −0.031] on SciFact and ties on Belebele: it is weaker on English scientific retrieval at 512 tokens, but not below on every interval, so it is not flagged. Its longer context is not tested here. EmbeddingGemma 2's licence is Apache-2.0 and its origin and GGUF repos are ungated, unlike EmbeddingGemma-300M (§F).

### Series S console bench of EmbeddingGemma 2 (2026-12-02)

Installed package 1.12.0.3583 (llama.cpp `8642541`), the model alone, the file uploaded under a LocalState override. Criteria were posted on [#522](https://github.com/gianlucamazza/xllama/issues/522#issuecomment-7357967502) before the run. Receipts: [`2026-12-02-embeddinggemma2-series-s`](../bench/results/2026-12-02-embeddinggemma2-series-s/README.md).

| Criterion                                                  | Result                                                                     |
| ---------------------------------------------------------- | -------------------------------------------------------------------------- |
| Peak WorkingSet alone ≤ 3584 MiB                           | PASS: 550 MiB                                                              |
| Parity, 10 texts, cosine ≥ 0.999 against host llama-server | PASS: 0.99981–0.99996, token counts equal                                  |
| Belebele-ita, 50 questions over 488 passages, against host | PASS: top-1 50/50, mean top-10 overlap 0.984                               |
| Two restarts, no new dump                                  | PASS                                                                       |
| Throughput, server time (reported only)                    | 2.69 vectors/s at 127 tokens, 0.66 vectors/s at 484 tokens (318–342 tok/s) |

These are the first Series S embedding throughput figures; `embed-nomic-v2-moe` and `embed-bge-m3` have none yet, so there is no peer to compare them with.
---

## G2. Speech-to-text catalogue (Series S probe)

Transcription models are not chat models: catalogue role `transcription`
keeps them out of the chat picker and the chat routes. They are loaded per
request under the compute permit ([ADR 0016](adr/0016-speech-to-text.md)).
The figures come from the `asr.flag` probe on Series S package 1.11.1.2822,
five English LibriSpeech clips ([#555](https://github.com/gianlucamazza/xllama/issues/555)).
The peak is the catalogue asset's (weights merged into the `.onnx` files,
package 1.12.0.2913); the same export with external data peaked at 551 MiB
([#893](https://github.com/gianlucamazza/xllama/issues/893)).

| Model         | Catalogue                | Arch            | Precision |   Files | License    | Series S peak | Status                                                                                                                                                                                                                                                                                                                   |
| ------------- | ------------------------ | --------------- | --------- | ------: | ---------- | ------------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Whisper base  | `whisper-base-cpu-fp32`  | encoder-decoder | fp32 CPU  | 379 MiB | Apache-2.0 |       666 MiB | **Series S probe PASS** · transcription role · RTF 0.111, English WER 6.6 % · Italian WER 26.8 % (fails the 15 % bar: whisper-small next) · DirectML fp16 correct but slower (RTF 0.152, #884), measured with a GenAI DLL the shipped one is not (#855) · peak next to chat models not yet measured                      |
| Whisper small | `whisper-small-dml-fp16` | encoder-decoder | fp16 DML  | 537 MiB | Apache-2.0 |      1166 MiB | **Series S probe PASS** · transcription role · English WER 6.6 %, Italian WER 13.4 % (passes the 15 % bar), RTF 0.31–0.41 · needs the vendor-dlls-v2 GenAI DLL · one intermittent probe stall in 3 runs (#1059) · peak next to chat models not yet measured ([receipts](../bench/results/2026-12-01-whisper-small-dml/)) |

## G3. Model names and makers reported by discovery

`/v1/models` and `/api/catalog` report `model_name` and `maker` beside
`display` ([api-endpoint.md](api-endpoint.md#discovery-health-and-v1models)).
They are catalogue fields, taken from the model card of the upstream
repository named here. `model_name` is the card's name of the model without
the packaging details `display` carries; a quantized or converted build keeps
the name and the maker of the model it was made from.

| Catalogue entries                             | `maker`         | Model card                                                                                        |
| --------------------------------------------- | --------------- | ------------------------------------------------------------------------------------------------- |
| `smollm2-*`                                   | Hugging Face    | [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) |
| `qwen35-0.8b`, `qwen3-1.7b`, `qwen25-coder-*` | Alibaba Cloud   | [Qwen](https://huggingface.co/Qwen)                                                               |
| `gemma3-270m`, `gemma4-e2b`                   | Google DeepMind | [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it)                           |
| `lfm25-*`, `lfm2-2.6b`                        | Liquid AI       | [LiquidAI](https://huggingface.co/LiquidAI)                                                       |
| `llama32-3b`                                  | Meta            | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)       |
| `granite42-3b`, `granite40-h-tiny`            | IBM             | [ibm-granite](https://huggingface.co/ibm-granite)                                                 |
| `embed-bge-m3`                                | BAAI            | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)                                                 |
| `embed-gemma2`                                | Google DeepMind | [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2)                         |
| `embed-nomic-v2-moe`                          | Nomic AI        | [nomic-ai/nomic-embed-text-v2-moe](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe)       |
| `rerank-bge-v2-m3`                            | BAAI            | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)                         |
| `sd-turbo-fp16`                               | Stability AI    | [stabilityai/sd-turbo](https://huggingface.co/stabilityai/sd-turbo)                               |
| `whisper-base-cpu-fp32`                       | OpenAI          | [openai/whisper-base](https://huggingface.co/openai/whisper-base)                                 |

A new catalogue entry states both fields or neither, and adds its row here.

## G4. Rerank catalogue (#558)

Cross-encoder rerankers score a query and a passage together. The LAN API
serves them on [`POST /v1/rerank`](api-embeddings.md#rerank-post-v1rerank), each
request a transient job, for a model with catalogue role `rerank`. They are not
chat models and stay out of the picker.

| Model              | Catalogue          | Arch | Quant | Pooling | n_ctx | License    | Series S peak | Status                                                                                                                                                                                                                                                                                                                                |
| ------------------ | ------------------ | ---- | ----- | ------- | ----: | ---------- | ------------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| BGE Reranker v2 m3 | `rerank-bge-v2-m3` | bert | Q8_0  | rank    |  2048 | Apache-2.0 |      1201 MiB | **Series S probe PASS** · top-1 6/6 against the host reference, max logit error 0.174 · `headroom_mb` 900 (+888 MiB next to `granite42-3b`, +887 next to `lfm25-350m`; both kept resident) · 0.93 / 0.57 / 0.33 pairs/s at 128 / 256 / 512 tokens including the 3.8 s load ([receipts](../bench/results/2026-12-02-rerank-series-s/)) |

The catalogue file is our conversion of `BAAI/bge-reranker-v2-m3` @ `953dc6f6`
at the llama.cpp pin, published to models-v1 with the Apache-2.0 text
(`LICENSES/SOURCES.md`). SHA-256
`6f92f018998fa460c74c2d0fc5338176881dc8ef4f20278cb5cb6acd3b2aa44e`. The Series
S peak was measured with `lfm25-350m` resident; next to `granite42-3b` the
process peaked at 3150 MiB.

### G4a. Host candidates

The host step ran on 2026-12-02 at llama.cpp v0.8.0 (`8642541b2`):
`llama-server --rerank` against a float32 transformers reference on 48
hand-written query–passage pairs in English, Italian and Chinese. Method, raw
scores and the timing caveat (a shared host under load) are in
[`2026-12-02-reranker-host-558`](research/evidence/2026-12-02-reranker-host-558/README.md).
The licence is the Hugging Face card field. None of these repositories has a
`LICENSE` file, and none is gated.

| Model                 | GGUF source                                                                                                            | Params | License    | Quant | Host peak RSS | Status                                                                                                                                                                               |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------- | -----: | ---------- | ----- | ------------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| bge-reranker-v2-m3    | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) converted at the pin                         |   568M | Apache-2.0 | Q8_0  |       837 MiB | **host parity PASS** → `rerank-bge-v2-m3` · top-1 6/6, Pearson 0.99995, max logit error 0.18; order differs only between near-tied irrelevant passages · peak with a 1911-token pair |
| bge-reranker-v2-m3    | [gpustack/bge-reranker-v2-m3-GGUF](https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF)                            |   568M | Apache-2.0 | Q8_0  |       762 MiB | **not the catalogue file** · same top-1, but no `add_sep_token`: every pair is one `</s>` short of the reference; max logit error 0.91                                               |
| ms-marco-MiniLM-L6-v2 | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) converted at the pin |  22.7M | Apache-2.0 | F16   |        83 MiB | **reject — host parity FAIL** · the pin's converter drops the BERT pooler and the graph gives segment B token type 0; every score is about −0.05 (Pearson −0.11); no published GGUF  |

Neither v2-m3 GGUF declares `bert.pooling_type`, so a rerank session requests
rank pooling itself (`SessionParams::rerank`). The gpustack SHA-256 is
`a43c7c9b11a4c1517e5bf95151960e1621d1b72f7a493364b01e386cf1aaa1d3`.

## H. Gaps still open

1. ~~Console campaign phase14~~ — **done**.
2. ~~Thinking product path~~ — **done** (`model_is_thinking` + strip for display).
3. ~~**Ship MSIX** with phase14 code~~ — **done**; shipped in v1.5.2.0 and
   carried through the current cut (see [`../CHANGELOG.md`](../CHANGELOG.md)).
4. ~~**H3 speculative decoding**~~ — **done as opt-in** (Phase 15 W2 #210:
   draft-free prompt-lookup k=2). Console M3 **1.04× FAIL** product-default gate
   on `qwen25-coder-3b`; stays OFF. See [phase15-re-opt.md](phase15-re-opt.md).
5. **FIM / completions API** — out of scope (second prompt surface).
6. ~~Next models~~ — **done 2026-08-10.** The Phase 16 campaign
   ([phase16-model-scouting.md](phase16-model-scouting.md)) closed with one model
   shipped (`lfm25-230m`, §A1) and everything else rejected, deferred or blocked;
   the verdicts are in §F. Of the 2026-07-27 seeds, LFM2.5-230M shipped and the
   rest were not displaced. WS-E (embeddings) now has a named LAN API consumer;
   BGE-M3 (`embed-bge-m3`) and Nomic Embed Text v2 MoE (`embed-nomic-v2-moe`)
   pass host screening and the Series S contract check (see §G); host
   retrieval quality was measured on 2026-12-02, Series S throughput is not yet measured. WS-F (ASR): microphone capture PASS on Series S 2026-09-30 (#241). No ASR model is catalogued yet.
7. ~~**W3 gpubw** (#211)~~ — **closed PASS** Series S **119.07 GB/s** STREAM;
   H6 eng **#228** (`docs/phase15-re-opt.md`).
8. ~~**MiniCPM5-1B Series S T3**~~ — **closed** 2026-09-30: reject — measured
   (H9 3/8), see §F (#267).
9. **Arch-watch** — desk-only reopen gates in [§I](#i-arch-watch).
   [#273](https://github.com/gianlucamazza/xllama/issues/273) MoE remains open.
   [#274](https://github.com/gianlucamazza/xllama/issues/274) BitNet and
   [#275](https://github.com/gianlucamazza/xllama/issues/275) SSM/RWKV + mm
   are closed (completed): the gates are documented in §I2 / §I3 and the latest
   scan found no candidate; reopen if a qualifying model appears. Not a
   catalogue seed.

---

## I. Arch-watch

Standing desk watches for architectures that were measured or surveyed and
**must not re-enter a product tier** unless every listed gate holds. These are
not catalogue seeds and do **not** reopen the rejected H2 / H5 models. A
candidate that appears still follows the ladder in
[architecture.md](./architecture.md) (host smoke, then console bench, then
manifest). No new catalogue id without a Series S PASS.

Tracking: [#273](https://github.com/gianlucamazza/xllama/issues/273) MoE
(open). [#274](https://github.com/gianlucamazza/xllama/issues/274) BitNet 1.58
closed completed: the reopen gate is documented in §I2 and the latest scan
found no candidate; reopen if a qualifying model appears.
[#275](https://github.com/gianlucamazza/xllama/issues/275) SSM/RWKV + small
multimodal closed completed: the gate is documented in §I3 and the latest scan
found no candidate to pursue; reopen if a qualifying model appears.
Verdicts: [phase7-hypotheses.md](./phase7-hypotheses.md) H2 / H5.

### I1. MoE (post H2 FAIL)

Closed: H2 “decode scales with active weights” **FAIL** on Series S
(2026-07-30). `lfm25-8b-a1b` matched the dense 3B on decode, paid +~1.4 GB, and
was ~4× worse in perceived latency. Result stays in §A3. Do not re-argue that
run. Gate: #273.

**Do not reopen unless all hold:**

- Official (or pin-compatible) GGUF on the current llama.cpp pin — **no fork**.
- Peak working set **≤ ~3.5 GB** at product `n_ctx` (Series S Developer Mode envelope).
- Decode **strictly above** the shipping dense peer at the same quality bar
  (Llama-3.2-3B / Phi-4-mini class), not “≈ active-param dense”.
- Prefill / perceived TTFT not several× worse than the dense peer for typical
  chat turns.
- Speculative draft, if any, must be a real catalogue draft with matching vocab
  — H2+H3 do not compose on orphan MoEs.

Out of scope: lowering quant on 8B-A1B to “make H2 pass” (would indict quant,
not the arch claim). granite-3.1-3b-a800m already rejected on the same pass.

**Scan 2026-09-30 (pin `7fe450e`): no candidate.** Maple-Preview 20B-A1B
(arch `maple` is on the pin) ships nothing smaller than a 4.98 GB TQ1_0 GGUF,
above the envelope. AliceAI-T5-35B-A0.6B and Nemotron-3.5-Lightning-30B-A3B
fail on total size. New supporting fact: at ~1B, dense decode on Series S is
bytes-per-token bound (shape gate, see §F), which is the bar any MoE must beat
on bytes actually read, not on active parameters.

**Streamed path, 2026-11-16 (reopened for capacity, not for the product).**
The gates above judge a resident MoE and stay as they are. The optional
expert-streaming path changes one input: the checkpoint no longer has to fit
the app's memory. LFM2.5-24B-A2B completed a turn on a project Series S at
0.72–1.00 tok/s under 2.1 GiB
([evidence](research/evidence/2026-11-16-moe-24b-console/README.md)), so
models this section rejected on size are worth measuring again on that path.
`lfm25-8b-a1b` at Q4_K_M (5.16 GB) loads resident but its compute buffer does
not fit, and streamed it runs at 1.18–2.47 tok/s
([evidence](research/evidence/2026-11-16-moe-8b-console/README.md)); the H2
`UD-IQ3_S` file re-measured resident at 14.42 tok/s. Maple-Preview 20B-A1B
(official TQ1_0/TQ2_0, 1B active) is next.
Order and status: [moe-streaming-candidates.md](research/moe-streaming-candidates.md).
None of this enters a product tier while the rate is below the dense peer.

**Q4_K_M validation, 2026-12-30.** LFM2.5-8B-A1B and LFM2.5-24B-A2B
passed [CPU parity on Linux](research/evidence/2026-12-30-moe-four-worker-parity/README.md)
and [file verification on Series S](research/evidence/2026-12-30-moe-reader-series-s/README.md#file-verification-time).
The upstream Reader probe generated no tokens. The resident catalogue entry
`lfm25-8b-a1b` still uses UD-IQ3_S. Both Q4_K_M files remain research inputs.

**F0 desk, 2026-11-24 — Granite-4.0-H-Tiny (`granitehybrid`), #525.** Official
GGUF on the pin of that date (`d812350`, arch in `src/llama-arch.cpp`). Q3_K_S is
3,062,452,832 bytes (the reopen quant); Q4_K_M is over the product peak gate
([uwp-constraints.md](uwp-constraints.md) §14b) as a file. Apache 2.0. Chat template is Granite 4.x (`ChatFormatKind::Granite`),
shared with #521. Hits against this page: granite-3.1-3b-a800m was rejected
on the same H2 pass (different checkpoint, 800M-active quality class);
§F “Granite 3.1 2B / 4.0 micro” is a low-priority defer, not this model;
granite-embedding-english-r2 is an embedding reject. Not in
`uwp/models/manifest.json`. File size is not peak: the peak must be measured
on Series S. Routed experts, Mamba2 layers and Q3_K dense projections stay
on the CPU here (#421).

**T3, 2026-11-24 — Granite-4.0-H-Tiny vs the dense peer `llama32-3b`.** Series
S, Developer Mode, CPU, 6 threads, `n_ctx` 2048, 512-token `standard-512`
prompt, 96 generated tokens, median of 3 recorded runs (warmup dropped).
Receipts: `t3-series-s.csv` and `t3-llama32-3b.csv` in
`bench/results/2026-11-24-granite40-h-tiny/`. Not a catalogue entry.

| Model                 | Id               | Quant  | Decode tok/s |    TTFT ms | peak_ws_mb |
| --------------------- | ---------------- | ------ | -----------: | ---------: | ---------: |
| Granite-4.0-H-Tiny    | granite40-h-tiny | Q3_K_S |    **21.73** | **5442.3** |   **3100** |
| Llama-3.2-3B Instruct | `llama32-3b`     | Q3_K_S |        14.06 |     7950.9 |       1832 |

Every Granite run `peak_ws_mb` 3100 ≤ 3584 (**PASS**). Decode 21.73 > 14.06
and TTFT 5442.3 ms is not several× worse than 7950.9 ms: **speed+memory gate
PASS**. H9 same-quality bar: **PASS** (receipts:
[`h9-20261125/`](../bench/results/2026-11-24-granite40-h-tiny/h9-20261125/),
paired granite40-h-tiny 7/8 vs llama32-3b 6/8). Host T1 and the #512
snapshot receipt sit in the same directory; LocalState override:
`manifest.override.json`.

**Catalogue, 2026-12-01.** The owner decided that a model clearing the #273
gate ships, after the two console checks still open. On Series S
1.12.0.3111 both passed:

- `validate-console.sh longchat`: the context shift fired, with no
  full-prefill fallback.
- `kvsnap`: the returning turn prefilled 19 of 510 tokens.

Receipt: [`2026-12-01-granite40-h-tiny-console`](../bench/results/2026-12-01-granite40-h-tiny-console/).
The host cold continuation after a real shift matched
([`2026-11-28-hybrid-shifts`](research/evidence/2026-11-28-hybrid-shifts/)).
`granite40-h-tiny` is now a catalogue entry (§A1). Tool calls and Series X
remain unmeasured.

### I2. BitNet 1.58 (post H5 NO-GO)

Closed: H5 **NO-GO** on absence of artefact, not on measured merit (2026-08-10,
Phase 15 M8). The pin already carries `bitnet`. No downloadable sub-4B weights
trained at ≤2 bits. Gate:
[#274](https://github.com/gianlucamazza/xllama/issues/274) (closed completed:
documented here; latest scan found no candidate).

**Do not reopen unless all hold:**

- Public weights for a **sub-4B** model **trained** at ≤2 bits (not PTQ of
  BF16, and not post-hoc IQ2).
- GGUF loads on the **current product pin** — not a bitnet.cpp / custom fork.
- Envelope target from H5: roughly 400–800 MB class aiming ≥20 tok/s on
  Series S (re-measure; those numbers are hypotheses).
- Host smoke + console T-gate before any catalogue id.

Out of scope: 8B–20B ternary MoE, robotics VLA, diffusion LMs with custom
runtimes, recipe-only papers. Post-hoc IQ2 on a normal model is a different
(discouraged) bet — IQ2_M garbage precedent.

**Scan 2026-09-30 (pin `7fe450e`): no candidate.** No new sub-4B checkpoint
trained at ≤2 bits. Ternary-Bonsai-1.7B/4B and Uluka-Comet-1.5B are
derived from BF16 Qwen models (out by the first rule). The only new
bitnet-b1.58-2B-4T files are community requants, and one of them names its own
llama.cpp fork. The pin carries `GGML_TYPE_Q2_0` (block 64, since before `b29c606`); a
checkpoint in that type would still have to pass the first rule.

### I3. SSM/RWKV + small multimodal (desk)

Track non-Transformer / hybrid and small multimodal options that might fit
Series S without repeating closed kills. **Do not reopen unless** the arch is
on the UWP llama.cpp pin, a GGUF exists, and the Series S envelope holds.
Diffusion **text** and custom runtimes stay out (WS-D closed; image SD-Turbo
remains product). Gate:
[#275](https://github.com/gianlucamazza/xllama/issues/275) (closed completed:
documented here; latest scan found no candidate to pursue; the 2026-11-24
fact below is the first Mamba2-class hit of that reopen condition).

| Class                      | Interest            | Do not reopen unless                                                                 |
| -------------------------- | ------------------- | ------------------------------------------------------------------------------------ |
| SSM / Mamba-class          | Long-ctx efficiency | Arch in UWP llama.cpp pin + GGUF ≤ envelope                                          |
| RWKV                       | RNN-ish decode      | Same — pin + GGUF + console                                                          |
| Gemma-3-4B + mmproj        | Vision              | Peak + mmproj often breaks Series S; text-only 1B rejected — measured, see §F (#269) |
| Diffusion LM (byte / mask) | Novelty             | Custom runtime ≠ product pin — reject unless llama.cpp path                          |

**Scan 2026-09-30 (pin `7fe450e`), with host smoke on the new pin:**

| Candidate                                            | Verdict                   | Reason                                                                                                                                                                                                                                                                         |
| ---------------------------------------------------- | ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| DFM Mimir v1.5 (`hrm_text`, 1.8B, Q4_K_M 1.17 GB)    | reject — host smoke FAIL  | First loadable on `7fe450e`. Stock pin generates incoherent text, with or without a template (upstream is causal-only; the model is a PrefixLM, and its GGUF card says stock compatibility "is not implied"). KV 1.5 GB at `n_ctx` 2048 puts it at ~3.2 GB, at the envelope.   |
| RWKV7-G1j 1.5B / 2.9B (`rwkv7`, Q4_K_M 1.02/1.92 GB) | defer — no product reason | Loads and generates coherent text on the pin. It is a reasoning (`<think>`) model, so it pays the thinking tax (§A3), and at ~1 GB its decode is bytes-bound like the dense peers. Its only edge is O(1) state for long chats; reopen when a long-context surface asks for it. |
| Mamba-3, Mage-VL                                     | reject                    | Arch not on the pin                                                                                                                                                                                                                                                            |
| LFM2.5-VL-3B                                         | reject                    | 2.6B text tower plus mmproj; above the small-multimodal class                                                                                                                                                                                                                  |

No catalogue ids without a console PASS against the shipping LFM2.5 peers
(`lfm25-1.2b-instruct` at 1B; MiniCPM5-1B was rejected, §F). Nearby
closed kills (do not re-argue): diffusion **image** SD-Turbo remains product;
diffusion **text** WS-D closed; ORT DML int4 text reject; speculative default
FAIL (opt-in only).

**#275 new fact, 2026-11-24:** Granite-4.0-H-Tiny is a Mamba2 hybrid + MoE
(`granitehybrid` on pin `d812350`) with an official Q3_K_S GGUF of
3,062,452,832 bytes, under the 3584 MiB file-size envelope. That is the
condition recorded when #275 closed (architecture on the pin and a GGUF
within the envelope). It is evaluated as a **resident MoE** against the #273
gate (#525), not as a product reopen of #275. T3 is in §I1.

---

## Candidates

November 2026 Series S tracking:
[#523](https://github.com/gianlucamazza/xllama/issues/523)
(Model candidates, Nov 2026 (Series S)). Open candidates:
[#907](https://github.com/gianlucamazza/xllama/issues/907) Phi-tiny-MoE (waits for an upstream fix),
[#959](https://github.com/gianlucamazza/xllama/issues/959) Falcon-E (licence review first).
These are not catalogue entries. This page records no reopen verdict for them.
Decided on 2026-12-01: Granite-4.0-H-Tiny (#525) and Granite 4.2-3B (#521) to §A1; DeepSeek-R1-Distill (#903),
Granite-4.0-H-1B/350M (#957), MiniCPM5-2B (#520), LFM2.5-2.6B (#519) and K2-Horizon-3.7B (#522) to §F.
Decided on 2026-12-02: EmbeddingGemma 2 (#522) to §G as `embed-gemma2`, a third embedding model next to the two already catalogued.
Decided on 2026-12-03: LFM3-1.7B (#522) to §A1 as `lfm3-1.7b`, the reasoning tier, after it won the Series S time-to-answer comparison the owner set in #981 (T3 and host GSM8K in [`2026-12-01-v080-ladder-522`](../bench/results/2026-12-01-v080-ladder-522/)).
December 2026 tracking: [#1262](https://github.com/gianlucamazza/xllama/issues/1262) (Model candidates, Dec 2026 (Series S)). Decided on 2026-12-14: Nanbeige4.3-3B (#1263) to §F.

The [streamed candidate matrix](research/moe-streaming-candidates.md#header-qualification-for-qwen-deepseek-and-ling-2026-11-28) tracks the separate low-bit Qwen and Qwen Coder study (#720), DeepSeek MLA layouts (#721) and Ling (#526). The resident decisions in §F and §I1 still apply to their measured configurations.

---

## See also

- Generated tok/s table → [benchmarks.md](./benchmarks.md)
- Catalogue data → [`../uwp/models/manifest.json`](../uwp/models/manifest.json)
- Selection / add-your-own → [model-selection.md](./model-selection.md)
- Phase 7 research → [phase7-hypotheses.md](./phase7-hypotheses.md)
- Runtime structure → [architecture.md](./architecture.md)
- Arch-watch issues → [#273](https://github.com/gianlucamazza/xllama/issues/273) (open) · [#274](https://github.com/gianlucamazza/xllama/issues/274) (closed) · [#275](https://github.com/gianlucamazza/xllama/issues/275) (closed)
- Candidates (Nov 2026, Series S) → [#523](https://github.com/gianlucamazza/xllama/issues/523)
