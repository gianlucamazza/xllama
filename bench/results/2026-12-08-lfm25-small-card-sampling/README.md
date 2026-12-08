# LFM2.5 model-card sampling on the 350M and 230M vs the global defaults (2026-12-08)

A paired evaluation on a project Xbox Series S in Developer Mode. It decides whether the LFM2.5
model cards' sampling values go into the catalogue (`uwp/models/manifest.json`, an entry's
`sampling`) for `lfm25-350m` and `lfm25-230m`, the two LFM2.5 entries that
`../2026-11-27-lfm25-card-sampling/` left on the global defaults until they were measured.

**Outcome: ruled out.** No gain beyond noise on either model, and a regression on short messages.
The manifest does not change.

## Binding

- Package: `xllama_1.13.0.3683_x64.msix`. Requests went through the LAN API only.
- Console state before and after the run (reference hashes, prefixes): `model.txt` 8e30ad88…,
  `settings.json` 4834a6af…, `samples.jsonl` 1d7a1c9d…. The active model was reloaded as
  `lfm25-350m` afterwards.
- Script: the client's paired-eval script (`card_sampling_eval.py`), one block per arm, never
  interleaved, `--trials 2`, seeds 0..1.
- Card values, from Liquid AI's model cards (`top_p` is not set, so it stayed at the global 0.9):

| Model        | Card values                                        | Source                                                              |
| ------------ | -------------------------------------------------- | ------------------------------------------------------------------- |
| `lfm25-350m` | temperature 0.1, top_k 50, repetition_penalty 1.05 | [LiquidAI/LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M) |
| `lfm25-230m` | temperature 0.1, top_k 50, repetition_penalty 1.05 | [LiquidAI/LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M) |

## Method

A client's agent eval suite (v1.2) ran each case through `/v1/chat/completions`: a tool proposal,
irrelevant tools (including short messages such as "ok" or "thanks", with and without history),
a multi-turn tool chain, environment questions, abstention and plain chat, in English and Italian.
109 cases × 2 trials per arm.

- **base:** no sampling fields in the request, so the global defaults applied: temperature 0.8,
  `top_p` 0.9, `top_k` 40, `repetition_penalty` 1.1 (`include/xllama/sampling.h`).
- **card:** the card values in the request.

Each receipt records every row: the case, the reply's first 300 characters, the checks, usage and
`finish_reason`. Paths under the client's temporary directory read `/tmp/eval-<dir>`, and the
console's address reads `console`.

## Results

| Model        | Cases × trials | base pass^1 [95% CI] | card pass^1 [95% CI] | Paired card − base [95% CI] | Better / worse | Sign test |
| ------------ | -------------: | -------------------- | -------------------- | --------------------------- | -------------: | --------: |
| `lfm25-350m` |        109 × 2 | 0.587 [0.514, 0.661] | 0.615 [0.523, 0.702] | +0.028 [−0.037, +0.096]     |        20 / 17 |  p = 0.74 |
| `lfm25-230m` |        109 × 2 | 0.404 [0.339, 0.472] | 0.440 [0.358, 0.532] | +0.037 [−0.037, +0.115]     |        28 / 25 |  p = 0.78 |

Rows passed, by category (base → card, out of cases × trials):

| Category       | `lfm25-350m` | `lfm25-230m` |
| -------------- | ------------ | ------------ |
| single         | 26 → 23 / 46 | 10 → 13 / 46 |
| irrelevance    | 45 → 39 / 52 | 32 → 24 / 52 |
| of which short | 21 → 13 / 24 | 13 → 9 / 24  |
| multiturn      | 16 → 14 / 30 | 12 → 18 / 30 |
| environment    | 17 → 18 / 28 | 16 → 16 / 28 |
| abstention     | 17 → 29 / 42 | 12 → 18 / 42 |
| chat           | 7 → 11 / 20  | 6 → 7 / 20   |

- The card values help abstention and chat, and hurt short messages: on the 350M, calls to
  `read_file` after a bare "ok" or "thanks" go from 3 to 11 of 24.
- Empty replies: 4 (base) and 3 (card) on the 350M, all `finish_reason: stop`; none on the 230M.
- Median latency: about 0.5 s in every arm.

**Decision:** the 350M and 230M keep the global defaults. Unlike the 1.2B and 8B, where the card
values were adopted with no regression measured, here the change is within noise and a category
people use regresses.

## Files

- `lfm25-350m-base.json`, `lfm25-350m-card.json`, `lfm25-230m-base.json`, `lfm25-230m-card.json`:
  per-row results and summaries. `variant` is the suite's harness configuration (`base`) in all
  four files; `arm` is the sampling arm, added here from the file name.
- `console-log.txt`: each arm's summary and the paired comparison, from the run log.
- `SHA256SUMS`: hashes of the files above as committed.
