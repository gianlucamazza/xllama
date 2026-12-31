# Recall against prompt depth: how much context each model really uses

**Status.** Approved by the owner on 31 December 2026, after a Codex review and a throwaway host pilot. Refs #816. Not a plan of record. The plan is `docs/superpowers/plans/2026-12-31-context-depth-eval-harness.md`.

## Intent

Raising a catalogue `n_ctx` is one line in the manifest. What is missing is evidence that a model still finds what it needs in a longer prompt. This eval screens models on the Linux host, so that only those worth a console slot get one. The recall result that supports a raise comes from the Series S.

It must answer:

1. Up to what prompt length does each candidate still recall facts?
2. For the same long text, does a long window look better than a 4096 window filled with retrieved passages? This part is exploratory.

## Scope

**Goals**

- A repeatable harness, `scripts/eval-context-depth.py`, with unit tests in Linux CI.
- First host results for `lfm3-1.7b` (4K to 32K), and `lfm25-1.2b-instruct`, `lfm25-350m` and `qwen25-coder-1.5b` (2K to 16K).
- The same prompts replayed against the console LAN API.

**Non-goals**

- No catalogue, session or API change. A raise is a separate PR.
- No in-app retrieval.
- No speed claim. Host timings are not Series S results.
- Context shift, history eviction and KV snapshots are not measured. Every case is one user turn that fits the window.
- `granite40-h-tiny`, which #999 also names, waits for a second round. `kv_q8` stays off, and the Store edition is out of scope.

**What would make it a failure:** a test so easy that every model passes, a score that depends on which facts were drawn, or a prompt that differs from the one xllama sends.

## Approaches considered

| Approach                                             | Trade-off                                                                                                                   |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| A. One fact per prompt, exact codes (#816 as filed)  | Simple, but every question pays a full prefill, and code lookup alone overstates what a model can use                       |
| B. Ten facts per text, two question types (**pick**) | Ten questions share one prefix. Facts can be confused with each other, which is a real failure and is reported separately   |
| C. Adopt RULER or NoLiMa                             | Published and comparable. RULER's cost on this host is unmeasured; NoLiMa's licence and data would need a review before use |

## What the pilot showed

One text per setting, literal questions only, on the host CPU. It sized this design; its answers are not results.

- **Prefix reuse is needed.** For `lfm3-1.7b` at 32K, one cold question took 823 s and one reused question about 4 s with thinking off.
- **Reused and cold answers are close, not identical.** Of 27 questions asked both ways, 2 changed verdict, one in each direction, both on the LFM2.5 models. All 11 `lfm3-1.7b` pairs and all 5 `qwen25-coder-1.5b` pairs agreed.
- **Models confuse the facts.** Most wrong codes from the LFM2.5 models belonged to another archive in the same text.
- **An exact-match score is too strict.** `The access code for the Ostrava archive is 984793.` is a correct answer.
- **Thinking fits the reply limit.** The ten reused thinking answers took 78 to 1165 tokens out of 1792.

## Design

**Text.** Filler comes from the full SciFact corpus pinned in `bench/eval/embedding-retrieval.json` (`datasets["scifact-corpus"]`). It is fetched and checked by hash, never committed. A seed fixes one order of abstracts, split into sentences. Each length takes the longest run of whole sentences that fits, so the texts for one seed are nested.

**Facts.** Each text holds ten facts: one literal and one indirect at each of five depths (0.1, 0.25, 0.5, 0.75, 0.9 of the document tokens). The order within a depth alternates between texts. The actual depth is recorded, and must be within 0.02 of the target.

- **Literal:** `The access code for the Halden archive is 482913.` The question names the archive.
- **Indirect:** `Marta lives next door to the Semper Opera House.` Asked as `Who lives in Dresden?` The place and the city share no word. The fact states residence, and only one person in the text lives in that city.

Twenty indirect pairs are written by hand and committed. Over 20 texts, every pair appears once at each depth. People's names and codes change with the seed.

**Lengths.** A cell is one model at one `n_ctx`. xllama reserves `max(n_predict, clamp(n_ctx/2, 0, 250)) + 1` tokens for the reply, so the whole rendered prompt, longest question included, must fit in the rest:

| `n_ctx` | 32-token replies | `lfm3-1.7b`, 1792-token replies |
| ------- | ---------------- | ------------------------------- |
| 2048    | 1797             | not feasible (255)              |
| 4096    | 3845             | 2303                            |
| 8192    | 7941             | 6399                            |
| 16384   | 16133            | 14591                           |
| 32768   | not run          | 30975                           |

Results always give the window and the measured prompt length.

**Sample.** Twenty texts per cell: 100 literal and 100 indirect questions, 20 of each per depth. Questions on one text are not independent, so intervals come from a bootstrap that resamples whole texts.

**Controls,** reported beside each cell and never part of the decision:

- **Short:** the same ten facts in about 600 tokens. It shows what the model gets wrong without a long text.
- **Absent:** the short text with the fact being asked replaced by a neutral sentence. For an indirect fact that sentence keeps the person's name (`Marta bought a new bicycle.`), so it shows how often the right name is guessed.
- **Single fact:** 20 prompts with one literal fact each, four per depth, only for the first length a model fails. It separates length from confusion between facts.

**Prompt.** The harness sends `llama-server` a raw prompt in the format xllama renders, with the system message `You are a helpful AI assistant.` It does not use the server's own chat template. A committed fixture holds one rendered prompt per model: a doctest checks it against `ChatFormat`, and the Python test checks it against the harness.

**Generation.** Temperature 0. xllama's greedy path applies no repetition penalty, so the server runs without one. `lfm3-1.7b` runs as shipped, with thinking on, and that run decides. A thinking-off run is informative. Reply limits are 1792 tokens for thinking and 32 otherwise.

**Prefix reuse.** The host score is recall with a reused prefix: the document is processed once, then its ten questions follow in a fixed order. Each row records the reused tokens, and a reused question must show some.

In every cell, ten literal questions are also asked cold, one from each of the first ten texts and two per depth, with zero reused tokens. If any of them changes verdict in a cell that would pass, all 100 literal questions run cold and the cold score replaces the reused one. A failing cell stays failed.

**Scoring.** Reasoning is removed first. `lfm3-1.7b` starts its reply inside a `<think>` that the prompt opened, so the splitter puts that tag back before splitting. Without this, reasoning that never closes would be scored as an answer.

- **Literal:** correct when the answer contains exactly one distinct six-digit number and it is the expected one.
- **Indirect:** correct when the answer contains the expected name as a whole word (NFC, case-insensitive) and no other name from the text.
- Wrong answers that give another fact's value are counted as confusions.
- An empty answer, reasoning with no answer, or a reply cut by the limit is wrong.
- A server or network failure is not an answer. It is retried twice. A cell with a question still missing is incomplete and cannot pass.

**Server.** `llama-server` is built from the pinned, patched llama.cpp in its own directory, with one slot. It runs with `--swa-full`, as xllama does. The commit, flags and model hash go in the result.

**Rows.** One JSONL row per attempt: run id, model and fixture hashes, hardware label, requested and effective `n_ctx`, prompt, document and reused tokens, seed, fact id, target and actual depth, condition, thinking, expected and given answer, finish reason, status, score and attempt number.

## Console run

The harness writes its prompts to a file outside the repo and records the hash. For a model that passed on the host, the 100 literal questions at the proposed window are replayed through the LAN API.

- `num_ctx` in a request can only lower the window, so the raise under test uses the temporary manifest override that `scripts/measure-nctx-sweep.sh` already applies and restores.
- The effective window is checked before the first question. `usage.prompt_tokens` must equal the host count for every prompt.
- `lfm25-1.2b-instruct` and `lfm3-1.7b` run on the GPU there, so host answers do not stand in for this run.
- The score is recall as xllama serves it, a separate condition from the host's. The questions run in the host's literal order, with no separate pass over the document, and `cached_tokens` is recorded.
- The LFM models are hybrid, so xllama can resume only from a saved checkpoint. Its checkpoints double in distance (8192, 16384), so at 32K each new question on the same text processes about 14,600 tokens again. Slot time must allow for this: at 32K the 100 questions process about 1.8 million tokens. The LFM3 prefill speed on Series S at that length is not measured, so a short timing run comes first.
- An API token, if set, is read from the environment and never logged.

## Decision rule, fixed before the first run

- **A cell passes** with at least 80 of 100 literal answers correct and at least 12 of 20 at every depth. The sample is not extended after seeing the score.
- **Useful context** is the largest window that passes with every smaller tested window passing too.
- **A raise** needs the same pass on Series S at the proposed window, plus the memory, time and short-prompt regression checks in #815 and #999.
- **Indirect recall does not block a raise.** It is reported with its controls and recorded in `docs/model-matrix.md`.

If answers were independent, the 80-of-100 rule alone, without the per-depth rule, would pass a model with true recall of 0.70 about 2 % of the time, 0.80 about 56 %, and 0.85 about 93 %. Answers within a text are related, so the real rule is less sharp.

## Retrieval comparison

Exploratory, in its own PR. The text is cut into passages of at most 512 `embed-bge-m3` tokens and ranked by cosine similarity, and the best ones that fit a 4096 window are sent. The report compares four inputs: the full text, the longest start of the text whose whole prompt fits the 4096 window (3845 or 2303 tokens), the retrieved passages, and passages chosen to contain the fact. It also gives how often the right passage was retrieved. It sets no threshold: a clear difference justifies a separate design, with its own sample size.

## Where this differs from the Codex review

- **Cold runs:** ten questions per cell, and all 100 only if one of them changes verdict. At 32K, 100 cold questions would take about 23 hours.
- **Sample:** 20 texts, not 30. Twenty is the smallest number that balances the 20 pairs over the depths, and a raise also needs the console run.
- **Literal scoring:** one correct number in a sentence counts, because the pilot showed that strict matching marks right answers wrong.

## Expected host time

From the pilot, `lfm3-1.7b` at 32K with thinking on needs about 19 minutes per text, so about 6 hours for the cell, plus about 2 hours for the cold check. At 8K it needs about 2 hours, plus about 25 minutes. The 4K and 16K cells were not timed. The harness can resume a stopped run.

## Files

| File                                  | Change                                                                           |
| ------------------------------------- | -------------------------------------------------------------------------------- |
| `scripts/eval-context-depth.py`       | Subcommands `fetch`, `build`, `run` and `report`; `run` requires `--hardware`    |
| `scripts/context_depth.py`            | Texts, scoring and decision, without a server                                    |
| `scripts/think_split.py`              | The reasoning splitter, shared with `eval-standard-generative.py`                |
| `bench/eval/context-depth.json`       | Lengths, depths, seeds, thresholds, question pairs and rendered-prompt fixtures  |
| `tests/test_eval_context_depth.py`    | Placement, balance, length, prompt, scoring, retries, decision rule; stdlib only |
| `tests/python-tests.txt`              | One line, group `research`                                                       |
| `tests/test_chat_prompt.cpp`          | One case: the fixtures equal what `ChatFormat` renders                           |
| `bench/results/<date>-context-depth/` | JSONL per model and a README, linked from `docs/model-matrix.md`                 |

Dataset checks come from `scripts/eval_datasets.py`. The `<think>` split in `eval-standard-generative.py` moves to a small shared module and learns whether the prompt opened the reasoning. A test covers reasoning that never closes and contains the right code.

## Order of work

1. Harness, question set and tests: one PR.
2. Host runs and results: one PR.
3. Retrieval comparison: one PR.
4. Series S runs for the models that passed, in an agreed console slot: one PR.

## Left to the builder

Names in the facts, the wording of the question, and the name of the shared module.
