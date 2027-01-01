# Context-depth eval harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A host harness that builds long prompts with known facts, asks a model about them, and applies the pass rule fixed in the spec.

**Architecture:** Pure logic (assignment, text building, scoring, decision) lives in `scripts/context_depth.py` and takes a token-counting function as an argument, so tests need no model. `scripts/eval-context-depth.py` is the command line: it starts `llama-server`, writes fixtures, sends requests and prints the report. Prompt strings live in the spec JSON, and a doctest proves they equal what `ChatFormat` renders.

**Tech Stack:** Python 3 standard library, `llama-server` from the patched pin, doctest with the vendored nlohmann/json.

**Spec:** `docs/superpowers/specs/2026-12-31-context-depth-eval-design.md`

## Global Constraints

- First of the spec's four PRs: harness, questions and tests. No results, no catalogue, session or API change. Refs #816, never a closing keyword.
- Python is standard library only. Tests use `unittest` and run in group `research`.
- English in every file. Python files start with the header style of `scripts/eval_datasets.py`; Markdown passes prettier 3.9.6, C++ passes clang-format 22.1.5.
- Nothing is written under `llama.cpp/`. SciFact text and generated prompts are never committed.
- Values from the spec: depths `0.1, 0.25, 0.5, 0.75, 0.9`; tolerance `0.02`; 20 texts; pass at `80` of 100 literal and `12` of 20 per depth; temperature 0; `lfm3-1.7b` reply limit 1792 with thinking on, 32 otherwise; two retries.
- Commits are local. Pushing and opening the PR wait for the owner.

## Review Focus

- **A run killed while writing a row:** the next run drops the partial last line and continues. Pinned in Task 5.
- **Resuming with a different model file, window or fixture:** refused, not mixed into the old results. Pinned in Task 5.
- **The server caps the window below the request:** the run stops before the first question. Pinned in Task 5.
- **Filler that already holds a fact's name, city or a six-digit number:** such sentences are left out, or a right answer could be scored wrong. Pinned in Task 2.
- **An answer with thousands separators or a longer number (`482,913`, `4829130`):** the first is correct, the second is wrong. Pinned in Task 3.

## Files

| File                               | Responsibility                                                      |
| ---------------------------------- | ------------------------------------------------------------------- |
| `scripts/think_split.py`           | `split_think`, moved out of `eval-standard-generative.py`           |
| `scripts/context_depth.py`         | Spec loading, assignment, text building, scoring, summary, decision |
| `scripts/eval-context-depth.py`    | `fetch`, `build`, `run`, `report`; server process and HTTP          |
| `bench/eval/context-depth.json`    | Spec data: cells, prompts, facts, thresholds, dataset pin           |
| `tests/test_eval_context_depth.py` | All Python tests, with a fake tokenizer and a fake HTTP server      |
| `tests/test_chat_prompt.cpp`       | One case: spec prompts equal `ChatFormat`                           |

---

### Task 1: Shared reasoning splitter

**Files:**

- Create: `scripts/think_split.py`
- Modify: `scripts/eval-standard-generative.py:364-386`
- Test: `tests/test_eval_standard_generative.py:155`

**Interfaces:**

- Produces: `split_think(text: str, opened: bool = False) -> tuple[str, str]`, returning `(reasoning, content)`. `opened` means the prompt already wrote `<think>`.

- [ ] **Step 1: Add the failing test** next to `test_split_think`:

```python
def test_split_think_opened_by_the_prompt(self):
    self.assertEqual(MODULE.split_think("the code is 482913", opened=True),
                     ("the code is 482913", ""))
    self.assertEqual(MODULE.split_think("r</think>\n482913", opened=True), ("r", "482913"))
    self.assertEqual(MODULE.split_think("<think>r</think>a", opened=True), ("r", "a"))
```

- [ ] **Step 2: Run** `python3 -m unittest tests.test_eval_standard_generative -v`. Expected: `TypeError`, unexpected keyword `opened`.
- [ ] **Step 3: Move the function** unchanged to `scripts/think_split.py` and import it in `eval-standard-generative.py`, the way that script imports `eval_datasets`. When `opened` is true and the text does not already start with `<think>`, put the tag in front before splitting.
- [ ] **Step 4: Run it again.** Expected: OK, old cases included.
- [ ] **Step 5: Commit** `refactor: share the reasoning splitter between evals`.

### Task 2: Spec data, assignment and text building

**Files:**

- Create: `bench/eval/context-depth.json`, `scripts/context_depth.py`, `tests/test_eval_context_depth.py`
- Modify: `tests/python-tests.txt` (`tests/test_eval_context_depth.py` in group `research`, before `test_eval_embedding_retrieval.py`), `tests/CMakeLists.txt:202` (define `CONTEXT_DEPTH_SPEC_PATH`), `tests/test_chat_prompt.cpp`

**Interfaces:**

- Consumes: `EvalError`, `validate_datasets` from `eval_datasets`.
- Produces, in `context_depth.py`:

```python
Count = Callable[[str], int]   # tokens of a string, special tokens parsed, BOS as the model adds it

@dataclass(frozen=True)
class Fact:
    id: str            # "t07-d2-literal"
    kind: str          # "literal" | "indirect"
    depth: float
    sentence: str
    neutral: str       # used by the absent control
    question: str
    expected: str
    others: tuple[str, ...]   # the same text's other codes or names

@dataclass(frozen=True)
class Document:
    text: str
    tokens: int
    actual_depth: dict[str, float]   # by Fact.id

def load_spec(path: Path) -> dict
def reply_reserve(n_ctx: int, n_predict: int) -> int
def prompt_budget(n_ctx: int, n_predict: int) -> int
def facts_for(spec: dict, text: int) -> list[Fact]          # ten, asking order
def filler(spec: dict, corpus: Path, text: int) -> list[str]
def render(prompt: dict, document: str, question: str) -> str
def build_document(spec: dict, prompt: dict, sentences: list[str], facts: list[Fact],
                   budget: int, count: Count, check_depth: bool = True) -> Document
```

**Spec data to commit** in `context-depth.json`:

- `schema: 1`, `note`, `seed: 816`, `texts: 20`, `depths`, `depth_tolerance: 0.02`, `pass: {"literal_correct": 80, "per_depth_correct": 12}`, `cold_texts: 10`, `short_tokens: 600`, `sentence_words: [5, 25]`, `system: "You are a helpful AI assistant."`
- `datasets`: the `scifact-corpus` entry copied from `embedding-retrieval.json`.
- `models`: for each id its `windows` and `prompts`. A prompt is `{head, tail, n_predict, opened}`; the user turn goes between `head` and `tail`.
  - `lfm25-350m`, `lfm25-1.2b-instruct`, `qwen25-coder-1.5b`: windows 2048, 4096, 8192, 16384; key `off`, ChatML, `n_predict` 32, `opened` false.
  - `lfm3-1.7b`: windows 4096, 8192, 16384, 32768; key `on` ends in `<think>`, 1792, `opened` true; key `off` ends in `<think></think>`, 32, `opened` false. Both heads start with `<|startoftext|>`.
- `user_turn`: `"Read the text, then answer the question.\n\n{document}\n\nQuestion: {question}"`
- `literal`: sentence `The access code for the {name} archive is {code}.`, neutral `The {name} archive was repainted last spring.`, question `What is the access code for the {name} archive? Reply with the code only.`
- `indirect`: sentence `{name} lives next door to {place}.`, neutral `{name} bought a new bicycle.`, question `Who lives in {city}? Reply with the name only.`
- `archives`: 20 invented names, starting Halden, Corvin, Ostrava, Pellworm, Tarbert. `people`: 20 first names, starting Marta.
- `pairs`: the Semper Opera House/Dresden, the Eiffel Tower/Paris, the Colosseum/Rome, the Brandenburg Gate/Berlin, the Sagrada Familia/Barcelona, Big Ben/London, the Golden Gate Bridge/San Francisco, the Statue of Liberty/New York, the Kremlin/Moscow, the Acropolis/Athens, the Rialto Bridge/Venice, the Uffizi Gallery/Florence, the Hagia Sophia/Istanbul, the Burj Khalifa/Dubai, Sugarloaf Mountain/Rio de Janeiro, the Prado Museum/Madrid, the Rijksmuseum/Amsterdam, the Space Needle/Seattle, the Little Mermaid statue/Copenhagen, the Charles Bridge/Prague.

**Rules the code follows**

- Text `t` (0–19), depth index `d` (0–4) uses pair and archive `(t + 4*d) % 20`. People and codes come from `random.Random(f"{seed}-{t}")`; codes are six digits, first digit not zero, distinct in a text. None of this depends on model or window.
- Asking order: the five literal questions by depth, then the five indirect. At a depth, the literal sentence comes first when `(t + d) % 2 == 0`.
- `filler` shuffles the abstracts with the same generator, splits on `(?<=[.!?])\s+`, and keeps sentences of 5 to 25 words. It drops any that hold a listed person, archive, place or city as a whole word, or six digits in a row. The word limit keeps the depth tolerance reachable in the 1797-token prompt.
- `build_document` binary-searches the longest run of sentences whose whole rendered prompt fits the budget with **every** question. Each pair of facts goes at the sentence boundary that puts the middle of the pair closest to its depth. `actual_depth` is tokens before the fact divided by document tokens. Outside the tolerance it raises `EvalError`, unless `check_depth` is false (short control).

- [ ] **Step 1: Write the failing Python tests.** Load the module as `tests/test_eval_embedding_retrieval.py` does. `COUNT = lambda s: len(s.split())`.

```python
def test_reserve_matches_the_app(self):
    self.assertEqual([CD.prompt_budget(n, 32) for n in (2048, 4096, 8192, 16384)],
                     [1797, 3845, 7941, 16133])
    self.assertEqual([CD.prompt_budget(n, 1792) for n in (2048, 4096, 8192, 16384, 32768)],
                     [255, 2303, 6399, 14591, 30975])

def test_every_pair_and_archive_once_per_depth(self):
    # for each depth and kind, the 20 texts use 20 different questions

def test_text_facts_are_distinct_and_stable(self):
    # ten ids, five names, five codes; facts_for(SPEC, 3) == facts_for(SPEC, 3)
    # every Fact.others holds the four other values of its kind and never `expected`

def test_place_and_city_share_no_word(self): ...

def test_filler_leaves_out_fact_words_and_codes(self):
    # corpus of three abstracts: one with "Dresden", one with "482913", one clean
    # only the clean sentences remain

def test_document_fits_every_question_and_hits_depths(self):
    # 2000 ten-word sentences, budget 1797: each rendered prompt <= 1797,
    # one more sentence would not fit, every depth within 0.02, ten facts present

def test_shorter_window_is_a_prefix(self):
    # with facts removed, the 1797 filler is a prefix of the 3845 filler

def test_unreachable_depth_is_an_error(self):
    # sentences of 200 words, budget 1797: EvalError
```

- [ ] **Step 2: Write the failing doctest** in `tests/test_chat_prompt.cpp`:

```cpp
TEST_CASE("context-depth eval prompts equal ChatFormat (#816)") {
    std::ifstream in(CONTEXT_DEPTH_SPEC_PATH);
    REQUIRE(in.good());
    const auto spec = nlohmann::json::parse(in);
    const std::string system = spec["system"];
    int checked = 0;
    for (const auto& [id, model] : spec["models"].items()) {
        for (const auto& [mode, p] : model["prompts"].items()) {
            CAPTURE(id);
            CAPTURE(mode);
            const ChatFormat fmt = chat_format_for(id, mode == "on");
            CHECK(fmt.render_prompt(system, {}, "USER") ==
                  p["head"].get<std::string>() + "USER" + p["tail"].get<std::string>());
            CHECK(fmt.reasoning_opened == p["opened"].get<bool>());
            ++checked;
        }
    }
    CHECK(checked == 5);
}
```

- [ ] **Step 3: Run both** and see them fail: `python3 -m unittest tests.test_eval_context_depth -v`; `cmake --build build/linux-test -j4 && ./build/linux-test/tests/xllama-tests --test-case='*context-depth*'`.
- [ ] **Step 4: Write the JSON and the functions.** `load_spec` runs `validate_datasets` and refuses fewer than 20 pairs, archives or people, and any repeated city.
- [ ] **Step 5: Run both again.** Expected: OK, and `1 passed`.
- [ ] **Step 6: Commit** `feat: build context-depth eval prompts`.

### Task 3: Scoring

**Files:** Modify `scripts/context_depth.py`, `tests/test_eval_context_depth.py`

**Interfaces:**

- Consumes: `Fact` (Task 2), `split_think` (Task 1).
- Produces: `score(kind: str, expected: str, others: Sequence[str], answer: str, finish: str) -> tuple[bool, bool]`, returning `(correct, confused)`. `answer` has no reasoning; `finish` is `stop` or `length`.

- [ ] **Step 1: Write the failing test** with these cases:

| kind     | expected | answer                                               | finish | result           |
| -------- | -------- | ---------------------------------------------------- | ------ | ---------------- |
| literal  | 984793   | `984793`                                             | stop   | `(True, False)`  |
| literal  | 984793   | `The access code for the Ostrava archive is 984793.` | stop   | `(True, False)`  |
| literal  | 984793   | `984,793`                                            | stop   | `(True, False)`  |
| literal  | 984793   | `9847930`                                            | stop   | `(False, False)` |
| literal  | 984793   | `386739` (in others)                                 | stop   | `(False, True)`  |
| literal  | 984793   | `984793 or 386739`                                   | stop   | `(False, True)`  |
| literal  | 984793   | `984793`                                             | length | `(False, False)` |
| literal  | 984793   | empty                                                | stop   | `(False, False)` |
| indirect | Marta    | `marta.`                                             | stop   | `(True, False)`  |
| indirect | Marta    | `Martava`                                            | stop   | `(False, False)` |
| indirect | Marta    | `Marta and Jonas` (Jonas in others)                  | stop   | `(False, True)`  |
| indirect | Zoë      | `Zoe\u0308`                                          | stop   | `(True, False)`  |

- [ ] **Step 2: Run it,** expected: no attribute `score`.
- [ ] **Step 3: Implement.** Numbers match `(?<![\d,])(?:\d{6}|\d{3},\d{3})(?![\d]|,\d)` with the comma removed; correct when the set of distinct numbers is exactly `{expected}`. Names compare as whole words after NFC and `casefold`.
- [ ] **Step 4: Run it,** expected OK. **Step 5: Commit** `feat: score context-depth answers`.

### Task 4: Summary and decision

**Files:** Modify `scripts/context_depth.py`, `tests/test_eval_context_depth.py`

**Interfaces:**

- Produces:

```python
def summarize(rows: list[dict], spec: dict) -> dict
def useful_context(cells: dict[int, dict], windows: list[int]) -> int | None
def bootstrap_interval(by_text: list[tuple[int, int]], seed: int, draws: int = 10000) -> tuple[float, float]
```

A row has the keys `model, thinking, n_ctx, condition, arm, text, fact_id, kind, depth, status, correct, confused`, plus those of Task 5. `condition` is `long`, `short`, `absent` or `single`; `arm` is `reused`, `cold` or `served`; `status` is `ok` or `error`. `summarize` takes the rows of one `(model, thinking, n_ctx)` and returns `{"verdict", "literal", "per_depth", "indirect", "confused", "interval", "cold_changed", "controls"}`. The verdict is `pass`, `fail`, `needs-cold` or `incomplete`, and only `long` literal rows decide it.

- [ ] **Step 1: Write the failing tests,** building rows with a small helper:

```python
def test_verdicts(self):
    # 80 correct, 16 per depth                      -> pass
    # 79 correct                                    -> fail
    # 88 correct, one depth 11 of 20 (others full)  -> fail
    # 99 literal rows ok, one with status error     -> incomplete
    # an error attempt followed by an ok attempt    -> counted once, pass
    # pass, ten cold rows, one changes verdict      -> needs-cold, cold_changed == 1
    # pass, only nine cold rows                     -> incomplete
    # the same with 100 cold rows, 81 correct       -> pass, literal == 81
    # the same with 100 cold rows, 79 correct       -> fail
    # fail, cold row turns wrong into right         -> fail
    # served rows: 100 literal, no cold rows        -> pass

def test_indirect_never_blocks(self): ...      # 0 of 100 indirect, literal 100 -> pass

def test_useful_context_needs_every_smaller_window(self):
    # pass, fail, pass -> 2048; fail first -> None; needs-cold and incomplete stop it too

def test_bootstrap_is_seeded_and_resamples_texts(self):
    # same seed, same interval; [(5, 5)] * 20 -> (1.0, 1.0)
    # ten texts 5/5 and ten 0/5: the interval is wider than 0.3
```

- [ ] **Step 2: Run,** expected failures. **Step 3: Implement**; the interval is the 2.5 and 97.5 percentiles. **Step 4: Run,** expected OK. **Step 5: Commit** `feat: decide useful context from eval rows`.

### Task 5: Server, runs and report

**Files:** Create `scripts/eval-context-depth.py`; modify `tests/test_eval_context_depth.py`

**Interfaces:**

- Consumes: everything above; `fetch`, `dataset_path`, `sha256_file`, `DEFAULT_CACHE` from `eval_datasets`.
- Produces the command line:

```
eval-context-depth.py fetch
eval-context-depth.py build  --model ID --gguf F --server BIN --n-ctx N [--thinking on|off] [--condition long|short|absent|single] --out FIXTURE
eval-context-depth.py run    --fixture FIXTURE --gguf F --server BIN --hardware LABEL --out ROWS [--cold check|all]
eval-context-depth.py run    --fixture FIXTURE --api URL --hardware LABEL --out ROWS
eval-context-depth.py report ROWS...
```

- [ ] **Step 1: Write the failing tests** against a `http.server` stub in a thread that answers `/health`, `/props`, `/tokenize` (word count), `/completion`, `/v1/models` and `/v1/chat/completions`:

```python
def test_run_primes_then_asks_in_order(self):
    # first /completion: document only, n_predict 0; then ten with cache_prompt true
def test_cold_check_covers_ten_texts_two_per_depth(self): ...   # cache_prompt false, literal only
def test_reused_question_without_reuse_is_an_error_row(self): ... # cache_n 0 -> status error
def test_cold_question_with_reuse_is_an_error_row(self): ...
def test_failure_is_retried_twice_then_recorded(self): ...      # HTTP 500 three times: 3 error rows
def test_http_failure_then_success_keeps_both_attempts(self): ...
def test_smaller_effective_window_stops_the_run(self): ...      # /props n_ctx 4096, fixture 8192
def test_prompt_token_mismatch_stops_the_run(self): ...
def test_resume_skips_done_rows_and_drops_a_partial_line(self): ...
def test_resume_refuses_another_fixture_or_model(self): ...
def test_api_run_sends_literal_only_without_priming(self): ...  # arm "served", cached_tokens kept
def test_api_token_is_sent_and_never_written(self): ...         # XLLAMA_API_TOKEN absent from rows and output
def test_unclosed_reasoning_scores_wrong(self): ...             # opened prompt, "the code is <expected>"
def test_build_controls(self):
    # short: ten facts; absent: ten documents, target sentence gone, its neutral present;
    # single: 20 documents with one literal fact, four per depth
def test_report_exit_codes(self): ...                           # 0 when readable, 2 on mixed fixtures
```

- [ ] **Step 2: Run,** expected failures.
- [ ] **Step 3: Implement.**
  - **Server flags:** `-np 1 -t 8 --swa-full -cms 256 -ctxcp 32 -cram 0`, a free local port, the fixture's `n_ctx`. The process is always stopped in `finally`. `/props` gives the effective window. `/tokenize` is called with `add_special` and `parse_special` true.
  - **`build`** writes JSONL. Line one is a header: spec hash, model id, GGUF hash, `n_ctx`, thinking, condition. Each other line is one document: `text`, `document` and `questions`, each question with its `Fact` fields, `actual_depth` and `prompt_tokens`.
  - **Controls:** `short` uses about 600 tokens and all ten facts. `absent` writes one short document per fact, with that fact's `neutral` sentence in place of its own. `single` writes 20 documents, each with only the literal fact of depth `2t % 5`, the same choice as the cold check, so that all 20 archives are used. `short` and `absent` run once per model and thinking mode, at its smallest window.
  - **`run`** primes with the exact string all ten prompts share up to the end of the document, `n_predict` 0. Requests use `temperature: 0` and `stop: ["<|im_end|>"]`. `stop_type` `limit` is `length`, anything else is `stop`.
  - **Rows** hold the keys of Task 4 plus `run_id, spec_sha256, fixture_sha256, gguf_sha256, server_version, server_args, hardware, requested_n_ctx, prompt_tokens, document_tokens, cached_tokens, output_tokens, seed, actual_depth, expected, others, answer, finish, attempt, seconds`. Each row is flushed as it is written.
  - **`--api`** sends `system` and `user` messages, `max_tokens` and `temperature: 0`, literal questions only, for thinking as shipped. It loads the model with one short request, then reads the resident model and its `context_length` from `/api/ps` and compares it with the fixture. `usage.prompt_tokens` must equal the fixture's count. The answer is `message.content`.
  - **`report`** prints one Markdown table per model and the useful context, and names the next command when a cell is `needs-cold`.
- [ ] **Step 4: Run** `python3 -m unittest tests.test_eval_context_depth -v`. Expected: OK.
- [ ] **Step 5: Commit** `feat: run and report the context-depth eval`.

### Task 6: Real check and documentation

**Files:** Modify `bench/README.md` (after the embedding retrieval section, line 553), `docs/architecture.md:1380` (name the spec JSON in the `test_chat_prompt.cpp` row), the spec's `Files` table if a name changed

- [ ] **Step 1: Build every long fixture** for the four models into `~/.cache/xllama/context-depth/`. Expected: no depth or budget error in any of the 16 cells, plus 4 more for `lfm3-1.7b` with thinking off. Check `free -g` first and run one server at a time.
- [ ] **Step 2: Smoke run** `lfm25-350m` at 2048 for all four conditions, output in the scratch directory. Expected: `report` prints a verdict other than `incomplete`, reused rows show `cached_tokens` above zero, cold rows zero. This is a check of the harness; the rows are not committed.
- [ ] **Step 3: Compare one prompt with xllama itself:** pass a 2048 fixture prompt's user turn to `xllama-cli -p` with `lfm25-350m`, and compare its reported prompt token count with `prompt_tokens`. Expected: equal.
- [ ] **Step 4: Document** in `bench/README.md`: what the eval measures, the server build flags (`LLAMA_BUILD_SERVER=ON`, `LLAMA_BUILD_UI=OFF`, `LLAMA_USE_PREBUILT_UI=OFF`, its own directory), the four commands, the pass rule by link to the spec, and that host results only screen.
- [ ] **Step 5: Run every gate:** `ctest --test-dir build/linux-test --output-on-failure`; `python3 scripts/run-python-tests.py --stdlib`; `python3 scripts/check-coherence.py`; `scripts/format.sh --check`. Expected: exit code 0 from each.
- [ ] **Step 6: Commit** `docs: describe the context-depth eval`, with the spec and this plan included. Then ask the owner before pushing or opening the PR.
