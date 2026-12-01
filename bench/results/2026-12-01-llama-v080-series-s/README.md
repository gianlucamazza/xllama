# 2026-12-01 llama.cpp v0.8.0 pin: preregistered qualification

The qualification of the llama.cpp pin move from `d8123504` (shipping) to
`8642541b` (upstream v0.8.0) in
[#741](https://github.com/gianlucamazza/xllama/pull/741), written and
committed before any run it describes. It is run once, as written. A gate that
fails is reported as failed; its data are not replaced by a rerun.

**Status: run once, as preregistered, on 2026-12-01. Result: PASS on every gate.** Everything above the Result section is the text committed before the run (`dc46247e`).

## Arms

- **A, base:** `main` at the commit the packages are built from, recorded
  below with each package.
- **B, candidate:** the head of `chore/qualify-llama-v0-8-0` with that same
  `main` merged in, so the two arms differ only by the pin, its patches and
  the files the pin move touches.

Packages are MSVC CI builds (`build-uwp`, artifact `xllama-appx`), dispatched
in the order A1, B1, B2, A2, B3 so their revisions rise in that order, and
installed in place in that order on one Xbox Series S under the Game
designation. Each package's file name, CI run, commit and SHA-256 go in the
table under Result.

## Part 1, host: every catalogue model against its own noise floor

Linux, Debug `linux-test` build of each arm, CPU only, two threads, context
256, greedy, three generated tokens, the prompt `What is the capital of
Italy?`, full-vocabulary logits at every prompt position (the settings of
[the 2026-11-28 candidate run](../2026-11-28-llama-v080-candidate/README.md)).

- Every generative GGUF in `uwp/models/manifest.json`, checked against its
  manifest SHA-256, is captured three times: base at the default batch, base
  with `--ubatch 1` (the noise floor), candidate at the default batch.
- **Gate:** `scripts/compare-pin-logits.py BASELINE REORDERED CANDIDATE` exits
  0 for every model. The limits are the script's: max abs 0.5 and NMSE 1e-3,
  raised only to the model's measured floor; top-1 equal and top-10 overlap
  ≥ 0.8 at every position.
- Embedding GGUFs: `xllama-cli --embed` on both arms; **gate:** identical
  output.

## Part 2, Series S

On each of A1, B1, B2, A2, in this order, with nothing else on the console:

```bash
./scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities --out selftest-<arm>.csv
XLLAMA_EXPECTED_PFN=<pfn> ./scripts/bench-headline-remeasure.sh --hardware xbox-series-s headline-<arm>
```

The headline remeasure runs the six rows of `bench/benchmark-summary.json`
that carry a `protocol` block, with its shared settings (four runs, the first
a warm-up, idle gate before each row).

On B3, in this order:

```bash
./scripts/validate-console.sh all
./scripts/validate-api.sh all
./scripts/validate-api.sh spike && bench/results/2026-12-01-llama-v080-series-s/catalogue-smoke.sh catalogue-smoke.tsv
```

and the ADR 0010 control of `lfm25-1.2b-instruct`, unchanged from
[the 2026-11-30 rerun](../../../docs/research/evidence/2026-11-30-adr0010-control-lfm25-1.2b-rerun/README.md):
the 2026-11-16 `declaration.json` (SHA-256 `f9390695…`), its sixteen prompts,
console GPU arm (`gpu_layers` 99) and console CPU arm, host floor arm a Release
build of arm B with `GGML_CPU_REPACK=OFF`.

### Gates

| Gate               | Rule                                                                                                                                                                                                                                                                                                                                                           |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| G1 selftest        | `GATE=PASS` on A1, B1, B2, A2                                                                                                                                                                                                                                                                                                                                  |
| G2 headline speed  | Per row, mean over the six recorded runs of B (B1, B2) against the six of A (A1, A2). Decode and prefill tok/s: B/A ≥ 0.98. Time to first token: B/A ≤ 1.02. A row outside the bound still passes when B's difference from A is smaller than the difference between A1 and A2 on that metric (the console's drift during the campaign). An improvement passes. |
| G3 headline memory | Per row, B's mean peak working set ≤ A's + 32 MiB                                                                                                                                                                                                                                                                                                              |
| G4 functional      | `validate-console.sh all` and `validate-api.sh all` PASS on B3                                                                                                                                                                                                                                                                                                 |
| G5 catalogue smoke | Every installed catalogue GGUF chat model answers HTTP 200 with non-empty text                                                                                                                                                                                                                                                                                 |
| G6 control         | Both parts PASS against the frozen declaration. Byte identity with the 2026-11-30 dumps is not expected across a pin change and is not a gate.                                                                                                                                                                                                                 |

The pin moves only if Part 1 and G1 to G6 all pass. A failed gate holds the
pin and is investigated in #741; it is not waived here.

### Time

About 20 minutes per package for G1 and G2 (install, selftest, the six rows
as on 2026-11-30), so about 85 minutes for A1 to A2, then about 90 minutes on
B3. The two blocks may be two console slots, with B3 the next package
installed after A2.

## Limits, stated before the run

- Two packages and six recorded runs per arm and row. Overlapping spreads mean
  no difference at this resolution, not that none exists below it.
- One console, one firmware, no power or thermal data.
- The rows carry the current `-proto2` host tag and are compared only with
  each other, not with the published headlines.

## Result

**PASS.** Part 1 and G1 to G6 all pass.

### Packages

| Arm | Package                       | Commit     | CI run      | SHA-256                                                            |
| --- | ----------------------------- | ---------- | ----------- | ------------------------------------------------------------------ |
| A1  | `xllama_1.12.0.3164_x64.msix` | `344d5564` | 46555122321 | `ddf0b8f71d79d930c6399a895bd8c7a33570a4ed06d0c516b24b81083364634d` |
| B1  | `xllama_1.12.0.3165_x64.msix` | `dc46247e` | 46555149703 | `107edeb617c20f473b1cecdb045fa5fbf6984bbf6ac68bf00805ad480d54cbc2` |
| B2  | `xllama_1.12.0.3166_x64.msix` | `dc46247e` | 46555177651 | `1f3ea27c85d5b747c517e4b8d28d3757a0f70efc683fdb1d3fdeaba29d90a560` |
| A2  | `xllama_1.12.0.3167_x64.msix` | `344d5564` | 46555204613 | `9eccfdeaa578f00909ca3b7691187cc977c015055a19f6b3dc4bbc79f096362e` |
| B3  | `xllama_1.12.0.3168_x64.msix` | `dc46247e` | 46555231822 | `e3e027750bc3370fa9cd6cb750fc0fb4d63093cd8f46e96513dbdd896946f640` |

A is `main` at `344d5564` (branch `bench/llama-v080-base`); B is this PR at
`dc46247e`, which contains that `main`. Installed in place in the table's
order on one Xbox Series S, Game designation, between 02:25 and 03:56 UTC.
The console drivers were run from `dc46247e` for every package; between the
two commits `scripts/` differs only in `check-uwp-sources.py`.

### Part 1, host: PASS

All 15 generative catalogue GGUFs pass `compare-pin-logits.py`. On 14 of
them the candidate's full-vocabulary logits are byte-identical to the
baseline's at every prompt position. Qwen3.5-0.8B is the one that differs:
max abs 0.604359 and NMSE 1.45e-3 against its measured floor of 0.674399 and
1.74e-3, top-1 equal and top-10 overlap at least 0.9 at every position. The
two embedding GGUFs give identical `--embed` output, and their complete
vectors, from the 2026-11-28 `embedding-probe.cpp` built against each arm,
are byte-identical. Per-model verdicts and the summary with file SHA-256 are
in [`host/`](host/summary.json).

### Part 2, Series S

| Gate               | Result                                                                        |
| ------------------ | ----------------------------------------------------------------------------- |
| G1 selftest        | `GATE=PASS` on A1, B1, B2, A2                                                 |
| G2 headline speed  | PASS on all six rows (table below)                                            |
| G3 headline memory | PASS: B − A between −0.3 and +0.8 MiB                                         |
| G4 functional      | `validate-console.sh all`: ALL PASS. `validate-api.sh all`: ALL PASS          |
| G5 catalogue smoke | PASS: 11 of 11 installed catalogue GGUF chat models answer HTTP 200 with text |
| G6 control         | PASS on both parts (below)                                                    |

Headline rows, mean of six recorded runs per arm (three per package):

| Row                              | Decode tok/s A → B | Prefill tok/s A → B | TTFT ms A → B   | B/A decode, prefill, TTFT |
| -------------------------------- | ------------------ | ------------------- | --------------- | ------------------------- |
| LFM2.5-230M CPU                  | 126.93 → 128.00    | 626.35 → 638.09     | 442.7 → 434.5   | 1.008, 1.019, 0.982       |
| LFM2.5-350M CPU                  | 97.57 → 98.22      | 371.66 → 376.86     | 745.8 → 735.5   | 1.007, 1.014, 0.986       |
| LFM2.5-1.2B CPU                  | 39.83 → 40.08      | 109.57 → 110.48     | 2528.7 → 2507.9 | 1.006, 1.008, 0.992       |
| LFM2.5-1.2B D3D12                | 74.80 → 74.91      | 255.28 → 260.67     | 1086.2 → 1063.8 | 1.002, 1.021, 0.979       |
| Qwen2.5-Coder-1.5B CPU, ctx 4096 | 26.11 → 25.68      | 102.94 → 104.00     | 2633.7 → 2607.1 | 0.984, 1.010, 0.990       |
| LFM2-2.6B CPU                    | 18.08 → 17.83      | 58.75 → 59.95       | 4715.5 → 4621.3 | 0.986, 1.020, 0.980       |

Every ratio is inside its bound, so the drift clause was not needed. The
computed gates, with the A1–A2 drift per metric, are in
[`headline-gates.json`](headline-gates.json); the rows are under `A1/`,
`B1/`, `B2/`, `A2/`.

ADR 0010 control of `lfm25-1.2b-instruct` on B3, frozen declaration
`f9390695…`:

- Part 1, every weight product against an exact reference: GPU arm worst
  NMSE 1.67e-14 (`k1`) and 6.47e-15 (`t01`); CPU arm 8.23e-14 and 7.93e-14;
  limit 1e-7.
- Part 2, output distribution: mean KL divergence console GPU 1.66e-3 and
  host floor 1.61e-3, ratio 1.035, upper bound 1.068, limit 1.95. Top-token
  agreement deficit −0.04 points, upper bound 0.17, margin 1.
- The 48 per-position dumps (console GPU, console CPU, host no-repack floor,
  sixteen prompts each) are byte-identical to those of
  [the 2026-11-30 rerun](../../../docs/research/evidence/2026-11-30-adr0010-control-lfm25-1.2b-rerun/README.md).
  On this model the pin move changes no logit on any of the three paths.
  Hashes: [`control/dump-hashes.json`](control/dump-hashes.json); verdicts in
  [`control/`](control/).

### Added after the preregistration

Not preregistered, added for coverage of chat-template parsing, which the pin
move touches: on B3, `validate-api.sh disconnect` PASS and
`validate-api.sh compat` (Ollama framing, refused fields, load and busy,
tool proposal and replay, `keep_alive` and `num_ctx`) exit 0 with every check
passed. Outputs in `B3/extra-*.txt`.

### Limits found during the run

- The catalogue smoke covers the 11 catalogue GGUF chat models installed on
  this console. Qwen3.5-0.8B, Phi-4-mini, Qwen3-1.7B and Granite-4.0-H-Tiny
  were not installed; Part 1 covers them on the host only.
- The smoke checks that a model loads and answers, not that the answer is
  right: LFM2.5-230M answered "Italy", and the two reasoning models reached
  the 16-token cap while thinking. LFM2.5-230M's logits are byte-identical
  across the pins on the host, so its answer does not come from the pin.
- `--embed` prints a summary (width, norm, token count), not the vector; the
  full-vector comparison above is what the embedding result rests on.
