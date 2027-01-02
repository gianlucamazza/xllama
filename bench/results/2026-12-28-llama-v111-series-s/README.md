# 2026-12-28 llama.cpp v1.1.1 pin: preregistered qualification

The qualification of the llama.cpp pin move from `8642541b` (upstream v0.8.0,
shipping) to `1579b025` (upstream v1.1.1) for
[#1157](https://github.com/gianlucamazza/xllama/issues/1157), written and
committed before any run it describes. It is run once, as written. A gate that
fails is reported as failed; its data are not replaced by a rerun.

**Status: Part 1 run once on 2026-12-28, as preregistered. Result: FAIL. The
pin is held and Part 2 was not run.** Everything above the Result section is
the text committed before the run (`549bc036`).

The ladder is the one of the
[v0.8.0 qualification](../2026-12-01-llama-v080-series-s/README.md), with one
gate added for the LFM2 tool-call grammar (G7), which this pin move changes.

## Arms

- **A, base:** `main` at `44d969a6`, branch `bench/llama-v111-base`.
- **B, candidate:** the head of `chore/llama-pin-v1.1.1` recorded with each
  package below. It is based on that `main`, so the two arms differ only by
  the pin, its patches and the files the pin move touches.

Packages are MSVC CI builds (`build-uwp`, artifact `xllama-appx`), dispatched
in the order A1, B1, B2, A2, B3 so their revisions rise in that order, and
installed in place in that order on one Xbox Series S under the Game
designation. Each package's file name, CI run, commit and SHA-256 go in the
table under Result.

## Known before the run

Upstream changes between the two tags that can move a number, read from the
upstream log and not yet measured here:

- CPU Flash Attention accumulates an F16 V in F32 on every path
  ([#29810](https://github.com/ggml-org/llama.cpp/pull/29810)). At v0.8.0 the
  single-query paths rounded the running sum to FP16.
- The scheduler's input copies were reworked (asynchronous host inputs,
  prefetch), and CPU `MUL_MAT_ID` gained a scale step.
- The old batch API (`llama_decode`, `llama_batch_init`) is deprecated and
  still works; xllama keeps it in this move (#1288).

None of these changes a gate below. A model whose logits differ fails or
passes by the Part 1 rule like any other.

## Part 1, host: every catalogue model against its own noise floor

Linux, Debug `linux-test` build of each arm, CPU only, two threads, context
256, greedy, three generated tokens, the prompt `What is the capital of
Italy?`, full-vocabulary logits at every prompt position (the settings of the
v0.8.0 qualification).

- Every generative GGUF in `uwp/models/manifest.json`, checked against its
  manifest SHA-256, is captured three times: base at the default batch, base
  with `--ubatch 1` (the noise floor), candidate at the default batch.
- **Gate:** `scripts/compare-pin-logits.py BASELINE REORDERED CANDIDATE` exits
  0 for every model. The limits are the script's: max abs 0.5 and NMSE 1e-3,
  raised only to the model's measured floor; top-1 equal and top-10 overlap
  ≥ 0.8 at every position.
- Embedding and reranker GGUFs: `xllama-cli --embed` on both arms; **gate:**
  identical output.

## Part 2, Series S

On each of A1, B1, B2, A2, in this order, with nothing else on the console:

```bash
./scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities --out selftest-<arm>.csv
XLLAMA_EXPECTED_PFN=<pfn> ./scripts/bench-headline-remeasure.sh --hardware xbox-series-s headline-<arm>
```

The headline remeasure runs the six rows of `bench/benchmark-summary.json`
that carry a `protocol` block, with its shared settings (four runs, the first
a warm-up, idle gate before each row).

On A2, after its headline rows, and again on B3, the tool-call probes:

```bash
bench/results/2026-12-28-llama-v111-series-s/tool-probes.py http://<console>:<port> lfm25-1.2b-instruct probes-<arm>-lfm25-1.2b-instruct.json
bench/results/2026-12-28-llama-v111-series-s/tool-probes.py http://<console>:<port> lfm25-8b-a1b probes-<arm>-lfm25-8b-a1b.json
```

On B3, in this order:

```bash
./scripts/validate-console.sh all
./scripts/validate-api.sh all
./scripts/validate-api.sh tools
./scripts/validate-api.sh compat
./scripts/validate-api.sh spike && bench/results/2026-12-28-llama-v111-series-s/catalogue-smoke.sh catalogue-smoke.tsv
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
| G4 functional      | `validate-console.sh all`, `validate-api.sh all`, `tools` and `compat` PASS on B3                                                                                                                                                                                                                                                                              |
| G5 catalogue smoke | Every installed catalogue GGUF chat model answers HTTP 200 with non-empty text                                                                                                                                                                                                                                                                                 |
| G6 control         | Both parts PASS against the frozen declaration. Byte identity with the earlier dumps is not expected across a pin change and is not a gate.                                                                                                                                                                                                                    |
| G7 tool grammar    | On B3, for both models: every request answers HTTP 200; no row has call markers left in the text; every returned call has arguments that parse as a JSON object; every `named` row returns a call and that call is `get_weather`. For `undecl`, if A2 returns `reseat_sim_card` on at least one seed, B3 does on at least one seed.                            |

The pin moves only if Part 1 and G1 to G7 all pass. A failed gate holds the
pin and is investigated in #1157; it is not waived here.

Owner files on the console (chats, samples, settings, model, `api.flag`,
`prompt.txt`) are hashed before the first package and after the last step and
must be identical.

### Time

About 20 minutes per package for G1 and G2, so about 85 minutes for A1 to A2,
then about 100 minutes on B3. The two blocks may be two console slots, with
B3 the next package installed after A2.

## Limits, stated before the run

- Two packages and six recorded runs per arm and row. Overlapping spreads mean
  no difference at this resolution, not that none exists below it.
- One console, one firmware, no power or thermal data.
- The rows are compared only with each other, not with the published
  headlines.
- The tool probes sample at temperature 0.7 with eight seeds per probe. G7
  checks properties every answer must have, not rates.
- The catalogue smoke covers the catalogue GGUF chat models installed on the
  console. Models that are not installed are covered by Part 1 only.
- The console ends the campaign with package B3 installed, which is the
  candidate and not a release.

## Result

**FAIL on Part 1. The pin does not move.** Part 2 was not started: no package
of this campaign was built or installed, and the console was not touched.

### Part 1, host: FAIL

Base `44d969a6`, candidate `549bc036`, each a Debug `linux-test` build. Every
GGUF was checked against its manifest SHA-256 first.

- **Generative models: 2 of 15 pass** `compare-pin-logits.py`. No model gives
  byte-identical logits on the two pins.
- **Embedding and reranker models: 4 of 4** give identical `--embed` output.
  That output is a summary (width, norm, token count), not the vector.

| Model                 | Verdict | Positions outside the limits | Positions with another top token | Largest logit difference | Limits                                                 |
| --------------------- | ------- | ---------------------------- | -------------------------------- | ------------------------ | ------------------------------------------------------ |
| `qwen35-0.8b`         | FAIL    | 1 of 7                       | 0                                | 0.661                    | max abs 0.679176, nmse 1.697e-03 (raised to the floor) |
| `gemma3-270m`         | FAIL    | 1 of 8                       | 0                                | 2.584                    | max abs 2.387706, nmse 2.658e-02 (raised to the floor) |
| `gemma4-e2b`          | FAIL    | 4 of 8                       | 1                                | 3.830                    | max abs 3.224594, nmse 2.141e-02 (raised to the floor) |
| `lfm25-230m`          | FAIL    | 2 of 8                       | 1                                | 0.591                    | max abs 0.500000, nmse 1.000e-03 (fixed)               |
| `lfm25-350m`          | FAIL    | 2 of 8                       | 0                                | 0.537                    | max abs 0.500000, nmse 1.000e-03 (fixed)               |
| `lfm25-1.2b-instruct` | FAIL    | 1 of 8                       | 0                                | 0.461                    | max abs 0.500000, nmse 1.000e-03 (fixed)               |
| `lfm2-2.6b`           | FAIL    | 1 of 8                       | 0                                | 0.981                    | max abs 1.043842, nmse 6.540e-03 (raised to the floor) |
| `llama32-3b`          | FAIL    | 2 of 8                       | 0                                | 0.479                    | max abs 0.500000, nmse 1.662e-03 (raised to the floor) |
| `qwen25-coder-0.5b`   | PASS    | 0 of 7                       | 0                                | 0.585                    | max abs 0.590786, nmse 1.000e-03 (raised to the floor) |
| `qwen25-coder-1.5b`   | FAIL    | 1 of 7                       | 0                                | 0.631                    | max abs 0.700483, nmse 1.000e-03 (raised to the floor) |
| `granite42-3b`        | FAIL    | 3 of 7                       | 0                                | 1.131                    | max abs 0.812246, nmse 3.373e-03 (raised to the floor) |
| `qwen3-1.7b`          | FAIL    | 1 of 7                       | 0                                | 1.119                    | max abs 1.004027, nmse 2.583e-03 (raised to the floor) |
| `lfm3-1.7b`           | PASS    | 0 of 7                       | 0                                | 0.329                    | max abs 0.500000, nmse 1.000e-03 (fixed)               |
| `granite40-h-tiny`    | FAIL    | 4 of 7                       | 1                                | 1.955                    | max abs 0.982128, nmse 6.902e-03 (raised to the floor) |
| `lfm25-8b-a1b`        | FAIL    | 2 of 8                       | 0                                | 4.683                    | max abs 4.778119, nmse 6.719e-03 (raised to the floor) |

Per-model verdicts and the summary with file SHA-256 are in
[`host/`](host/summary.json).

### What the difference is

Not float noise. Five models keep the fixed limits because their own floor is
far below them: `--ubatch 1` on the base pin moves the three LFM2.5 models by
about 1e-6. On the candidate the same models move by 0.46 to 0.59, and
`lfm25-230m` picks another top token at one position.

Measured after the gate, as a diagnosis and not as a second run of it: with
upstream [#29810](https://github.com/ggml-org/llama.cpp/pull/29810) reverted
on the candidate, `lfm25-230m` logits move by up to 0.52 against the
candidate's, and still differ from the base pin's on all four models tried
(`lfm25-230m`, `lfm25-1.2b-instruct`, `gemma3-270m`, `qwen25-coder-1.5b`). So
that change contributes and is not the only one.

Read from the upstream log, not isolated here: between the two tags upstream
changed CPU precision on purpose. Besides #29810,
[#31854](https://github.com/ggml-org/llama.cpp/pull/31854) keeps the
activations in F32 when a weight is F16, where v0.8.0 rounded them to F16, and
[#31851](https://github.com/ggml-org/llama.cpp/pull/31851) changes which
products request F32 accumulation. Neither reverts cleanly on v1.1.1, so the
share of each is not measured.

### What this does not say

- It does not say the candidate computes worse. The gate asks whether the two
  pins compute the same thing, and they do not. The upstream changes all go
  toward more precision, but no run here compares either pin with a reference
  of higher precision.
- It says nothing about speed, memory or the console.

### Also found, outside the gates

Both UWP variants fail to compile on the candidate. MSVC reports the calls to
the deprecated batch API as errors (C4996 under the project's SDL checks), in
`llama_transfer.h`, `decode_loop.h`, `inference.cpp` and `session_llama.cpp`.
The Linux build only warns. So the batch API migration (#1288) or an explicit
decision on that warning comes before any package of the candidate exists.

Later the same day the migration merged on `main` (#1291) and this branch took
it. That changes what compiles, not the Part 1 result above.

### Next, for the owner

The rule written above holds the pin. Moving it needs a decision this
campaign cannot make for itself: either the pin waits, or a new gate is
declared before a new run, one that measures each pin against a reference
instead of against the other pin.
