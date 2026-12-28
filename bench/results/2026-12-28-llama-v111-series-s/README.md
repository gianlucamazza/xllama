# 2026-12-28 llama.cpp v1.1.1 pin: preregistered qualification

The qualification of the llama.cpp pin move from `8642541b` (upstream v0.8.0,
shipping) to `1579b025` (upstream v1.1.1) for
[#1157](https://github.com/gianlucamazza/xllama/issues/1157), written and
committed before any run it describes. It is run once, as written. A gate that
fails is reported as failed; its data are not replaced by a rerun.

**Status: not run.** Everything above the Result section is the text
committed before the runs.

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

Not run.
