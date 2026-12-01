# 2026-12-01 llama.cpp v0.8.0 pin: preregistered qualification

The qualification of the llama.cpp pin move from `d8123504` (shipping) to
`8642541b` (upstream v0.8.0) in
[#741](https://github.com/gianlucamazza/xllama/pull/741), written and
committed before any run it describes. It is run once, as written. A gate that
fails is reported as failed; its data are not replaced by a rerun.

**Status: preregistered, not run.**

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

Not run.
