# Vendor runtime lifecycle

Active removal conditions for the two patched runtime DLLs shipped by the
unified UWP package. Completed release and demo work belongs in `CHANGELOG.md`.

## Current pins

| Runtime            | NuGet pin | Local overlay                       | Tracker    | Drop condition                                                                         |
| ------------------ | --------- | ----------------------------------- | ---------- | -------------------------------------------------------------------------------------- |
| ORT GenAI DirectML | 0.14.1    | `vendor/onnxruntime-genai-patched/` | xllama #85 | A DirectML NuGet with GenAI #2280 and #2300; none has shipped since 0.14.1 (see below) |
| ORT DirectML       | 1.24.4    | `vendor/onnxruntime-patched/`       | xllama #85 | A DirectML NuGet with ORT #28509 and #29732; none has shipped since 1.24.4             |

On 2026-11-27 the NuGet package indices for these two DirectML variants still ended at the shipping pins. The separate Microsoft.AI.DirectML package also matched the project's 1.15.4 pin. Verify the exact package ID when comparing releases. [GenAI DirectML](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntimeGenAI.DirectML) · [ORT DirectML](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.DirectML) · [DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML).

`build-uwp.yml` verifies hashes and fails closed if a required cached DLL is
missing. Source rebuild workflows are maintenance lanes, not normal shipping
builds.

## The DirectML packages have stopped (2026-12-01)

The checks below come from the NuGet API and GitHub on 2026-12-01 (#646 research). The base packages kept shipping, but their DirectML variants did not:

| Package                                  | Latest     | Date       |
| ---------------------------------------- | ---------- | ---------- |
| `Microsoft.ML.OnnxRuntime`               | 1.32.0     | 2026-11-13 |
| `Microsoft.ML.OnnxRuntime.DirectML`      | **1.24.4** | 2026-03-17 |
| `Microsoft.ML.OnnxRuntimeGenAI`          | 0.20.0     | 2026-11-14 |
| `Microsoft.ML.OnnxRuntimeGenAI.DirectML` | **0.14.1** | 2026-06-02 |
| `Microsoft.AI.DirectML`                  | 1.15.4     | 2024-10-28 |

[DirectML is in sustained engineering](https://learn.microsoft.com/en-us/windows/ai/directml/dml). New work moved to Windows ML, which needs Windows 11 24H2 and has no stated Xbox path. In source, the fixes exist: GenAI #2280 and #2300 from v0.15.0, and ORT #28509 from 1.27.0. ORT #29732 (the read chunk) is still unfixed at 1.32.0. No DirectML package carries any of them, so **the drop conditions above may never trigger as written.**

Two routes are realistic. Choosing one is an **owner decision**; until it is taken, `vendor-dlls-v2` stays the shipping pin:

1. **A DirectML source build at a fixed upstream release.** GenAI ≥ 0.15.0 and ORT ≥ 1.27.0, built with the DML provider by the existing rebuild lanes from verified mirrors (below). The #29732 read-chunk patch stays. This replaces "wait for a NuGet" with "pin a source release", and the console acceptance is unchanged.
2. **Evaluate the `Microsoft.ML.OnnxRuntimeGenAI.WinML` DLL.** The #2280 fallback string is present in its 0.20.0 build and absent from the base 0.20.0 package. It is untested on the console, where Windows ML's requirements may not hold. A console probe would decide it before any pin change.

`scripts/check-vendor-nuget-status.sh` still watches the DirectML package IDs, so a new DirectML release would show up there.

## Rebuild source

A source rebuild binds its checkout to the source commit Microsoft recorded in
the official NuGet nuspec, plus one reviewed patch, before it builds.

| Runtime            | Source pin (nuspec, checked 2026-11-27)           | Verifier                          |
| ------------------ | ------------------------------------------------- | --------------------------------- |
| ORT GenAI DirectML | `a30f479` (`<releaseNotes>`, branch `rel-0.14.1`) | `scripts/prepare_genai_source.py` |
| ORT DirectML       | `2d92497` (`<repository commit=...>`)             | `scripts/prepare_ort_source.py`   |

`github.com/microsoft/onnxruntime`, `onnxruntime-genai` and
`onnxruntime-extensions` return a plain 404 (no redirect) since about
2026-11-17 (xllama #646; [onnx/onnx#8842](https://github.com/onnx/onnx/issues/8842)),
so the default upstream fetch fails closed. The GenAI lane takes a mirror:
`vendor-genai-dml-patch.ps1 -SourceUrl`, or `build-uwp.yml` `genai_source_url`.
The ORT lane takes one too: `vendor-ort-extdata-patch.ps1 -SourceUrl`, or the
required `ort_source_url` and `genai_source_url` inputs of
`build-uwp-ort-patched.yml`. Mirrors whose pinned
commit and tree were confirmed on 2026-12-01:

- ORT `2d924974` (tree `d2cdcd0d…`): `gianlucamazza/onnxruntime`,
  `intel/onnxruntime`, `csukuangfj/onnxruntime`.
- GenAI `a30f479a`: `gianlucamazza/onnxruntime-genai` (built `vendor-dlls-v2`). A mirror
  or fork is acceptable only when its checkout passes the verifier unchanged:
  pinned commit, pinned tree or pinned tree + reviewed patch, no untracked,
  ignored or hidden local files. Until a rebuild passes that check and the
  console acceptance, keep the existing DLLs and `SHA256SUMS`.

The GenAI build also needs `microsoft/onnxruntime-extensions` (404 too). It
comes from the owner's mirror, verified the same way: the commit pinned in
the verified tree's `cmake/deps.txt`, an untouched checkout
(`prepare_genai_source.py --dependencies`, `DEP_MIRRORS`).

On 2026-11-28 the two DLLs downloaded from the
[vendor release](https://github.com/gianlucamazza/xllama/releases/tag/vendor-dlls-v2)
matched the full SHA-256 in their tracked `SHA256SUMS` (GenAI 2,640,384 bytes,
ORT 20,606,464 bytes), and the DirectML NuGet listings still showed both
versions above. That checks the published binaries only. A source rebuild and
its Windows and Series S acceptance stay open under #646 and #85.

## Active upstream work

- **GenAI #2280:** merged upstream; still absent from NuGet 0.14.1. Keep
  PatchedGenAI until the package version changes and the XAML + DirectML device
  creation smoke passes.
- **ORT #28509:** AppContainer canonical-path fix merged upstream; still absent
  from ORT 1.24.4.
- **ORT #29732:** 16 MB `ReadFileIntoBuffer` chunk remains the second PatchedOrt
  requirement.
- **GenAI #2300:** merged upstream (v0.15.0 and later); absent from 0.14.1. It
  is now the second reviewed rebuild patch
  (`patches/onnxruntime-genai-2300-dml-graph-capture-opt-out.patch`), because
  the Whisper DML decoder cannot run under forced graph capture (#855). The
  shipping DLL carries it since `vendor-dlls-v2` (#859), after the rebuilt
  candidate passed the console smoke.
- **ORT #29739:** driver investigation opened while
  #91 was attributed to the attention kernels. Superseded by the RMSNorm
  finding (`dml-rmsnorm-fix-runbook.md`): #29739 is to be updated with the
  `(Skip)SimplifiedLayerNormalization` root cause and single-op repro (#111 —
  fork/analyze/fix the DML operator where needed, same vendored pattern as the
  extdata and #2280 patches).
- **Local #91 experiment:** `ep.dml.disable_metacommands` vendored knob to test
  whether the broken attention is a driver metacommand
  ([dml-metacommands-runbook.md](./dml-metacommands-runbook.md)); run on
  console 2026-07-19: **FAIL**, knob-on logits bit-identical to stock — patch
  dropped per its drop condition. Closed: plan B found the culprit the same
  day, the DML `(Skip)SimplifiedLayerNormalization` kernel, not attention
  ([dml-rmsnorm-fix-runbook.md](./dml-rmsnorm-fix-runbook.md)).

## Refresh procedure

```bash
./scripts/check-vendor-nuget-status.sh
```

When a newer package appears:

1. update one pin at a time;
2. build without the corresponding overlay;
3. run host/CI tests;
4. validate XAML startup, external-data loading and the full console suite;
5. remove the patch, cached DLL, hash and special build flag in the same change.

## Invariants

- Never enable DML text because a DLL loads; require target-device logit parity.
- Never remove PatchedOrt after only one of its two fixes ships.
- Never silently fall back to an unverified runtime DLL.
- Keep issue trackers, rather than this document, as the live status source.
