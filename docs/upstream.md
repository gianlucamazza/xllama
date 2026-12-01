# Upstream contributions

Running xllama on an Xbox Series S in Developer Mode surfaced problems in the
open-source ONNX Runtime projects. These are the pull requests Gianluca Mazza
opened against them. Both repositories have returned 404 since about
17 November 2026 ([#646](https://github.com/gianlucamazza/xllama/issues/646)),
so the links below do not open and each status is the one GitHub showed
before that date:

| Project           | Pull request                                                      | What it does                                                                                      | Status              |
| ----------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------- |
| onnxruntime-genai | [#2280](https://github.com/microsoft/onnxruntime-genai/pull/2280) | Falls back to the system D3D12 runtime when the Agility SDK device factory cannot create a device | Merged, 13 Jul 2026 |
| onnxruntime-genai | [#2300](https://github.com/microsoft/onnxruntime-genai/pull/2300) | Lets a model opt out of DirectML graph capture through a provider option                          | Merged, 20 Jul 2026 |
| onnxruntime-genai | [#2316](https://github.com/microsoft/onnxruntime-genai/pull/2316) | Adds tests and documentation for the #2300 opt-out                                                | Open                |
| onnxruntime       | [#29732](https://github.com/microsoft/onnxruntime/pull/29732)     | Reduces the Windows `ReadFileIntoBuffer` chunk size to 16 MB (AppContainer error 1450)            | Open                |

xllama ships builds of these libraries with its own patches until an official
package includes the fixes it needs; see [`patches/`](../patches/README.md)
and the licence notice in the [README](../README.md#license).

## Reported

Issues filed against the open-source ONNX Runtime project. Both were closed
for inactivity, without a fix:

| Project     | Issue                                                           | Summary                                                                                                                                                                                                                                                                                         | Status                             |
| ----------- | --------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| onnxruntime | [#29739](https://github.com/microsoft/onnxruntime/issues/29739) | Wrong decoder logits on the DirectML execution provider on Xbox Series S, correct on the CPU execution provider. The issue was opened about attention; a later comment on it traces the fault to the fused RMSNorm (`SimplifiedLayerNormalization` / `SkipSimplifiedLayerNormalization`) nodes. | Closed for inactivity, 18 Sep 2026 |
| onnxruntime | [#29730](https://github.com/microsoft/onnxruntime/issues/29730) | Large `ReadFileIntoBuffer` chunks can fail with `ERROR_NO_SYSTEM_RESOURCES` (1450) inside a Windows AppContainer. Pull request [#29732](https://github.com/microsoft/onnxruntime/pull/29732) proposes the change.                                                                               | Closed for inactivity, 18 Sep 2026 |

## Candidates, not yet filed

Defects found in upstream code that this project has not yet reported. Each needs a measurement or a minimal reproduction before it is filed.

| Project   | Location at the pin                                                                                                                                                                   | Finding                                                                                                                                                                                                                                                                                                                                                   | Next step                                                                                                                                                                                                       |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| llama.cpp | [`ggml_thread_cpu_relax`](https://github.com/ggml-org/llama.cpp/blob/d81235049384534c167caea52b85a694f6103d14/ggml/src/ggml-cpu/ggml-cpu.c#L520-L539), `ggml/src/ggml-cpu/ggml-cpu.c` | The x86 branch tests `__x86_64__`, which MSVC does not define (it defines `_M_X64`). MSVC builds, including the UWP package, take the empty fallback, so ggml-cpu spin loops run without `_mm_pause`. Upstream `master` has the same code on 2026-12-01. Found in the [#590 review](community-forks.md#chorss-featd3d12-perf-and-featd3d12-rope-gpu-590). | Measure decode speed and process CPU time with and without an `_M_X64` branch (experiment E8 in the [December 1 checkpoint](research/gpu-acceleration-report.md#experiment-backlog)), then open an upstream PR. |
