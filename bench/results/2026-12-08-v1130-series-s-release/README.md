# v1.13.0 release package: Series S validation (2026-12-08)

Package-bound validation of the v1.13.0 release package on a project Xbox Series S in Developer Mode. Times are
UTC.

## Binding

- Source commit: `690cdb400ab40c0678bf397f4579f5cb5f8a9dbc` (main, merge of #1150).
- Package: CI MSVC unified `xllama-appx` from the `build-uwp` push workflow on that commit (run `48027934188`),
  `xllama_1.13.0.3683_x64.msix`, SHA-256 `3319d04bc7139944eca9884efedb118162d207c7289209020afd652918211198`.
- Provenance: `gh attestation verify` against `build-uwp.yml`, `refs/heads/main` and the source commit exits 0
  (`receipts/attestation.log`).
- Install: sideloaded through Device Portal as an in-place update over `1.12.0.3668`. The LocalState top-level
  listing was identical before and after (`receipts/localstate-before.txt`, `receipts/localstate-after.txt`).
- Gates ran from a worktree of the source commit, so the scripts match the package. The gpustep verdict was
  computed with `xllama-cli` built from the same commit.
- Package SHA-256: `receipts/package-SHA256SUMS`. Device and OS: `receipts/bindings.json`, `receipts/os-info.json`.
  Summary: `receipts/release-validation.json` (also a release asset). `receipts/SHA256SUMS` covers the other
  receipts.

## Outcomes

| Gate                                         | Command                                                                         | Result                                                                                   | Receipt                                                                    |
| -------------------------------------------- | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| In-place update                              | `deploy.sh <msix>`                                                              | PASS                                                                                     | `install.log`, `localstate-before.txt`, `localstate-after.txt`             |
| Console suite (10 gates)                     | `validate-console.sh all`, then `routing`, `gguf`, `kvsnap` again               | PASS, 10/10 (7 in the first run, the other 3 on the rerun; see below)                    | `validate-console.log`, `validate-console-rerun-{routing,gguf,kvsnap}.log` |
| GUI dictation (ADR 0016 §7)                  | `validate-console.sh dictation`, LibriSpeech fixture, `whisper-small-dml-fp16`  | PASS: 5.9 s of audio, 22 tokens in 4.8 s, expected words in the prompt box, nothing sent | `validate-console-dictation.log`                                           |
| LAN API suite (12 gates)                     | `validate-api.sh all`                                                           | PASS, 12/12                                                                              | `validate-api.log`                                                         |
| Client disconnect                            | `validate-api.sh disconnect`                                                    | PASS (limit 30 s)                                                                        | `validate-api-disconnect.log`                                              |
| Native Ollama                                | `validate-api.sh compat`                                                        | PASS                                                                                     | `validate-api-compat.log`                                                  |
| Transcription route                          | `validate-api.sh transcribe`, same fixture and model                            | PASS: the reference sentence word for word, in 4.5 s; every refusal as specified         | `validate-api-transcribe.log`                                              |
| Trained-model delete                         | `validate-api.sh delete`                                                        | PASS                                                                                     | `validate-api-delete.log`                                                  |
| Response format and generation fields (#665) | `validate-api-response-format.py` (openai-python 3.60.0, `lfm25-350m`)          | PASS                                                                                     | `validate-api-response-format.log`                                         |
| D3D12 selftest, knobs absent                 | `bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities`               | PASS, 24/24 cases under Game; receipt schema 4, `shader_model_highest` 6.4               | `d3d12-selftest-690cdb40.csv`, `.log`, `.capabilities.json`                |
| D3D12 bias ADD (#844)                        | same, `d3d12-bias-add.txt` = 1, `--require-bias-add --require-activation-cache` | PASS, 26 cases; `add_f32` with `denorm_min` inputs reports `match=ftz`                   | `d3d12-selftest-biasadd-690cdb40.csv`, `.log`, `.capabilities.json`        |
| GPU read bandwidth                           | `bench-gpubw.sh`                                                                | PASS, 119.19 GB/s against the 100 GB/s kill gate                                         | `gpubw.csv`, `gpubw.log`                                                   |
| GPU GEMV                                     | `bench-gpugemv.sh`                                                              | dot4 kernel 131.02 GB/s median                                                           | `gpugemv.csv`, `gpugemv.log`                                               |
| GPU step                                     | `bench-gpustep.sh`, then `xllama-cli --gpustep-verdict`                         | D1a 50.6 µs (≤ 100), D1b 21.15 ms (≤ 40), in-process PASS; ladder D2-matmul-only         | `gpustep.csv`, `gpustep-verdict.txt`                                       |

`GET /health` (`receipts/health.json`) names the package (`"version":"1.13.0.3683"`, `"api":1`), llama.cpp
`8642541` with five patches, and the new capabilities `transcriptions`, `rerank`, `delete` and
`reasoning_budget`.

### The console suite rerun

In the first `validate-console.sh all` run (09:26 UTC), `routing`, `gguf` and `kvsnap` failed at their first
`send` with `busy`: another compute job held the permit. The app log shows that job was LAN API traffic
(`api: tool_proposal` requests and a d3d12 model load) that no gate sends. It came from an evaluation of another
project on the same network, which had started before this validation and stopped at about 09:30. The other seven
gates passed in that run. The three gates were run again at 09:49 on the same package and harness, with no other
client, and passed (`validate-console-rerun-*.log`). The first run's log is kept as recorded.

### Owner files

The owner's LocalState files (chats, settings, training samples, model selection, LAN API flag and port, prompt,
generated images) were hashed before the update and after the last gate. One differed: `validate-api.sh prefs`
appends a `dislike` sample to `training\samples.jsonl` and did not remove it. The line was removed by hand, and the
file's SHA-256 then matched the one taken before the run. The script is fixed in #1151. After the rerun every owner
file was identical by SHA-256, and the app was left running with `/health` answering.

The validation host reached the console directly on its local network. The console's address and the Device
Portal user are replaced with `console` and `<user>` in the receipts.

## Performance

The six headline rows were remeasured on this package:
[`2026-12-08-v1130-remeasure`](../2026-12-08-v1130-remeasure/README.md). No row regressed by more than 2%.

## Not in scope

- `micdictation` (needs a microphone) and `store` (a separate SKU).
- Power and thermal figures.
- The GUI half of the Ollama residency runbook, which needs the pad.
