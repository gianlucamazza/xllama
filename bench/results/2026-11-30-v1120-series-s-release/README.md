# v1.12.0 release package: Series S validation (2026-11-30)

Package-bound validation of the v1.12.0 release package on a project Xbox Series S in Developer Mode. Times are
UTC.

## Binding

- Source commit: `2763685ed48dcf7bc0a1fb9ac01c4956681d7e2c` (main, merge of #856).
- Package: CI MSVC unified `xllama-appx` from the `build-uwp` push workflow on that commit (run `46386113875`),
  `xllama_1.12.0.2849_x64.msix`, SHA-256 `c975584faa0351fc172a91cefcd2dc0ffa61221ff40ad042710269a16109f950`.
- Provenance: `gh attestation verify` against `build-uwp.yml`, `refs/heads/main` and the source commit exits 0
  (`receipts/attestation.log`).
- Install: sideloaded through Device Portal as an in-place update over `1.11.1.2822`, a higher revision (#603).
  The LocalState top-level listing was identical before and after, except `xllama.log`.
- Gates ran from a worktree of the source commit, so the scripts match the package. The gpustep verdict was
  computed with `xllama-cli` built from the same commit.
- Package SHA-256: `receipts/package-SHA256SUMS`. Device and OS: `receipts/bindings.json`. Summary:
  `receipts/release-validation.json`. `receipts/SHA256SUMS` covers the other receipts.

## Outcomes

| Gate                                         | Command                                                                         | Result                                                                           | Receipt                                                                   |
| -------------------------------------------- | ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| In-place update                              | `deploy.sh <msix>`                                                              | PASS                                                                             | `install.log`, `localstate-before.txt`, `localstate-after.txt`            |
| Console suite (10 gates)                     | `validate-console.sh all`                                                       | PASS, 10/10                                                                      | `validate-console.log`                                                    |
| LAN API suite (12 gates)                     | `validate-api.sh all`                                                           | PASS, 12/12                                                                      | `validate-api.log`                                                        |
| Client disconnect                            | `validate-api.sh disconnect`                                                    | PASS (limit 30 s)                                                                | `validate-api-disconnect.log`                                             |
| Native Ollama                                | `validate-api.sh compat`                                                        | PASS                                                                             | `validate-api-compat.log`                                                 |
| Response format and generation fields (#665) | `validate-api-response-format.py` (openai-python 3.60.0, `lfm25-350m`)          | PASS                                                                             | `validate-api-response-format.log`                                        |
| D3D12 selftest, knobs absent                 | `bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities`               | PASS, 24/24 cases under Game                                                     | `d3d12-selftest-2763685e.csv`, `d3d12-selftest.log`, `.capabilities.json` |
| D3D12 bias ADD (#844)                        | same, `d3d12-bias-add.txt` = 1, `--require-bias-add --require-activation-cache` | PASS, 26 cases; `add_f32` with `denorm_min` inputs reports `match=ftz`           | `d3d12-selftest-biasadd-2763685e.csv`, `d3d12-selftest-biasadd.log`       |
| GPU read bandwidth                           | `bench-gpubw.sh`                                                                | PASS, 118.39 GB/s against the 100 GB/s kill gate                                 | `gpubw.csv`, `gpubw.log`                                                  |
| GPU GEMV                                     | `bench-gpugemv.sh`                                                              | dot4 kernel 136.21 GB/s median, ladder K3                                        | `gpugemv.csv`, `gpugemv.log`                                              |
| GPU step                                     | `bench-gpustep.sh`, then `xllama-cli --gpustep-verdict`                         | D1a 53.1 µs (≤ 100), D1b 21.15 ms (≤ 40), in-process PASS; ladder D2-matmul-only | `gpustep.csv`, `gpustep-verdict.txt`                                      |

`GET /health` (`receipts/health.json`) names the package (`"version":"1.12.0.2849"`, `"api":1`).

The bias ADD receipt is the release-package record of the platform fact in the v1.12.0 notes: the Series S GPU
flushes fp32 subnormals to zero despite `fp32-denorm-mode=preserve`. Both selftests ran under the Game
designation; the COPY-queue fact is recorded in
[`2026-11-29-d3d12-queue-capabilities`](../2026-11-29-d3d12-queue-capabilities/README.md).

The gamepad fixes in this release (#837, #847, #848, #849) were checked by the owner at the pad on integration
package 1.11.1.2822, which carried the same PR heads; the evidence is in each PR. #835 (Run retries a failed
chat-model setup) has no console evidence: its network-off check was not run.

The validation host reached the console directly on its local network. The console's address and the Device
Portal user are replaced with `console` and `<user>` in the receipts.

## Performance

The six headline rows were remeasured on this package:
[`2026-11-30-v1120-remeasure`](../2026-11-30-v1120-remeasure/README.md). No row regressed against v1.11.0.

## Not in scope

- Power and thermal figures.
- The GUI half of the Ollama residency runbook, which needs the pad.
