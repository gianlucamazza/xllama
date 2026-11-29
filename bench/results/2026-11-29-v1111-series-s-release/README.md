# v1.11.1 release package: Series S validation (2026-11-29)

Package-bound validation of the v1.11.1 release package on a project Xbox Series S in Developer
Mode. Times are UTC.

## Binding

- Source commit: `661997c01a9eecef46c633afff09a0670e5963a5` (main, merge of #787).
- Package: CI MSVC unified `xllama-appx` from the `build-uwp` push workflow on that commit (run
  `46258673824`), `xllama_1.11.1.2552_x64.msix`, SHA-256
  `79a8d6c950af0d650ea39548e2f08a63c24371aa409438d8e19276955c6fe2f2`.
- Provenance: `gh attestation verify` against `build-uwp.yml`, `refs/heads/main` and the source
  commit exits 0.
- Install: sideloaded through Device Portal as an in-place update over `1.11.0.2473`, a higher
  revision (#603). The LocalState top-level listing was identical before and after, except
  `xllama.log`.
- Gates ran from a worktree of the source commit, so the scripts match the package.
- Package SHA-256: `receipts/package-SHA256SUMS`. Device and OS: `receipts/bindings.json`.
  Summary: `receipts/release-validation.json`.

## Outcomes

| Gate                                         | Command                                                  | Result                                                                                                               | Receipt                                                        |
| -------------------------------------------- | -------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| In-place update                              | `deploy.sh <msix>`                                       | PASS                                                                                                                 | `install.log`, `localstate-before.txt`, `localstate-after.txt` |
| Console suite (10 gates)                     | `validate-console.sh all`                                | PASS, 10/10; `settings.json` restored and gate chats removed                                                         | `validate-console.log`                                         |
| LAN API suite (12 gates)                     | `validate-api.sh all`                                    | PASS, 12/12                                                                                                          | `validate-api.log`                                             |
| Client disconnect                            | `validate-api.sh disconnect`                             | PASS: a probe was served 10 s after a plain stream's client left and 8 s after a tool-proposal stream's (limit 30 s) | `validate-api-disconnect.log`                                  |
| Native Ollama                                | `validate-api.sh compat`                                 | PASS: framing, refused fields, load and busy, tool replay, `keep_alive`, `/api/ps`, `num_ctx`                        | `validate-api-compat.log`                                      |
| Response format and generation fields (#665) | `validate-api-response-format.py` (openai-python 3.60.0) | PASS                                                                                                                 | `validate-api-response-format.log`                             |
| D3D12 selftest, knobs absent                 | `bench-d3d12-selftest.sh --out …`                        | PASS, 24/24 cases (`verify-d3d12-selftest.py`)                                                                       | `d3d12-selftest-661997c0.csv`, `d3d12-selftest.log`            |

`GET /health` (`receipts/health.json`) names the package (`"version":"1.11.1.2552"`, `"api":1`).

The console suite covers what this release changes: the chat gates exercise saves and reloads with
the staged, flushed writes (#726, #781), `longchat` exercises the hybrid context-shift rebuild
(#723), and the API suite exercises the slot release after a buffered reply (#727) and the refused
OpenAI fields (#665). The USB import (#729, #782), model-update space (#728) and PNG output (#730)
paths were exercised on Series S by the architecture-review acceptance
(`docs/audit/excellence/architecture-2026-11-28/`) on an integrated package; this record does not
repeat them.

The validation host reached the console directly on its local network. The console's address and
the Device Portal user are replaced with `console` and `<user>` in the receipts.

## Not in scope

- Throughput, power and thermal figures: this record makes no performance claim. The headline
  figures are in `bench/results/2026-11-27-v1110-remeasure/`; no change in this release touches
  the decode loop or the sampler chains.
- The GUI half of the Ollama residency runbook, which needs the pad.
