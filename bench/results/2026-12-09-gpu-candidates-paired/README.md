# 2026-12-09 GPU candidate paired campaigns, raw cells (E12–E16)

Raw cells of the paired Series S speed campaigns of rows E12–E16 of the
[GPU acceleration report](../../../docs/research/gpu-acceleration-report.md#experiment-backlog),
preregistered on [#704](https://github.com/gianlucamazza/xllama/issues/704). Each model's evidence README
says what was measured, on which package, and the verdict; nothing is restated here. E11 has no cell: its
control failed, and the preregistration stops there.

| Cell                                                                   | Evidence                                                                                             |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| [`cells/lfm2-2.6b/long-1k/`](cells/lfm2-2.6b/long-1k/)                 | [E12](../../../docs/research/evidence/2026-12-09-adr0010-control-lfm2-2.6b/README.md#result)         |
| [`cells/qwen3-1.7b/long-1k/`](cells/qwen3-1.7b/long-1k/)               | [E13](../../../docs/research/evidence/2026-12-09-adr0010-control-qwen3-1.7b/README.md#result)        |
| [`cells/lfm3-1.7b/long-1k/`](cells/lfm3-1.7b/long-1k/)                 | [E14](../../../docs/research/evidence/2026-12-09-adr0010-control-lfm3-1.7b/README.md#result)         |
| [`cells/qwen25-coder-1.5b/long-1k/`](cells/qwen25-coder-1.5b/long-1k/) | [E15](../../../docs/research/evidence/2026-12-09-adr0010-control-qwen25-coder-1.5b/README.md#result) |
| [`cells/llama32-3b/long-1k/`](cells/llama32-3b/long-1k/)               | [E16](../../../docs/research/evidence/2026-12-09-adr0010-control-llama32-3b/README.md#result)        |

`cells/<model>/long-1k/` holds one cell, written by `scripts/bench-paired-knob.sh`: `A.csv` (CPU) and `B.csv`
(`--gpu-layers 99`), their `*-dispatch.log`, `ledger.jsonl`, `run.log` (the campaign output from the ABBA
step on) and `verdict.json`. `verdict.json` is the `scripts/paired-bench-summary.py --report` output with the
preregistered rule applied to its decode interval and to arm B's working set plus GPU current
(`preregistered_rule`). The E16 cell's model id is `llama32-3b-q4km`, the temporary id of the Q4_K_M candidate
file; it is not a catalogue entry.

These rows are campaign receipts, not benchmark summary rows: `docs/benchmarks.md` does not read them.
