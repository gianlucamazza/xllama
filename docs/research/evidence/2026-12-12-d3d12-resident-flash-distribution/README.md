# ADR 0010 distribution with resident Flash Attention KV

Refs #754 and #1237. Xbox Series S ran the [attested Developer Mode MSIX
1.13.0.3957](https://github.com/gianlucamazza/xllama/actions/runs/48921939977)
from `d986f74b0d18499fc4cfe281174f3116bd33a910`. The package gate and a second
local check both verified the packaged shader bytes against the generated
headers. The catalogue model was LFM2.5-1.2B Instruct QAD-Q4_0, SHA-256
`bb741ebb106d543e9de114b843a3d3d73d51c74b5801e69da2abde821a0cb3e1`.

The [frozen declaration](declaration.json) uses the sixteen [existing LFM2.5
control prompts](../2026-11-16-adr0010-control-lfm25-1.2b/prompts/). All three
arms used the same raw prompt strings, context 2048, physical microbatch one,
F16 KV and logit stride two. This made the console process teacher-forced
single-token inputs through the decode shader. The console CPU arm requested
zero GPU layers. The resident arm requested 99 layers and enabled the
experimental D3D12 Flash path. It reported actual GPU weights, D3D12-hosted
KV and Flash Attention dispatches. The host CPU arm used the Release preset
with GCC 16.2.1 and `GGML_CPU_REPACK=ON`. Its source tree matched the
package commit, and the [CLI hash](host-cli.sha256) identifies the executable.

The [ADR 0010 distribution comparator](../../../../scripts/control-parity.py)
checked 5,284 aligned columns of 65,536 finite logits across sixteen prompts.
The resident arm passed against the declared thresholds.

| Metric                                                    |        Upper 95% bound |     Declared limit |
| --------------------------------------------------------- | ---------------------: | -----------------: |
| Mean KL-divergence ratio to the host CPU reference spread |                  1.271 |               1.95 |
| Top-token agreement deficit versus the host CPU reference | 0.31 percentage points | 1 percentage point |

See the [full verdict](verdict.json), the [dump hashes](dumps.sha256) and the
[console placement traces](placement.txt). The
[paired throughput and context-cap receipt](../../../../bench/results/2026-12-12-d3d12-flash-value-stripes-series-s/README.md)
covers the smaller smoke comparison and the speed experiment. The
distribution verdict applies to the recorded model and headless single-token
workload. Product routing, budget refusal, cancellation and context lifecycle
remain #754 qualification items.
