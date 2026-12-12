# Series S Flash Attention value stripes

Refs #754 and #1235. Two signed unified packages from GitHub Actions were installed in place on the Series S. The [original shader](https://github.com/gianlucamazza/xllama/actions/runs/48914437399) ran as `1.13.0.3947` from `d9c5e748`. The [striped shader](https://github.com/gianlucamazza/xllama/actions/runs/48916517442) ran as `1.13.0.3950` from `44ee449f`. The rebase of #1235 over the first evidence receipt preserved the shader source and DXIL bytes.

Settings matched the [resident KV diagnostic](../2026-12-12-d3d12-resident-kv-series-s/README.md). Each package ran three A/B pairs in AB, BA, AB order, with one warmup discarded per arm. Arm A kept hybrid GPU weights with CPU KV. Arm B requested the resident cache and logged 24 MiB of D3D12-hosted F16 KV and 768 Flash Attention decode dispatches per measured run. Dispatch timing remained disabled. The original package's exploratory pair is in the first receipt and is excluded from these medians.

| Shader            | CPU KV median decode tok/s | D3D12 KV median decode tok/s | Median paired change |
| ----------------- | -------------------------: | ---------------------------: | -------------------: |
| Original          |                      59.80 |                        57.41 |               −4.00% |
| Two value stripes |                      59.82 |                        61.01 |               +2.04% |

The [WARP job](https://github.com/gianlucamazza/xllama/actions/runs/48916517295/job/150444806680) checked four masked and bounded shapes against GGML and an FP64 oracle, plus dependent nodes within one graph submission. On Series S, the same short and standard prompts from the preceding logit smoke produced 36 sampled columns with 65,536 finite logits each. Both shaders returned the same top token at all sampled positions. The minimum per-position top-10 overlap was 8 out of 10. The JSON reports maximum absolute error and per-position NMSE.

The performance result covers one model and one device. The implementation remains opt-in while #754 retains distribution, context lifecycle, memory admission, and product routing qualification.

The signed striped package passed the default GGUF chat and saved-title gate
and LAN discovery. With resident KV requested at context 4096, the short
logit probe completed with 48 MiB of CPU KV and zero Flash Attention GPU
dispatches. The first attempt's context regex expected punctuation absent
from the log. The verified repeat used the emitted admission and KV lines.
This check exercises the shape guard. Memory-budget refusal remains a
separate gate.
