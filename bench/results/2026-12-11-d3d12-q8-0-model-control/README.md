# Series S Q8_0 model logit control

SmolLM2-360M-Instruct converted from the local F16 GGUF to Q8_0 using the pinned
llama.cpp quantizer. Source SHA-256:
`7d23be4097d67c5c43c3df62ebc19609a25f483c7d0b77d3989e1d94e36ccab6`.
Q8_0 GGUF SHA-256:
`e959612110f248b8d1fe4eda31b1d79554480bbaa386c71b86296bda1d2aee3d`.

Console CPU and GPU arms used unified CI package `1.13.0.3870` from
`d24bc2aa` ([build](https://github.com/gianlucamazza/xllama/actions/runs/48843296263)).
MSIX SHA-256: `4dc71032203884e92d667b83d90ee43ec857b1b9c08e7abf010320f598d7be19`. The host arm used Release with
`GGML_CPU_REPACK=OFF` and llama.cpp pin `8642541b`.
The [frozen declaration](declaration.json) reuses the
[existing control prompts](../../../docs/research/evidence/2026-12-09-adr0010-control-qwen25-coder-1.5b/prompts/).
All arms used ubatch 512 and logit stride 2.

The [ADR 0010 distribution verdict](distribution.json) passed over 5,471
positions across 16 prompts. The KL ratio upper bound was 1.016 and the
top-token agreement deficit upper bound was 0.0023.
[Placement](placement.json) confirms 64 D3D12 prefill dispatches per GPU
prompt and none on CPU. This is mixed placement. The 960-wide matmuls that
fail D3D12 eligibility ran on CPU. The hashes bind the retained local dumps.
This receipt covers the model-level distribution control.

The same package also passed a fresh [native self-test](selftest-3870-verdict.txt)
in Game mode on all 29 cases, including all five Q8_0 layouts.
