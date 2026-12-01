# 2026-12-01 D3D12 tensor census: which weight bytes the backend can read

This census asks, for each GGUF a model ladder already uses on the host, which share of the weight bytes a token reads through `MUL_MAT` has a d3d12 kernel ([#694](https://github.com/gianlucamazza/xllama/issues/694)). It reads only the GGUF header and tensor index; no weights are loaded and nothing runs on a GPU. Block sizes come from gguf-py's `GGML_QUANT_SIZES` at the llama.cpp pin `d81235049384534c167caea52b85a694f6103d14`. The predicates mirror `d3d12_mm_supported` and the tied-embedding `GET_ROWS` rule in `src/bridge/ggml_d3d12.cpp` at `80e19eba`: Q4_0, Q4_K, Q6_K, Q5_K, IQ4_XS and IQ3_XXS weights, with the row length divisible by 256.

**This is a static upper bound, not an observed placement.** It does not know the scheduler's split decisions, `n_gpu_layers` or the loader's buffer override, and it does not prove that any operator executed on the GPU ([operator coverage](../../../gguf-gpu-decode.md#ggml-operator-coverage)).

```bash
python3 -I census.py --gguf-py llama.cpp/gguf-py <model.gguf> ... > census.json
```

The script needs only the Python standard library. Rerunning it on the same 15 files reproduced `census.json` byte for byte (`cmp`). `census.json` records each file's basename and size, the byte totals by ggml type and by class, and the totals below.

| GGUF                                 | Architecture    | Dense matmul MiB | d3d12-readable | Expert MiB (`MUL_MAT_ID`) | Not covered                                      |
| ------------------------------------ | --------------- | ---------------: | -------------: | ------------------------: | ------------------------------------------------ |
| LFM2.5-350M QAD Q4_0                 | `lfm2`          |              207 |           100% |                         0 | —                                                |
| LFM2.5-1.2B Instruct QAD Q4_0        | `lfm2`          |              661 |           100% |                         0 | —                                                |
| LFM2.5-1.2B Thinking Q4_K_M          | `lfm2`          |              694 |           100% |                         0 | —                                                |
| LFM2.5-2.6B QAD Q4_0                 | `lfm2`          |             1511 |           100% |                         0 | —                                                |
| Gemma 4 E2B it Q3_K_S                | `gemma4`        |             1056 |         **0%** |                         0 | Q3_K 760, F32 105, BF16 26; tied Q3_K output 165 |
| Qwen2.5-Coder-3B Instruct Q4_K_M     | `qwen2`         |             1834 |           100% |                         0 | —                                                |
| Qwen3-1.7B Q4_K_M                    | `qwen3`         |             1050 |           100% |                         0 | —                                                |
| Qwen3.5-0.8B Q4_K_M                  | `qwen35`        |              495 |           100% |                         0 | Q8_0 < 1                                         |
| DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M | `qwen2`         |              934 |           100% |                         0 | —                                                |
| Granite-4.0-H-Tiny Q3_K_S            | `granitehybrid` |              439 |        **27%** |                      2475 | Q3_K 303, F32 15; the tied Q6_K output is 27%    |
| Granite-4.0-H-1B Q4_0                | `granitehybrid` |              821 |           100% |                         0 | —                                                |
| Granite-4.0-H-350M Q4_0              | `granitehybrid` |              201 |           100% |                         0 | —                                                |
| Granite-4.2-3B Q4_K_M                | `granite`       |             1998 |           100% |                         0 | —                                                |
| MiniCPM5-2B Q4_K_M                   | `llama`         |             1340 |           100% |                         0 | —                                                |
| LFM2.5-8B-A1B Q4_K_M                 | `lfm2moe`       |              461 |            99% |                      4447 | F32 6                                            |

"Dense matmul" counts the 2-D weights a token reads through `MUL_MAT`, plus the embedding when it is tied to the output. Norms, convolution kernels, SSM parameters and untied input embeddings are excluded. Expert tensors are 3-D and run through `MUL_MAT_ID`, which the backend does not support.

## Findings

1. **Gemma 4 E2B Q3_K_S gets nothing from d3d12.** Every layer weight is Q3_K, F32 or BF16, and the output is tied to a Q3_K `token_embd`, which the tied-embedding rule (Q6_K only) does not place. The Q4_K tensor in this file is `per_layer_token_embd`, which the CPU reads with `GET_ROWS`. Requesting GPU layers for this file would add a device and buffers but no weight read on the GPU. A Q3_K `MUL_MAT` kernel would cover the Q3_K layers and the tied output, 925 of 1056 MiB (88%); the rest is F32 and BF16.
2. **Granite-4.0-H-Tiny Q3_K_S has the same gap, and its experts dominate.** 2475 MiB of experts need `MUL_MAT_ID`. The only dense bytes the backend could read are the tied Q6_K output. GPU work for it belongs to the MoE program (#481), not to a dense-kernel change.
3. **Every other file is fully covered by type and shape.** Their remaining GPU cost is synchronization and CPU work between matmuls, not missing kernels (see the time budget in the [working report](../../gpu-acceleration-report.md)).
4. **LFM2.5-8B-A1B:** 91% of its weight bytes are experts.

## Limits

- Host files only. They are the files the model ladders use ([model matrix](../../../model-matrix.md)); the catalogue entries' SHA-256 bindings were not rechecked here.
- Shape support assumes contiguous 2-D weights. The backend also refuses batched matmuls, which this census cannot see.
- `NOT_RUN` on any GPU. Placement needs a device log with `d3d12_ran=1` or per-phase submission counts.
