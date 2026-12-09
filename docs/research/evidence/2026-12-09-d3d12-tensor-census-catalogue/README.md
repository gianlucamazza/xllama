# 2026-12-09 D3D12 tensor census: catalogue files the 2026-12-01 census did not cover

The [2026-12-01 census](../2026-12-01-d3d12-tensor-census/README.md) measured the GGUFs the model ladders use on the host. Several catalogue entries ship a different file, or were missing. This bundle runs the same `census.py` (a byte-identical copy is beside this README) on the exact catalogue files. It answers one question per entry: which share of the weight bytes a token reads through `MUL_MAT` has a d3d12 kernel ([#694](https://github.com/gianlucamazza/xllama/issues/694)).

**This is a static upper bound, not an observed placement.** The limits of the 2026-12-01 census apply unchanged: header and tensor index only, no `n_gpu_layers`, no scheduler splits, `NOT_RUN` on any GPU.

```bash
python3 -I census.py --gguf-py llama.cpp/gguf-py <model.gguf> ... > census.json
# LFM3-1.7B was read from a 32 MiB HTTP Range prefix of the pinned catalogue URL:
FULL_BYTES=1049615680 python3 -I census_prefix.py census.py --gguf-py llama.cpp/gguf-py LFM3-1.7B-QAD-Q4_0.gguf
```

gguf-py came from the llama.cpp pin `8642541b255bfb5dc39cd351a178be09013a55d6`. Every full file's SHA-256 matched its `uwp/models/manifest.json` entry at `b0c363f2`. LFM3-1.7B was not hashed, because only its header was fetched; it came from the entry's pinned Hugging Face revision. Rerunning `census_prefix.py` on the same prefix reproduced its row byte for byte.

| Catalogue entry     | GGUF                               | Dense matmul MiB | d3d12-readable | Expert MiB (`MUL_MAT_ID`) | Not covered                               |
| ------------------- | ---------------------------------- | ---------------: | -------------: | ------------------------: | ----------------------------------------- |
| `lfm25-230m`        | LFM2.5-230M-QAD-Q4_0               |              140 |           100% |                         0 | —                                         |
| `lfm2-2.6b`         | LFM2-2.6B-Q4_K_M                   |             1488 |           100% |                         0 | —                                         |
| `lfm3-1.7b`         | LFM3-1.7B-QAD-Q4_0 (`lfm3`)        |              992 |           100% |                         0 | —                                         |
| `qwen25-coder-1.5b` | Qwen2.5-Coder-1.5B-Instruct-Q4_K_M |              934 |           100% |                         0 | —                                         |
| `llama32-3b`        | Llama-3.2-3B-Instruct-Q3_K_S       |             1463 |        **21%** |                         0 | Q3_K layers 1155; only the tied Q6_K head |
| `qwen25-coder-0.5b` | Qwen2.5-Coder-0.5B-Instruct-Q4_K_M |              373 |            18% |                         0 | Q5_0 165, Q8_0 1; tied Q8_0 embedding 138 |
| `gemma3-270m`       | gemma-3-270m-it-Q4_K_M             |              235 |             9% |                         0 | Q5_0 42, Q8_0 1; tied Q8_0 embedding 170  |
| `lfm25-8b-a1b`      | LFM2.5-8B-A1B-UD-IQ3_S             |              452 |            71% |                      2944 | IQ3_S 124, F32 6; experts                 |
| `embed-bge-m3`      | bge-m3-Q8_0                        |              597 |         **0%** |                         0 | Q8_0 and F32 throughout                   |

Column meanings follow the 2026-12-01 table. For the encoder (`bge-m3`) the census counts the embedding as a tied head, which an encoder does not have; its row means only that no weight it reads through `MUL_MAT` has a kernel.

## Findings

1. **Five dense catalogue files are fully covered and have no GPU receipt:** `lfm2-2.6b`, `lfm3-1.7b` and `qwen25-coder-1.5b` here, and `qwen3-1.7b` and `granite42-3b` in the 2026-12-01 census. They need no kernel work, only the ADR 0010 gate on the console.
2. **`llama32-3b` (Q3_K_S) is in the same position as Gemma 4 E2B.** Every layer weight is Q3_K; only the tied Q6_K output is readable. The same publisher's Q4_K_M and IQ4_XS files (`unsloth/Llama-3.2-3B-Instruct-GGUF` at `e7d0997e`, header prefixes) are **100%** readable. For `gemma4-e2b` the same publisher's Q4_K_M, IQ4_XS and Q4_0 files (`unsloth/gemma-4-E2B-it-GGUF` at `0314792d`) reach only **75%, 73% and 72%**: the tied output stays a CPU `GET_ROWS` type and F32/BF16 tensors remain. A different quant therefore makes Llama-3.2-3B a GPU candidate, but not Gemma 4 E2B.
3. **The two sub-1B Q4_K_M files are mostly not readable.** In `qwen25-coder-0.5b` and `gemma3-270m`, llama.cpp's Q4_K_M mix stores part of the layers in Q5_0, and the tied embedding is Q8_0 with a row length (896, 640) that is not a multiple of 256. They are also below the size where the GPU wins on decode: LFM2.5-350M decodes no faster on it ([gguf-gpu-decode.md](../../../gguf-gpu-decode.md)).
4. **The shipped LFM2.5-8B-A1B (UD-IQ3_S) differs from the Q4_K_M file in the 2026-12-01 census:** 124 MiB of its dense bytes are IQ3_S, which has no kernel, and 2944 MiB are experts. GPU work for it belongs to the MoE program (#481).
5. **Q8_0 embedding files get nothing from d3d12**, as expected: there is no Q8_0 weight kernel.

## Limits

- Same as the 2026-12-01 census. The LFM3 row relies on its header alone; the predicates do not know whether the `lfm3` graph runs any extra operator on the CPU.
- Not run on any GPU. A model enters the GPU path only through the ADR 0010 gate and a console receipt.
