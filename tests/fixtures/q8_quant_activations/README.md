# Q8 host-twin activation rows

Host-only fixture for ADR 0017 E1: byte identity of `d3d12_quantize_q8_0_emulate`
and `d3d12_quantize_q8_K_emulate` on activation rows taken from the in-tree
synthetic GGUF models, not on random floats.

## What the files are

| File                    | Shape        | Consumer                          |
| ----------------------- | ------------ | --------------------------------- |
| `q8_0_rmsnorm_embd.f32` | 19 × 32 f32  | Q4_0 matmul (q8_0 activations)    |
| `q8_K_rmsnorm_embd.f32` | 19 × 256 f32 | K-quant matmul (q8_K activations) |

Each row is RMSNorm(`token_embd[i]`, eps = 1e-5). That is the F32 vector a
first-layer `MUL_MAT` would see after `attn_norm` on a single token whose
hidden state is the embedding.

Little-endian binary32, C order, no header.

## Provenance

The embedding tables are the first tensor written by
`scripts/cpu-smoke-fixture.py` (`write_model`):

- generator `numpy.random.Generator(numpy.random.PCG64(431))`
- values `integers(-16, 17) / scale` as float32
- token list length 19 (`<unk>`, `<s>`, `</s>`, `a`…`p`)

`q8_0_rmsnorm_embd.f32` uses the CPU-smoke shape (`width=32`, `scale=64`) from
that script. `q8_K_rmsnorm_embd.f32` uses the WARP logit-control shape
(`width=256`, `scale=256`) from the same function. Neither file is a GGUF;
only the embedding rows, after RMSNorm, are stored.

The models themselves are first-party synthetic weights in this repository.
They are not catalogue checkpoints and are not measured console results.

To regenerate:

```python
# same PCG64(431) order as cpu-smoke-fixture.py's first tensor
```

`tests/test_d3d12_q8_quant.cpp` reloads the `.f32` files.
