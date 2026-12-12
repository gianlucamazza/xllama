# Series S CPU attention and KV boundary profile

Refs #421 and #754. Xbox Series S ran the signed unified diagnostic
package `1.13.0.3935` from #1228. The catalogue model was LFM2.5-1.2B
Instruct QAD-Q4_0, with 957 prompt tokens, 128 generated tokens, 2,048
context, microbatch 512, six CPU threads, greedy sampling, and 99
requested GPU layers. Bias ADD, the segment, GPU activation quantization,
and SwiGLU were enabled. GPU dispatch timing was off.

The local GGUF matched the catalogue SHA-256. Its metadata declares
32 query heads, eight KV heads on six attention layers, and embedding
width 2,048. The pinned GGML model loader derives K and V head width 64. These are the dimensions to exercise in the follow-up grouped
query attention fixture.

The first pair holds CPU Flash Attention on and toggles the new headless
profile. The second keeps the profile on and toggles Flash Attention
off/on. Each arm discards the first repetition. The profile-off arm
contains neither counter class. The FA-off arm records zero fused FA
nodes and still records KV writes. These are exploratory pairs on a
single console. Use `python3 replay.py` to recreate the JSON from the
filtered raw traces and measured CSV rows in this directory.

## Measured FA-on runs

| Counter                                                  |        Prefill |         Decode |
| -------------------------------------------------------- | -------------: | -------------: |
| CPU Flash Attention wall time through the worker barrier | 217.0–217.3 ms | 427.8–429.0 ms |
| KV write wall time through the worker barrier            | 0.836–0.846 ms | 1.286–1.317 ms |
| Scheduler copy-helper requests                           |             24 |              0 |
| Scheduler input bytes presented                          |          6,144 |              0 |
| Scheduler copy-helper wall time                          | 1.334–1.353 ms |              0 |
| Scheduler no-input boundary wait calls                   |            198 |         14,080 |
| Scheduler no-input boundary wait time                    | 0.042–0.043 ms | 0.601–0.640 ms |

The FA count is 12 in prefill and 768 in decode. CPU Flash Attention
represents about 6% of measured prefill and 19% of measured decode wall
time on these two instrumented runs. This includes the existing worker
barrier. It bounds an optimization opportunity under the measured setup
and is not a forecast of the throughput gain from GPU offload.

The scheduler counts requests and time in its existing helper calls.
They do not assign transfer costs inside the D3D12 backend, such as a
producer flush, to an individual CPU operator. See the [earlier GPU
phase receipt](../2026-12-12-d3d12-flash-attention-series-s/README.md)
for the aggregate GPU submission-to-fence residual. The FA-on
instrumentation A/B recorded 59.48 and 57.76 decode tok/s, respectively.
The change is a single-pair observation and is excluded from a product
timing verdict.

This is sufficient to qualify a bounded decode Flash Attention
experiment. The GPU operator and KV placement still need separate
correctness and end-to-end gates.
