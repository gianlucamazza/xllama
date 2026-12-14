# Series S persistent Flash Attention session performance

Refs #754 and #1243. The [signed unified package 1.13.0.3968](https://github.com/gianlucamazza/xllama/actions/runs/48934457562)
was built from `80d80106e91c128b472c3d9825041f199245bed8`.
The [Device Portal receipt](os-info.json) identifies the Xbox Series S.
The logged process memory limit identifies the Game designation. The package
and both on-device GGUF hashes were verified before the first timed arm.

The [frozen protocol](https://github.com/gianlucamazza/xllama/pull/1243) describes
the matching and acceptance margins. Each surface ran AB, BA, AB with a fresh
process per arm. A used CPU KV. B enabled the resident Flash KV opt-in. All
other GPU options were shared, and the startup log confirmed dispatch timing
was disabled. The baseline uses the qualified D3D12 model path. The short
prompt started the session and the long prompt reused the loaded model with
a fresh conversation. The LAN client reports elapsed time from connecting to
the first visible SSE content, including load on the short request.

The [lifecycle receipt](../2026-12-12-d3d12-resident-session-series-s/README.md)
covers snapshot reuse and stream cancellation. The [numerical qualification](../../../docs/research/evidence/2026-12-12-d3d12-resident-flash-distribution/README.md)
covers teacher-forced logits on the same weights. The WARP model comparison
ran in [separate Windows CI](https://github.com/gianlucamazza/xllama/actions/runs/48934457512).

## Paired timing

The [24 replies](paired-trials.json) each generated 128 tokens. Every short
prompt prefills 48 tokens and every long prompt prefills 984. Ratios and
differences below are medians over the three matched pairs in each cell.

| Surface | Prompt | Prefill time B/A | Engine TTFT B/A | Decode throughput B/A | Peak working set Δ (MiB) |
| ------- | ------ | ---------------: | --------------: | --------------------: | -----------------------: |
| UI      | short  |           0.9626 |          0.9632 |                0.9313 |                      +11 |
| UI      | long   |           1.0009 |          1.0009 |                0.9244 |                       +8 |
| LAN     | short  |           0.9940 |          0.9931 |                0.9254 |                       +6 |
| LAN     | long   |           0.9995 |          0.9995 |                0.9977 |                       +6 |

The two UI cells and the LAN short cell fell below the preregistered 0.97
decode ratio in all three pairs. LAN long was close to parity. The pilot leaves
the bootstrap verdict open and gives no basis to promote the opt-in. The
[LAN stream records](lan-timing.json) retain client timing through `[DONE]`.
The short request includes model load. Median first content moved from
4,460.7 to 4,604.5 ms on the short request and from 3,807.3 to 3,804.7 ms
on the long request.

## Context and memory

At 2,048 context, D3D12-hosted KV was 0 bytes in A and 25,329,664 bytes in B.
D3D12-hosted compute was 73,419,264 bytes in both arms. After allocation,
DXGI local usage rose by approximately 24 MiB in B, with a reported budget of
3,801 MiB. The [filtered device trace](console-trace.txt) retains each sample.
The working-set observations in the table are process-lifetime peaks. DXGI
usage is sampled after context allocation.

The LAN context replacement changed capacity from 1,024 to 2,048. Both turns
returned eight tokens. In B, KV grew from 12,746,752 to 25,329,664 bytes and
compute from 72,370,688 to 73,419,264 bytes. Sampled DXGI usage rose from 772
to 785 MiB and the process working-set peak from 913 to 923 MiB.

The [model switch receipt](model-switch.jsonl) attempts LFM2.5-350M while
LFM2.5-1.2B Instruct has an active stream. The short preliminary streams
ended during the busy wait and the waiting requests succeeded. The replay
kept the stream active for 1,536 decode tokens. The contender received HTTP
503 with `Retry-After: 15` and the primary stream reached `[DONE]`. Subsequent
requests loaded the 350M model and returned to the 1.2B model at 2,048 context.
The log places old D3D12 compute-buffer teardown before the 350M load. The
process working-set peak was 909 MiB and the returned D3D12 context had
781 MiB in sampled DXGI local usage. The replay exercises attempted overlap
and serialized allocation under the shared session lock.

The short prompt asks for an uninterrupted numbered list of 100 practical
tips for organizing a library and one full sentence for each tip. The long
prompt appends a request for 100 detailed observations, with at least one full
sentence each, to the [existing long prompt](../../prompts/long-1k.txt).
Series X has no receipt for this candidate.
