# Offline expert-cache policies on the archived 24B route (2026-11-29)

An offline bound on one workload for MoE plan [M3.1–M3.3](../../../superpowers/plans/2026-11-24-moe-engineering-program.md#m3--adaptive-expert-cache-and-io-research-p2) ([#479](https://github.com/gianlucamazza/xllama/issues/479)). The input is the single complete route of the [2026-11-16 24B console run](../2026-11-16-moe-24b-console/README.md). Its A2 and B512 arms share that route (same prompt, same 199 generated tokens), so nothing here is held out. No runtime policy changed. The replay counts logical requests and bytes. It measures no time, SSD traffic or tokens per second.

## Input

| Item           | Value                                                                                                                |
| -------------- | -------------------------------------------------------------------------------------------------------------------- |
| Route          | 246 frames (48 prompt, 198 fed tokens), 112,176 requests, 6,447 distinct slices, 12,237,447,168 bytes of working set |
| Slice lengths  | 1,769,472 bytes (96 roles) and 2,580,480 bytes (18 roles)                                                            |
| v1 route SHA   | `1896f9f88973b03432ae50a613d7194fd1ab3e352f812d7c056d3bfaaf437630` (both arms)                                       |
| v2 route SHA   | `4307a533e86aa3a9694f76b9da8723c841686c8808bdb106e3543fa96608ddba`                                                   |
| Leases         | 0, as recorded: the fork provider released its single lease before every acquire                                     |
| Baseline check | `lru` reproduces both arms' nine footer counters and all 246 per-frame hit/miss records (B512: 39,330 hits)          |

## Result

Request hit rate / byte hit rate. "Bound" is the request-hit upper bound: exact Belady on slots, Belady at the largest slice count the budget holds on bytes. [sweep.json](sweep.json) has every row, including 1, 8, 32 and 2,048 slots, a 16 MiB budget, bytes per token and evictions.

| Budget      | lru           | lfu-decay     | arc           | w-tinylfu     | role-lru      | belady        | Bound |
| ----------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ----- |
| 2 slots     | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.002 / 0.002 | 0.002 |
| 128 slots   | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.110 / 0.110 | 0.005 / 0.005 | 0.255 / 0.253 | 0.255 |
| 512 slots   | 0.351 / 0.350 | 0.251 / 0.251 | 0.320 / 0.320 | 0.305 / 0.306 | 0.350 / 0.350 | 0.569 / 0.569 | 0.569 |
| 1,024 slots | 0.487 / 0.487 | 0.503 / 0.503 | 0.498 / 0.499 | 0.435 / 0.435 | 0.511 / 0.511 | 0.711 / 0.711 | 0.711 |
| 4,096 slots | 0.863 / 0.863 | 0.864 / 0.864 | 0.869 / 0.869 | 0.854 / 0.854 | 0.854 / 0.854 | 0.926 / 0.926 | 0.926 |
| 6,447 slots | 0.943 / 0.943 | 0.943 / 0.943 | 0.943 / 0.943 | 0.943 / 0.943 | 0.943 / 0.943 | 0.943 / 0.943 | 0.943 |
| 128 MiB     | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.042 / 0.043 | 0.000 / 0.000 | 0.149 / 0.147 | 0.157 |
| 512 MiB     | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.220 / 0.221 | 0.049 / 0.049 | 0.433 / 0.432 | 0.448 |
| 1,280 MiB   | 0.370 / 0.370 | 0.427 / 0.427 | 0.410 / 0.410 | 0.378 / 0.379 | 0.416 / 0.415 | 0.637 / 0.637 | 0.651 |
| 4,096 MiB   | 0.713 / 0.713 | 0.713 / 0.713 | 0.707 / 0.707 | 0.670 / 0.671 | 0.711 / 0.710 | 0.850 / 0.850 | 0.860 |

`lfu-decay` uses the default 1,024-request half-life; no parameter was tuned on this route.

## Reading

- Every token makes 456 requests, four experts for each of 114 roles, in the same role order. Below about one token of slots, recency-based policies evict every slice before its next use, so `lru`, `lfu-decay` and `arc` score zero up to 128 slots and 512 MiB. `role-lru` keeps 0.5 % to 4.9 %. `w-tinylfu`'s admission filter keeps a frequent subset: 43 % of the request bound at 128 slots and 49 % at 512 MiB, but only 27 % at 128 MiB and 12 % at 32 slots.
- At the recorded B512 size, `lru` is the best deployable policy here. Above it the order changes with the budget: `role-lru` leads at 1,024 slots, `arc` at 4,096, `lfu-decay` at 1,280 MiB. No policy leads at every budget, and every gap to `lru` is smaller than the gap to the oracle.
- The future-aware bound leaves 22 points of request hit rate at 512 slots. That is headroom for a predictor (M3.5) on this route only, not evidence that one exists.
- The 1,280 MiB rows hold more slices than 512 fixed slots, because a byte budget charges each slice its length. The runtime sizes every slot for the largest slice: 1,280 MiB is 520 runtime slots.

Under the M3 exit rule the runtime keeps LRU. Choosing another policy needs held-out complete traces from different workloads, then matched runtime runs.

## Limits

- One route, one prompt, one checkpoint, CPU, one worker, 512-token context. Policy rankings may not transfer.
- Belady on bytes is a furthest-next-use heuristic, not the optimum. Variable-size optimal replacement is not computed. The bound column is a true upper bound.
- Lease constraints of a native integration (#480) are not known yet. `--leases frame` models leases held until graph drain; it was not swept.
- The trace keeps cumulative Reader time per frame. Per-miss latency is not recorded, so no policy row has a latency figure.

## Reproduce

```bash
python3 scripts/replay-moe-cache.py docs/research/evidence/2026-11-16-moe-24b-console --sweep --json \
  > docs/research/evidence/2026-11-29-moe-cache-policies/sweep.json
```

The output is deterministic. It took about two minutes on one host core. Policy definitions: `scripts/moe_cache_policies.py`; procedure: [bench/moe-streaming/README.md](../../../../bench/moe-streaming/README.md#offline-replacement-policies).
