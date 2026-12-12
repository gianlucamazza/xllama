# Series S reordered resident KV against CPU KV

Ref #754. Xbox Series S in the Game designation ran the [signed Developer Mode MSIX 1.13.0.3979](https://github.com/gianlucamazza/xllama/actions/runs/48941263268),
source `239e18626fa51f0b1448da4f009bc809aa1e9e4c`.
The [console OS](os-info.json), [package](package.sha256), [model](models.sha256)
and [prompt](prompts.sha256) identities accompany the results.
The [preregistered protocol](declaration.md) was published before collection.

Both arms used LFM2.5-1.2B Instruct QAD-Q4_0, F16 KV, a 2048-token context and
the same opt-in graph order. A kept KV on CPU. B used D3D12 resident KV and
dispatched the Flash decode shader. Each surface ran 20 matched pairs with
alternating arm order and a fresh process for each arm. Each arm ran a short
prompt and a long prompt with a 128-token cap. Dispatch timing stayed off.
All 160 replies generated 128 tokens.

| Surface | Prompt | Decode throughput B/A |      Engine TTFT B/A | Peak working set Δ (MiB) |     Prefill time B/A | Threshold outcomes |
| ------- | ------ | --------------------: | -------------------: | -----------------------: | -------------------: | ------------------ |
| UI      | short  |  0.980 [0.976, 0.993] | 0.961 [0.951, 0.973] |   -0.500 [-2.000, 1.000] | 0.961 [0.951, 0.975] | PASS, PASS, PASS   |
| UI      | long   |  1.042 [1.031, 1.047] | 1.000 [0.998, 1.002] |   -0.500 [-2.000, 1.000] | 1.000 [0.998, 1.002] | PASS, PASS, PASS   |
| LAN     | short  |  0.994 [0.988, 1.000] | 1.006 [0.999, 1.014] |     6.000 [1.500, 9.500] | 1.005 [1.000, 1.016] | PASS, PASS, PASS   |
| LAN     | long   |  1.046 [1.040, 1.049] | 0.999 [0.998, 1.000] |     6.000 [1.500, 9.500] | 0.999 [0.998, 1.000] | PASS, PASS, PASS   |

Each value is the median paired ratio or difference with its 95% bootstrap
interval. The threshold outcomes follow column order for decode, TTFT and peak
working set. Prefill is descriptive. The [paired trials](paired-trials.csv)
contain engine metrics, KV and scratch allocations, DXGI samples and client
first-content latency for LAN. The [verdict](verdict.jsonl) records the exact
intervals and per-metric outcomes.

All preregistered Series S paired performance thresholds passed.

## Attested main package smoke

The [attested Developer Mode MSIX 1.13.0.3980](https://github.com/gianlucamazza/xllama/actions/runs/48944372720)
from main commit `01a076b85eb622cc82e8626f097dd5429aef1794` was installed in place on the same Series S.
The [package digest](main-package.sha256) identifies the verified attestation
subject. All 35 embedded shader payloads matched their generated headers.
The [LAN smoke](main-submission-trace.jsonl) checked 72 Flash dispatches per arm.
Every enabled dispatch shared its graph and submission with the pending Q8_0
quantizer and Q4_0 projection. The paired performance tables above use the
fixed signed candidate 1.13.0.3979.
