# Series S LFM2 Flash projection order

Refs #753, #754 and #1247. [Signed Developer Mode package 1.13.0.3979](https://github.com/gianlucamazza/xllama/actions/runs/48941263268),
source `239e18626fa51f0b1448da4f009bc809aa1e9e4c`, ran on Xbox Series S in the Game designation.
The [console OS receipt](os-info.json) identifies the hardware and OS build.
The [package](package.sha256) and [console models](models.sha256) have recorded SHA-256 digests.
The paired model was LFM2.5-1.2B Instruct QAD-Q4_0.

## Submission and logit controls

Both arms used resident F16 KV and targeted the same attention shape at context 2048. A used the existing graph order. B enabled `d3d12-lfm2-flash-order.txt`.
With dispatch timing enabled, the [LAN diagnostic](trace-verdict.jsonl) recorded
72 Flash dispatches in each arm. B placed every Flash dispatch, pending Q8_0
quantizer and Q4_0 projection in one command list. A placed each Flash dispatch
and projection in successive calls. With dispatch timing off, all 123 aligned
rows of 65,536 logits in the [short and long teacher-forced smoke](logit-smoke.jsonl)
were finite and bit-identical.

The [16-prompt teacher-forced comparison](distribution.jsonl) checked 5,284
aligned positions with 65,536 logits per position. Every value was finite
and bit-identical across both orders. The control dumps also matched the
[previously qualified resident-KV dumps](../../../docs/research/evidence/2026-12-12-d3d12-resident-flash-distribution/README.md)
byte for byte. The [dump digests](distribution-dumps.sha256) identify the
two arms.

## Unprofiled UI and LAN pilot

Each surface ran AB, BA, AB with a fresh process per arm, a short prompt then a
long prompt, and the same GPU operators in both arms. Every reply generated
128 tokens. The short and long prompts prefilled 48 and 984 tokens respectively.
The [paired trials](paired-trials.json), [filtered device trace](console-trace.txt)
and [LAN stream records](lan-timing.json) retain the observations.

| Surface | Prompt | Prefill time B/A | Engine TTFT B/A | Decode throughput B/A | Peak working set Δ (MiB) | Decode submissions Δ |
| ------- | ------ | ---------------: | --------------: | --------------------: | -----------------------: | -------------------: |
| UI      | short  |           1.0035 |          1.0035 |                1.0601 |                       −6 |                 −768 |
| UI      | long   |           1.0027 |          1.0027 |                1.1502 |                       −6 |                 −768 |
| LAN     | short  |           0.9912 |          0.9927 |                1.1095 |                       +7 |                 −768 |
| LAN     | long   |           1.0010 |          1.0010 |                1.0690 |                       +7 |                 −768 |

The table shows medians of paired ratios and differences. The submission
reduction held for every pair. This pilot compares two resident-KV graph
orders. The [older CPU-KV pilot](../2026-12-12-d3d12-session-performance-series-s/README.md)
used a different candidate. The [matched Series S CPU-KV comparison](../2026-12-12-d3d12-resident-kv-cpu-control-series-s/README.md)
uses this order on the same package. A Series X receipt remains open.
