# Streamed CPU turns on Xbox Series S, 2026-12-31

All four headless launches returned the digit `7` twice, each time followed
by a generated end token. Each launch kept one context, one expert cache
and the same verified file across the two responses. The targeted Stop ran
between graph calls. Each linked receipt came from a separate process.

| Full Q4_K_M model             | Slots | First turn tokens | Second turn tokens | Stop read submitted / committed | Cancellation requests |
| ----------------------------- | ----: | ----------------: | -----------------: | ------------------------------: | --------------------: |
| [LFM2.5-8B-A1B](8b-2.txt)     |     2 |                97 |                148 |                           1 / 0 |                     0 |
| [LFM2.5-8B-A1B](8b-512.txt)   |   512 |                97 |                148 |                           1 / 0 |                     0 |
| [LFM2.5-24B-A2B](24b-2.txt)   |     2 |                 2 |                  2 |                           1 / 0 |                     0 |
| [LFM2.5-24B-A2B](24b-512.txt) |   512 |                 2 |                  2 |                           1 / 0 |                     1 |

## Interpreting the receipts

The [turn protocol](../../../../bench/moe-streaming/windows-reader/README.md#turn-lifecycle)
counts generated tokens including reasoning and the final end token. The
24B input already closes reasoning. The 8B generates its own close. The
inputs differ, so these rows do not compare model speeds.

Each diagnostic read reached submission. No read published its staged bytes.
The 24B run with 512 slots requested cancellation once. All four report
`stop_error=0`, so none demonstrates a native aborted completion. The
[probe](../../../../bench/moe-streaming/windows-reader/console.cpp) checked
the sentinel buffer, terminal accounting, refusal of a late read, renewal
and isolation from a stale Stop. It compared committed bytes with logical
expert reads, checked finite logits and sampled app memory under the live
quota. Each launch produced its done marker and exit log, then the process
stopped before the next operation.

The [Linux 8B trace](linux-8b.json) contains the incremental input and
greedy output IDs for each turn. The resident run and both streamed cache
sizes produced identical IDs on Linux. A local Debug harness used
`f62d0802` with the same provider sources, llama.cpp pin and CPU patch as
the probe, four workers, context 512, batch and microbatch 64, no flash
attention or GPU offload and `GGML_CPU_DISABLE_FUSION=1`. It followed
the same token loop without the Windows Stop. The second answer took
158 tokens on Linux and 148 on Series S. The console receipts record
counts and check the visible suffix only. Locating the first difference
requires a console token trace and a comparison with the same prefix.
These observations do not establish full-logit parity.

## Build and scope

The [manual build](https://github.com/gianlucamazza/xllama/actions/runs/52933074784)
used `e2ac9a3f9bcebcc30ece68cf0d31092abbfe94d8` from
[#1310](https://github.com/gianlucamazza/xllama/pull/1310). Its tree matches
`4857a015`. The package was `GianlucaMazza.xllama` version `1.17.0.4133`,
MSIX SHA-256 `11bf284e1c41ce00edd6e64477ac82b18c36b106a756987502ed9e068bbc329f`.
The [ordinary unified build](https://github.com/gianlucamazza/xllama/actions/runs/52933092003)
version `1.17.0.4134` replaced it in place after the runs.

The [ownership proposal](../../../adr/0020-streamed-session-ownership.md)
still needs interactive testing. This job holds the slot continuously.
It does not cover idle ownership, Stop during graph execution, pressure
recovery, suspend or switching through the GUI or LAN API.
