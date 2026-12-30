# CPU expert streaming on Xbox Series S, 2026-12-30

Both full LFM2.5 Q4_K_M checkpoints produced the first three greedy token IDs
of the Linux resident reference at both cache sizes on the `code-en` prompt.
Each row is a separate headless launch of the [Developer Mode CPU probe](../../../../bench/moe-streaming/windows-reader/README.md#cpu-inference-smoke).
Each link opens the original receipt.

| Model              | Slots | Cache hits / requests | Logical reads (MiB) | Sampled app usage (MiB) | Projected incl. reserve (MiB) | Generated IDs    |
| ------------------ | ----: | --------------------: | ------------------: | ----------------------: | ----------------------------: | ---------------- |
| [8B](8b-2.txt)     |     2 |              0 / 2088 |              4377.8 |                   631.2 |                        1728.5 | `124901 207 597` |
| [8B](8b-512.txt)   |   512 |            237 / 2088 |              3873.4 |                  2098.5 |                        3192.8 | `124901 207 597` |
| [24B](24b-2.txt)   |     2 |              0 / 5259 |              9511.1 |                   841.9 |                        1727.7 | `2083 1094 310`  |
| [24B](24b-512.txt) |   512 |            202 / 5259 |              9147.8 |                  2099.5 |                        2982.8 | `2083 1094 310`  |

![A larger cache reduced logical reads and raised sampled memory usage for both models. Values appear in the table above.](cache.svg)

Run `python3 chart.py --check` here to check the chart against the receipts.
The two panels use independent scales starting at zero.

## What was checked

The [dispatch](https://github.com/gianlucamazza/xllama/actions/runs/52775873002)
built `GianlucaMazza.xllama_1.17.0.4118_x64__pj67f1fcj4n14` at
`9a287ded9e341231d471786e3f5f561bf277b2ad`. MSIX SHA-256
`b7f4823b61489a022a62c9368aab914278cd47da7c1dccb13ea939308846d42a`.
The diff against [#1306](https://github.com/gianlucamazza/xllama/pull/1306)
at `eeec268b` contains only ADR 0020 and a host test fix. The build used
llama.cpp `8642541b` with the optional CPU patch and
[Vetax's Windows Reader](https://github.com/vetax-by/xllama/commit/4e7e71ba970cb810f0d9f3ba54c57a5515e184f5).

- The probe verified the checkpoint digest, retained the same file through
  the load, checked every routed binding and required nonzero expert reads.
  Committed Reader bytes matched logical cache reads. Both exclude hashing,
  resident weights and filesystem caching effects.
- For each row, compare the token IDs with the first three
  `teacher_forced_token_ids` of `code-en` in the
  [8B](../../../../bench/moe-streaming/parity-preparation-8b-v080-t4.json)
  or [24B](../../../../bench/moe-streaming/parity-preparation-24b-v080-t4.json)
  declaration. The probe selected each maximum from finite logits and fed
  the generated token back. Cache allocation matched the corresponding
  [host profile](../2026-12-30-moe-four-worker-parity/README.md).
- Each launch checked usage against the live quota and the fixed research
  budget. The maximum observed app usage across samples stayed below the
  projection. This sampling can miss peaks. Each receipt had a fresh
  completion marker, matching log and normal headless exit followed by
  process termination. The [standard package](https://github.com/gianlucamazza/xllama/actions/runs/52780602438)
  replaced the probe in place after the runs.

## Limits

Larger caches reduced logical reads on this prompt and increased sampled
memory usage. The run did not measure physical SSD traffic or throughput.
The three-token cutoff gives no EOS result. The host campaign used different
batch settings and checked full logit rows. This smoke check establishes
neither full numerical parity on Xbox nor a preferred cache size. Interactive
ownership, cancellation under load and production memory admission remain
open in [#481](https://github.com/gianlucamazza/xllama/issues/481).
