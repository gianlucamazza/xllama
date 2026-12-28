# Full-checkpoint 24B streamed CPU parity on the host (2026-12-28)

Plan item [M2.4](../../../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track), issue [#480](https://github.com/gianlucamazza/xllama/issues/480). The complete LFM2.5-24B-A2B Q4_K_M checkpoint, with its routed experts streamed from disk, gives the same logits as the resident model, bit for bit.

**Result: PASS.** 24 resident rows, 48 streamed pairs, 48 PASS. Every pair has `max_abs_diff` 0, NMSE 0, the same top token and the same top 10. No row error.

This is the project's own run. It is separate from the contributor-reported [two-send, 511-slot comparison](https://github.com/gianlucamazza/xllama/issues/480#issuecomment-8146114411), which uses another protocol and is not replayed here.

## Order of work

1. The checkpoint was fetched from the publisher's repository and checked against the [unbound preparation](../../../../bench/moe-streaming/parity-preparation.json): 14,526,258,464 bytes, SHA-256 `d3334405…c64e7d`.
2. The resident arm ran once at llama.cpp v0.8.0 (`8642541b`) with the MoE patch applied, candidate `912f0f3a`. `freeze` bound the preparation to that export, and the verifier accepted its 24 rows.
3. The [declaration](../../../../bench/moe-streaming/parity-preparation-24b-v080.json) was committed and pushed (`3c7b8b46`) before any streamed run.
4. Both streamed arms ran once, then were sealed and compared once. No run was repeated or discarded.

## Streamed arms

| Counter             | 2 slots        | 512 slots      |
| ------------------- | -------------- | -------------- |
| Expert requests     | 34,995         | 34,995         |
| Hits                | 0              | 4,926          |
| Evictions           | 34,993         | 29,557         |
| Bytes read          | 66,338,611,200 | 57,058,541,568 |
| Cache bytes         | 5,166,687      | 1,321,231,887  |
| Peak RSS of the run | 765 MiB        | 2,021 MiB      |

The resident run peaked at 13,959 MiB. 114 routed tensors (13,844,348,928 bytes) were streamed. With two slots no request hit the cache, so every expert the model used came from disk. Bytes read are logical: the page cache was not controlled. The two arms ran at the same time in a Debug build, so nothing here is a speed result.

## Files

- `report.json`: the verifier's output, all 48 pairs.
- `receipt.json`, `build.json`: candidate `912f0f3a`, patch and library hashes, CPU settings.
- `stream-2.json`, `stream-512.json`: the counters above.

The rows stay outside version control; their hashes are in the declaration, and a passing pair is equal to its resident row. [The bench README](../../../../bench/moe-streaming/README.md#preparing-the-first-verifier-compatible-24b-declaration) has the commands.

## Scope

- One checkpoint, one x86-64 AVX2 host, one worker, no fusion, no repacking, prompts up to 128 tokens and nine fed tokens.
- `NOT_RUN`: Xbox (CPU or GPU), Windows, multi-turn, more than one worker. [#481](https://github.com/gianlucamazza/xllama/issues/481) owns the console stages.
- Kernel equivalence is a source review, the one of the [8B campaign](../2026-12-22-moe-8b-host-parity/README.md): the patch bytes are the same, both arms call the same per-expert function in the same library, and only the pointer to the expert's weights differs. The captures did not record which kernel ran.
- The recorded exporter invocation was not attested by a second party.
- No catalogue or product change follows. The feature stays OFF by default.
