# Full-checkpoint 8B streamed CPU parity on the host (2026-12-22)

Plan item [M2.3](../../../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track), issue [#480](https://github.com/gianlucamazza/xllama/issues/480). The complete LFM2.5-8B-A1B Q4_K_M checkpoint, with its routed experts streamed from disk, gives the same logits as the resident model, bit for bit.

**Result: PASS.** 24 resident rows, 48 streamed pairs, 48 PASS. Every pair has `max_abs_diff` 0, NMSE 0, the same top token and the same top 10. No row error.

## Order of work

1. The resident arm ran at llama.cpp v0.8.0 (`8642541b`) with the MoE patch applied. All 24 rows equal the hashes of the [earlier declaration](../../../../bench/moe-streaming/parity-preparation-8b.json), made at the previous pin without that patch: neither changed the resident result.
2. The [declaration for this pin](../../../../bench/moe-streaming/parity-preparation-8b-v080.json) was committed (`d674a1dc`) before any streamed run. Prompts, token IDs, thresholds and execution settings are those of the earlier one.
3. Both streamed arms ran once, then were sealed and compared once.

## Streamed arms

| Counter             | 2 slots        | 512 slots      |
| ------------------- | -------------- | -------------- |
| Expert requests     | 15,909         | 15,909         |
| Hits                | 0              | 5,325          |
| Evictions           | 15,907         | 10,072         |
| Bytes read          | 35,050,659,840 | 23,281,004,544 |
| Cache bytes         | 6,024,543      | 1,541,430,543  |
| Peak RSS of the run | 572 MiB        | 2,021 MiB      |

The resident run peaked at 5,011 MiB. 66 routed tensors (4,662,755,328 bytes) were streamed. With two slots no request hit the cache, so every expert the model used came from disk. Bytes read are logical: the page cache was not controlled. The two arms ran at the same time on a loaded host in a Debug build, so nothing here is a speed result.

## Files

- `report.json`: the verifier's output, all 48 pairs.
- `receipt.json`, `build.json`: candidate `7cd846d2`, patch and library hashes, CPU settings.
- `stream-2.json`, `stream-512.json`: the counters above.

The rows (512,000 bytes each) stay outside version control; their hashes are in the declaration, and a passing pair is equal to its resident row. [The bench README](../../../../bench/moe-streaming/README.md#running-the-8b-campaign) has the commands.

## Scope

- One checkpoint, one x86-64 AVX2 host, one worker, no fusion, no repacking, prompts up to 128 tokens and nine fed tokens.
- `NOT_RUN`: Xbox (CPU or GPU), Windows, multi-turn, more than one worker on this checkpoint, the 24B checkpoint. [#481](https://github.com/gianlucamazza/xllama/issues/481) owns the console stages.
- Kernel equivalence is a source review: both arms call the same per-expert function in the same library, and only the pointer to the expert's weights differs. The captures did not record which kernel ran.
- No catalogue or product change follows. The feature stays OFF by default.
