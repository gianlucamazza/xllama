# Repeated hybrid context shifts on Xbox Series S (#725)

Both models completed 36 sends in a single conversation without a full-prefill retry or a context-full error. Each model ran once with its catalogue context. The different contexts make this an observation of two configurations, not a controlled comparison of model sizes.

| Model                                                  | Context | Sends with a rebuild | Completed sends between rebuilds | Prefill on rebuild sends |
| ------------------------------------------------------ | ------: | -------------------- | -------------------------------- | ------------------------ |
| [lfm25-350m](lfm25-350m/shifts.json)                   |    2048 | 4, 11, 19, 26, 34    | 6–7                              | 2.85–3.07 s              |
| [lfm25-1.2b-instruct](lfm25-1.2b-instruct/shifts.json) |    4096 | 15, 29               | 13                               | 9.05–9.99 s              |

Prefill includes replaying the surviving history and processing the new input. The first rebuild restored zero tokens. Later rebuilds restored the 13-token pinned prefix. The larger configuration still processed more than 2000 tokens on each rebuild for 87 new tokens. These timings exclude decoding and display latency.

Keep the current eviction policy for now. Testing a shorter retained history on the 1.2B configuration is the next useful comparison. Measure both the frequency of pauses and recall of earlier items before trading retained history for speed. This run measured neither an alternative eviction policy nor recall.

## Reproduction

The [console procedure](../../../docs/console-validation-runbook.md#repeated-hybrid-context-shifts-725) describes the two arms. The first attempt completed on the console but the original host parser rejected the timing fields after spec_accept. These receipts come from a fresh run of both arms with the corrected [driver revision](harness-commit.txt). The application and acceptance conditions stayed fixed.

- [Device and OS](device.json), [installed package](package.txt) and [unified CI build](https://github.com/gianlucamazza/xllama/actions/runs/52642924940) from PR head `cd165542141223be94a0111cf79167d1c2550e1a`.
- MSIX `xllama_1.16.1.4087_x64.msix` SHA-256 `5110bd2b8cd391b5ba401e8c3d9be98d5e4f54ba3c72800095df9f943ee39b1e`.
- Each model directory holds the verified checkpoint digest, synthetic seed, autopilot plan, observed settings, completion marker, scoped log with LF line endings and per-shift results.

From this directory, rerun the analysis with the repository script.

```bash
for model in lfm25-350m lfm25-1.2b-instruct; do
    python3 ../../../scripts/console_hybrid_shifts.py "$model/autopilot.json" --log "$model/run.log" | diff -u "$model/shifts.json" -
done
```
