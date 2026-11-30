# 2026-11-30 bench protocol 1 against protocol 2, one paired row on Series S

The paired run [#862](https://github.com/gianlucamazza/xllama/issues/862) asks
for. Before #872 a `bench.flag` text run tokenised its rendered chat template
as plain text, so the template's markers became ordinary tokens. Since #872 it
tokenises them as special tokens, as `--chat` does, and tags the row `-proto2`.

Two MSVC CI packages that differ by that change only, installed in place on one
Xbox Series S, base first:

| Arm       | Package                       | Commit     | CI run      | SHA-256                                                            |
| --------- | ----------------------------- | ---------- | ----------- | ------------------------------------------------------------------ |
| base      | `xllama_1.12.0.2971_x64.msix` | `21d4e8ff` | 46466913692 | `1331d54de0d0196bf664f62a1f2cc374e424cee2d934ec99ac16a5bcbedd7ca9` |
| candidate | `xllama_1.12.0.2972_x64.msix` | `b5898cc5` | 46466949523 | `4fd3cd6170bd97b93a2f750d3148ed1698e4ad70364fb15c93dcf3bb76559a2d` |

The row is the LFM2.5-350M headline row with its protocol:

```bash
./scripts/bench-xbox-ort.sh lfm25-350m --hardware xbox-series-s --threads 6 --runs 4 \
  --ctx 2048 --n-predict 512 --max-length 0 --ignore-eog --out <arm>.csv
```

Run 1 is warm-up; runs 2–4 are recorded.

| Arm       | Prompt tokens | Generated tokens | Time to first token ms | Prefill tok/s          | Decode tok/s        |
| --------- | ------------: | ---------------: | ---------------------- | ---------------------- | ------------------- |
| base      |           298 |              512 | 808.4, 801.4, 801.9    | 368.83, 372.04, 371.82 | 97.78, 98.08, 98.26 |
| candidate |           277 |              512 | 746.2, 744.6, 743.5    | 371.46, 372.22, 372.78 | 97.71, 97.84, 98.26 |

What changes is the prompt: 21 fewer tokens (7 %), because each template marker
is one token instead of several. Time to first token falls by about 57 ms
(7 %), in proportion. Prefill and decode throughput are unchanged within the
spread of three runs.

So rows recorded under the two protocols agree on tok/s for this model, and
differ on prompt token count, prefill time and time to first token. The host
tag keeps them apart; `bench/README.md` says which rows belong to which
protocol.

## Limits

- One model, three recorded runs per arm, one order (base then candidate): a
  description of the size of the change, not a margin.
- The decode length is fixed (`--ignore-eog`), so this run does not show
  whether the generated text differs between the protocols.
- No idle gate, power, ambient or thermal data.
- Not selected by `bench/benchmark-summary.json`.
