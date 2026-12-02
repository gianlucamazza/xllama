# Embedding retrieval on the host: two catalogue models and EmbeddingGemma 2 (#522)

The catalogue's two embedding models had passed the Series S contract check, but their retrieval quality had never been measured. EmbeddingGemma 2 passed the host smoke on llama.cpp v0.8.0 and waited for a retrieval reason (`2026-12-01-v080-ladder-522`). This campaign scores all three on the same tasks through the same llama.cpp path. The gates were frozen first in [DECLARATION.md](DECLARATION.md).

| Item     | Value                                                                                                                                                                                                                                                                                                     |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Script   | [`scripts/eval-embedding-retrieval.py`](../../../scripts/eval-embedding-retrieval.py), spec [`bench/eval/embedding-retrieval.json`](../../eval/embedding-retrieval.json) (sha256 `6156e136…`, in every summary row)                                                                                       |
| Server   | llama-server llama.cpp v0.8.0 (`8642541b`, build 532) with the five `patches/` of `main` `38badf48` applied (`apply-llama-patches.sh --check`; `patches/` is unchanged on `main` since), Release, AVX2, OpenMP; `--embedding -c 512 -b 512 -ub 512 -np 1 --load-mode none --poll 0`, `-t 4`, `nice -n 15` |
| Inputs   | One input per request. Over 512 tokens: tokenized with special tokens and cut to the first 512, as `trim_tokens_for_pooling` does for MEAN and CLS pooling                                                                                                                                                |
| Host     | `linux-host-declared`: an 8-thread laptop CPU shared with other jobs (1-minute load 10–15 during the runs; each summary row records it)                                                                                                                                                                   |
| Datasets | BEIR SciFact test (MTEB copy `cf10ab68`; 300 queries over a seeded 600-document corpus, ids sha256 `2a5bc6c9…`), Belebele `ita_Latn` (`c8e56b6f`; 900 questions over 488 passages). File sha256 pins are in the spec                                                                                      |

## Scope change, decided before the full runs

The first plan was the full SciFact and NFCorpus corpora plus Belebele. Smokes on this host embedded 30 to 70 tokens/s at `nice -n 15`, and those two corpora need about 1.7M and 1.2M tokens per model. So, before any full run, NFCorpus was dropped and SciFact was cut to a seeded 600-document corpus: all 283 documents relevant to a test query plus 317 others, `random.Random(42)`. The sampled id list is pinned by sha256 in the spec. A 1000-document attempt was stopped after 26 documents, and its partial file was deleted. [DECLARATION.md](DECLARATION.md) was written after this change and before the full runs. A small corpus makes SciFact easier than the published task, so its scores are high. Compare them between models; do not compare them with MTEB.

## Models and prefixes

| Model                | GGUF (sha256)                                     | Licence    | Query                                  | Document                                                     | Prefix source                                                                                      |
| -------------------- | ------------------------------------------------- | ---------- | -------------------------------------- | ------------------------------------------------------------ | -------------------------------------------------------------------------------------------------- |
| `embed-bge-m3`       | `bge-m3-Q8_0.gguf` (`950f4a8e…`, catalogue)       | MIT        | none                                   | `{title} {text}`                                             | [BAAI/bge-m3 card](https://huggingface.co/BAAI/bge-m3): no instruction for queries                 |
| `embed-nomic-v2-moe` | `nomic-embed-text-v2-moe-q8_0.gguf` (`36c5817b…`) | Apache-2.0 | `search_query: {text}`                 | `search_document: {title} {text}`                            | [nomic-embed-text-v2-moe card](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe)            |
| EmbeddingGemma 2     | `embeddinggemma-2-Q8_0.gguf` (`2188ac1d…`)        | Apache-2.0 | `task: search result \| query: {text}` | `title: {title} \| text: {text}` (`title: none` without one) | [google/embeddinggemma-2 card](https://huggingface.co/google/embeddinggemma-2), SearchQuery prompt |

EmbeddingGemma 2's GGUF is `ggml-org/embeddinggemma-2-GGUF` at `6ea3e3a3`, the file #1018 measured. Licence check, 2026-12-02: `google/embeddinggemma-2` (`f9972ac2`) and the GGUF repo both report `gated: false` and `license: apache-2.0`, and the card links the Apache 2.0 Gemma licence page. That is not the case EmbeddingGemma-300M was rejected for (origin repo `gated: manual`).

## Results

| Model                | GGUF size | Width | SciFact-600 nDCG@10 | SciFact recall@10 | Belebele-ita nDCG@10 | Belebele recall@10 | Docs cut at 512 (SciFact) | Corpus tokens/s (SciFact, Belebele) | Peak RSS |
| -------------------- | --------: | ----: | ------------------: | ----------------: | -------------------: | -----------------: | ------------------------: | ----------------------------------- | -------: |
| EmbeddingGemma 2     |   296 MiB |   768 |          **0.9415** |        **0.9800** |           **0.9423** |             0.9744 |                        64 | 70.9, 40.6                          |  477 MiB |
| `embed-nomic-v2-moe` |   489 MiB |   768 |              0.8595 |            0.9267 |               0.9393 |             0.9800 |                       101 | 83.4, 169.6                         |  656 MiB |
| `embed-bge-m3`       |   605 MiB |  1024 |              0.8067 |            0.8970 |               0.9386 |         **0.9811** |                        99 | 76.3, 70.3                          |  773 MiB |

Peak RSS is the llama-server `VmHWM` with `--load-mode none` at a 512-token context, after both tasks. Throughput is corpus tokens per second through HTTP on a host whose 1-minute load ranged from 7.6 to 18.8. Each tokenizer counts tokens differently, so the column only ranks the models roughly. The Series S figures are still to measure.

Paired per-query nDCG@10 against `embed-nomic-v2-moe`, 95% percentile bootstrap, 2000 rounds, seed 42 ([`comparison.jsonl`](comparison.jsonl)):

| Model            | SciFact                 | Belebele-ita            | Pooled (1200 queries)   |
| ---------------- | ----------------------- | ----------------------- | ----------------------- |
| EmbeddingGemma 2 | +0.082 [+0.053, +0.112] | +0.003 [−0.006, +0.012] | +0.023 [+0.013, +0.032] |
| `embed-bge-m3`   | −0.053 [−0.074, −0.031] | −0.001 [−0.009, +0.007] | −0.014 [−0.022, −0.006] |

## Verdicts against the declaration

- **EmbeddingGemma 2: gate passed, ladder next.** Its pooled interval is above zero and neither task interval is below zero. The licence is clean (Apache-2.0; origin and GGUF repos ungated). The gain is on English scientific retrieval; on Italian it ties nomic. It is also the smallest file and the lowest peak of the three. Next step: the Series S console bench, with a manifest entry only if that passes. This campaign does not make it a catalogue entry.
- **No shipped model is flagged.** `embed-bge-m3` is below `embed-nomic-v2-moe` on SciFact and pooled, but ties it on Italian, so the declared flag (every interval below) does not fire. The 512-token cut hides BGE-M3's longer context (8192 in the catalogue), and this campaign does not measure long inputs.

## Files

- `<model>.jsonl`: one summary row per task (metrics, truncations, throughput, load average, hashes), then a `process` row with the server's peak RSS (`VmHWM`) and its command, paths cut to file names.
- `<model>.runs.jsonl`: every query's top 10 with its nDCG@10 and recall@10, so the scores and the paired comparison can be recomputed without a model.
- [`comparison.jsonl`](comparison.jsonl): `--compare --baseline embed-nomic-v2-moe` output.
- [`SHA256SUMS`](SHA256SUMS): hashes of the declaration and the JSONL files.

## Repeat

```bash
./scripts/eval-embedding-retrieval.py --fetch
<venv with numpy>/bin/python scripts/eval-embedding-retrieval.py --model <key> --gguf <file> \
  --llama-server <llama-server at 8642541b> --hardware linux-host-declared \
  --out-dir bench/results/2026-12-02-embedding-retrieval
./scripts/eval-embedding-retrieval.py --compare bench/results/2026-12-02-embedding-retrieval \
  --baseline embed-nomic-v2-moe
```

The models ran one after another. Each server was stopped by the script after its last task. No console was used.
