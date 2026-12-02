# 2026-12-02 Reranker host parity: bge-reranker-v2-m3 on llama.cpp v0.8.0

Host step of the model ladder ([architecture.md](../../../architecture.md)) for [#558](https://github.com/gianlucamazza/xllama/issues/558): does the pinned llama.cpp score a cross-encoder reranker the way the reference does, and what does it cost in memory? No console, no catalogue entry, no route.

**Method.** `fixture.json` holds six queries with eight passages each (48 pairs), written for this test: English, Italian, Chinese, one cross-lingual passage per query, distractors and near-misses. No third-party dataset.

- Reference: `ref.py`, transformers `AutoModelForSequenceClassification` in float32 on the CPU, 4 threads. This is the computation `FlagReranker` and sentence-transformers' `CrossEncoder` wrap. Output: the raw logit per pair.
- GGUF: `serve-run.sh` starts `llama-server --rerank -t 4 -tb 4 -c 8192 -b 8192 -ub 512 -np 1` at pin `8642541b2`, then `run-server.py` posts each query to `/v1/rerank`. `relevance_score` is the raw logit, so the two compare directly. `compare.py` and `swaps.py` produce the `.txt` files.
- Peak memory: `VmHWM` of the server process.

## Results

| GGUF (`bge-reranker-v2-m3`, Q8_0)                         | Top-1 agrees | Same full order | Pearson (48 logits) | Spearman | max / mean abs logit error | Tokens per pair vs reference |
| --------------------------------------------------------- | -----------: | --------------: | ------------------: | -------: | -------------------------: | ---------------------------- |
| `gpustack/bge-reranker-v2-m3-GGUF` (`a43c7c9b…`)          |          6/6 |             4/6 |             0.99900 |  0.99305 |              0.913 / 0.162 | one short (see finding 1)    |
| Converted at the pin from the BAAI weights (`6f92f018…`)  |          6/6 |             4/6 |             0.99995 |  0.99913 |              0.178 / 0.037 | identical                    |
| `ms-marco-MiniLM-L6-v2` F16, converted at the pin (small) |          1/6 |             0/6 |            −0.10539 | −0.10606 |             11.352 / 7.156 | —                            |

Every order difference in both v2-m3 runs is a swap of two irrelevant passages whose reference logits are within 0.09 of each other, around −6 to −9 (sigmoid below 0.003): `swaps-*.txt`.

Peak RSS, host:

| Run                                                           |  `VmHWM` |
| ------------------------------------------------------------- | -------: |
| v2-m3 Q8_0, ubatch 512, after load                            |  757 MiB |
| v2-m3 Q8_0, ubatch 512, after the fixture and the sweep       |  762 MiB |
| v2-m3 Q8_0 (pin conversion), ubatch 2048, one 1911-token pair |  837 MiB |
| MiniLM F16, ubatch 512                                        |   83 MiB |
| Reference, transformers float32                               | 1947 MiB |

Throughput, `-t 4`, eight pairs per request (gpustack GGUF; the extra separator token does not change the cost):

| Tokens per pair | Wall per request | Pairs/s | Server CPU-s per request | Tokens per CPU-second |
| --------------: | ---------------: | ------: | -----------------------: | --------------------: |
|             125 |           39.7 s |    0.20 |                     73.1 |                  13.6 |
|             239 |           43.8 s |    0.18 |                    120.4 |                  15.8 |
|             486 |          129.5 s |   0.062 |                    216.9 |                  17.9 |

**The timings are not a performance claim.** Other jobs held the host at a load average of 13 to 17 on 8 logical CPUs during every timed run, and ggml's spin-waiting threadpool degrades badly under that contention; the same fixture request varied from 3.9 s to 21.3 s. The reference ran under the same load: 48 pairs in 58.6 s. Only a Series S bench gives a usable latency.

## Findings

1. **The gpustack GGUF builds the pair one separator short.** It was converted in 2024 without `tokenizer.ggml.add_sep_token`, so llama-server lays a pair out as `<s> query </s> doc </s>`, while the reference tokenizer uses `<s> query </s></s> doc </s>`. Order still agrees, but logits drift by up to 0.91. The pin's converter reads the pair template from `tokenizer.json` and writes `add_sep_token = true`, and that file matches the reference token for token, with logit error under 0.18. An xllama catalogue entry should use a file converted at the pin (published to models-v1 with the Apache-2.0 text), not the gpustack file.
2. **Neither GGUF declares a pooling type.** `bert.pooling_type` is absent, and llama-server logs "model default pooling_type is [-1], but [4] was specified": `--rerank` forces rank pooling. xllama would have to set `LLAMA_POOLING_TYPE_RANK` from the catalogue role. The refusal in `Session::embed` (`llama_pooling_type(ctx) == RANK`) does not fire for these files when they open with the model default.
3. **One pair must fit one physical batch.** llama-server sets `n_batch = n_ubatch` for a non-causal model and returns 500 "input (542 tokens) is too large to process" above it. This is the same one-microbatch rule the embedding API documents.
4. **MiniLM-L6 does not work on the pin.** The converter drops the BERT pooler (`bert.pooler.dense`, no `cls.weight`) and feeds every token type id 0, while this cross-encoder was trained with segment B as type 1. Every score collapses to about −0.05. There is no published GGUF to fall back on, so it is not a candidate on this pin.

## In-process check (`Session::rerank`)

The same fixture, with its reference logits, is `tests/fixtures/rerank/bge-reranker-v2-m3-558.json`. The opt-in host test `rerank: bge-reranker-v2-m3 matches the reference on the 48-pair fixture` (`tests/test_rerank.cpp`) runs it through xllama's own rank-pooling session, which builds the pair as llama-server does (`include/xllama/rerank.h`).

- Run: `XLLAMA_TEST_RERANK_MODEL=<pin conversion>`, Release build with tests, `n_ctx` 2048, 4 threads, 2026-12-02.
- Every pair has the reference's token count. Top-1 agrees on 6/6 queries. The largest logit error is 0.178, the same as through llama-server.
- The process peaked at 874 MiB, 139 MiB of it before the load. The session's own estimate was 689 MB: 600 MB of weights and 89 MB of compute.
