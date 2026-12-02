# Declaration: embedding retrieval eval (#522)

Written on 2026-12-02 before any full-task run. Smoke runs (20 Belebele queries on `embed-nomic-v2-moe`, stopped by a timeout; 30 Belebele queries on EmbeddingGemma 2; the first 26 SciFact documents of an aborted 1000-document run) checked the plumbing and the speed only; their numbers are not used.

- **Question.** Does EmbeddingGemma 2 (Q8_0, text only) retrieve better than the catalogue's `embed-nomic-v2-moe`, the 768-dimension model it would compete with? Is either catalogue model clearly worse than the other?
- **Tasks and metric.** `bench/eval/embedding-retrieval.json`:
  - BEIR SciFact test: 300 queries over a seeded 600-document corpus (all 283 relevant documents plus 317 others, seed 42);
  - Belebele Italian as retrieval: 900 questions over 488 passages.

  nDCG@10 is the gate metric; recall@10 is reported. NFCorpus and the full SciFact corpus were dropped before any full run: smokes on the shared host embedded 30 to 70 tokens/s, and they need about 1.2M and 1.7M tokens per model.

- **Footing.** The same llama-server binary (llama.cpp v0.8.0, `8642541b`), 4 threads at `nice -n 15`, inputs cut to 512 tokens, one input per request, each model's card prefixes.
- **Paired test.** Per-query nDCG@10 difference against `embed-nomic-v2-moe`, 95% percentile bootstrap (2000 rounds, seed 42), per task and pooled over all 1200 queries.
- **Gate for EmbeddingGemma 2 to enter the ladder (console bench next).** The pooled interval lies above zero, no task interval lies below zero, and the licence is clean (Apache-2.0, ungated origin and GGUF repos). Otherwise it is rejected with these numbers; being smaller does not pass the gate on its own.
- **Flag for a shipped model.** A catalogue model whose pooled interval and both task intervals lie below the other catalogue model's is flagged as clearly worse. A flag opens a follow-up; this campaign removes nothing.
- **Not measured here.** Series S throughput and peak working set. Host throughput is informational: the host is shared and was saturated by other jobs.
