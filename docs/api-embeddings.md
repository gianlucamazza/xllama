# LAN API: embeddings and rerank

Embedding and rerank routes.
Setup, security, discovery, the route table and concurrency are in
[api-endpoint.md](api-endpoint.md).

## Embeddings (`/api/embed`, `/api/embeddings`, `/v1/embeddings`)

Embedding requests use the same resident `Session` and single-slot mutex as chat. Inputs in
a batch are encoded serially, preserving order and avoiding a second model or a large
multi-sequence activation allocation. The supported inference path is GGUF via llama.cpp;
ORT GenAI sessions and ranking-only models return an explicit unsupported error. Use an
embedding model already present in `LocalState\models\<id>` or download one from the
built-in model list with `/api/pull`.

`/api/embed` accepts `input` as a string or string array (up to 128 items), optional `truncate` (default true),
`dimensions`, and an Ollama `options` object. `options.num_ctx` can lower the configured
context and may recreate the resident session when it differs from the active context; it
cannot exceed xllama's configured model limit. Omitting it restores the catalogue context,
even after a previous request lowered that context. Other sampling options have no
meaning for embeddings and are ignored. The response follows Ollama's model/embeddings and
duration/token-count fields. `/api/embeddings` adapts the legacy `prompt` string to an
`embedding` response. `/v1/embeddings` accepts the same scalar or batch `input` and returns
OpenAI `data[]`, indices, and token usage; `base64` serializes little-endian float32 values.
All returned vectors are L2-normalized after optional dimension truncation. Context overflow
with `truncate:false`, empty inputs, impossible dimensions, and unsupported backend/model
combinations return errors.

```bash
curl -s http://<ip-xbox>:11434/api/embed \
  -H 'Content-Type: application/json' \
  -d '{"model":"embed-bge-m3","input":["first document","second document"]}'

curl -s http://<ip-xbox>:11434/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"embed-nomic-v2-moe","input":"search_query: find relevant documents","encoding_format":"base64"}'
```

**Available embedding models** (catalogue ids, LAN API only):

- **embed-bge-m3**: BAAI/bge-m3 (Q8_0, 1024 dim, 8192 ctx). Dense retrieval, no required prefix. Not Matryoshka — `dimensions` must be 0 or 1024.
- **embed-nomic-v2-moe**: nomic-ai/nomic-embed-text-v2-moe (Q8_0, 768 dim, 512 ctx). Client must prepend `search_query:` or `search_document:` to inputs.
- **embed-gemma2**: google/embeddinggemma-2, text only (ggml-org Q8_0 GGUF, 768 dim, 512 ctx). Client should use the card's task prompts: `task: search result | query: …` for queries and `title: … | text: …` for documents (`title: none` without a title).

Qwen3-Embedding-4B Q4_K_M is not in the catalogue: its Release embedding smoke peaked at 4411 MiB, above the host gate (the product peak gate, [uwp-constraints.md](uwp-constraints.md) §14b). `embed-bge-m3` and `embed-nomic-v2-moe` pass host Release smoke and the Series S contract check.
BGE-M3 (`embed-bge-m3`) and Nomic Embed Text v2 MoE (`embed-nomic-v2-moe`)
passed the Series S contract check. Their host retrieval quality was measured
on 2026-12-02; Series S throughput is not yet measured.
EmbeddingGemma 2 (`embed-gemma2`) passed a Series S console bench on 2026-12-02
(peak, host parity, a retrieval spot check, restarts), not yet the
`validate-api.sh embed` contract run.
[Catalogue status](model-matrix.md#g-embedding-api-catalogue-host-and-series-s-validated) owns
the current validation evidence.

**Ollama name aliases**: The API also accepts `bge-m3` and `nomic-embed-text-v2-moe`. The `qwen3-embedding:4b` alias is reserved for a future catalogue entry.

**Model swap**: Embedding requests share the single-slot `session_hub()` with chat. An embedding call that names a different model swaps the resident chat model out. The next chat turn will prefill cleanly (KV is cleared on swap).

**Dimensions**: `dimensions=0` (the default) returns the model's native width. The catalogue BGE-M3 API accepts only 0 or 1024; other widths return 400. Nomic v2 MoE accepts reduced widths from 1 through 768 and re-normalizes the retained prefix. This API width policy is distinct from the generic SDK normalization helper.

**Context limits**: Each model opens at its catalogue `n_ctx` (BGE-M3: 8192, Nomic MoE: 512). The `options.num_ctx` field cannot exceed that limit or go below 32. The effective input limit is the smaller of the context and the logical embedding batch
(default 2048 tokens): **BGE-M3 accepts at most 2048 tokens**, including tokenizer
special tokens, despite its 8192-token catalogue context; Nomic accepts at most 512.
A smaller `options.num_ctx` reduces this limit; an omitted value restores the
catalogue context after an earlier small-context request. Non-causal sequences
run in one physical microbatch. Inputs beyond
that limit are truncated when `truncate=true` (default), or rejected with 400 when
`truncate=false`.

Embedding models retain their own pooling behavior from GGUF metadata. The API does not inject task prefixes automatically: clients must prepend the appropriate instruction strings themselves. Models can be downloaded only from the built-in model list; full Ollama model-management parity is not implemented: `/api/show` reports
what [Ollama connection checks](api-models.md#ollama-connection-checks-apiversion-apishow)
lists, and `/api/create`, `/api/copy` and `/api/push` are not served.

## Rerank (`POST /v1/rerank`)

#558. A build serves it when `/health` reports `capabilities.rerank: true`
(builds with llama.cpp); a build without it answers 404 like any unknown path.
The model is a `/v1/models` id with `role: "rerank"` and
`capabilities.rerank: true`: a cross-encoder GGUF that llama.cpp scores with
rank pooling. The catalogue reranker is `rerank-bge-v2-m3` (BGE Reranker v2
m3, Q8_0, multilingual, pair limit 2048 tokens), measured on Series S
([model matrix](model-matrix.md#g4-rerank-catalogue-558)). Provision it with
`POST /api/pull`; the pull ends at the download.

The request and the reply follow the shape llama-server, Jina and Cohere
share, so their clients need no adapter:

| Field              | Rule                                                                                                           |
| ------------------ | -------------------------------------------------------------------------------------------------------------- |
| `model`            | Required. A `/v1/models` id with `role: "rerank"`.                                                             |
| `query`            | Required. A non-empty string.                                                                                  |
| `documents`        | Required. A non-empty array of non-empty strings, at most 128 (`kRerankMaxDocuments`). Objects are refused.    |
| `top_n`            | Optional positive integer: how many results to return. Absent or `null` returns every document.                |
| `return_documents` | Optional boolean, default `false`: each result echoes its document as `"document":{"text":…}`.                 |
| `truncate`         | Optional boolean, default `true`: a pair over the limit loses the end of its document. `false` makes it a 400. |

```json
{
  "object": "list",
  "model": "rerank-bge-v2-m3",
  "results": [
    { "index": 1, "relevance_score": 7.84 },
    { "index": 0, "relevance_score": -3.12 }
  ],
  "usage": { "prompt_tokens": 61, "total_tokens": 61 }
}
```

- **Order.** `results` is ordered by `relevance_score`, highest first; equal
  scores keep request order. `index` is the document's position in the request.
- **Score.** `relevance_score` is the model's **raw logit**, not a
  probability, exactly as llama-server returns it. Compare scores within one
  model; apply a sigmoid on the client for a 0–1 value
  (`FlagReranker(normalize=True)` does that). The raw value is what the host
  parity check compares, and a sigmoid hides differences among the irrelevant
  documents.
- **Pair layout.** Each document is scored with the query in one forward pass,
  laid out as llama-server lays it out from the GGUF's vocabulary flags:
  `[BOS] query [EOS] [SEP] document [EOS]`. For bge-reranker-v2-m3 that is
  `<s> query </s></s> document </s>`, the reference tokenizer's pair encoding
  (`include/xllama/rerank.h`).
- **Pair limit.** A pair must fit in one physical micro-batch, because the
  model is non-causal: at most the smaller of the model's `n_ctx` and the
  logical batch (2048 tokens), special tokens included. With `truncate: true`
  the end of the document is dropped and the closing special kept; the query
  is never cut. A query that leaves no room for one document token is a 400
  either way.
- **Usage.** `prompt_tokens` counts every token scored, special tokens
  included.

Errors use the OpenAI envelope, as transcription does:

| Status | Body                                      | When                                                                                                                   |
| ------ | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| 400    | `code: invalid_value`, `param`: the field | Not a JSON object; a missing or empty `model` or `query`; a bad `documents`, `top_n`, `return_documents` or `truncate` |
| 400    | `code: invalid_value`, `param: documents` | A pair over the limit with `truncate: false`, or a query too long for one document token                               |
| 400    | message naming the route, `param: model`  | The model is downloaded but its catalogue role is not `rerank`                                                         |
| 400    | memory refusal, as for chat               | The reranker does not fit in memory even with the chat model released                                                  |
| 404    | message only, as for chat                 | The model is not downloaded                                                                                            |
| 503    | message `busy`, as for chat               | The compute permit is held ([Concurrency](api-endpoint.md#concurrency))                                                |

**A rerank is a transient job.** Each request loads the reranker, scores the
pairs and frees it; nothing stays resident. It loads beside the resident chat
model when the catalogue `headroom_mb` of the reranker fits under the App
memory limit, and otherwise releases the chat model first, as a transcription
does (`include/xllama/transient_job.h`). An entry without `headroom_mb`
always releases it. `/api/pull` of a reranker ends at the download. Like
embeddings, documents cross the LAN as plain HTTP.

```bash
curl -s http://<ip-xbox>:11434/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"model":"rerank-bge-v2-m3","query":"what is a giant panda?","documents":["The giant panda is a bear endemic to China.","Pandas is a Python library."],"top_n":1}'
```
