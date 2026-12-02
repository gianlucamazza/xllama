# EmbeddingGemma 2 on Series S: console bench (#522)

This is the console rung of the ladder in [`docs/architecture.md`](../../../docs/architecture.md): host smoke, then console bench, then manifest. It comes after the host retrieval eval [`2026-12-02-embedding-retrieval`](../2026-12-02-embedding-retrieval/README.md). The criteria were posted on #522 before any console run: [preregistration](https://github.com/gianlucamazza/xllama/issues/522#issuecomment-7357967502). Result: [receipt](https://github.com/gianlucamazza/xllama/issues/522#issuecomment-7358765756).

| Item         | Value                                                                                                                                                                                                                                              |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Package      | `GianlucaMazza.xllama_1.12.0.3583_x64__pj67f1fcj4n14` (installed build, no install in the slot); `/health` reports llama.cpp `8642541` and `capabilities.embeddings: true`. App memory limit 5120 MiB                                              |
| Model        | `ggml-org/embeddinggemma-2-GGUF` at `6ea3e3a309d12a4779cfda98b8c19800d2d5da71`, `embeddinggemma-2-Q8_0.gguf`, 309,855,456 B, sha256 `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135`. Apache-2.0, ungated                        |
| Provisioning | `/api/pull` reads only the bundled manifest, so the hash-checked file was uploaded to `models\embed-gemma2` under a LocalState override ([`override-manifest.json`](override-manifest.json): role `embedding`, `n_ctx` 512) with nothing preloaded |
| Host side    | llama-server v0.8.0 `8642541b`, `--embedding -c 512 -b 512 -ub 512 -np 1 --load-mode none`, `-t 4`, the same flags as the host retrieval receipts                                                                                                  |
| Date         | 2026-12-02, about 7 minutes of console time for the measured part (21:58–22:04 local), plus the owner-state checks before and after                                                                                                                |

## Results against the preregistered criteria

| #   | Criterion                                                                                                       | Result                                                                                                                                                               |
| --- | --------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Peak WorkingSet with the embedding model alone ≤ 3584 MiB (uwp-constraints §14b)                                | **PASS**: 550 MiB (private 478 MiB), the maximum of every 1 s WDP sample in the slot ([`samples.tsv`](samples.tsv))                                                  |
| 2   | Throughput, `/api/embed` server time, median of 5 after a warm-up (reported only)                               | 127-token input: 2.69 vectors/s, 342 tokens/s. 484-token input: 0.66 vectors/s, 318 tokens/s. Batches of 8: the same per vector ([`throughput.tsv`](throughput.tsv)) |
| 3   | Parity: 10 fixed texts, console `/v1/embeddings` against host vectors, cosine ≥ 0.999 each                      | **PASS**: cosine 0.99981–0.99996, 768 dimensions, unit norm, token counts equal to the host's ([`check-parity.json`](check-parity.json))                             |
| 4   | Belebele-ita, 50 questions over all 488 passages: top-1 equal to the host on ≥ 49/50, mean top-10 overlap ≥ 0.9 | **PASS**: top-1 50/50, mean top-10 overlap 0.984 (7 queries below 1.0, minimum 0.8) ([`check-belebele.json`](check-belebele.json))                                   |
| 5   | Two restarts, each with `/health` 200, the capability, the model listed and parity text 0 ≥ 0.999; no new dump  | **PASS**: cosine 0.99994 after each restart; the dump list is unchanged ([`dumps-summary.txt`](dumps-summary.txt))                                                   |

Every request returned 200. The walk and the owner-file sha256 set were identical before and after, the override and the model folder were removed, LocalState was restored, and the final `/health` was 200 ([`localstate-summary.txt`](localstate-summary.txt)).

The first attempt ([`slot-attempt1.log`](slot-attempt1.log)) stopped at the script's own precondition before measuring anything. It looked for an 8-character llama.cpp hash, while `/health` reports the 7-character `8642541`. `runtime_ok` in [`slot_helpers.py`](slot_helpers.py) was fixed, and the run above is the second attempt.

## Files

- [`slot.sh`](slot.sh), [`slot_helpers.py`](slot_helpers.py), [`walk.py`](walk.py): the slot, as run. Its owner-state, restore and cleanup steps follow the #1111 rerank slot.
- [`build_fixture.py`](build_fixture.py): builds the host reference from the pinned llama-server and the Belebele file pinned in `bench/eval/embedding-retrieval.json`.
- [`fixture-reference.json`](fixture-reference.json): that reference without dataset text. It holds the parity texts and host vectors, the throughput texts, the Belebele ids and the host top-10. `source_fixture_sha256` names the full fixture the slot used.
- `check-*.json`, [`throughput.tsv`](throughput.tsv), [`samples.tsv`](samples.tsv), `health-*.json`, [`model-dir.json`](model-dir.json), [`slot.log`](slot.log): the slot's outputs.
- [`responses/`](responses/): the console `/v1/embeddings` responses for the parity texts and the two restart checks. The passage and query vectors (about 11 MB) are not committed; [`check-belebele.json`](check-belebele.json) keeps each query's top-1 and overlap.
- [`SHA256SUMS`](SHA256SUMS).

The raw Device Portal dump list and the LocalState walks name other packages and the owner's chats. They stay outside the repository; the two summaries state what was compared.
