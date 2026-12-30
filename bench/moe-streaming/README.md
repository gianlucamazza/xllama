# MoE contribution review and parity preparation

This directory supports maintainer review of the existing contributor code. It does not enable MoE streaming in xLlama. The [readiness report](../../docs/research/moe-upstream-readiness.md) maps the source, completed checks and remaining gates; [#482](https://github.com/gianlucamazza/xllama/pull/482) contains the proposed integration sequence.

## Upstream portable candidate

Run the registered `test_moe_expert_cache.cpp` cases through the Linux test preset. These exercise the upstream implementation directly. They do not require fork source or a model.

## Historical independent cache check

The following records the November 16 procedure and its limitations. The November 24 program requires clean-room development. Use the registered upstream tests for the current candidate.

`cache-contract.cpp` exercises the contributor's real cache header with a deterministic in-memory Reader. It checks payloads and actual read offsets, including pinned leases, short/throwing/over-reported reads, LRU eviction, budgets and mixed quant layouts. It is a standalone review harness, not a shipping test or a model-math test.

Use a local checkout of `vetax-by/xllama` at `61bf63ad541510a03a36993e60ec204f98bc0b3e` and a local llama.cpp checkout at `d81235049384534c167caea52b85a694f6103d14`. No model is needed. The commands below create only an extracted review header in a temporary directory; do not apply these patches to the shipping submodule.

```bash
moe_repo="$PWD"
moe_fork=/absolute/path/to/contributor-checkout
moe_llama=/absolute/path/to/pinned-llama-checkout
moe_review="$(mktemp -d)"
python3 - "$moe_fork" "$moe_llama" "$moe_review" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
fork, llama, review = map(Path, sys.argv[1:])
def head(path):
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
assert head(fork) == '61bf63ad541510a03a36993e60ec204f98bc0b3e'
assert head(llama) == 'd81235049384534c167caea52b85a694f6103d14'
lock_bytes = (fork/'ua50/PATCH-LOCK.json').read_bytes()
assert hashlib.sha256(lock_bytes).hexdigest() == '921fc2a5d9724fc28851146266fc67b7627e54a45c8a10775f30c52eb2a20ebe'
for item in json.loads(lock_bytes)['patches']:
    raw = (fork/'ua50'/item['file']).read_bytes()
    assert len(raw) == item['bytes'] and hashlib.sha256(raw).hexdigest() == item['sha256']
text = (fork/'ua50/patch/runtime-llama.patch').read_text()
section = text.split('+++ b/src/ua50/expert_cache.h\n', 1)[1].split('--- /dev/null', 1)[0]
target = review/'src/ua50/expert_cache.h'
target.parent.mkdir(parents=True)
target.write_text('\n'.join(line[1:] for line in section.splitlines() if line.startswith('+'))+'\n')
subprocess.run(['git', 'apply', '--include=src/ua50/expert_cache.h', str((fork/'ua50/patch/cache-ab-llama.patch').resolve())], cwd=review, check=True)
assert hashlib.sha256(target.read_bytes()).hexdigest() == 'a5187e1e42a2f135e67702f6f2c50472f1f327bb0fcde4d3cd04339c85236daf'
assert hashlib.sha256((llama/'ggml/src/ggml-common.h').read_bytes()).hexdigest() == '0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c'
PY
g++ -std=c++17 -Wall -Wextra -Werror \
  -fsanitize=address,undefined -fno-omit-frame-pointer -g \
  -I "$moe_review/src/ua50" -I "$moe_llama/ggml/src" \
  "$moe_repo/bench/moe-streaming/cache-contract.cpp" \
  -o "$moe_review/cache-contract"
ASAN_OPTIONS=detect_leaks=0 "$moe_review/cache-contract"
```

Expected: eight groups pass and exit status is zero. Leak checking was disabled in the recorded cloud run because LeakSanitizer refuses the traced environment. ASan and UBSan instrumentation remained enabled. This result does not prove absence of leaks. On a compatible host, also run with leak detection enabled.

The recorded sensitivity control removed only the extracted header's short-read refusal and rebuilt the harness. It exited 1 at `short_read: expected refusal`, proving that the short-read check rejects that deliberate defect. The contributor checkout was not modified.

## Replay the recorded fixed-slot cache

The two [24B console profiles](../../docs/research/evidence/2026-11-16-moe-24b-console/README.md) contain independently captured requests from the same workload. To replay them from an empty LRU cache on a host:

```bash
python3 scripts/replay-moe-cache.py docs/research/evidence/2026-11-16-moe-24b-console
python3 -m unittest tests/test_replay_moe_cache.py tests/test_moe_cache_policies.py
```

The reader supports the contributor's `UA50TRC1` binary format at the project's [archived package source](https://github.com/gianlucamazza/xllama/blob/75fe271ecb695e05288292aa6f2ee056b5beae56/patches/0005-ua50-cache-ab-llama.patch); `scripts/moe_trace.py` holds its layout. Use the version-controlled `result.json` as the trusted receipt. Exit 0 requires matching output and trace SHA-256 digests, checkpoint identity, complete frames and identical ordered slice requests and lengths across profiles. The script compares reconstructed requests, hits, evictions and logical Reader bytes with the binary footer and the output counters, and the cumulative hits and misses with every frame record. Exit 2 rejects incomplete or inconsistent inputs, including the [partial 8B captures](../../docs/research/evidence/2026-11-16-moe-8b-console/README.md). Add `--json` for a machine-readable report.

The replay counts demand requests for each recorded slot capacity. Add `--reader-timing` to attribute the original synchronous Reader measurements to the prompt and the remainder of the same generation. It checks the one-worker CPU mode, bound token IDs, non-overlapping native frames, cumulative Reader/acquire times, footer and common workload. The trace keeps cumulative Reader time per frame, not per read, so the only latency it reports is the percentiles of each frame's mean Reader time per miss. The [archived timing breakdown](../../docs/research/evidence/2026-11-16-moe-24b-console/README.md#where-the-single-cpu-worker-spent-time) uses application clocks. Lease intervals, physical I/O, performance on held-out routes and timings of a new runtime require additional measurement.

## Offline replacement policies

After both arms pass, `--slots N`, `--byte-budget BYTES` (both repeatable) or `--sweep` replay the verified route through the policies of `scripts/moe_cache_policies.py`: `lru`, `lfu-decay`, `arc`, `w-tinylfu`, `role-lru` and `belady`. `--policy` restricts the set. Each row reports request and byte hit rates, requested and missed logical bytes per token, evictions, and two bounds. The module docstring defines each policy and its parameters.

```bash
python3 scripts/replay-moe-cache.py docs/research/evidence/2026-11-16-moe-24b-console --sweep --json
```

- Every miss is admitted, as the runtime reads every miss into a slot. On slots, `lru` is bit-exact with `include/xllama/moe_expert_cache.h`; the replay's own counter check uses it.
- `--leases` mirrors pinned slots: a leased key is never a victim, and a budget where every candidate is leased is reported as refused, like the runtime's "all expert slots are leased". The default 0 is the recorded fork provider, which released its single lease before each acquire. `frame` keeps every earlier request of a frame leased, as a native hook holding leases until graph drain would.
- A byte budget charges each slice its length. The runtime has no such mode: it sizes every slot for the largest slice, and `runtime_fixed_slots_at_budget` gives that slot count.
- `belady` is the exact optimum only on slots without leases. On bytes it is a furthest-next-use heuristic that other policies can beat. `request_hit_upper_bound` (Belady at the largest slice count the budget can hold, without leases) and `hit_bytes_upper_bound` (compulsory misses only) are true bounds.
- One archived route is one workload. A2 and B512 share it, so there is no held-out set. Results bound policy headroom on that route; they do not select a runtime policy or predict tokens per second.

## Route trace v2

`xllama-moe-route-trace-v2` is the self-describing JSON form of one complete capture (M3.1). `scripts/moe_trace.py` converts a complete v1 trace (`v1_to_v2`) and validates a document (`v2_frames`); `--write-v2 DIR` writes each verified arm. A native v2 writer belongs to the #480 integration.

| Field                | Meaning                                                                                                                                               |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema`, `complete` | `xllama-moe-route-trace-v2`; only a complete capture is a v2 document                                                                                 |
| `source`             | Original format, version, file SHA-256 and that format's route digest                                                                                 |
| `model.sha256`       | Checkpoint identity                                                                                                                                   |
| `bounds`             | `max_frames`, `max_requests` the writer allocated; a document may not exceed them                                                                     |
| `recorded_cache`     | Policy and slot count of the capture, and its recorded counters                                                                                       |
| `roles[]`            | `role` (0..n-1), `layer`, `tensor`, `slice_bytes`. v1 records only the slice length, so a converted trace has null `layer` and `tensor`               |
| `frames[]`           | One per fed token: `phase` (`prefill`, `decode` or `unknown` when the prompt length is not supplied) and ordered `requests` as `[role, expert]` pairs |
| `frames[].recorded`  | Optional frame clocks and per-frame deltas of acquire time, Reader time, hits and misses                                                              |
| `route_sha256`       | SHA-256 of the compact JSON of `[[slice_bytes...], [requests per frame...]]`                                                                          |

A v2 document carries no prompt text, token IDs or token fingerprints. The prompt length is the only workload detail used, and only to label phases.

## Prepared numerical campaign

[The original 24B preparation](parity-preparation.json) binds four prompt files, the checkpoint identity and a strict same-source/same-kernel comparison diagnostic. It is explicitly **not executable yet**: rendered token IDs, resident-derived continuation IDs, a prepared build receipt and an upstream candidate identity are absent. Nulls are missing prerequisites, not wildcard bindings. The [frozen 24B declaration](parity-preparation-24b-v080.json) has its own [verified result](../../docs/research/evidence/2026-12-28-moe-24b-host-parity/README.md). The [four-worker follow-up](../../docs/research/evidence/2026-12-30-moe-four-worker-parity/README.md) records independent declarations for both models.

On a host with enough resident-model RAM:

1. Verify the checkpoint bytes and hash, template and prepared source receipt. Confirm identical CPU kernels, nonfused execution, no repacking and the declared thread count in both arms (one for the original profile). If that equivalence cannot be established, do not run this declaration as a parity gate.
2. Render each prompt using the actual pinned template and tokenizer. Save exact IDs with one tokenizer-owned BOS. Refuse a prompt above the declared token limit; never silently truncate it.
3. Use the resident reference to obtain a fixed continuation of at least nine tokens, retaining EOS as data if encountered. Freeze the exact token sequence and prefill/decode row positions before running either streamed cache configuration. Export the complete vocabulary row at the end of prefill and after feeding 1, 2, 3, 5 and 9 continuation tokens. The 24B declaration stores the decode positions as zero-based indices into the continuation, so index 0 means the row after feeding its first token. Do not compare independently sampled sequences.
4. Close the resident owner, then run both streamed arms on the same frozen sequence. Bind model/tokenizer/vocabulary hashes and exact token positions in the dump sidecars and campaign receipt; the current comparator does not enforce every one of those provenance fields automatically.
5. Run the existing comparator for every pair of full rows:

```bash
python3 scripts/compare-logits.py reference.bin streamed.bin \
  --max-abs-diff 0 --nmse 0 --top-k 10 --top-k-min 1
```

This strict diagnostic requires zero numeric difference and identical top-token/top-10 sets. A mismatch fails this diagnostic; it is not automatically a model-quality finding. A different floating-point comparison protocol needs a separately reviewed declaration before new candidate measurements. Do not relax the declaration to rewrite a failed result.

Existing comparator tests and synthetic equal/different-row controls were run during preparation. They validate the comparison tool, not MoE model parity. Runtime export/wiring and full-checkpoint parity remain PR 2 work.

## Preparing the first verifier-compatible 24B declaration

M2.4 uses the existing [unbound 24B preparation](parity-preparation.json), not
a copy of the 8B token IDs, tokenizer or row hashes. The preparation remains
unchanged. The contributor's
[two-send, 511-slot Linux comparison](https://github.com/gianlucamazza/xllama/issues/480#issuecomment-8146114411)
is useful complementary evidence; its file-backed full CPU control, sequence,
cache capacity and prefill positions are not this campaign.

Run on a suitably provisioned x86-64 Linux host. The full reference loads the
checkpoint without mmap or lazy weights, so verify sufficient RAM for both
weights and inference. Set `MODEL` to the exact pinned GGUF and `OUT` to a
fresh directory outside Git. Verify the original checkpoint bytes and SHA-256,
template, four prompt hashes, prepared source and build before inference.
Install the existing numeric/GGUF test requirements (NumPy and gguf-py).

```bash
CANDIDATE=$(git rev-parse HEAD)
scripts/apply-moe-patches.sh
cmake --preset linux-moe
cmake --build build/linux-moe --target moe-resident-reference moe-streamed-capture -j4
export GGML_CPU_DISABLE_FUSION=1
build/linux-moe/bin/moe-resident-reference "$MODEL" "$OUT/resident" \
  bench/moe-streaming/prompts/{greeting-ru,arithmetic-it,code-en,prose-it}.txt
DECL=bench/moe-streaming/parity-preparation-24b-v080.json # committed; another candidate or pin takes a new name
python3 scripts/moe-parity-campaign.py freeze bench/moe-streaming/parity-preparation.json \
  --checkpoint "$MODEL" --resident "$OUT/resident" --build build/linux-moe \
  --candidate "$CANDIDATE" --output "$DECL"
python3 scripts/verify-moe-parity.py "$DECL" "$OUT/resident" --reference-only
```

The `freeze` command accepts only an unbound preparation. It checks the
checkpoint and prompt bindings, takes IDs and complete-row hashes from the
actual resident export, binds the prepared source and library hashes, and
uses the existing verifier to preflight all 24 rows before writing a new
declaration. It refuses an export whose rendered prompt does not contain the prepared
prompt, and it refuses to overwrite an existing declaration.

Both tools record the files they read: `moe-resident-reference` writes
`inputs.json` (size and SHA-256 of the model file, SHA-256 of each prompt
file) and `moe-streamed-capture` adds the model file to `stream.json`.
`freeze`, `declare` and `seal` compare those records with the declaration's
checkpoint and prompt pins and stop on a difference, and on an export that
lacks them. The record is the tool's own statement: it rules out a mixed-up
file, not a modified tool, which the source and binary hashes in the
declaration cover. The two declarations committed for v0.8.0 were made before
the tools wrote these records; their evidence stands as recorded and is not
re-sealed. A successful
reference preflight proves consistency of the supplied export and declaration,
not that the recorded exporter invocation or kernel dispatch was independently
attested. Keep the actual command, successful exit, build and source receipts
with the raw files. The number of executions is not inferred from exported
rows.

Review and commit the new declaration **before** either streamed run. Use the
same verified model and CPU build with the already existing two-cache harness:

```bash
build/linux-moe/bin/moe-streamed-capture "$MODEL" "$OUT/resident" "$OUT/cache-2" 2
build/linux-moe/bin/moe-streamed-capture "$MODEL" "$OUT/resident" "$OUT/cache-512" 512
python3 scripts/moe-parity-campaign.py seal "$DECL" \
  --resident "$OUT/resident" --build build/linux-moe --checkpoint "$MODEL" \
  --candidate "$CANDIDATE" --streamed-2 "$OUT/cache-2" --streamed-512 "$OUT/cache-512" \
  --kernel-review "reference to the CPU kernel equivalence review" --output "$OUT/sealed"
python3 scripts/verify-moe-parity.py "$DECL" "$OUT/resident" \
  --streamed-2 "$OUT/cache-2" --streamed-512 "$OUT/cache-512" \
  --receipt "$OUT/sealed/receipt.json"
```

Keep the reviewed compiled source commit as `--candidate` after the declaration
commit; do not substitute the later documentation-only commit. Retain all failed and invalid-input results.
Zero error across all 48 required pairs completes this strict numerical
diagnostic only; separate native worker/ownership, Windows and console
acceptance remains with [#480](https://github.com/gianlucamazza/xllama/issues/480)
and [#481](https://github.com/gianlucamazza/xllama/issues/481). GPU and
cache policy are independent gates.

## Reproducing the 8B resident reference

The [8B declaration](parity-preparation-8b.json) records a resident-only CPU export from the complete checkpoint. It binds the input and output hashes, frozen token IDs, model settings and build receipt. Its candidate identity stays empty: it is the reference that later declarations are checked against.

From the repository root, use the pinned llama.cpp submodule and a host with enough RAM for the full GGUF and inference workspace. Download the exact [checkpoint revision](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/tree/49c14831707011e64d70b2ebd8462ba08d608434), then verify the size and SHA-256 against the declaration before running.

```bash
cmake --preset linux-test
cmake --build build/linux-test --target llama-common -j4
moe_libs="$PWD/build/linux-test/bin"
moe_output="$PWD/build/moe-reference"
mkdir -p "$moe_output"
g++ -std=c++17 -g -O2 -Wall -Wextra -Werror -I include \
  -isystem llama.cpp/include -isystem llama.cpp/ggml/include \
  -isystem llama.cpp/common -isystem llama.cpp/vendor \
  bench/moe-streaming/resident-reference.cpp -L "$moe_libs" \
  -Wl,-rpath,"$moe_libs" -lllama-common -lllama -lggml \
  -o "$moe_output/resident-reference"
GGML_CPU_DISABLE_FUSION=1 "$moe_output/resident-reference" \
  /absolute/path/to/LFM2.5-8B-A1B-Q4_K_M.gguf "$moe_output/8b" \
  bench/moe-streaming/prompts/{greeting-ru,arithmetic-it,code-en,prose-it}.txt
```

Use a fresh output directory for each run and retain it only after a successful exit. Each case contains the rendered text, token IDs and one complete little-endian float32 vocabulary row per declared step on the x86-64 host. Step zero is the end of prefill. Later steps count continuation IDs already fed to the context. The raw files stay outside version control. For each case, compare the token IDs and SHA-256 hashes with the declaration before using a regenerated reference for candidate evaluation. Bind streamed rows to the tokenizer and vocabulary using the hash rules in the declaration.

## Running the 8B campaign

Both capture tools default to one CPU thread. To repeat a bound campaign with four, export `XLLAMA_MOE_THREADS=4` before **both** captures, use the matching checkpoint's bound declaration as input and pass `--threads 4` to `declare`. The tools check the decode and batch thread counts on the context. Keep `--candidate` fixed to the build commit for both `declare` and `seal`. A missing or mismatched thread count in any new capture invalidates the run. Older sealed evidence remains independently verifiable.

A new llama.cpp pin or candidate needs its own declaration. Commit it before any streamed run. The [declaration for the v0.8.0 pin](parity-preparation-8b-v080.json) and its [result](../../docs/research/evidence/2026-12-22-moe-8b-host-parity/README.md) were made this way:

```bash
scripts/apply-moe-patches.sh
cmake --preset linux-moe
cmake --build build/linux-moe --target moe-resident-reference moe-streamed-capture -j4
export GGML_CPU_DISABLE_FUSION=1
build/linux-moe/bin/moe-resident-reference MODEL.gguf OUT/resident \
  bench/moe-streaming/prompts/{greeting-ru,arithmetic-it,code-en,prose-it}.txt
python3 scripts/moe-parity-campaign.py declare bench/moe-streaming/parity-preparation-8b.json \
  --resident OUT/resident --build build/linux-moe --output NEW-DECLARATION.json
git add NEW-DECLARATION.json && git commit
build/linux-moe/bin/moe-streamed-capture MODEL.gguf OUT/resident OUT/cache-2 2
build/linux-moe/bin/moe-streamed-capture MODEL.gguf OUT/resident OUT/cache-512 512
python3 scripts/moe-parity-campaign.py seal NEW-DECLARATION.json \
  --resident OUT/resident --build build/linux-moe --checkpoint MODEL.gguf \
  --streamed-2 OUT/cache-2 --streamed-512 OUT/cache-512 \
  --kernel-review "reference to the kernel review" --output OUT/sealed
```

`declare` refuses a prompt or token that differs from the earlier declaration. `seal` writes the sidecars from what each capture recorded, not from the declaration, so the verifier below still compares two independent sources.

## Verifying the 8B reference and streamed parity

Use Python with NumPy. Keep the row directories unchanged after capture.
The verifier reads the resident export directly.

```bash
python3 scripts/verify-moe-parity.py bench/moe-streaming/parity-preparation-8b.json \
  /path/to/resident --reference-only
```

The verifier checks `chat-template.jinja`, each case's `rendered.txt` and
`tokens.json`, and every `<case>/row-<step>.bin` against the declaration.
`REFERENCE_VERIFIED` certifies the resident inputs only.

Once the native CPU candidate and both cache captures are available:

```bash
python3 scripts/verify-moe-parity.py bench/moe-streaming/parity-preparation-8b.json \
  /path/to/resident --streamed-2 /path/to/cache-2 --streamed-512 /path/to/cache-512 \
  --receipt /path/to/receipt.json
```

Each streamed row requires a sibling `row-<step>.bin.json` sidecar with
`checkpoint_sha256`, `template_sha256`, `tokenizer_sha256`, `vocab_sha256`,
`vocab_size`, the rendered `prompt`, `prompt_token_ids`, and
`fed_continuation_token_ids` for the first _step_ continuation IDs (empty at
prefill). It also carries `candidate_commit`, integer `cache_slots`,
`build_sha256` and `row_sha256`. The receipt is a JSON object with:

- `schema` set to `xllama-moe-parity-receipt-v1`.
- `declaration_sha256` set to the digest of the declaration file as used for the run.
- `candidate_commit` set to the full native CPU candidate SHA.
- `cpu_kernel_review` set to the reference to the review of kernel equivalence.
- `cpu_settings` with the actual shared `platform`, `cpu`, `compiler`, `cmake`
  and `environment` from the resident build record, plus `threads`, `context`,
  `n_batch` and `n_ubatch` from execution and `repacking` and `flash_attention`
  both set to false. The verifier checks the recorded settings. The review
  must establish that the candidate dispatches the same kernels.
- `streamed_build_sha256` mapping the keys `"2"` and `"512"` to the SHA-256 of
  the actual streamed build artifacts or their build receipts. Use the same
  digest in the corresponding per-row sidecars. A shared binary can have the same digest in both profiles.

Treat the receipt as a maintainer attestation. Review the source and build artifacts before signing off on kernel equivalence. The verifier checks consistency between that receipt, the declaration and the row sidecars.

The verifier checks all inputs before comparing the 48 pairs with the declared
thresholds. For a valid CLI invocation, the JSON report on stdout lists outcomes
in cache, case and step order, along with the receipt and streamed build hashes.
It reports `max_abs_diff`, `nmse`, `top1_match` and `top_k_overlap` for each
pair. A zero reference has NMSE zero for an identical row. For any nonzero
candidate against a zero reference, the report uses JSON `null` for NMSE and
marks the pair `FAIL`. Exit 0 means the requested check passed, 1 means
numerical divergence, and 2 means invalid input or provenance. Keep the report
with the candidate receipt and raw captures. After shared metadata and receipt
validation, row preflight records every missing or invalid row or sidecar in
`row_errors` with its arm, case, step and cause. Any row error withholds all
numerical comparisons. Numerical divergence with valid inputs still reports
every pair, including every failed row.
