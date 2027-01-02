# UWP Constraints

> **SSOT for UWP/AppContainer constraints** (numbered §1–§15, plus §5b–§5f on DirectML and CPU threading, §7a on fp32 denormals): the measured GPU
> budget (3801 MB), the heap ceiling and product peak gate (§14), the per-SKU hardware capability matrix (§15), the 2 GB per-file limit, disk budget, no-mmap, `887A0036`,
> `weakly_canonical`, thread cap, and the DirectML low-bit GEMM analysis. Other
> docs link to a `§n` here rather than restating these.

Platform limitations relevant to running LLM inference on Xbox Series S consoles in Developer Mode, and how xllama addresses each one. Supported on Series S and Series X. The project measures on Series S. Repairs and Series X results contributed by Eidon Labs Inc (Joshua Henne and Aletheia).

## 1. No POSIX `mmap`

**Problem**: `mmap()` is unavailable in the UWP sandbox.

**Status**: Not an issue for the ORT GenAI path — ORT loads the model internally using Win32 file APIs compatible with UWP. For the GGUF/llama.cpp path the `patches/0001` guards disable the desktop-only `_WIN32` mmap on the AppContainer, so GGUF weights are read into the heap (buffered). Enabling an AppContainer mmap via `CreateFileMappingFromApp`/`MapViewOfFileFromApp` was **tried and reverted (2026-07-14): no benefit**. ⚠️ The original attribution — "load is dominated by the AVX2 tensor repack" — predates PR #155: the repack path was dead code on Series S at the time, and actually enabling it made loads _faster_ (lfm25 1645→1284 ms, `phase13-repack-{before,after}.csv`). The mmap conclusion (no benefit) stands on its own measurement; the mechanism claim does not.

**ORT external data is file-mapped under the AppContainer (measured 2026-12-02, #893).** ORT 1.24.4 maps `.onnx.data` with `CreateFileMappingW` + `MapViewOfFile` and falls back to a buffered read only when mapping fails (§8). On Series S (1.12.0.3539) the mapping succeeds from `LocalState\models`: with the model resident, Device Portal's `PrivateWorkingSet` falls by more than the token-embedding table and the shareable part of the working set (`WorkingSetSize − PrivateWorkingSet`) rises, which a buffered read could not produce.

| Entry (`Gather` table)            | Private WS, merged → external | Non-private WS, merged → external |
| --------------------------------- | ----------------------------- | --------------------------------- |
| `smollm2-360m-cpu-int4` (180 MiB) | 538 → 308 MiB (−230)          | 77 → 121 MiB                      |
| `smollm2-1.7b-cpu-int4` (384 MiB) | 1876 → 1460 MiB (−415)        | 77 → 102 MiB                      |
| `whisper-base-cpu-fp32` (101 MiB) | 631 → 519 MiB (−111)          | 35 → 43 MiB                       |

SmolLM2 figures are medians over an idle window with the model resident through the LAN API; Whisper's are the probe sample with the highest private working set. Only `smollm2-360m-cpu-int4` ships external data: the 1.7B peak did not fall and Whisper loaded 3.2× slower (§8). Evidence: `bench/results/2026-12-02-ort-external-data-893/`.

## 2. Sandboxed Filesystem

**Problem**: UWP apps can only read/write their `LocalFolder` (`ApplicationData::Current::LocalFolder`) and locations explicitly granted by the user. Arbitrary path access (e.g. `C:\Users\...`) is denied.

**Workaround**: No model ships in the MSIX (`check-coherence.py` and `scripts/msix_sbom.py` refuse model files in the package). Every model is downloaded into `LocalState\models\` when the user chooses it (or provisioned there via Device Portal or USB in Developer Mode), and `resolve_model_path` (`src/bridge/path_utils.cpp`) reads it from there. Writes (log, bench CSV) land in the same writable sandbox. Device Portal is used for one-off file transfers in dev.

## 3. No `dlopen` / Dynamic Backend Loading

**Problem**: UWP does not allow loading unsigned DLLs at runtime.

**Workaround**: ORT GenAI and its dependencies (`onnxruntime-genai.dll`, `onnxruntime.dll`, `DirectML.dll`) are NuGet packages restored at build time and included in the MSIX as **app-local** DLLs with `<DeploymentContent>true</DeploymentContent>`. No system-wide DLL loading. Which backends are compiled in is a build-time choice (`XLLAMA_USE_ORT` / `XLLAMA_USE_LLAMA`): the `default` and `llamacpp` variants link a single backend, while the shipping **`unified`** build links both and dispatches **per model at runtime** (`Backend::Auto` → `model_uses_llama_backend()`: `*.gguf` → llama.cpp, else ORT GenAI). See `docs/architecture.md`.

## 4. No JIT Compilation

**Problem**: UWP blocks `VirtualAlloc` with `PAGE_EXECUTE_*`, preventing JIT-compiled kernels.

**Impact**: Minimal. GGML and ORT GenAI kernels are pre-compiled C/C++. Only ggml-jit (experimental, unused here) is affected.

## 5. DirectML: Works on GPU (Headless) but Loses to CPU on Small Models

**Background — pool estimate corrected (2026-07-07)**: the GPU budget measured
in-app (`QueryVideoMemoryInfo(LOCAL).Budget`) is **3801 MB** (package designated Game — verified 2026-07-08, see §5) on
Series S — the earlier "~768 MB pool" was a coarse inference from the
Phi-3.5-mini OOM bracketing and is superseded. Disk was then the operative
sizing constraint, but the Developer Mode allocation was raised to **90 GB** on
2026-07-08 (§9, superseded note) — the binding limits now are the **2 GB ONNX
protobuf / per-file ceiling** (§8; §9 caveat) and the RAM/GPU budget.

**Effect on DirectML EP**: with a DML model variant and the headless path
(§7), the EP loads and executes on the GPU. Very large models can still OOM
(`0xC0000005`, null-deref in the DML allocator).

DirectML EP test results (Series S):

| Model        | Variant              | On-disk | Result                                                                                              |
| ------------ | -------------------- | ------- | --------------------------------------------------------------------------------------------------- |
| Phi-3.5-mini | GPU INT4 AWQ         | ~2.2 GB | GPU OOM (`0xC0000005`), v0.3.1 (2026-05-23)                                                         |
| SmolLM2-360M | INT4 CPU, DML config | 403 MB  | v0.3.1: silent CPU fallback (71.7 tok/s); v0.3.4: DML fused node fails (`80070057`, CPU-int4 graph) |
| SmolLM2-360M | INT4 **DML build**   | 285 MB  | ✅ **GPU execution, decode completes — 8.8 tok/s** (v0.3.4 headless, 2026-07-07)                    |

**Interpretation note** (updated 2026-07-07, evening): settled — **the DML EP
executes on the GPU** when the process is D3D12-clean. In headless bench mode
(v0.3.4, no XAML compositor) the profiled run yields **`VERDICT: GPU`** (fused
DML node on `DmlExecutionProvider`, 96% of kernel time) with 411 MB of weights
resident on the GPU (`gpu-mem post-load`). The earlier `887A0036` init failure
was the Agility-factory vs XAML-compositor device conflict (§7). Exp 1's
"~71 tok/s ≈ CPU baseline" was a silent CPU fallback on a pre-614 OS.

**Hardware utilization matrix** (2026-07-07, v0.3.6 with separate
prefill/decode timing; SmolLM2-360M, 2 runs each, median-ish first run shown):

| Variant  | prefill 285 tok | prefill ~1050 tok | decode (short ctx) | decode (long ctx) |
| -------- | --------------- | ----------------- | ------------------ | ----------------- |
| CPU int4 | **220 tok/s**   | 198 tok/s         | **68.0 tok/s**     | **50.9 tok/s**    |
| GPU int4 | 152 tok/s       | 334 tok/s         | 8.8 tok/s          | 8.3 tok/s         |
| GPU fp16 | 169 tok/s       | **354 tok/s**     | 46.8 tok/s         | 36.5 tok/s        |

Readings:

1. **Prefill: the GPU scales with batch size, the CPU does not.** ⚠️ The
   crossover claim that used to sit here — "between ~285 and ~1050 prompt
   tokens" — was an interpolation across the only two prompt lengths ever
   measured, on the pre-#91 asset that `dml_text_model_ok()` now excludes. A
   proper sweep of the shipping `-v2` asset (2026-07-21,
   `bench/results/phase12-dml-crossover.csv`, 10 prompt lengths, each row a median of 3 runs)
   shows the curve is **not** monotone and no single interpolated crossover
   exists. See §5b.
2. **The int4 decode collapse is a non-fused DML kernel, not a missing/CPU one**
   (corrected 2026-07-08 — see §12). The `MatMulNBits` op **is** present in the
   graph (225 nodes, `bits=4 block_size=32`, verified) and **does run on the GPU**:
   the profiled run shows the whole model as one `DmlFusedNode_0_0` on
   `DmlExecutionProvider` (96% of kernel time), with no `MatMulNBits` on CPU — so
   it is neither absent nor a CPU fallback. But DirectML's `MatMulNBits` kernel
   (`DmlOperatorMatMulNBits.cpp`) is a **non-fused** `DML_DEQUANTIZE`
   (int4→fp16 on GPU) + full `DML_GEMM`: it materialises the fp16 weight tensor,
   so int4 decode moves **more** bandwidth than plain fp16 (read 4-bit, write
   fp16, read fp16). That is why int4-DML (8.8) is _slower_ than fp16-DML (46.8
   on the pre-fix graph; 44.4 on the current `-v2` decomposed graph).
   The builder also targets DML with `int4_accuracy_level=0` (fp16 compute) while
   CPU gets `=4` (fused int8 MLAS `SQNBitGemm`) — the reason CPU int4 reaches 68.
   There is **no fused low-bit GPU GEMM** on DirectML through 1.15.x, so the
   ~180 tok/s "bandwidth ceiling" is **not** reachable on DML by any config we
   control; fp16 is the best DML decode config, and it still loses to CPU int4.
3. CPU decode degrades ~25% from short to ~1 k context; GPU fp16 similarly.

**Verdict**: CPU int4 remains the decode winner (68 vs fp16-DML 46.8 pre-fix /
44.4 on the shipping `-v2` graph vs int4-DML 8.8); GPU fp16 is superior only for
prompt-heavy prefill. The int4-DML gap is a
DirectML kernel-_design_ limit (non-fused low-bit GEMM), not a hardware limit and
not fixable by our quantization config — see §12 for the full analysis and the
config tests that confirm it. Effective bandwidth: CPU ~13 GB/s, GPU fp16
~34 GB/s, against a ~224 GB/s theoretical bus. **#91 note**: the throughput
numbers in this section were measured on the pre-fix fused-RMSNorm graph,
whose text output was numerically wrong (broken
`(Skip)SimplifiedLayerNormalization` kernel — `dml-rmsnorm-fix-runbook.md`).
The shipping `-v2` decomposed graph measures 236.7 prefill / 44.4 decode /
1268 MiB — same conclusions (CPU int4 wins decode, GPU wins long prefill), and
GPU text routing is live again behind the routing threshold (see §5b).

### §5b — Prefill vs prompt length on the shipping `-v2` asset (2026-07-21)

`scripts/bench-prompt-sweep.sh`, SmolLM2-360M, `n_ctx` 2048, median of 3 runs
after a dropped warmup; every point below was re-measured at least once and
reproduced. Raw rows: `bench/results/phase12-dml-crossover.csv`.

| prompt tok | CPU prefill | GPU prefill | GPU prefill time | break-even answer | context allows |
| ---------- | ----------- | ----------- | ---------------- | ----------------- | -------------- |
| 172        | 259 tok/s   | 146 tok/s   | 1.18 s           | GPU never wins    | 1876           |
| 320        | 253         | 268         | 1.20 s           | 8 tok             | 1728           |
| 557        | 233         | 362         | 1.54 s           | 121 tok           | 1491           |
| 791        | 221         | **447**     | 1.77 s           | 291 tok           | 1257           |
| 1098       | 209         | 289         | 3.80 s           | 211 tok           | 950            |
| 1289       | 203         | **119**     | **10.4 s**       | GPU never wins    | 759            |
| 1384       | —           | 208         | 6.67 s           | —                 | 664            |
| 1480       | —           | 227         | 6.51 s           | —                 | 568            |
| 1574       | 196         | **636**     | 2.47 s           | 975 tok           | **474**        |
| 1671       | —           | 681         | 2.45 s           | —                 | 377            |

> **Superseded in part by §5c (2026-07-21, same day).** Finding 1 below reads the
> anomaly as a band in _prompt length_. It is not: a controlled experiment holding
> the prompt byte-identical and varying only `n_predict` showed the controlling
> variable is `max_length`. The measurements in this table are correct; the
> interpretation of finding 1, and the threshold in finding 3 that follows from
> it, are not. Read §5c before using either.

Three findings:

1. **There is a pathological band, roughly 1100–1500 tokens.** GPU prefill time
   rises to 3.8–10.4 s while the CPU stays on its monotone 5.2–8.0 s line. The
   1289-token point takes **10.4 s to prefill fewer tokens than the 1574-token
   point does in 2.5 s**. Each row is a median of 3 runs after a dropped warmup,
   and the 1098 / 1289 / 1574 points were re-measured as separate runs 3.5-16
   minutes later, reproducing to three digits (3.803/3.800 s, 10.83/9.95 s,
   2.473/2.477 s); CPU points taken in between stayed on their monotone line, so
   session drift does not explain the band. The mechanism is **not explained**:
   it is not memory pressure (the fastest point, 1574, has the largest working
   set at 2869 MB). Resolving it needs the per-node ORT profiler
   (`scripts/profile-dml-run.sh`, §11).
2. **The right criterion is two-dimensional, not a prompt-length threshold.**
   The GPU buys a one-off prefill saving and pays it back at a fixed rate on
   every generated token, so what matters is prompt length **and** answer
   length. The "break-even answer" column is that number: above it the CPU wins.
3. ~~**Past ~1550 tokens the GPU wins unconditionally**~~ — **retracted, see
   §5d.** The arithmetic here is right for a single turn of a single
   conversation and wrong for the app. It omits the asymmetric model load and
   the fact that DirectML cannot reuse a KV cache, and it measures total turn
   time when the app streams tokens, so what the user waits for is the first
   one. Corrected: from the second turn onward the CPU wins at every prompt
   length the context trimmer allows.

Caveats: measured for one model and one `n_ctx`. Both are fixed in the shipping
config, so the number is valid for what ships — but it is not a general law, and
it must be re-measured when the asset, the model, or `n_ctx` changes. Both are
now controllable from the console bench path (`bench_ctx.txt` /
`bench_npredict.txt`, exposed as `--ctx` / `--n-predict`), which is what #130
uses to test whether the band's edges track `n_ctx`. Note also that `n_gen_tok`
is blank for these rows: the column was added after they were taken
(`src/bridge/bench.cpp`), so turn times here are derived from the rates.

### §5c — The anomaly is in `max_length`, not prompt length (2026-07-21)

§5b read the slowdown as a band in prompt length. A controlled experiment says
otherwise. One prompt file, 1289 tokens, **byte-identical across every run**;
`n_ctx` 2048 unless stated; only `n_predict` varied, which moves
`max_length = min(n_ctx, n_prompt_tok + n_predict)`. Median of 2 runs after a
dropped warmup; pairs reproduced to three digits.

| `max_length` | `n_ctx`  | GPU prefill | time   | peak WS |
| ------------ | -------- | ----------- | ------ | ------- |
| 1297         | 2048     | 511 tok/s   | 2.52 s | 1905 MB |
| 1400         | 2048     | 472         | 2.73 s | 1906 MB |
| 1545         | 2048     | **150**     | 8.61 s | 1897 MB |
| 1650         | 2048     | 195         | 6.61 s | 1969 MB |
| 1801         | 2048     | **131**     | 9.83 s | 1970 MB |
| 1801         | **3072** | 131         | 9.83 s | 1971 MB |
| 1950         | 2048     | 212         | 6.09 s | 2483 MB |
| 2048         | 2048     | **612**     | 2.11 s | 1970 MB |

Taken twice, two hours apart, on two different MSIX builds (1.4.0.624 and
1.4.0.628); every point reproduced. The table is the second set — the one whose
rows carry `max_length` as a column. The first set is not committed: it predates
that column, so its rows differ only in `prompt_tok_s` and cannot be told apart.
That is the same defect `n_prompt_tok` fixed in #128, and the reason to
re-measure rather than annotate by hand.

1. **The prompt never changed, so this is not a prompt-length effect.** A 4.1×
   swing in prefill throughput on identical input tokens (511 → 131 → 612).
2. **`n_ctx` has no effect of its own.** The control row — `n_ctx` 3072 holding
   `max_length` at 1801 — reproduces the 2048 row to the digit (131.09 tok/s in
   both). This matches the code: on the ORT path `params.n_ctx` appears in exactly one
   place, the `min()` that computes `max_length` (`src/bridge/inference.cpp`,
   `src/bridge/session_ort.cpp`). It is never passed to ORT GenAI as a context size;
   the model's real context is `context_length: 8192` in `genai_config.json`.
3. **The valley is interior, with both edges clean.** Fast at 1297–1400, fast
   again at 2048, slowest near 1800. It is a dip, not a step.
4. **It is not memory pressure, and saturating is not expensive.** The fastest
   row (2048) has a _smaller_ working set than the 1950 row (1970 vs 2483 MiB).
5. **The shipping default sat inside the valley.** `n_predict` 256 on a
   1289-token prompt gives `max_length` 1545 — 150 tok/s where 612 was available.

**Consequence.** `Session::generate` now requests the full `m_n_ctx` as
`max_length` and bounds generation with the `n_predict` cap in `run_decode` —
which is what the KV-reuse chat path already did, so the two paths are now
symmetric. This is a straight win: faster and no more memory.

`run_inference` (CLI and bench) deliberately keeps the old `min()`. It is the
instrument that found this, and sweeping `max_length` independently of `n_ctx`
is the only way to re-measure the valley on a new asset or driver.

The mechanism remains **unknown** — suspected shape-bucketed kernel selection in
DirectML, which the per-node profiler (§11) cannot localise on its own because
the graph collapses into a single `DmlFusedNode_0_0` at 96% of kernel time.
Because §5b's finding 3 rests on the prompt-length reading, `token_threshold`
(1550) is calibrated on a misattributed variable. The re-derivation is in §5d,
and its conclusion is that there is no correct single prompt-length threshold —
the value is a product judgement, not a number to re-measure. It also has to stay
below the context trimmer's budget, which is #133.

Raw rows: `bench/results/phase12-maxlen-band.csv`.

### §5d — What the GPU is actually for: TTFT, turn one only (2026-07-21)

§5b compared **total turn time**. The app streams tokens (`on_token` → 40 ms
flush in `FlushTokenBuffer`), so that is the wrong quantity: what the user waits
for is the **first** token, and the rate afterwards is invisible as long as it
beats reading speed (~10 tok/s). Both backends clear that by 3–6×.

Read as TTFT, the two backends do not compete — they own different turns.

| P = 1400 | turn 1     | turn 2+               |
| -------- | ---------- | --------------------- |
| CPU      | 7.03 s     | **0.11 s** (KV reuse) |
| DML      | **2.32 s** | 1.56 s                |

Three things the earlier criterion left out, all measured 2026-07-21
(`bench/results/phase12-threshold-rederivation.csv`, `phase12-kv-reuse.csv`):

1. **Asymmetric model load** _(historical — eliminated by PR #161)_. At
   measurement time `EnsureSession` kept one session (`avoid 2× model in RAM`,
   and the working sets confirm it: 1303 + 2869 MiB do not coexist) and a
   GPU-routed turn loaded the CPU model to tokenize, then destroyed it to load
   DirectML: 2786 ms against 1570 ms. Since PR #161 the routing count never
   loads a model (resident-session count or chars/5.0 estimator), so this term
   of the criterion no longer applies to current builds; the ownership moved
   to the process-wide `session_hub()` (PR #164).
2. **DirectML still rejects continuous decoding.** Verified, not assumed:
   `prefill2_reuse_ms = 0.0`, `n_p2_reuse = 0`. So it re-prefills the whole
   context every turn while the CPU reuses its KV — 68.8× on the measured turn 2.
3. **Routing is sticky**, decided on turn 1, when the app cannot know whether the
   conversation will continue.

Net, in total turn time (positive = DirectML ahead):

| P    | N=1         | N=2     | N=3     |
| ---- | ----------- | ------- | ------- |
| 1250 | **+0.64 s** | −2.43 s | −5.66 s |
| 1400 | **+1.54 s** | −1.57 s | −4.94 s |
| 1571 | **+2.72 s** | −0.55 s | −4.01 s |
| 1685 | **+3.13 s** | −0.25 s | −3.71 s |

The per-turn breakdown at 1400 says why, and it is not the valley: prefill costs
DirectML 1.55 s per extra turn (no KV reuse), **decode costs it 2.05 s per turn,
every turn**, for the §12 reason — no fused low-bit GEMM on DirectML. Decode
dominates and never amortises.

**Consequence.** DirectML routing pays for a _single-turn_ conversation above
~1250 tokens and loses from the second turn at every length the context trimmer
allows. Whether that is worth taking depends on how many long-prompt
conversations are one-shot, which is not measurable from here — hence the TTFT
instrumentation added to the UI, which makes it observable in real use.

### §5e — Per-process warm-up, DirectML only (2026-07-21)

Same `Session::generate` call, same timer, differing only in call ordinal within
the process:

| prompt → prompt | cold      | warm       | corrected for length |
| --------------- | --------- | ---------- | -------------------- |
| 1380 → 1495     | 597 tok/s | 1021 tok/s | **1.64×**            |
| 792 → 907       | 452 tok/s | 839 tok/s  | **1.72×**            |
| CPU control     | 198 tok/s | 198 tok/s  | 1.00×                |

Strong evidence for lazy kernel compilation on first use, which is the standing
hypothesis for the §5c valley. Two consequences: **every DirectML prefill figure
in `bench/results/` is a cold-process number** (the bench path bypasses
`Session` and never warms), and the app pays the cost once per model load, not
once per turn — since PR #158+#164 that load-time cost is paid by the warm-up
during pre-load, so **in-app turns run at the warm regime**.

**2026-07-25 addendum (PR #158).** Re-measured on the Session/LAN-API path
(960-token request, same process, build 1.4.0.675): turn-1 5.90 s vs turn-2
1.77 s wall, and decode goes 18.2 → 23.1 tok/s — the first-use cost hits
**decode kernels too**, not just prefill. A load-time warm-up now pays this
inside the "loading model" phase (`SessionParams::dml_warmup`,
`detail::create_ort`). First cut (build 678, ~2-token warm-up prompt, one
generate step) recovered only part of the gap — turn-1 prefill 682 vs 899 tok/s
warm, decode 19.4 vs 23.3 — because one `GenerateNextToken` _is_ the prefill
compute (zero decode steps ran) and a tiny prompt never exercises the
long-sequence prefill GEMMs. The shipped warm-up therefore uses a ~256-word
prompt and 3 generate steps; compilation is at least coarsely shape-dependent.
**Validated (build 680):** warm-up 2034 ms at load; turn-1 prefill 867 tok/s
(97% of the 898 warm rate) and decode 23.3 (full parity).

**Scope of the win** _(updated — the caveat below resolved the same day)_: at
first cut both surfaces created the session _lazily on the first turn_, so the
warm-up only moved the cost inside the same perceived wait (turn-1 wall 6.69 s
with warm-up vs 5.90 s without). **PR #164 closed exactly that gap**: sessions
now pre-load when a model becomes Ready (`PreloadSessionAsync`), so load +
warm-up run before the user's first send and the first turn pays
prefill+decode only — confirmed on-console after the 1.5.0.0 migration (first
DML request: prefill 873 tok/s on 961 tok, decode 23.4, both at warm parity).

**#130 closed 2026-08-08 (product-mitigated).** Shipping path saturates
`max_length` to `n_ctx` and warms at load; in-app turns do not sit in the
interior valley. Mechanism (lazy DML compile vs other) is **not** proven
node-level — reopen only for a profile campaign or a regression with warm-up
off. Issue tracker: closed as mitigation-only.

### §5f — CPU threading: prefill does not scale, and t8 is worse than recorded (2026-07-21)

`docs/recommended-config.md` previously recommended `intra_op_num_threads: 4`
(now corrected to 6, below). That 4 came from a sweep whose every row has
`prompt_tok_s = 0.00` — a **decode** optimum. Prefill had never
been measured against threads, which mattered because prefill is what GPU routing
exists to compensate for.

P = 1380, `bench/results/phase12-cpu-threads.csv`:

| `intra_op_num_threads`      | prefill   | decode |
| --------------------------- | --------- | ------ |
| unset (what actually ships) | 198.9     | 46.9   |
| 4                           | 199.1     | 47.3   |
| **6**                       | **215.9** | 46.5   |
| 8                           | 87.0      | 9.9    |

- The "more threads help prefill" expectation is **refuted here**: 8 threads hits
  the Series S pathology first. Best is 6, worth +8.5% — not the ~2× that would
  have removed the case for GPU routing.
- The t8 pathology is **worse than documented**. It was recorded as a decode
  collapse attributed to bandwidth saturation; it takes prefill down 2.3× as
  well, which bandwidth does not explain.
- The shipped asset sets **no** `intra_op_num_threads` at all, so the documented
  recommendation of 4 has never run in production. t4 and the default measure the
  same, so nothing was lost — but the doc described a configuration nobody ran.

**2026-07-25 — the conditional 3-length sweep ran**
(`bench/results/phase12b-threads-sweep.csv`, build 1.4.0.675, pristine device
config verified first — a stale t4 swap from an earlier sweep was found on the
device and removed):

| P (tok) | unset prefill / decode | t4           | t6               |
| ------- | ---------------------- | ------------ | ---------------- |
| 39      | 240.5 / 84.5           | 237.3 / 80.6 | **251.1** / 80.7 |
| 285     | 244.8 / 74.3           | 246.9 / 75.5 | **256.3** / 72.6 |
| 960     | 221.4 / 51.8           | 221.4 / 51.9 | **234.8** / 51.2 |

t6 prefill +4.4% / +4.7% / +6.1% — consistent, but below §5f's single-length
+8.5%. Decode deltas sit inside the closing-control drift (unset re-measured at
the end: 245.2 / 72.0 vs 244.8 / 74.3 at the start, ≈ −3% decode over the
session), so decode is neutral within noise. t4 ≈ unset confirmed on all three
lengths. **Shipped 2026-07-25** with the 1.5.0.0 identity migration (the forced
re-provision was the "next models-v1 republish" the ship condition bundled
with); the release's `genai_config.json` now sets `intra_op_num_threads: 6`.

**2026-07-26 — the GGUF path had its own thread gap all along (#168).**
Everything above concerns the ORT knob (`intra_op_num_threads`). On the
llama.cpp side the app set only `n_threads` (decode), never
`n_threads_batch` — and llama.cpp runs prefill on `n_threads_batch`, whose
default is 4 regardless of `n_threads`. So while these sweeps tuned ORT
prefill, **GGUF prefill ran on 4 of the 6 usable cores in every measurement
ever published**, the +62% repack rows included. Fixed in PR #177 (`n_threads_batch = n_threads`).
**Measured on-console the same day** (build 698 → 711, `lfm25-350m` Q4_K_M,
3 recorded runs per point, `bench/results/phase13b-threadsbatch-{before,after}.csv`):
prefill **390.7 → 438.1 tok/s (+12.1%)** at P=298 and **388.6 → 429.2
(+10.5%)** at P=1000, decode neutral (94.9 vs the pre-fix spread), peak RAM
unchanged, load slightly faster. No livelock at 6 prefill threads — the
measurement doubled as the t7/t8 spin-wait check. Every GGUF prefill row
recorded before build 711 is a 4-prefill-thread figure (see the
comparability note in `bench/README.md`).

### §5 (continued) — disk, availability and the App/Game lever

**Effect on disk**: models too large to fit the Developer Mode partition also fail before reaching `OgaCreateModel`. This is a distinct failure mode — see §9.

Disk budget failures (deploy-time or LocalState copy):

| Model        | Variant  | On-disk | Failure           |
| ------------ | -------- | ------- | ----------------- |
| Phi-3.5-mini | INT4 CPU | ~2.7 GB | Above disk budget |
| SmolLM2-1.7B | INT4 CPU | 1.4 GB  | Above disk budget |
| SmolLM2-360M | INT4 CPU | 403 MB  | ✅ Works (CPU EP) |

Note: DirectML itself _is_ available in Developer Mode (NuGet `Microsoft.AI.DirectML 1.15.4`). The memory pool constraint applies to model weight size, not to the API itself.

**Current approach**: CPU EP (`"provider_options": []` in `genai_config.json`) remains the default for the interactive app (decode-heavy chat). DML fp16 is measured-viable for prompt-heavy workloads and profiling tooling exists (§11). The remaining GPU/CPU unlock levers — larger models via no-bundle deploy,
llama.cpp CPU kernel A/B, per-workload routing — are tracked in `ROADMAP.md`
Phase 3.5. (int4-on-DML decode is **not** a lever: it is blocked by DirectML's
non-fused low-bit kernel, see §12.) See §7 for GPU pool detail and §9 for disk budget.

**Platform lever — App vs Game designation (settled 2026-07-08)**: Dev Home
can flip a sideloaded package between **App** and **Game** (tile → View
details → App type); Game grants Game OS resources (full GPU access, more
RAM). Checked on console: **xllama is already designated Game** — on the
Series S the designation persisted per package family across forward
upgrades. On a Series X it did not always: an in-place upgrade between two
CI packages signed with different test certificates (1.7.0.1614 to
1.7.0.1626) kept LocalState but reset the designation to App
([#421 report](https://github.com/gianlucamazza/xllama/issues/421#issuecomment-6914667256)). The
startup log confirms it since 1.7.0.1587 (`[resources] ...
exclusive_cpus=6 logical_cpus=8 app_memory_limit_mb=5120`; Microsoft documents
1 GB and a share of 2 to 4 cores for an App). Therefore
the measured figures in this document (3801 MB GPU budget, the utilization
matrix, the per-token DML dispatch overhead) are **Game-mode numbers**, and
the earlier assumption labelling them "App-mode" was wrong. Consequence: the
GPU decode gap cannot be blamed on App-mode scheduling — it is a DML/kernel
issue, consistent with the fused-int4 analysis above. Operational note:
re-check the designation after any package install or upgrade (it can reset
to App).

**App designation on a Series X (#457, 2026-11-16).**
The app runs at full speed for about ten seconds after launch,
then runs much slower: the system caps an App's CPU. Fewer threads are slower at every step from six down, so it is a
CPU cap, not oversubscription. The `[resources]` startup line reports six
exclusive cores in both designations; only `app_memory_limit_mb` (1024 for
App, 5120 for Game) tells them apart. A headless bench run starts and ends
inside the launch window, so it does not show the slow state: an App
measurement needs the UI process and more than 20 seconds after launch. On
the Series S the same comparison was about 9 % in the 2026-08-21 headless
bench, which may have sat inside that window. Re-measured on 2026-11-18 in the
UI process, with the request starting more than 20 seconds after launch
([release-readiness.md](release-readiness.md) §6). That remeasure does not
replace the Game-metadata verdict.

**The `expandedResources` capability is not a Store route (2026-12-09).**
Microsoft lists `expandedResources` as a restricted capability that grants
the Game Mode resources: on Xbox, CPU cores for the app's exclusive use and a
memory partition of at least 4 GB
([capability declarations](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/app-capability-declarations)).
The Game Mode documentation says the capability "is granted on a per-title
basis", and that a UWP app declaring it which targets Xbox "will be rejected
in certification"; the Game Mode APIs are deprecated since Windows 10, version
1809 ([Game Mode](https://learn.microsoft.com/en-us/previous-versions/windows/desktop/gamemode)).
Advance approval of a restricted capability for an Xbox game goes through
ID@Xbox or a managed partner, and the Xbox apps FAQ says UWP based games are
no longer accepted in the Xbox Store
([FAQ](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/frequently-asked-questions)).
So neither manifest declares it, and the Store package runs as an **App**
([store-edition.md](store-edition.md) D1). The Developer Mode Game
designation does not go through this capability either: on the Series S,
`HasExpandedResources` returned 0 on every 2026-11-18 startup logged with
`app_memory_limit_mb=5120`
([evidence](research/evidence/2026-11-18-d3d12-layer-overhead/README.md)).
The `[resources]` field `expanded` therefore does not tell the designations
apart; `app_memory_limit_mb` does. Declaring the capability does not change that
in Developer Mode: a test package with it in the Developer Mode manifest
installed in place on the Series S (CI 1.13.0.3805, 2026-12-09) and, as Game,
logged the same `expanded=0 exclusive_cpus=6 app_memory_limit_mb=5120` as the
package without it. The App designation with the capability was not tried.

**Image generation next to a resident chat model (#548, Series S, 2026-11-25).**
SD-Turbo adds 2.5–3.2 GB to the process working set over whatever chat model is
resident. Five catalogue models from `lfm25-350m` to `llama32-3b` (1838 MB after
context) generate fine next to it; with `lfm25-8b-a1b` resident (3574 MB) the UNet
load fails with `bad allocation`
([receipt](../bench/results/2026-11-25-diffusion-coexistence/)). The rule lives in
`include/xllama/transient_job.h` and covers every model that loads per use
(images, transcription): before the job runs, the resident session is released
only when the current working set plus the job model's measured headroom
(catalogue `headroom_mb`, 3250 for `sd-turbo-fp16`) would exceed
`app_memory_limit_mb`. A model without a measured headroom always releases. The
Image dialog, the LAN API and `diffuse-inproc.flag` all apply it.

**Two ONNX Runtime GenAI DirectML models cannot be loaded at the same time.**
GenAI closes its process-wide DirectML objects when any DirectML model is
destroyed (`Model::~Model` → `CloseDmlInterface()`), so the one that stays fails
every later call with SEH `0xC0000005` (#1340, measured on Series S with
1.18.0). `transient_job.h` releases the resident chat model before such a pair,
whatever the memory.

## 6. Limited Thread Count

**Problem**: Developer Mode apps share CPU resources. Xbox Series S has 8 Zen 2 cores; typically 6–7 are available.

**Workaround**: `detect_threads()` in `src/bridge/platform.cpp` reads `hardware_concurrency()` at runtime and ORT GenAI respects the system thread pool. Thread count can be overridden via `InferenceParams`.

## 7. GPU Memory Pool — Detail

**Measured budget (2026-07-07, in-app `QueryVideoMemoryInfo(LOCAL).Budget`):
3801 MB** on Series S (package designated Game, verified 2026-07-08 — see §5). The "~768 MB" figure previously documented
here was inferred from OOM bracketing and is superseded by this direct
measurement.

When `OgaCreateModel` initialises the DirectML execution provider, the DML allocator attempts to reserve GPU memory for model weights. If the model's total weight size exceeds the available pool, the allocator returns a null pointer; subsequent use of that pointer produces a STATUS_ACCESS_VIOLATION fault.

The fault manifests before any inference call — at model load time. There is no recovery path short of using a smaller model or switching to CPU EP.

**The binding limit is the inference working set, not just the weights (measured 2026-07-15).** A native-DML Llama-3.2-1B fp16 (2.49 GB weights, GQA) **loads** fine — `gpu-mem post-load: 2878/3801 MB` — but every inference call then OOMs: `AppendTokenSequences … DmlCommittedResourceAllocator … 8007000E Not enough memory`, even at `context_length=2048`. The DML inference working set (graph-capture command allocators + prefill activations + the `past_present_share_buffer` KV buffer) needs more than the ~900 MB left after weights. So the usable DML-fp16 ceiling on Series S is set by **weights + working set ≤ 3801 MB**, which in practice caps fp16 at ~360-500 M (e.g. `smollm2-360m-dml-fp16-v2`, ~725 MB weights). Any fp16 model large enough to require the >2 GB external-data path (§8) is ≥~1 B → over this wall. (For **text** models the ceiling is live again: the `-v2` RMSNorm-decomposed asset routes GPU prefill — #91 postmortem in `dml-rmsnorm-fix-runbook.md`; the ceiling also governs diffusion.)

**Distinct failure mode — DML EP init `887A0036` in XAML apps** (2026-07-07,
GPU-truth run, ORT GenAI 0.13.2 / ORT 1.24.4 / DirectML 1.15.4) — **root cause
found at the exact source line and fixed architecturally in v0.3.4**:

`OgaCreateModel` threw `887A0036 DXGI_ERROR_ALREADY_EXISTS` at
`onnxruntime-genai/src/dml/dml_helpers.cpp(140)` (`CreateDmlObjects`): ORT GenAI
creates its D3D12 device through the **Agility SDK device factory** —
`ID3D12SDKConfiguration1::CreateDeviceFactory(614, module_path)` succeeds on
Xbox OS 26100 via the in-box runtime ≥ 614 (no app-local `D3D12Core.dll`
needed; verified absent from the MSIX), and the factory's `CreateDevice`
collides with the process-wide D3D12 device the **XAML compositor**
(D3D11on12) created at `Window.Activate()`. Two different D3D12 runtimes cannot
share a process. Not OOM, not the profiling config, not our telemetry
(reproduced 3× including after removing the `gpu_mem_info` pre-load probe).
Exp 1 (May) passed because the then-OS had in-box < 614, so ORT fell back to
plain `D3D12CreateDevice` (line 144) which coexists with the compositor device
— the OS update flipped the branch. NuGet **0.14.0 / 0.14.1** still lack the
fallback when the factory returns `ALREADY_EXISTS` (they predate the fix).

**Fix (v0.3.4): headless bench mode** — with `bench.flag` present, `wWinMain`
skips `Application::Start` entirely and runs `main_loop()` under a minimal
`CoreApplication` `IFrameworkView` (CoreWindow activated for the PLM watchdog,
no compositor, no in-process D3D12 device). Result: DML EP initialises, weights
load onto the GPU (411 MB), profiled kernels run on `DmlExecutionProvider`
(**`VERDICT: GPU`**). Config prerequisite: DML graph capture requires
`past_present_share_buffer: true` in `genai_config.json`.

**Upstream fix (merged + shipping via vendor pin)**: we patched
`CreateDmlObjects` to fall back to the system D3D12 runtime when the Agility
device factory cannot create a device. Upstream PR
[microsoft/onnxruntime-genai#2280](https://github.com/microsoft/onnxruntime-genai/pull/2280)
**merged 2026-07-13** onto Microsoft `main` (commit `ff53d6b9`). Validated on
console with a patched DLL (XAML path): the same XAML + DML scenario that threw
`887A0036` loads in 886 ms and completes decode at 8.8 tok/s; CPU path
unaffected (67.2 tok/s). **Gap:** the shipping NuGet pin is still GenAI
**0.14.1** (`a30f479`, 2026-06-02), which does **not** include #2280 — xllama
overlays a pinned `onnxruntime-genai.dll` from
[`vendor-dlls-v2`](https://github.com/gianlucamazza/xllama/releases/tag/vendor-dlls-v2)
(`vendor/onnxruntime-genai-patched/SHA256SUMS`, same doctrine as PatchedOrt).
Drop `-PatchedGenAI` when an official NuGet release includes #2280.

**Plain ORT DML coexists with the XAML compositor — ✅ MEASURED 2026-07-09.**
The `887A0036` conflict was measured with **ORT GenAI**, whose DML EP goes
through the Agility device factory. The diffusion pipeline (`uwp/diffuse.cpp`)
uses **plain ORT DirectML** (`OrtSessionOptionsAppendExecutionProvider_DML`,
ORT 1.24.4), and the headless requirement was _inherited_ from the GenAI finding,
never falsified for plain ORT. `diffuse-inproc.flag` (`App.cpp`) runs
`run_diffuse()` on a background MTA thread **inside the live XAML process**;
on console it ran the full SD-Turbo pipeline to a coherent 512×512 PNG **with
the compositor alive** — no `887A0036`, no OOM (te 1006 ms, UNet 2991 ms, VAE
1576 ms, **total 5.57 s**, actually faster than the 6.9 s headless run, warm GPU).
**Conclusion**: the device conflict is specific to GenAI's Agility factory;
plain ORT DML shares the compositor's device fine. Image generation can run
**in-app without the restart flow** — the headless `diffuse.flag` path is no
longer required for diffusion (kept for bench parity). GPU headroom held:
compositor + sequential-lifetime weights (~2.4 GB) inside the 3801 MB budget.

**Diagnosis**: SEH `0xC0000005` in `OgaCreateModel`. WDP minidump (`type=2`) and the `xllama.log` entry `OgaCreateModel failed: ...` confirm the cause.

**Our own system D3D12 device inside the XAML process** (2026-10-01, D1d,
`gpustep-inproc.flag`): creates, compiles and runs next to the compositor with
correct results — no `887A0036`. The compositor shares the GPU: DEFAULT-heap
GEMV reads 118.7 vs 144.4 GB/s headless and the round-trip p90 triples
(155 vs 54 µs). Details: [gguf-gpu-decode.md](gguf-gpu-decode.md) D1 result.

**Source note**: the GPU budget (3801 MB) is measured per-process via
`QueryVideoMemoryInfo(LOCAL).Budget` with the package designated Game. The historical "~768 MB"
estimate came from OOM bracketing (Phi-3.5-mini vs SmolLM2-360M) and proved to
be a strong underestimate. We do not document the underlying Xbox OS memory
partition layout — treat any claim about the internal platform architecture as
informed inference unless backed by a Microsoft source.

### §7a — fp32 denormals are flushed on the D3D12 GPU (Series S)

The Series S GPU, driven through D3D12 from the UWP process, flushes fp32
subnormals to zero even when the DXIL carries `fp32-denorm-mode=preserve`
(`dxc -denorm preserve`). Observed in the #757 bias ADD selftest on
integration package 1.11.1.2759 and on main 1.11.1.2766. `denorm_min + denorm_min`
returned `+0`, and every other float was bit-identical to ggml-cpu. WARP
preserves subnormals.

Kernels that promise CPU bit identity state it as "ggml-cpu, or the DAZ+FTZ
reference". The bias ADD contract is in [gguf-gpu-decode.md](gguf-gpu-decode.md#bias-add-on-the-gpu-opt-in-experimental).
Series X: not measured.

## 8. AppContainer Filesystem Walk (`weakly_canonical`)

**Problem**: ORT Runtime 1.24.4 calls `std::filesystem::weakly_canonical()` in `ValidateExternalDataPath()` for models that have a separate `.onnx.data` file. MSVC STL implements `weakly_canonical` by walking path segments from the root: `Q:\` → `Q:\Users` → `Q:\Users\UserMgr0` → ... The intermediate segment `UserMgr0` (Xbox AppContainer user manager) is not accessible from the AppContainer → `ACCESS_DENIED` → exception → crash.

The `\\?\` long-path prefix does not help: it bypasses MAX_PATH but not the access check.

**Fix A (default, ≤2 GB)**: merge `model.onnx.data` into `model.onnx` to produce a self-contained model file. With no external data file, `ValidateExternalDataPath` is never called and `weakly_canonical` is never invoked. Tool: `scripts/merge_onnx_external_data.py`; `scripts/package-catalogue-ort-model.sh` requires it for every entry whose manifest lists no `.onnx.data`. No CI job runs it: models are not in the MSIX. **Caps at the 2 GB protobuf single-file ceiling.**

**Fix B (patched ORT DLL, shipping since 1.1.8.0 — console-validated 2026-07-15)**: loads every external-data model: the catalogue entries on external data (#893) and any model whose `.onnx.data` is >2 GB (un-mergeable). A patched `onnxruntime.dll` applies two AppContainer fixes (`patches/onnxruntime-extdata-appcontainer.patch`). The shipping `build-uwp.yml` installs the pinned DLL from the [`vendor-dlls-v2`](https://github.com/gianlucamazza/xllama/releases/tag/vendor-dlls-v2) release (hash in `vendor/onnxruntime-patched/SHA256SUMS`); full source rebuild is `build-uwp-ort-patched.yml` (1–3 h). See `docs/fp16-extdata-runbook.md`.

1. **`weakly_canonical` guard** (against the **1.24.4** call sites): use the `std::error_code` overload + lexical fallback so path walk failures do not throw. **Upstream note:** Microsoft landed a related fix on ORT `main` in [#28509](https://github.com/microsoft/onnxruntime/pull/28509) (`GetWeaklyCanonicalPath` + NT-volume AppContainer fallback, 2026-05-15) — **not** present in NuGet DirectML **1.24.4**, which is why the vendor pin still carries our guard.
2. **`ReadFileIntoBuffer` chunk 1 GB → 16 MB** (`env.cc`): a single ~0.5–1 GB `ReadFile` of a large un-quantized tensor (e.g. 128k-vocab embedding) locks too many pages in the AppContainer → intermittent `errcode 1450` (ERROR_NO_SYSTEM_RESOURCES). **Still open on ORT `main`** (chunk remains 1 GB as of 2026-07); tracked for upstream contribution.

**Validated**: a 1.86 GB-extdata int4 model that crashed pre-patch now loads and runs, 6/6 restarts, 0 crashes. Note: Fix B unblocks _loading_, but fp16 >2 GB models still hit the GPU **inference** budget wall (§7).

**Layout per entry (#893)**: an entry ships external data (`<graph>.onnx.data`, `scripts/split_onnx_external_data.py`) only when a preregistered Series S measurement shows a lower peak, the same output and no slower load; today that is `smollm2-360m-cpu-int4`. Every other entry stays merged (Fix A). The manifest is the record: `files[]` lists the `.onnx.data` pins of an external-data entry. ORT 1.24.4 treats the two layouts differently (source at the pinned `2d924974`):

- **Merged**: `Model::Load` parses the whole file into protobuf heap strings (`onnxruntime/core/graph/model.cc` L743-756); `Graph::ConvertInitializersIntoOrtValues` copies every initializer above 127 bytes into a new CPU buffer (`graph.cc` L3784-3792), and the CPU session uses that buffer (`session_state_utils.cc` L391-398). Every weight byte stays resident, including the whole token-embedding table that `Gather` reads a few rows of.
- **External data**: `GetFileContent` maps the data file with `Env::MapFileIntoMemory` (`CreateFileMappingW` + `MapViewOfFile` on Windows) and falls back to `ReadFileIntoBuffer` only if mapping fails (`tensorprotoutils.cc` L1271-1290); a CPU tensor uses the mapping directly (`session_state_utils.cc` L111-118). Prepacked `MatMulNBits`/`MatMul` weights cost the same in both layouts; the embedding table is paged in only where a prompt touches it.

Series S, package 1.12.0.3539, same weights in both layouts (criteria preregistered on #893; evidence `bench/results/2026-12-02-ort-external-data-893/`):

| Entry                   | Private WS after load | Peak WS     | Load           | Output                       | Verdict                       |
| ----------------------- | --------------------- | ----------- | -------------- | ---------------------------- | ----------------------------- |
| `smollm2-360m-cpu-int4` | 538 → 308 MiB         | 708 → 524   | 1696 → 1393 ms | greedy identical, tok/s same | **external data**             |
| `smollm2-1.7b-cpu-int4` | 1876 → 1460 MiB       | 2326 → 2320 | 6369 → 6998 ms | greedy identical, tok/s same | merged: the peak did not move |
| `whisper-base-cpu-fp32` | 631 → 519 MiB         | 677 → 570   | 1241 → 3947 ms | WER 6.62 % in both           | merged: load +218 %           |

The 1.7B peak is set by something other than the resident table (per-run peaks 2320, 2320, 1933 MiB), probably the load-time transient; Whisper's load is slower, probably because pages fault in from the mapping on first use. Neither was studied further. On DML the table goes to the GPU in both layouts, and the measured Series S saving is 71 MiB for a 845 ms slower load, so DML entries stay merged.

**Diagnosis**: Win32 probes on the model path — `GetFileAttributesW` and `CreateFile2` with `GENERIC_READ` succeed on `model_dir\model.onnx`, but the crash occurs inside the ORT segment-walking loop. Confirmed by matching the call site to `onnxruntime/core/framework/tensorprotoutils.cc` L337/338/346.

## 9. Disk Budget (Developer Mode Partition)

> **Corrected (2026-11-15)**: disk is still a binding constraint for models.
> LocalState is on `Q:`, which the app measured at **30 GiB** in total
> (`[storage] LocalState volume=Q: capacity_mb=30719`), on a console whose Dev
> Home storage allocation is 90 GB. That allocation was raised to 90 GB on
> 2026-07-08, and this section then said disk was no longer a constraint; the
> allocation does not size the volume models are written to. Device Portal
> reports `DevelopmentFiles` on `D:`. Every sideloaded app shares `Q:`, so
> another app's data reduces what xllama can download. The figures below
> describe a fresh Developer Mode activation.

**Observed**: the Xbox Series S Developer Mode partition (`Q:\`) provides approximately **2.2–2.5 GB of free space** after a clean Developer Mode activation, before any sideloaded package.

**Effect on model selection**: peak disk usage during deploy is approximately **2× the MSIX size**, because the package is uploaded to a staging area before installation completes. A 400 MB MSIX requires ~800 MB free during deploy, and ~400 MB residual after.

**Working budgets** (empirical, Series S Developer Mode, with xllama installed):

| Budget                      | Conservative | Borderline | Over budget |
| --------------------------- | ------------ | ---------- | ----------- |
| MSIX size                   | < 600 MB     | 600–800 MB | > 800 MB    |
| Model on-disk (ONNX + data) | < 400 MB     | 400–600 MB | > 600 MB    |

**Failure mode**: deploy fails with `0x80070070` (ERROR_DISK_FULL) if free space drops below the staging requirement. A model download that runs out of space fails with `no_space_on_device` (`check_download_space`, `model_write.h`).

**Source**: repeated `deploy.sh` runs against `https://<XBOX_IP>:11443/api/devices/file/usage`. Series X was not tested; its partition layout and free space were not measured by this project.

**Observed 2026-11-15**: a 2.45 GB GGUF (`gemma4-e2b`) could not be placed in
LocalState. `POST /api/pull` ended six times with "There is not enough space on
the disk", after 0.61 to 1.45 GB, and deleting 2.2 GB of other models did not
move that point in a consistent way. Three causes were found:

- **`Q:` was nearly full.** Device Portal accounting put sideloaded app data at
  about 29.6 GB: xllama 18.4 GB and another sideloaded app 10.1 GB. The volume
  holds 30 GiB.
- **The download was stored twice.** The downloader also wrote each response to
  the system HTTP cache (#440). With that write off, the same pull stopped at
  0.33 GB, then at 2.34 GB after 2.01 GB were freed, and completed after a
  further 0.40 GB were freed. The double write is inferred from those numbers;
  the cache was not read directly.
- **A failed attempt left its `.part` file behind**, holding the space the next
  attempt needed.

The downloader now checks free space before the first request, reports both
numbers, and removes the partial file after a write error. A Device Portal
upload of the same 2.45 GB file had returned HTTP 500 while uploads of 0.5 and
1.4 GB succeeded; with about 2.3 GB free at the time, lack of space is the
likely reason, not confirmed separately.

The size of this volume is not documented by Microsoft. A Microsoft answer on
a public forum describes app data as living on a fixed-size drive that is not
the developer drive, and another user reports the same 30 GB; no setting or
tool to enlarge it was found (desk research, 2026-11-15, not verified on the
console). `broadFileSystemAccess` is documented as unsupported on Xbox. A
community report says Dev Mode UWP apps can read an NTFS USB drive once
"All App Packages" has full control of it; that was not tried here.

For models not distributed through the catalogue, see the USB/Device Portal
provisioning paths in `docs/model-selection.md`, `docs/device-portal.md` and
`src/bridge/path_utils.cpp`.

See also `docs/model-selection.md` for a consolidated checklist.

## 10. Win32 APIs Available in WINAPI_PARTITION_APP (Xbox Developer Mode)

Reference for future work — APIs that do **not** require a desktop-only guard on Xbox UWP:

| API                                                                   | Header   | Notes                                  |
| --------------------------------------------------------------------- | -------- | -------------------------------------- |
| `CreateThread`, `WaitForSingleObject`, `CloseHandle`, `Sleep`         | kernel32 | PARTITION_APP since 10.0.14393         |
| `FreeLibrary`                                                         | kernel32 | PARTITION_APP                          |
| `GlobalMemoryStatusEx`                                                | kernel32 | PARTITION_APP since 10.0.15063         |
| `GetModuleFileNameW`                                                  | kernel32 | PARTITION_APP                          |
| `SetThreadPriority`, `GetCurrentThread`                               | kernel32 | PARTITION_APP                          |
| SRWLOCK, CONDITION_VARIABLE, Interlocked\*                            | kernel32 | PARTITION_APP                          |
| `QueryPerformanceCounter/Frequency`                                   | kernel32 | PARTITION_APP                          |
| `_aligned_malloc` / `_aligned_free`                                   | CRT      | Available                              |
| `MoveFileExW` (`MOVEFILE_REPLACE_EXISTING \| MOVEFILE_WRITE_THROUGH`) | kernel32 | PARTITION_APP; `atomic_file.h` replace |
| `FlushFileBuffers` (via CRT `_commit`)                                | kernel32 | PARTITION_APP                          |

`ReplaceFileW` is in PARTITION_APP too, but it does not support `REPLACEFILE_WRITE_THROUGH`; `MoveFileFromAppW` cannot replace an existing file. Neither is used for durable saves.

APIs that are **desktop-only** and require `#if WINAPI_PARTITION_DESKTOP` guards: `RegOpenKeyEx`, `RegQueryValueExA`, `SetThreadAffinityMask`, `SetThreadInformation(ThreadPowerThrottling)`, `<winevt.h>` includes.

### §10b — The Desktop **contract** is absent, whatever the manifest says (2026-07-30)

`AppxManifest.xml` declares two target device families, `Windows.Xbox` and
`Windows.Desktop`. That declaration says which families may install the package;
it does **not** mean the Desktop API contracts exist at runtime on any of them.

Measured on the console (Developer Mode, package 1.5.2.x) by the `[caprec]` probe in
`App.cpp`:

```
[caprec] AppRecordingManager present=0 GraphicsCaptureSession present=1
```

- **`Windows.Media.AppRecording`** — Desktop Extension SDK, 10.0.16299. **Not on
  the console.** This is the API by which an app records its own audio/video
  through the SoC video encoder, so the cheapest possible route to a real demo
  recording is closed. An SDKReference to the Desktop extension was added to
  compile against it and removed again the same day: the projection compiles,
  the type is not there to activate.
- **`Windows.Graphics.Capture`** — Universal contract. **Present.** Self-capture
  is therefore not closed, only more expensive: that path encodes in-process,
  which competes for the ~6 usable cores (§6) with whatever inference a demo is
  meant to be showing. Unmeasured; do not assume it is usable.

The general rule, and the reason the probe logs rather than assumes:
**`ApiInformation::IsTypePresent` is the only statement about a contract that is
worth anything.** A projection existing at compile time, an SDKReference in the
vcxproj, and a `TargetDeviceFamily` in the manifest are all compile-time or
install-time facts, and none of the three implies the type can be activated on
the device in front of you.

### §10b.1 — GraphicsCapture presence probe (2026-08-26)

The `[caprec]` line in §10b only checks type presence. A structured runtime
presence probe lives in `include/xllama/capture_probe.h` /
`src/bridge/capture_probe.cpp` and is called from `App::OnLaunched` after
`log_app_recording_probe()` and `log_microphone_probe()`. It writes a
`[gcprobe]` line with named fields:

```
[gcprobe] session_present=1 item_present=1 viable=0
          encoder=0 presence_error=0 duration_us=1234
```

Probe sequence:

1. `ApiInformation::IsTypePresent` for `GraphicsCaptureSession` and
   `GraphicsCaptureItem`.
2. Structured summary of runtime presence.

The probe never activates a session or requests consent, so it cannot alter
inference or kill the process. The `capture_metadata` struct is pure C++ with no
WinRT headers, so it can be validated on the host (Linux) without a UWP
toolchain.

**Current verdict:** the probe has not yet been run on console — the module was
just added. The `[caprec]` line (§10b) confirms the types are present, which
is necessary but not sufficient. No activation or capture viability is claimed.

**What is NOT implemented:** no in-process video encoder exists. GraphicsCapture
produces CPU memory frames; encoding to H.264 requires a separate encoder
(MediaFoundation `IMFSinkWriter` or a UWP-compatible software encoder). That
is the **next seam** — documented in
`include/xllama/capture_probe.h` under "Next seam (not implemented)". The next
PR must implement and measure the frame-pool and encoder seams behind
an opt-in flag before the native path can replace the screenshot fallback.

**Store SKU safe:** GraphicsCaptureSession is Universal contract — no Desktop
Extension SDK needed — so the probe compiles and runs on both Developer Mode and
Store SKUs.

### §10b.2 — Native frame-pool capture probe (2026-08-26)

The research package now has an opt-in native frame-rate probe in
`uwp/native_capture.cpp`. Uploading `native-capture.flag` to LocalState starts
a bounded five-second capture of the app's XAML visual using
`Direct3D11CaptureFramePool::CreateFreeThreaded`; it does not block the UI
thread. The result is written to `native-capture-result.json` and includes the
frame count, timestamp span, measured fps, and elapsed time.

This is a measurement seam, not yet the published video path: it does not copy
surfaces to CPU memory and does not encode H.264. A successful run must first
show stable timestamps and an acceptable inference impact; only then should an
encoder be added. The normal screenshot-based capture remains the only
publishing path until that gate passes.

For a README or product walkthrough, `scripts/edit-demo-video.sh` creates a
separate presentation edit with deterministic hard cuts. The default cut
removes measured waiting time and does not add frames; the optional
`--interpolate` mode is explicitly presentation-only and must never support a
throughput claim. The raw MP4 and its `fps_achieved` manifest field remain the
evidence artifact.

### §10c — A second `ContentDialog` kills the process, silently (2026-07-30)

XAML allows exactly **one** `ContentDialog` open per `XamlRoot`. Showing a second
throws. That alone would be ordinary — the trap is where the exception lands.

Every dialog in this app is opened from a `winrt::fire_and_forget` coroutine, and
`fire_and_forget`'s promise implements `unhandled_exception()` as
**`std::terminate()`**. So the failure is not an exception you can catch at the
call site and not an error on screen: the process disappears. No `xllama.log`
line, no crash dialog, and — because the autopilot marker is written by the app
itself — **no `autopilot-done.txt`**. From the host side that is indistinguishable
from a hung run, so an automated gate reports a timeout for what is actually an
instant death, and the operator goes looking for a deadlock that is not there.

It stayed unreachable for a long time by accident, not by design: the first-run
disclaimer was the only programmatic dialog, and every gate script seeds it away.
The `show_pane` autopilot op made it reachable, which is how it was found.

The guard is an `std::atomic<bool>` owned by `MainPageController` (`m_pane_open`),
set from the dialog's `Opened` / `Closed` events by `ApTrackDialog`, and checked
before opening a pane: a collision now fails with a readable `error:` in the
marker instead of taking the process with it. Verified by running `show_pane`
under the unaccepted disclaimer — the only collision actually reachable today.

**The rule this generalises to:** in a `fire_and_forget` that touches XAML, an
uncaught throw is a process kill, not an error path. Anything that can throw
there needs either a guard before it or a `try`/`catch` inside it. Prefer the
guard, because a caught exception still leaves the UI in whatever state the
half-finished coroutine left it.

### §10d — Audio capture works under the AppContainer (probe 2026-08-10, PASS 2026-09-30)

Phase 16 WS-F needed one fact nobody had measured: does the Xbox AppContainer
grant a microphone? Measured by the `mic.flag` probe (`run_mic_probe` in
`uwp/inference-bridge.cpp`, driven by `scripts/probe-mic.sh`) on Developer Mode
package 1.5.4.897, with `<DeviceCapability Name="microphone"/>` in
`AppxManifest.xml`. Raw result: [`../bench/results/phase16-mic.json`](../bench/results/phase16-mic.json).

```
[mic] AudioGraph present=1 MediaCapture present=1
graph_status       = Success          (48000 Hz, 2 ch)
input_node_status  = DeviceNotAvailable
samples            = 0
```

What this **does** establish:

- **The `microphone` capability is accepted at install.** The MSIX registered
  and launched normally; declaring it is not itself a Developer Mode blocker.
- **`AudioGraph::CreateAsync` succeeds under AppContainer** with
  `AudioRenderCategory::Speech`, and reports a real 48 kHz stereo format. The
  audio subsystem is reachable from inside the sandbox.
- **`AccessDenied` did not fire.** That is the enum value the sandbox returns
  when it refuses capture, and it is the single most likely way WS-F dies. It
  was not returned.

What it does **not** establish, and must not be read as: nothing about whether
capture works. `AudioDeviceNodeCreationStatus::DeviceNotAvailable` means there
is **no capture device attached to the console** — a statement about the room,
not about the sandbox. No headset was connected when this ran.

**The distinction is the finding.** A probe that reported a boolean would have
returned false here, and WS-F would have been closed as "the AppContainer
denies the microphone" on a test that never reached the microphone. The WinRT
enums separate `AccessDenied` from `DeviceNotAvailable` and the probe carries
both by name for exactly this reason; the harness prints `NOT A VERDICT` and
refuses to score it.

**Rerun 2026-08-20, same room, same result.** The probe was run a second time
with still no headset attached and returned `graph_status = Success` /
`input_node_status = DeviceNotAvailable` again — byte-identical to the file
above, which is why `git status` shows nothing after it. That identity is the
point worth recording: `probe-mic.sh` overwrites one fixed path, so a repeated
run leaves no trace in the repo and the _count_ of runs is not derivable from
the evidence. Anyone citing "run twice" is citing this paragraph, not a file.

**Result 2026-09-30: PASS.** With an Xbox Wireless headset connected and the
owner speaking into it, the same probe (CI package 1.6.0.1072) returned
`graph_status = Success`, `input_node_status = Success`, 287 040 samples in
3 s at 48 kHz stereo, RMS 0.0191 (bar 1e-3) and peak 0.297. Raw result:
[`../bench/results/2026-09-30-mic.json`](../bench/results/2026-09-30-mic.json).
An AppContainer app in Developer Mode can capture audio. The chat headset is
enumerated as the default capture device, and no extra capability or prompt
is needed beyond `microphone`. The two earlier `DeviceNotAvailable` runs were
the empty room, as argued above.

**One capture per device (2026-12, speech-to-text P3).** The probe now records
through `MicRecorder` (`uwp/mic-capture.*`), the recorder dictation uses. It
records 3 s from the system default endpoint, as above, then 3 s from each
device `MediaDevice::GetAudioCaptureSelector()` lists, opened by its
`DeviceInformation`. `mic-result.json` gains a `devices` array with each
device's id, name, default flag, input-node status, RMS and peak. A headset
and a USB microphone attached together are measured separately; the speech
settings choose between them (`mic_select.h`). Each WinRT call that opens or
lists a device waits at most `kMicCallLimit` (10 s). A call still pending
then is cancelled and reported as `Timeout` (in `graph_status`,
`input_node_status` or the enumeration), instead of leaving the headless
process running with no receipt. On 1.12.0.3453, with a headset attached, the
unbounded probe reached `mic: probing` and never wrote its receipt. A desk USB
microphone (USB audio class, working on a Linux host) was never listed on
Series S, by the old or the new probe; the owner has dropped it from
validation, and the headset is the device under test.

**Consent comes from a window (2026-12, 1.12.0.3462).** With an Xbox Wireless
Headset paired, the device was listed ("Headset Microphone"), but every input
node returned `AccessDenied`, and Settings > App privacy cannot be selected in
Developer Mode. The headless probe has no window, so the console cannot ask.
`mic-consent.flag` (`scripts/mic-consent.sh`) starts the app normally, and its
window opens a MediaCapture audio session, which raises the system prompt;
the answer is written to `mic-consent-result.txt`. Dictation asks the same way
on first use.

**A recorded "no", reset by a clean install (2026-12-02, 1.12.0.3504–3509).**
On 3504 the request from the window returned `Denied` at once, with no
prompt on the TV, and the probe then listed no capture device. The same
identity (`GianlucaMazza.xllama`, `CN=xllama-dev`) had captured from the same
kind of headset on 2026-09-30, so Developer Mode does not refuse a sideload by
identity. Both receipts now carry `AppCapability("microphone").CheckAccess()`
(the consent receipt on its second line, `mic-result.json` as
`capability_access`). On 3506 it read **`DeniedByUser`**: the system held a "no"
for the package family, so it did not ask again and hid the capture endpoints.
App privacy cannot be changed in Developer Mode, so the only reset is to
uninstall the family, which wipes LocalState. On 3509, after a clean install
(LocalState backed up and restored, catalogue models re-provisioned), access
read `UserPromptRequired`, `mic-consent.flag` raised the system prompt, the owner
chose Allow (`Allowed`), and the probe captured speech from the headset at RMS
0.0245 on the default endpoint and 0.0205 on the device (0.0001–0.0007 with no
one speaking). `DeniedBySystem` would instead mean a console or account policy,
which no reinstall reaches. Giving the package a Microsoft publisher identity,
as one public Xbox project does to get the microphone, is impersonation and is
not an option here.

Generalising §10b's rule one step further: `IsTypePresent` tells you the
contract exists, an activation status tells you why it did not activate, and
only the second distinguishes "the platform said no" from "you did not give it
anything to work with". Both lines are worth logging, and neither substitutes
for the other.

### §10e — B is the shell's exit, not an app key (2026-08-20)

On Xbox the gamepad **B** button is routed as a back request:
`SystemNavigationManager::GetForCurrentView().BackRequested`. If no handler
sets `Handled(true)`, the shell reads that as "the app has nowhere left to go
back to" and **suspends the app to Home**. There is no separate "exit" event to
opt out of, and no manifest switch: the only lever is the `Handled` flag.

`MainPage.cpp` originally set `Handled(true)` only while an inference was
running, so B cancelled a reply mid-stream but closed the app on an idle chat.
The two behaviours came from one line, which is why the second one was easy to
miss at desk — nothing logs a shell-initiated suspend. The conversation itself
survived (`SaveCurrentConversation` runs at the end of every turn); what was
lost was the prompt box, the KV cache and the model load.

The handler now marks **every** `BackRequested` handled and branches inside:
cancel if running, no-op otherwise. Leaving the app stays on the Xbox (Guide)
button, which the shell owns and an AppContainer cannot intercept.

**What is verified, and what cannot be.** The cancel _decision_ is policy over
three booleans and now lives in `include/xllama/cancel_policy.h`, exhaustively
tested on the host (`tests/test_cancel_policy.cpp`, all eight combinations).
The `Handled(true)` _wiring_ has no automated test and cannot get one: the
regression was the shell suspending the app on an unhandled back request, and
nothing in-process can raise that. An autopilot `back` op was considered and
**rejected** — it would call `OnCancelClick` directly, exercising a path the B
button does not uniquely own, and ship a console gate named after a button it
never presses. That is §10d's boolean probe with a different label. Do not add
it. The irreducible check is one physical press on a Developer Mode console, and it
belongs in the release runbook, not in a gate that implies more than it proves.

**Cancelling goes through `OnCancelClick`, and that is load-bearing.** The
first version of this fix aborted inline — `m_abort.store(true)` plus a
disabled Cancel button — which reads correctly until you notice that
`SetRunning()` is called by three different jobs: inference, image generation
(`MainPage.cpp:2222`) and on-device training (`:1882`). So `m_is_running` means
"a job is running", not "text is running". `m_abort` is read only by the text
loop; images cancel through `diffuse-cancel.flag` and training through
`m_train_abort`. An inline abort therefore did the one thing worse than
nothing: it disabled the Cancel button while the image or the epoch kept
running, leaving no way to stop the job it claimed to have cancelled.
`OnCancelClick` already dispatches on all three flags, so B routes into it.

Two things this does **not** cover, by design:

- **`ContentDialog` consumes B first.** Settings, History and the image viewer
  are dialogs, and XAML closes the open dialog before the event reaches
  `BackRequested`. That is the wanted behaviour and needs no code.
- **An `App` designation may want the opposite.** The Xbox back-nav
  guideline for _apps_ (not games) is that back at the top level exits. xllama
  runs designated **Game** in Dev Home and this is a Developer Mode cut, so the suppression stands;
  revisit it with the App-vs-Game spike in
  [release-readiness.md](release-readiness.md).

## 11. GPU Truth — EP Attribution Without PIX

PIX for Xbox is GDK tooling gated behind the managed partner program; it is **not available for Developer Mode UWP**. GPU-vs-CPU execution truth is instead established by converging three surfaces (all verified against primary sources, ORT GenAI 0.13.2 / ORT 1.24.4):

1. **ORT profiling JSON (primary, definitive)**. `genai_config.json` → `session_options` accepts `enable_profiling` (a string: the profile file _path prefix_, producing `<prefix>_<timestamp>.json`) and `log_severity_level` (0 = VERBOSE). Every `<node>_kernel_time` event in the trace carries `args.provider` — literally `"DmlExecutionProvider"` or `"CPUExecutionProvider"`. Heavy kernels (MatMul/Attention) tagged CPU = silent fallback. This works regardless of ORT build flavor and log routing. Tooling: `scripts/profile-dml-run.sh` (config swap + run + fetch) and `scripts/analyze_ort_profile.py` (per-provider summary + greppable `VERDICT:` line).
   - _Profile location ladder_: the relative prefix resolves against the process CWD, which in AppContainer may be the read-only install root (ORT's profiler ofstream then fails silently). Step 1: the fetch script checks LocalState root **and** `models\<name>\`. Step 2: `--absolute-prefix` renders `genai_config-dml-profile.tpl.json` with an absolute LocalState path. Step 3 (definitive): `set_cwd_to_local_folder()` pins CWD to LocalState at bench startup (v0.3.2+ MSIX).
   - _Timing and integrity_: provider-tagged durations are ORT host trace intervals, not GPU hardware timestamps. Events may overlap and fused nodes hide internal layer boundaries. The analyzer's `--json-out report.json` retains provider/operator/node attribution and a SHA-256 binding to the raw profile; it does not infer hardware identity or inference success. `--strict` rejects truncated traces, invalid durations, missing kernel/session events and unknown providers. Without it, a recovered trace remains explicitly diagnostic with `VERDICT: INVALID-PROFILE`. `profile-dml-run.sh` uses strict analysis; incomplete evidence cannot pass its analysis stage. A structurally valid trace still needs the benchmark's run status and provenance gates.
2. **Device Portal telemetry (corroborating)**. `GET /api/resourcemanager/systemperf` exists on the Xbox device family and reports `GPUData.AvailableAdapters[]` with `EnginesUtilization[]` (0–1 per engine) and `DedicatedMemoryUsed`. System-wide, ~1 Hz — run a control pass with the CPU config to calibrate background noise. Tooling: `scripts/xbox-gpu-sample.sh`, integrated as `--gpu-sample` in the bench/profile scripts.
3. **In-app GPU memory (corroborating)**. `IDXGIAdapter3::QueryVideoMemoryInfo(LOCAL)` is callable from the AppContainer and is _per-process_: `CurrentUsage` climbing toward the model size after `OgaCreateModel` means the weights are resident on the GPU; `Budget` is the OS-granted ceiling (measured **3801 MB** on Series S with the package designated Game — trust this value over any hard-coded constant). Implemented as `gpu_mem_info()` in `src/bridge/platform.cpp`, logged pre-load/post-load/post-decode and exported as `gpu_mem_mb,gpu_budget_mb` bench CSV columns.

**Node-placement log caveat**: at `log_severity_level: 0` ORT emits "Node placements" lines from `session_state.cc`, but (a) only in full (non-minimal) ORT builds, and (b) ORT-core session logs may not route through the `OgaSetLogCallback` sink into `xllama.log`. Absence of the lines is not evidence — the profiling JSON is the primary probe.

**Fallbacks if the above is inconclusive** (not implemented; documentation only):

- Op inventory of the model graph (python + `onnx`, count `node.op_type` incl. `com.microsoft.*` domains) cross-referenced against the profiler's per-op CPU list to identify which ops force fallback.
- Full-vs-minimal ORT build probe: `strings onnxruntime.dll | grep "Node placements"` on the NuGet-restored DLL (affects only the log probe, not profiling).
- D3D12 debug layer: not viable in Developer Mode UWP (`DML_CREATE_DEVICE_FLAG_DEBUG` needs `DirectML.Debug.dll` and ORT creates the DML device internally); DXGI HRESULTs already surface through the SEH translator.

## 12. Why int4 Decode Is Slow on DirectML (not a missing kernel)

Desk-check dated 2026-07-08. Corrects the earlier wording that the int4 decode
collapse (8.8 tok/s) was a "missing fused int4 DML kernel" — the op is present
and GPU-executed; the limit is that DirectML's kernel is **non-fused**.

**Ground truth (verified locally)**:

- The ORT GenAI model builder `-p int4 -e dml` emits **225
  `com.microsoft::MatMulNBits`** nodes (`bits=4, block_size=32`) — a fused-op
  graph, not `DequantizeLinear`+`MatMul`. (`onnx` op inventory of the built
  `model.onnx`.)
- The profiled on-console run
  (`bench/results/profiles/20260707T144203Z/ort_profile_*.json`) shows the entire
  model as a single **`DmlFusedNode_0_0` on `DmlExecutionProvider`** (1549 ms,
  96% of kernel time); the only CPU kernels are `Gather` + `Cast` (0.1 ms). No
  `MatMulNBits` runs on CPU → **not a silent CPU fallback**.

**Root cause (verified against ORT source)**:

- DirectML **does** register `MatMulNBits`
  (`onnxruntime/core/providers/dml/.../Operators/OperatorRegistration.cpp`), but
  `DmlOperatorMatMulNBits.cpp` implements it as **`DML_DEQUANTIZE` (int4→fp16 on
  the GPU) + a full `DML_GEMM`** — it materialises the fp16 weight tensor. There
  is **no fused low-bit GPU GEMM**. In memory-bound decode (M=1) this reads the
  4-bit weights, writes a full fp16 weight matrix to VRAM, and reads it back —
  strictly **more** bandwidth than plain fp16, which is exactly why int4-DML
  (8.8) is _slower_ than fp16-DML (46.8 pre-fix; 44.4 on the `-v2` graph).
- The GenAI builder defaults `int4_accuracy_level = 4` for the CPU EP but **`0`
  for non-CPU EPs**. CPU's level 4 activates MLAS's fused int8 low-bit GEMM
  (`SQNBitGemm`) — the reason CPU int4 hits 68 tok/s. DML gets level 0 (fp16
  compute) and its kernel has no int8 fast path to switch into.
- ORT 1.19/1.20 int4 improvements ("QDQ INT4", int4 embeddings) were added to the
  **CPU and CUDA EPs only**; no DirectML fused low-bit kernel has shipped through
  DirectML 1.15.x. Published DirectML-GenAI INT4 models (Phi-3, Llama-3.1) note
  compute runs at fp16/fp32 accuracy — consistent with level 0.

**Consequence for xllama**: int4-on-DML has **no path to beat fp16-on-DML** for
decode by any quantization config we control, and fp16-on-DML (44.4 on the
shipping `-v2` graph; 46.8 pre-fix) still loses to CPU int4 (68). So **CPU int4 stays the decode default**, and the GPU's real
win is prefill (§5, reading 1 — realized for text by the `-v2` RMSNorm-decomposed
asset, #91 postmortem) and larger-model bandwidth. A genuinely fused
low-bit GPU GEMM would be a DirectML-team feature, not an ORT-side PR; treat GPU
int4 decode **through DirectML** as blocked upstream, not a local TODO. Our own
D3D12 compute shader is a separate path: the H6.3 Q4_K GEMV reads packed
weights at 143 GB/s on Series S ([phase15-re-opt.md](phase15-re-opt.md)
WS-E / H6.3). On that path a ggml backend (`d3d12`) decodes GGUF faster than the
CPU on 1.2B and 3B models, on by default for those two catalogue entries. The verdicts are in
[gguf-gpu-decode.md](gguf-gpu-decode.md), and this section's DirectML verdict
is unchanged.

**Config tests** (`int4_block_size=128`, `int4_accuracy_level=4` variants of
SmolLM2-360M) were **built but closed inconclusive 2026-07-09** — not console-
benched, and not a local lever. The §12 desk-check above stands (the kernel
structure predicts neither materially beats 8.8 tok/s); see `ROADMAP.md`
the historical Phase 3.5 / Phase 5 evidence in `CHANGELOG.md` and
`bench/results/`.

## 13. Training and adapters (RE inventory)

> Cross-link: full training pillar SSOT is
> [`training-architecture.md`](training-architecture.md). This section records
> **platform facts** only (what the Xbox UWP stack can and cannot do).

**NuGet pins are inference-only.** `uwp/packages.config` ships
`Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 and
`Microsoft.ML.OnnxRuntimeGenAI.DirectML` 0.14.1 — not an ORT **Training**
package. Those pins provide no ORT train loop. The llamacpp/unified variants
instead link the separate ggml-opt partial-FT engine (Lane B, gates PASS); it
does not turn ORT GenAI into a training runtime.

**ORT GenAI adapters ≠ training.** `strings` on the pinned
`onnxruntime-genai.dll` exposes `OgaCreateAdapters` / `OgaLoadAdapter` /
`OgaSetActiveAdapter` (inference-time adapter load) and the diagnostic
`No adapter is available for DML`. GenAI does not expose a gradient/train API
on this pin. DML adapter load is blocked; CPU-only adapter load is unproven in
xllama.

**llama.cpp** provides `llama_adapter_lora_*` for **runtime LoRA load** (forward)
and a separate WIP `llama-finetune` example that cites multi-ten-GB class memory
for small FP32 models — not a practical Series S path.

**Memory.** GPU budget remains **3801 MB** (§5/§7). Host PEFT on SmolLM2-360M
(r=8) trains ~1.64 M params — adapter state is PEFT-sized (tens of MB), so the
binding constraint for ORT ODT is **missing software**, not only VRAM for
LoRA-class adapters. Full fine-tune of catalogue models remains out of budget;
the ggml-opt Lane B experiment limits training to a supported last-block subset.

**AppContainer.** A train engine must be **app-local, signed, linked at build
time** (§3); Lane B follows that rule. No Python PEFT inside the sandbox.
Writable artefacts only under LocalState (§2).

**Architecture gate.** `training_device_supported(Device)` is compile-time true
only when `XLLAMA_DEVICE_TRAIN` is present (llamacpp/unified builds). The
`DeviceGgmlPartialFt` capability is **available** (host + console marker gates
PASS 2026-07-20: peak working set 1195 MiB, marker reproduced on the Series S);
ORT-only builds reject device jobs and still emit a failing
`training/result.done` marker instead of hanging the harness.

## 14. Memory ceilings and gates (Series S)

Three memory numbers recur in model and gate decisions. Each is measured or
decided once, here; other docs link the subsection instead of restating it.

### §14a — Heap ceiling: 4864 MB committed (2026-07-29)

**Measured**, Series S, MSIX 1.5.1.762, `ramceil.flag` via
`scripts/bench-ramceil.sh` (probe: `include/xllama/ramceil.h`), raw
`bench/results/phase15-ramceil.csv`: **4864 MB of heap committed, 4893 MiB peak
working set**, 38 × 128 MB steps with every page faulted in; `avail_phys` fell
from about 5113 MB to 240 MB. Narrative and the H2 decision it fed:
[phase7-hypotheses.md](phase7-hypotheses.md) §H2.

- It is a **lower bound**: the probe stopped on its own 256 MB `avail_phys`
  floor, not on a failed allocation.
- It is **headless**: no model, no XAML, no compositor. The in-app ceiling is
  lower by an amount the probe does not measure.
- It is a physics bound, **not headroom**: cite it, never quote it as a budget.

### §14b — Product peak gate: 3584 MiB (policy)

**Decided, not measured.** A catalogue model's peak working set must stay at or
under **3584 MiB** (3.5 GiB) on Series S. It started as the H4 acceptance bar
("peak < 3.5 GB", [phase7-hypotheses.md](phase7-hypotheses.md) §H4) and is the
gate the phase 16 scouting cards, the GGUF GPU decode criteria
([gguf-gpu-decode.md](gguf-gpu-decode.md)) and the MoE program G3 apply.
Host smoke uses the same number as its host gate for embedding and chat
candidates. It sits under the §14a ceiling on purpose; it is not a platform
limit (`include/xllama/ramceil.h` header comment).

**On the d3d12 path the working set already holds the GPU weights (2026-12-10, #1204).** On the Series S
the `D3D12_Weights` DEFAULT heap is counted in the process working set: a 512 MiB weight buffer raised the
working set by 509 MB and DXGI local usage by 513 MB ([#882 receipts](../bench/results/2026-12-01-d3d12-fault-large/README.md)), and a catalogue load
(`lfm2-2.6b`, `gpu_layers` 99) keeps a 1 MiB CPU weight buffer while its working set grows by the 1488 MiB
`D3D12_Weights` buffer ([E12 load log](research/evidence/2026-12-09-adr0010-control-lfm2-2.6b/README.md#load-memory-added-2026-12-10-1204)). The gate
for a GPU entry is therefore the peak working set alone, as for a CPU entry; adding the GPU current
(`gpu_mem_mb`, DXGI local usage) counts the weights twice. The E11–E16 rule on #704 used that sum and was
judged as written; a later rule uses the working set.

### §14c — App versus Game designation: GPU budget and available memory (2026-08-21)

**Measured**, Series S, package 1.5.5.922, `lfm25-350m`, same package switched
between designations (raw `bench/results/store-app-vs-game-2026-08-21.csv`):

| Designation | GPU budget (`QueryVideoMemoryInfo` LOCAL) | `avail_phys` after a 128 MB ramceil commit |
| ----------- | ----------------------------------------: | -----------------------------------------: |
| Game        |                                   3801 MB |                                    4983 MB |
| App         |                                    691 MB |                                     183 MB |

The App designation leaves the default CPU chat model working; the 1.2B and
larger models, DirectML and diffusion do not fit. The Game budget is the §7
figure. The App CPU throttle (Series X) is in
§5 (continued), "App designation on a Series X".

### §14d — Hardware peaks (roofline denominators)

The bandwidth and compute peaks that decode and prefill are compared with live
in `bench/hardware-peaks.json`, per SKU and path. Each value carries its unit,
whether it is `nominal` (a public spec value already cited in these docs),
`measured` (a committed probe result) or `derived` (computed from a cited value;
the JSON `note` gives the derivation), and its source. A value this project has
not measured, or whose public figure no repo doc cites, is `null` with kind
`NOT_MEASURED`; it is never estimated. The nominal and derived values cite the
Xbox product specifications recorded in
[gpu-acceleration-baseline.md](research/gpu-acceleration-baseline.md#platform-evidence-boundary).
A `measured` value must cite a committed raw record under `bench/results/` or
`docs/research/evidence/`, not a doc that quotes it. This project does not
measure on Series X, and the Series S `membw` run is not committed, so those
read ceilings are `null`. The Note column carries each derivation and caveat.

`scripts/generate-benchmark-summary.py` divides the derived decode bandwidth by
these peaks ([benchmarks.md](benchmarks.md#gpu-decode-in-context--known-hardware)).
`scripts/check-coherence.py` fails when this table and the JSON differ; edit the
JSON, then paste the table the check prints.

<!-- prettier-ignore-start -->
<!-- BEGIN HARDWARE PEAKS (bench/hardware-peaks.json) -->
<!-- Checked against bench/hardware-peaks.json by scripts/check-coherence.py. -->
| SKU | Path | Value | Kind | Source | Note |
| --- | --- | ---: | --- | --- | --- |
| Xbox Series S | DRAM bus, nominal | 224 GB/s | nominal | `docs/research/gpu-acceleration-baseline.md#platform-evidence-boundary` | Xbox product specification: 8 GB GDDR6 segment at 224 GB/s; the other 2 GB run at 56 GB/s. Also docs/technical-report.md §1 and docs/uwp-constraints.md §5. |
| Xbox Series S | CPU read ceiling, measured | — | NOT_MEASURED | — | The membw 8-thread read run is not committed under bench/results/, so it cannot be cited as a measured ceiling. |
| Xbox Series S | GPU read ceiling, measured | 143.06 GB/s | measured | `bench/results/phase15-gpugemv-h63.csv` | Highest committed GPU read rate: Q4_K GEMV rows packed-weight median, CI 1.6.0.1113 (kGpustepRowsBwGbs). The D3D12 STREAM probe read 119.07 GB/s (bench/results/phase15-gpubw.csv). |
| Xbox Series S | GPU int8 compute, derived | 16 TOPS | derived | `docs/research/gpu-acceleration-baseline.md#platform-evidence-boundary` | Derived, not a cited spec value: 4 x the cited 4 nominal TFLOPS fp32 (packed int8 dot product). |
| Xbox Series S | GPU fp16 compute, derived | 8 TFLOPS | derived | `docs/research/gpu-acceleration-baseline.md#platform-evidence-boundary` | Derived, not a cited spec value: 2 x the cited 4 nominal TFLOPS fp32 (packed fp16); docs/technical-report.md §1 gives ~8. |
| Xbox Series X | DRAM bus, nominal | 560 GB/s | nominal | `docs/research/gpu-acceleration-baseline.md#platform-evidence-boundary` | Xbox product specification: 10 GB GDDR6 segment at 560 GB/s; the other 6 GB run at 336 GB/s. |
| Xbox Series X | CPU read ceiling, measured | — | NOT_MEASURED | — | This project does not measure on Series X. |
| Xbox Series X | GPU read ceiling, measured | — | NOT_MEASURED | — | This project does not measure on Series X. |
| Xbox Series X | GPU int8 compute, derived | 48 TOPS | derived | `docs/research/gpu-acceleration-baseline.md#platform-evidence-boundary` | Derived, not a cited spec value: 4 x the cited 12 nominal TFLOPS fp32 (packed int8 dot product). |
| Xbox Series X | GPU fp16 compute, derived | 24 TFLOPS | derived | `docs/research/gpu-acceleration-baseline.md#platform-evidence-boundary` | Derived, not a cited spec value: 2 x the cited 12 nominal TFLOPS fp32 (packed fp16). |
<!-- END HARDWARE PEAKS -->
<!-- prettier-ignore-end -->

## 15. Hardware capability matrix

What each console offers, what a query from inside the package returns, what
each designation grants, and what this project has measured. Every cell cites
where the repo establishes it, or says why it cannot. Peak bandwidths and
arithmetic rates are not restated here: their only home is §14d and
`bench/hardware-peaks.json`, and the matrix names the JSON path instead.

Cell grammar, which `scripts/check-coherence.py` enforces inside the marked
block:

- A **value** carries at least one link to the repo file or section that
  establishes it. Links are relative; no outside source is cited that the
  linked repo doc does not already cite.
- **`NOT_MEASURED`** is followed by the probe or command that would fill it, or
  by a link explaining why no probe exists.
- **`NOT_APPLICABLE`** means the column cannot hold a value for that row.
- **Nominal spec** is the silicon as the repo docs cite it. **Exposed by API**
  is what a query inside the package returns. **App / Game** holds only
  receipts that record the designation (`app_memory_limit_mb` 1024 App, 5120
  Game, §5 continued and §14c). **Measured** is a committed probe result; it
  states the designation only when its receipt does.
- `GB/s`, `TFLOPS` and `TOPS` figures appear only in Storage rows. Every Peaks
  value links §14d.

The Series X table holds no project measurement: this project does not measure
on Series X, and results from external operators are not inputs here. Every
Series X cell outside the nominal column is `NOT_MEASURED` or
`NOT_APPLICABLE`, and the check fails otherwise (`CAPABILITY_UNMEASURED_SKUS`). How a cell changes, and the exact commands for each, are in
[console-validation-runbook.md](console-validation-runbook.md#capability-discovery-package).
Hardware validation is open on both SKUs.

`--capabilities` is the `bench-d3d12-selftest.sh` option that writes the
feature-query report (`d3d12be-capabilities.json`, fields in
[platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary)).
Series S captures are committed for App and Game
([2026-11-29](../bench/results/2026-11-29-d3d12-queue-capabilities/README.md),
[2026-11-30](../bench/results/2026-11-30-d3d12-capture-no-queue/README.md));
none exists for Series X. Open PR #765 checks the
same collector against a real Windows WARP adapter; that is not a console
receipt.

<!-- BEGIN CAPABILITY MATRIX -->

### §15a — Xbox Series S

| Area    | Capability                             | Nominal spec                                                                                                                                                                                         | Exposed by API                                                                                                                                                                                                                                                                                                                                                                     | App / Game                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Measured                                                                                                                                                                                                                                                                |
| ------- | -------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CPU     | Cores and logical processors           | 8 Zen 2 cores ([technical report](technical-report.md#1-the-machine-as-seen-from-an-app))                                                                                                            | `logical_cpus=8` in `[resources]` ([1.7.0.1587 receipt](research/evidence/2026-11-15-adr0010-control-2/receipt.json))                                                                                                                                                                                                                                                              | App: NOT_MEASURED — `exclusive_cpus` from an App `[resources]` line ([runbook](console-validation-runbook.md#capability-discovery-package)) · Game: `exclusive_cpus=6` ([1.7.0.1587 receipt](research/evidence/2026-11-15-adr0010-control-2/receipt.json))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | NOT_APPLICABLE — a count; usable workers are the next row                                                                                                                                                                                                               |
| CPU     | Usable worker threads                  | NOT_APPLICABLE — not a spec value                                                                                                                                                                    | NOT_APPLICABLE — no API reports it                                                                                                                                                                                                                                                                                                                                                 | App: NOT_MEASURED — needs a UI-process thread sweep past the launch window ([§5 continued](#5-continued--disk-availability-and-the-appgame-lever)) · Game: NOT_MEASURED — the thread sweeps do not record the designation ([§5f](#5f--cpu-threading-prefill-does-not-scale-and-t8-is-worse-than-recorded-2026-07-21))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 6; t7 and t8 are slower ([§5f](#5f--cpu-threading-prefill-does-not-scale-and-t8-is-worse-than-recorded-2026-07-21), [hardware bound](phase7-hypotheses.md#hardware-bound-measured))                                                                                     |
| CPU     | Vector ISA                             | NOT_MEASURED — no repo doc cites the CPU extension list ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                      | NOT_MEASURED — no CPUID probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                                                                                                                                                                                       | App: AVX2 code runs in the 1.7.0.1667 App arm ([store-app-vs-game-2026-11-18.csv](../bench/results/store-app-vs-game-2026-11-18.csv)) · Game: AVX2 code runs in the 1.7.0.1667 Game arm ([store-app-vs-game-2026-11-18.csv](../bench/results/store-app-vs-game-2026-11-18.csv))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | The Release build is `/arch:AVX2` ([uwp/xllama.vcxproj](../uwp/xllama.vcxproj)) and every console benchmark runs it ([benchmarks.md](benchmarks.md)); wider extensions unmeasured                                                                                       |
| CPU     | Caches                                 | NOT_MEASURED — no repo doc cites cache sizes ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                 | NOT_MEASURED — no cache-topology probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                                                                                                                                                                              | App: NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary)) · Game: NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | NOT_MEASURED — per-core cache residency is unmeasured ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                                                           |
| GPU     | Architecture and compute units         | RDNA 2, 20 CUs ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                               | NOT_APPLICABLE — D3D12 reports no CU count                                                                                                                                                                                                                                                                                                                                         | App: NOT_APPLICABLE — silicon, not a designation grant · Game: NOT_APPLICABLE — silicon, not a designation grant                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | NOT_APPLICABLE — a spec value                                                                                                                                                                                                                                           |
| GPU     | Feature level                          | 11_0 for App and Game in Microsoft's UWP table ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                               | `feature_level_through_12_1` = 11.0 in both Series S receipts ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json), [Game receipt](../bench/results/2026-11-30-d3d12-capture-no-queue/game-1.12.0.3059.capabilities.json))                                                                                                       | App: 11.0 ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json)) · Game: 11.0 ([Game receipt](../bench/results/2026-11-30-d3d12-capture-no-queue/game-1.12.0.3059.capabilities.json))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | NOT_APPLICABLE — a query, not a measurement                                                                                                                                                                                                                             |
| GPU     | Shader model                           | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                      | 6.4, unclamped under Game: `shader_model_highest` (schema 4) is the value the runtime returns ([Game receipt](../bench/results/2026-12-08-d3d12-raw-shader-model/game-1.12.0.3665.capabilities.json)); the App receipt has only `shader_model_through_6_4`, clamped to 6.4 ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json)) | App: 6.4, clamped ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json)) · Game: 6.4, unclamped ([Game receipt](../bench/results/2026-12-08-d3d12-raw-shader-model/game-1.12.0.3665.capabilities.json))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | The cs_6_4 `dot4` kernel ran and passed G1 ([gpugemv-h63.csv](../bench/results/phase15-gpugemv-h63.csv), [H6.3](phase15-re-opt.md#ws-e--h63--multi-row-q4_k-gemv-k3-measured-2026-10-01))                                                                               |
| GPU     | Wave ops                               | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                      | `wave_ops` = true in both receipts ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json), [Game receipt](../bench/results/2026-11-30-d3d12-capture-no-queue/game-1.12.0.3059.capabilities.json))                                                                                                                                  | App: true ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json)) · Game: true ([Game receipt](../bench/results/2026-11-30-d3d12-capture-no-queue/game-1.12.0.3059.capabilities.json))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | NOT_MEASURED — no committed kernel uses wave intrinsics; `wave32` reduces in groupshared memory ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                 |
| GPU     | Wave lane count                        | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                      | `wave_lane_count_min` = `wave_lane_count_max` = 64 in both receipts ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json), [Game receipt](../bench/results/2026-11-30-d3d12-capture-no-queue/game-1.12.0.3059.capabilities.json))                                                                                                 | App: 64 / 64 ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json)) · Game: 64 / 64 ([Game receipt](../bench/results/2026-11-30-d3d12-capture-no-queue/game-1.12.0.3059.capabilities.json))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | NOT_APPLICABLE — a query, not a measurement                                                                                                                                                                                                                             |
| GPU     | Native 16-bit shader ops               | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                      | `native_16bit_shader_ops` = false in both receipts ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json), [Game receipt](../bench/results/2026-11-30-d3d12-capture-no-queue/game-1.12.0.3059.capabilities.json))                                                                                                                  | App: false ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json)) · Game: false ([Game receipt](../bench/results/2026-11-30-d3d12-capture-no-queue/game-1.12.0.3059.capabilities.json))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | NOT_MEASURED — no committed kernel uses native 16-bit types; FP16 DirectML graphs are separate evidence ([§5](#5-directml-works-on-gpu-headless-but-loses-to-cpu-on-small-models))                                                                                      |
| GPU     | Packed int8 dot product                | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                      | `dot4add_i8packed` needs shader model 6.4, which the device reports (row above, [gpugemv-h63.csv](../bench/results/phase15-gpugemv-h63.csv))                                                                                                                                                                                                                                       | App: NOT_MEASURED — `scripts/bench-gpugemv.sh` beside an App `[resources]` line · Game: NOT_MEASURED — the h63 run does not record the designation; `scripts/bench-gpugemv.sh` beside a Game `[resources]` line                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | The `dot4` Q4_K GEMV passed G1 on CI 1.6.0.1113 ([gpugemv-h63.csv](../bench/results/phase15-gpugemv-h63.csv), [gguf-gpu-decode.md](gguf-gpu-decode.md))                                                                                                                 |
| GPU     | Binding, heap tiers and root signature | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                      | Resource binding tier 3, resource heap tier 2, root signature 1.1 in both receipts ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json), [Game receipt](../bench/results/2026-11-30-d3d12-capture-no-queue/game-1.12.0.3059.capabilities.json))                                                                                  | App: tier 3 / tier 2 / 1.1 ([App receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json)) · Game: tier 3 / tier 2 / 1.1 ([Game receipt](../bench/results/2026-11-30-d3d12-capture-no-queue/game-1.12.0.3059.capabilities.json))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | The selftest ran with its root signature; the highest supported version is unrecorded ([v1.11.0 selftest](../bench/results/2026-11-27-v1110-series-s-release/receipts/d3d12-selftest-ee6a718-off.csv))                                                                  |
| GPU     | Compute and copy queues                | NOT_APPLICABLE — retail specs give no queue facts ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                            | DIRECT: every D3D12 probe creates one ([v1.11.0 selftest](../bench/results/2026-11-27-v1110-series-s-release/receipts/d3d12-selftest-ee6a718-off.csv)); COMPUTE and COPY: [2026-11-29 queue receipts](../bench/results/2026-11-29-d3d12-queue-capabilities/README.md), created by the capability capture up to receipt schema 2; the capture creates no queue since #933           | App: DIRECT, COMPUTE and COPY created ([receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/app-1.11.1.2785.capabilities.json)) · Game: DIRECT and COMPUTE created; the old capture's COPY returned `0x8007000E` and the device was then removed ([receipt](../bench/results/2026-11-29-d3d12-queue-capabilities/game-1.11.1.2785.capabilities.json)). Traced by five probe campaigns (#941): a COPY queue is created after every stage of the backend's init and the selftest ([receipt](../bench/results/2026-12-01-d3d12-queue-init/README.md)); the device hangs (`0x887A0006`) right after a COMPUTE queue is released on the backend's device after the selftest, 4 of 6 launches, against 0 of 6 with the COMPUTE queue kept and 0 of 6 with DIRECT only; one console, one firmware ([receipt](../bench/results/2026-12-01-d3d12-queue-isolate/README.md)). The backend never releases a COMPUTE queue | DIRECT dispatch timing is calibrated ([timing evidence](research/evidence/2026-11-16-d3d12-dispatch-timing/README.md)); engine overlap is unmeasured                                                                                                                    |
| GPU     | Cache-coherent UMA                     | Unified GDDR6 ([technical report](technical-report.md#1-the-machine-as-seen-from-an-app))                                                                                                            | `uma=1`, `cc_uma=1` ([gpustep-d1.csv](../bench/results/phase15-gpustep-d1.csv))                                                                                                                                                                                                                                                                                                    | App: NOT_MEASURED — `scripts/bench-gpustep.sh` beside an App `[resources]` line · Game: NOT_MEASURED — the D1 run does not record the designation; `scripts/bench-gpustep.sh` beside a Game `[resources]` line                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | The backend requires coherent UMA ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary)) and its 24-case selftest ran ([v1.11.0 selftest](../bench/results/2026-11-27-v1110-series-s-release/receipts/d3d12-selftest-ee6a718-off.csv)) |
| Memory  | Capacity and process limit             | 10 GB GDDR6 ([technical report](technical-report.md#1-the-machine-as-seen-from-an-app)); Microsoft documents 1 GB for an App ([§5 continued](#5-continued--disk-availability-and-the-appgame-lever)) | `app_memory_limit_mb` in `[resources]` ([1.7.0.1587 receipt](research/evidence/2026-11-15-adr0010-control-2/receipt.json))                                                                                                                                                                                                                                                         | App: NOT_MEASURED — the 1.7.0.1667 App arm logged 1024 MB ([release-readiness §6](release-readiness.md#6-spike-procedure--app-vs-game-resources)), but no committed receipt holds that line; an App `[resources]` line ([runbook](console-validation-runbook.md#capability-discovery-package)) · Game: 5120 MB on 1.7.0.1587 ([1.7.0.1587 receipt](research/evidence/2026-11-15-adr0010-control-2/receipt.json))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | `avail_phys` after a 128 MB commit: App 183 MB, Game 4983 MB ([§14c](#14c--app-versus-game-designation-gpu-budget-and-available-memory-2026-08-21))                                                                                                                     |
| Memory  | GPU LOCAL budget                       | NOT_APPLICABLE — a per-process OS budget, not a silicon spec                                                                                                                                         | `QueryVideoMemoryInfo(LOCAL).Budget` ([§7](#7-gpu-memory-pool--detail))                                                                                                                                                                                                                                                                                                            | App: 691 MB ([§14c](#14c--app-versus-game-designation-gpu-budget-and-available-memory-2026-08-21), [store-app-vs-game-2026-08-21.csv](../bench/results/store-app-vs-game-2026-08-21.csv)) · Game: 3801 MB ([§14c](#14c--app-versus-game-designation-gpu-budget-and-available-memory-2026-08-21), [store-app-vs-game-2026-08-21.csv](../bench/results/store-app-vs-game-2026-08-21.csv))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | A 1B fp16 DirectML model loads, then inference runs out of memory ([§7](#7-gpu-memory-pool--detail))                                                                                                                                                                    |
| Memory  | Heap ceiling                           | NOT_APPLICABLE — not a spec value                                                                                                                                                                    | NOT_APPLICABLE — found by committing memory, not by a query                                                                                                                                                                                                                                                                                                                        | App: NOT_MEASURED — `scripts/bench-ramceil.sh` on App · Game: at least 4864 MB committed, headless; the run's `gpu_budget_mb` 3801 is the Game budget ([phase15-ramceil.csv](../bench/results/phase15-ramceil.csv), [§14a](#14a--heap-ceiling-4864-mb-committed-2026-07-29), [§14c](#14c--app-versus-game-designation-gpu-budget-and-available-memory-2026-08-21))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | At least 4864 MB, a lower bound ([§14a](#14a--heap-ceiling-4864-mb-committed-2026-07-29))                                                                                                                                                                               |
| Peaks   | DRAM bus                               | `dram_nominal` in [§14d](#14d--hardware-peaks-roofline-denominators)                                                                                                                                 | NOT_APPLICABLE — no API reports it                                                                                                                                                                                                                                                                                                                                                 | App: NOT_APPLICABLE — a bus spec · Game: NOT_APPLICABLE — a bus spec                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | NOT_APPLICABLE — a spec value; the next rows are measured paths                                                                                                                                                                                                         |
| Peaks   | CPU read                               | NOT_APPLICABLE — a path, not a spec                                                                                                                                                                  | NOT_APPLICABLE — no API reports it                                                                                                                                                                                                                                                                                                                                                 | App: NOT_MEASURED — `membw.flag` beside an App `[resources]` line · Game: NOT_MEASURED — no committed `membw` record; issue #842 tracks one ([§14d](#14d--hardware-peaks-roofline-denominators))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | NOT_MEASURED — `cpu_read_measured` is null in [§14d](#14d--hardware-peaks-roofline-denominators): the `membw.flag` run is not committed under `bench/results/` (#842)                                                                                                   |
| Peaks   | GPU read                               | NOT_APPLICABLE — a path, not a spec                                                                                                                                                                  | NOT_APPLICABLE — no API reports it                                                                                                                                                                                                                                                                                                                                                 | App: NOT_MEASURED — `scripts/bench-gpugemv.sh` beside an App `[resources]` line · Game: NOT_MEASURED — the h63 run does not record the designation ([§14d](#14d--hardware-peaks-roofline-denominators))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | `gpu_read_measured` in [§14d](#14d--hardware-peaks-roofline-denominators); the XAML compositor lowers it ([§7](#7-gpu-memory-pool--detail))                                                                                                                             |
| Peaks   | fp16 arithmetic                        | `fp16_compute`, derived, in [§14d](#14d--hardware-peaks-roofline-denominators)                                                                                                                       | NOT_APPLICABLE — no API reports it                                                                                                                                                                                                                                                                                                                                                 | App: NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators)) · Game: NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators))                                                                                                                                                               |
| Peaks   | int8 arithmetic                        | `int8_compute`, derived, in [§14d](#14d--hardware-peaks-roofline-denominators)                                                                                                                       | NOT_APPLICABLE — no API reports it                                                                                                                                                                                                                                                                                                                                                 | App: NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators)) · Game: NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators))                                                                                                                                                               |
| Storage | Sequential read                        | Up to 2.4 GB/s raw NVMe, vendor spec ([physics](ssd-inference-assessment.md#2-the-physics))                                                                                                          | `FILE_FLAG_NO_BUFFERING` is accepted in the AppContainer ([diskbw](ssd-inference-assessment.md#4-measured-sandboxed-nvme-read-bandwidth-diskbw))                                                                                                                                                                                                                                   | App: NOT_MEASURED — `scripts/bench-diskbw.sh` beside an App `[resources]` line · Game: NOT_MEASURED — the 2026-08-18 run does not record the designation; `scripts/bench-diskbw.sh` beside a Game `[resources]` line                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | About 2.0 GB/s, 1 thread, unbuffered, crossbuild 1.5.4.900 ([diskbw](ssd-inference-assessment.md#4-measured-sandboxed-nvme-read-bandwidth-diskbw), [diskbw.csv](../bench/results/diskbw.csv))                                                                           |
| Storage | Random 2 MiB read                      | NOT_APPLICABLE — the spec gives one raw rate                                                                                                                                                         | NOT_APPLICABLE — no API reports it                                                                                                                                                                                                                                                                                                                                                 | App: NOT_MEASURED — `scripts/bench-diskbw.sh` beside an App `[resources]` line · Game: NOT_MEASURED — the 2026-08-18 run does not record the designation; `scripts/bench-diskbw.sh` beside a Game `[resources]` line                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 1.55 to 1.76 GB/s, 1 to 4 threads, same run ([diskbw](ssd-inference-assessment.md#4-measured-sandboxed-nvme-read-bandwidth-diskbw), [diskbw.csv](../bench/results/diskbw.csv))                                                                                          |
| Storage | Per-file cap                           | NOT_APPLICABLE — a format limit, not hardware                                                                                                                                                        | 2 GB ONNX protobuf single file ([§8](#8-appcontainer-filesystem-walk-weakly_canonical))                                                                                                                                                                                                                                                                                            | App: NOT_APPLICABLE — a format limit · Game: NOT_APPLICABLE — a format limit                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | External data over 2 GB loads with the patched ORT DLL ([§8](#8-appcontainer-filesystem-walk-weakly_canonical))                                                                                                                                                         |
| Storage | DirectStorage                          | NOT_APPLICABLE — a software API, not a spec                                                                                                                                                          | NOT_MEASURED — no probe exists; the Windows SDK is a desktop experiment here ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                                                                                                                                               | App: NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary)) · Game: NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                                                                                  |
| Storage | Memory-mapped model files              | NOT_APPLICABLE — a sandbox rule, not a spec                                                                                                                                                          | POSIX `mmap` is unavailable; `CreateFileMappingFromApp` was tried and reverted ([§1](#1-no-posix-mmap))                                                                                                                                                                                                                                                                            | App: NOT_MEASURED — the 2026-07-14 trial does not record the designation ([§1](#1-no-posix-mmap)) · Game: NOT_MEASURED — the 2026-07-14 trial does not record the designation ([§1](#1-no-posix-mmap))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | No load-time benefit; GGUF weights load into the heap ([§1](#1-no-posix-mmap))                                                                                                                                                                                          |

### §15b — Xbox Series X

| Area    | Capability                             | Nominal spec                                                                                                                                    | Exposed by API                                                                                                                                                                          | App / Game                                                                                                                                                                                                                                                                                                                                                                                   | Measured                                                                                                                                                    |
| ------- | -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CPU     | Cores and logical processors           | 8 Zen 2 cores ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                           | NOT_MEASURED — `logical_cpus` from a `[resources]` line ([runbook](console-validation-runbook.md#capability-discovery-package))                                                         | App: NOT_MEASURED — `exclusive_cpus` from an App `[resources]` line · Game: NOT_MEASURED — `exclusive_cpus` from a Game `[resources]` line                                                                                                                                                                                                                                                   | NOT_APPLICABLE — a count; usable workers are the next row                                                                                                   |
| CPU     | Usable worker threads                  | NOT_APPLICABLE — not a spec value                                                                                                               | NOT_APPLICABLE — no API reports it                                                                                                                                                      | App: NOT_MEASURED — UI-process thread sweep past the launch window ([§5 continued](#5-continued--disk-availability-and-the-appgame-lever)) · Game: NOT_MEASURED — `scripts/bench-xbox-ort.sh --threads` sweep                                                                                                                                                                                | NOT_MEASURED — `scripts/bench-xbox-ort.sh --threads` sweep                                                                                                  |
| CPU     | Vector ISA                             | NOT_MEASURED — no repo doc cites the CPU extension list ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary)) | NOT_MEASURED — no CPUID probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                            | App: NOT_MEASURED — any `scripts/bench-xbox-ort.sh` run beside an App `[resources]` line · Game: NOT_MEASURED — any `scripts/bench-xbox-ort.sh` run beside a Game `[resources]` line                                                                                                                                                                                                         | NOT_MEASURED — any `scripts/bench-xbox-ort.sh` run of the `/arch:AVX2` build                                                                                |
| CPU     | Caches                                 | NOT_MEASURED — no repo doc cites cache sizes ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))            | NOT_MEASURED — no cache-topology probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                   | App: NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary)) · Game: NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                                                                   | NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                      |
| GPU     | Architecture and compute units         | RDNA 2, 52 CUs ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                          | NOT_APPLICABLE — D3D12 reports no CU count                                                                                                                                              | App: NOT_APPLICABLE — silicon, not a designation grant · Game: NOT_APPLICABLE — silicon, not a designation grant                                                                                                                                                                                                                                                                             | NOT_APPLICABLE — a spec value                                                                                                                               |
| GPU     | Feature level                          | 11_0 for App and Game in Microsoft's UWP table ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))          | NOT_MEASURED — `feature_level` from `scripts/bench-d3d12-selftest.sh --hardware xbox-series-x --capabilities`                                                                           | App: NOT_MEASURED — `--capabilities` on an App run · Game: NOT_MEASURED — `--capabilities` on a Game run                                                                                                                                                                                                                                                                                     | NOT_APPLICABLE — a query, not a measurement                                                                                                                 |
| GPU     | Shader model                           | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                 | NOT_MEASURED — `shader_model` from `--capabilities`                                                                                                                                     | App: NOT_MEASURED — `--capabilities` on an App run · Game: NOT_MEASURED — `--capabilities` on a Game run                                                                                                                                                                                                                                                                                     | NOT_MEASURED — the `cs_6_4` `dot4` kernel in `scripts/bench-gpugemv.sh`                                                                                     |
| GPU     | Wave ops                               | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                 | NOT_MEASURED — `OPTIONS1.WaveOps` from `--capabilities`                                                                                                                                 | App: NOT_MEASURED — `--capabilities` on an App run · Game: NOT_MEASURED — `--capabilities` on a Game run                                                                                                                                                                                                                                                                                     | NOT_MEASURED — no committed kernel uses wave intrinsics ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))             |
| GPU     | Wave lane count                        | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                 | NOT_MEASURED — `WaveLaneCountMin` and `WaveLaneCountMax` from `--capabilities`                                                                                                          | App: NOT_MEASURED — `--capabilities` on an App run · Game: NOT_MEASURED — `--capabilities` on a Game run                                                                                                                                                                                                                                                                                     | NOT_APPLICABLE — a query, not a measurement                                                                                                                 |
| GPU     | Native 16-bit shader ops               | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                 | NOT_MEASURED — `OPTIONS4.Native16BitShaderOpsSupported` from `--capabilities`                                                                                                           | App: NOT_MEASURED — `--capabilities` on an App run · Game: NOT_MEASURED — `--capabilities` on a Game run                                                                                                                                                                                                                                                                                     | NOT_MEASURED — no committed kernel uses native half-precision types ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary)) |
| GPU     | Packed int8 dot product                | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                 | NOT_MEASURED — follows from `shader_model` in `--capabilities`                                                                                                                          | App: NOT_MEASURED — `scripts/bench-gpugemv.sh` beside an App `[resources]` line · Game: NOT_MEASURED — `scripts/bench-gpugemv.sh` beside a Game `[resources]` line                                                                                                                                                                                                                           | NOT_MEASURED — the `dot4` rows of `scripts/bench-gpugemv.sh`                                                                                                |
| GPU     | Binding, heap tiers and root signature | NOT_APPLICABLE — retail specs give none ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                 | NOT_MEASURED — binding and resource heap tiers and the root signature version from `--capabilities`                                                                                     | App: NOT_MEASURED — `--capabilities` on an App run · Game: NOT_MEASURED — `--capabilities` on a Game run                                                                                                                                                                                                                                                                                     | NOT_APPLICABLE — a query, not a measurement                                                                                                                 |
| GPU     | Compute and copy queues                | NOT_APPLICABLE — retail specs give no queue facts ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))       | NOT_MEASURED — `scripts/bench-d3d12-queues.sh`, a probe that owns its device ([queue probe](gguf-gpu-decode.md#console-queue-probe-d3d12queuesflag)); `--capabilities` creates no queue | App: NOT_MEASURED — `scripts/bench-d3d12-queues.sh`, a probe that owns its device ([queue probe](gguf-gpu-decode.md#console-queue-probe-d3d12queuesflag)); `--capabilities` creates no queue · Game: NOT_MEASURED — `scripts/bench-d3d12-queues.sh`, a probe that owns its device ([queue probe](gguf-gpu-decode.md#console-queue-probe-d3d12queuesflag)); `--capabilities` creates no queue | NOT_MEASURED — no overlap capture exists for either SKU ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))             |
| GPU     | Cache-coherent UMA                     | Integrated GPU ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                          | NOT_MEASURED — `uma` and `cc_uma` from `scripts/bench-gpustep.sh` or `--capabilities`                                                                                                   | App: NOT_MEASURED — `scripts/bench-gpustep.sh` beside an App `[resources]` line · Game: NOT_MEASURED — `scripts/bench-gpustep.sh` beside a Game `[resources]` line                                                                                                                                                                                                                           | NOT_MEASURED — `scripts/bench-d3d12-selftest.sh --hardware xbox-series-x`                                                                                   |
| Memory  | Capacity and process limit             | 16 GB GDDR6 ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                             | NOT_MEASURED — `app_memory_limit_mb` from a `[resources]` line                                                                                                                          | App: NOT_MEASURED — an App `[resources]` line · Game: NOT_MEASURED — a Game `[resources]` line                                                                                                                                                                                                                                                                                               | NOT_MEASURED — `avail_phys_mb` from `scripts/bench-ramceil.sh`                                                                                              |
| Memory  | GPU LOCAL budget                       | NOT_APPLICABLE — a per-process OS budget, not a silicon spec                                                                                    | NOT_MEASURED — `gpu_budget_mb` from `scripts/bench-ramceil.sh` ([H8](phase7-hypotheses.md#h8--series-x-gpu-budget-for-1b-fp16-dml))                                                     | App: NOT_MEASURED — `scripts/bench-ramceil.sh` on App · Game: NOT_MEASURED — `scripts/bench-ramceil.sh` on Game                                                                                                                                                                                                                                                                              | NOT_MEASURED — H8 is open ([H8](phase7-hypotheses.md#h8--series-x-gpu-budget-for-1b-fp16-dml))                                                              |
| Memory  | Heap ceiling                           | NOT_APPLICABLE — not a spec value                                                                                                               | NOT_APPLICABLE — found by committing memory, not by a query                                                                                                                             | App: NOT_MEASURED — `scripts/bench-ramceil.sh` on App · Game: NOT_MEASURED — `scripts/bench-ramceil.sh` on Game                                                                                                                                                                                                                                                                              | NOT_MEASURED — `scripts/bench-ramceil.sh`                                                                                                                   |
| Peaks   | DRAM bus                               | `dram_nominal` in [§14d](#14d--hardware-peaks-roofline-denominators)                                                                            | NOT_APPLICABLE — no API reports it                                                                                                                                                      | App: NOT_APPLICABLE — a bus spec · Game: NOT_APPLICABLE — a bus spec                                                                                                                                                                                                                                                                                                                         | NOT_APPLICABLE — a spec value; the next rows are measured paths                                                                                             |
| Peaks   | CPU read                               | NOT_APPLICABLE — a path, not a spec                                                                                                             | NOT_APPLICABLE — no API reports it                                                                                                                                                      | App: NOT_MEASURED — `membw.flag` beside an App `[resources]` line · Game: NOT_MEASURED — `membw.flag` beside a Game `[resources]` line                                                                                                                                                                                                                                                       | NOT_MEASURED — `cpu_read_measured` is null in [§14d](#14d--hardware-peaks-roofline-denominators); `membw.flag`                                              |
| Peaks   | GPU read                               | NOT_APPLICABLE — a path, not a spec                                                                                                             | NOT_APPLICABLE — no API reports it                                                                                                                                                      | App: NOT_MEASURED — `scripts/bench-gpugemv.sh` beside an App `[resources]` line · Game: NOT_MEASURED — `scripts/bench-gpugemv.sh` beside a Game `[resources]` line                                                                                                                                                                                                                           | NOT_MEASURED — `gpu_read_measured` is null in [§14d](#14d--hardware-peaks-roofline-denominators); `scripts/bench-gpugemv.sh`                                |
| Peaks   | fp16 arithmetic                        | `fp16_compute`, derived, in [§14d](#14d--hardware-peaks-roofline-denominators)                                                                  | NOT_APPLICABLE — no API reports it                                                                                                                                                      | App: NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators)) · Game: NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators))                                                                                                                                                             | NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators))                                                   |
| Peaks   | int8 arithmetic                        | `int8_compute`, derived, in [§14d](#14d--hardware-peaks-roofline-denominators)                                                                  | NOT_APPLICABLE — no API reports it                                                                                                                                                      | App: NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators)) · Game: NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators))                                                                                                                                                             | NOT_MEASURED — no arithmetic-throughput probe exists ([§14d](#14d--hardware-peaks-roofline-denominators))                                                   |
| Storage | Sequential read                        | Up to 2.4 GB/s raw NVMe on both SKUs ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                    | NOT_MEASURED — the `unbuffered` column of `scripts/bench-diskbw.sh`                                                                                                                     | App: NOT_MEASURED — `scripts/bench-diskbw.sh` beside an App `[resources]` line · Game: NOT_MEASURED — `scripts/bench-diskbw.sh` beside a Game `[resources]` line                                                                                                                                                                                                                             | NOT_MEASURED — `scripts/bench-diskbw.sh`                                                                                                                    |
| Storage | Random 2 MiB read                      | NOT_APPLICABLE — the spec gives one raw rate                                                                                                    | NOT_APPLICABLE — no API reports it                                                                                                                                                      | App: NOT_MEASURED — `scripts/bench-diskbw.sh` beside an App `[resources]` line · Game: NOT_MEASURED — `scripts/bench-diskbw.sh` beside a Game `[resources]` line                                                                                                                                                                                                                             | NOT_MEASURED — `scripts/bench-diskbw.sh`                                                                                                                    |
| Storage | Per-file cap                           | NOT_APPLICABLE — a format limit, not hardware                                                                                                   | NOT_APPLICABLE — the ONNX protobuf single-file limit is a format rule on every SKU ([§8](#8-appcontainer-filesystem-walk-weakly_canonical))                                             | App: NOT_APPLICABLE — a format limit · Game: NOT_APPLICABLE — a format limit                                                                                                                                                                                                                                                                                                                 | NOT_MEASURED — `scripts/bench-xbox-ort.sh` on an external-data model ([§8](#8-appcontainer-filesystem-walk-weakly_canonical))                               |
| Storage | DirectStorage                          | NOT_APPLICABLE — a software API, not a spec                                                                                                     | NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                  | App: NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary)) · Game: NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                                                                                                                   | NOT_MEASURED — no probe exists ([platform evidence](research/gpu-acceleration-baseline.md#platform-evidence-boundary))                                      |
| Storage | Memory-mapped model files              | NOT_APPLICABLE — a sandbox rule, not a spec                                                                                                     | NOT_MEASURED — the §1 trial ran on Series S only ([§1](#1-no-posix-mmap))                                                                                                               | App: NOT_MEASURED — no Series X trial ([§1](#1-no-posix-mmap)) · Game: NOT_MEASURED — no Series X trial ([§1](#1-no-posix-mmap))                                                                                                                                                                                                                                                             | NOT_MEASURED — no Series X trial ([§1](#1-no-posix-mmap))                                                                                                   |

<!-- END CAPABILITY MATRIX -->

Gaps no probe in the repo fills: DirectStorage availability, CPUID and cache
topology, arithmetic throughput, and COMPUTE/COPY engine overlap. The
discovery package lists them as open rows, not as runs.
