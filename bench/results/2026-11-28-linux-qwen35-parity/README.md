# Qwen3.5-0.8B Linux CPU qualification, November 28, 2026

Four paired runs compared [baseline A](https://github.com/gianlucamazza/xllama/commit/827c22af2d361a4b6e185e332a50ef9a3c335609) with the integrated GPU program running its CPU inference path. B was built at local commit `8f7b54e276c8374ec6326382830a03602ec08bff`, tree `6cc59ea158ddc1ec5d877094b346d67720a2e42b`. Its inference and build sources match the [public qualification snapshot](https://github.com/gianlucamazza/xllama/commit/2f81d73d548eefdab637450f38fcc59405c49093). The five changed paths are the research report and four CI workflows. Both used the project's patched llama.cpp pin `d81235049384534c167caea52b85a694f6103d14`. The [receipt](receipt.json) binds both CLIs, their four llama/ggml shared libraries, the model, raw prompt and generated stdout by SHA-256.

| Median across four measured pairs | Baseline A | Candidate B |
| --------------------------------- | ---------: | ----------: |
| Prefill (tokens/s)                |       14.4 |        12.6 |
| Decode (tokens/s)                 |      5.405 |       5.435 |
| CLI model load (ms)               |    1,563.5 |     1,691.5 |
| Launch to first stdout byte (ms)  |    2,432.4 |     2,700.0 |
| Launch to process exit (ms)       |    4,027.5 |     4,291.9 |
| Peak process RSS (MiB)            |        785 |         785 |

Candidate prefill was slower in every pair. Decode favored each executable in two pairs. A shared virtual host, one short prompt and four pairs limit what can be inferred about throughput. Frequency, thermals, energy, disk-cache residency and GPU counters were unmeasured. Hardware GPU and Xbox qualification require their own runs.

## Inputs and measurement

The catalogue Qwen3.5-0.8B Q4_K_M file contains 532,517,120 bytes. Its SHA-256 was `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`. The raw prompt below used 12 tokens and produced eight greedy tokens. The Linux x86-64 host exposed an AMD EPYC 9V45. Both Debug builds used GCC 14.2.0, `-O0 -g0`, AVX2/FMA/F16C, OpenMP and CPU repacking. Both CMake caches enabled probes. Only B's CLI target received the probe compile definition.

Each arm warmed once in a fresh process. The next eight fresh processes ran in AB, BA, BA, AB order, with the same model file and no cache flush. SHA-256 verification read the model before the warmups. Each arm used two inference threads pinned to logical CPUs 2 and 3. Each [journal row](runs.jsonl) labels its warmup, measured pair or diagnostic. CLI logs supplied load, prefill/decode rates and peak RSS. An external monotonic clock ran from before process creation to the first stdout byte and to exit. The first-byte clock includes loading and setup. The last two diagnostic rows retain CLI metrics only. All 14 processes exited successfully and produced identical 36-byte stdout, including the CLI's trailing newline.

Separate diagnostics compared all 2,979,840 finite float32 logits at 12 prompt positions across the 248,320-token vocabulary. Maximum absolute difference and normalized MSE were zero. The top token and the top-10 set matched at every position. A separate last-position dump on the normal prefill path also matched all 248,320 values bit for bit. The captures cover prompt logits. Greedy generation was checked through stdout.

## Replay

Use Linux, Python 3.11+, the catalogue GGUF and an available CPU pair. Build the two source revisions with the project patches applied, using `cmake --preset linux-test -DCMAKE_C_FLAGS_DEBUG='-O0 -g0' -DCMAKE_CXX_FLAGS_DEBUG='-O0 -g0'` and `cmake --build build/linux-test --target xllama-cli`. Set `BASE`, `CANDIDATE` and `MODEL` to their paths and `OUT` to a new output directory. Start with no `XLLAMA_*` or `GGML_*` environment overrides. Run from the repository root in Bash.

```bash
: "${BASE:?}" "${CANDIDATE:?}" "${MODEL:?}" "${OUT:?}"
mkdir -p "$OUT"
receipt=bench/results/2026-11-28-linux-qwen35-parity
python3 "$receipt/verify.py" --model "$MODEL"
infer() {
    local cli=$1
    shift
    LC_ALL=C OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 taskset -c 2,3 "$cli" \
        -m "$MODEL" -p 'Answer in one sentence. What is the capital of Italy?' \
        -n 8 -c 128 -t 2 --batch 32 --ubatch 32 --gpu-layers 0 --greedy \
        --seed 42 --repetition-penalty 0 "$@"
}
for id in warm-A warm-B pair1-A pair1-B pair2-B pair2-A pair3-B pair3-A pair4-A pair4-B; do
    cli=$BASE
    if [[ ${id##*-} == B ]]; then cli=$CANDIDATE; fi
    infer "$cli" >"$OUT/$id.stdout" 2>"$OUT/$id.stderr" || exit 1
done
for mode in parity normal; do
    for arm in A B; do
        cli=$BASE
        if [[ $arm == B ]]; then cli=$CANDIDATE; fi
        id=$mode-$arm
        args=(--dump-logits "$OUT/$id.bin")
        if [[ $mode == parity ]]; then args+=(--dump-logits-stride 1); fi
        infer "$cli" "${args[@]}" >"$OUT/$id.stdout" 2>"$OUT/$id.stderr" || exit 1
    done
done
python3 "$receipt/verify.py" --captures "$OUT"
```

The verifier recomputes the table from the archived measured rows. Its optional capture check compares each new stdout transcript and float32 dump against the archived digests. For a different CPU or build, compare the two new last-position dumps with `scripts/compare-logits.py` and record the actual differences.
