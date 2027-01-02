# Whisper next to each resident chat model (#1140, #1141)

Series S (operator-declared), Developer Mode, Game designation
(`app_memory_limit_mb=5120`), package 1.18.0.4184 (v1.18.0), 2027-01-02.
Driver: [`scripts/measure-transcription-coexistence.sh`](../../../scripts/measure-transcription-coexistence.sh).
One run per cell, one cell per pair. Each cell:

1. restarts the app;
2. makes the chat model resident with one short chat turn;
3. transcribes a 29.4 s English clip through `POST /v1/audio/transcriptions`;
4. sends the chat turn again.

The clip is LibriSpeech speech (CC BY 4.0) and is not in the repository.

## Result

| Chat model                   | Peak before, MB | With whisper-small, MB | With whisper-base, MB | GPU with whisper-small, MB | Chat after whisper-small |
| ---------------------------- | --------------- | ---------------------- | --------------------- | -------------------------- | ------------------------ |
| `lfm25-8b-a1b`               | 3578            | 4687 (+1109)           | 4180 (+602)           | 136 → 1176                 | ok                       |
| `gemma4-e2b`                 | 2728            | 3851 (+1123)           | 3331 (+603)           | 156 → 1190                 | ok                       |
| `llama32-3b`                 | 1843            | 2972 (+1129)           | 2453 (+607)           | 158 → 1198                 | ok                       |
| `lfm2-2.6b`                  | 1744            | 2867 (+1123)           | 2341 (+597)           | 1754 → 2782                | ok                       |
| `lfm25-1.2b-instruct`        | 920             | 2038 (+1118)           | 1515 (+595)           | 912 → 1940                 | ok                       |
| `qwen25-coder-1.5b`          | 1309            | 2429 (+1120)           | 1915 (+606)           | 160 → 1188                 | ok                       |
| `qwen25-coder-0.5b`          | 572             | 1695 (+1123)           | 1171 (+599)           | 160 → 1194                 | ok                       |
| `gemma3-270m`                | 412             | 1541 (+1129)           | 1016 (+604)           | 158 → 1198                 | ok                       |
| `lfm25-350m`                 | 341             | 1464 (+1123)           | 944 (+603)            | 159 → 1186                 | ok                       |
| `lfm25-230m`                 | 324             | 1397 (+1073)           | 887 (+562)            | 160 → 1200                 | ok                       |
| `smollm2-360m-cpu-int4` *    | 305             | 1414 (+1109)           | 771 (+466)            | 160 → 1200                 | ok                       |
| `smollm2-360m-dml-fp16-v2` * | 1516            | 2607 (+1091)           | 2100 (+583)           | 1601 → 2621                | **fails**                |

`*` the ONNX backend logs no peak, so these rows use the Device Portal's
private working set, sampled about every second. It can miss a short peak.

- **Nothing was released.** All 24 pairs fit under 5120 MB. The highest peak is
  4687 MB, `lfm25-8b-a1b` with `whisper-small-dml-fp16`: 433 MB are left.
- **The catalogue headrooms hold.** `whisper-small-dml-fp16` adds 1073–1129 MB
  (`headroom_mb` 1150) and `whisper-base-cpu-fp32` 466–607 MB (650). Neither changes.
- **GPU memory.** whisper-small adds 1020–1040 MB, whisper-base nothing. The
  highest use is 2782 MB, with `lfm2-2.6b` on the GPU, under the 3801 MB budget the
  app logs. The fit rule does not need a GPU term for the pairs measured here.
- **The chat model stays loaded.** In the 23 good cells the turn after the
  transcription takes 0.1–1.0 s.
- **One pair breaks.** With `smollm2-360m-dml-fp16-v2` resident, the turn after
  whisper-small fails with SEH 0xC0000005.

## The pair that breaks (#1340)

[`dml-repeat.txt`](dml-repeat.txt) repeats it: in two app runs every chat turn
after the transcription fails, five of five each time. Without a
transcription, or with the CPU build of the same model, every turn answers.
Memory is not the cause: ONNX Runtime GenAI closes its process-wide DirectML
objects when any DirectML model is destroyed.

## Not measured

- Catalogue chat models that were not on the console: `qwen35-0.8b`,
  `qwen3-1.7b`, `granite42-3b`, `granite40-h-tiny`, `smollm2-1.7b-cpu-int4`,
  `lfm3-1.7b`.
- Long chats: the chat context was allocated but almost empty.
- Dictation from the pad, which uses the same rule and the same transcriber.

`gpu_*_mb` in `cells.csv` is the adapter's memory in use as the Device Portal
reports it, for every process and not only the app. `logs/` keeps the memory,
release and error lines of each cell. In the
`qwen25-coder-0.5b` cell with whisper-base the driver read the console's whole
log; the file here is cut to that cell, and the driver now reads only the newest
app start.
