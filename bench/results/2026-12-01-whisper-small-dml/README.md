# whisper-small DML fp16: Series S probe receipts for the catalogue entry

The `asr.flag` probe (`scripts/probe-asr.sh`, `scripts/score-asr-probe.py`) uses the five English LibriSpeech clips of #555 (`refs.json`, CC BY 4.0) and five Italian MLS clips (CC BY 4.0). Each clip is 48 kHz stereo and runs twice. The model is `openai/whisper-small` @ `973afd24`, exported for DirectML fp16 with `enable_graph_capture` 0, with the decoder's MultiHeadAttention rewritten (#899) and fp32 logits. It needs the vendor-dlls-v2 GenAI DLL (#859).

| File                                                       | Package     | Layout                 | Language | Status | Corpus WER | Median RTF | Peak MiB |
| ---------------------------------------------------------- | ----------- | ---------------------- | -------- | ------ | ---------: | ---------: | -------: |
| [`ext-3080-en.scored.json`](ext-3080-en.scored.json)       | 1.12.0.3080 | external data          | EN       | ok     |      6.6 % |       0.31 |     1149 |
| [`ext-3080-it.scored.json`](ext-3080-it.scored.json)       | 1.12.0.3080 | external data          | IT       | ok     |     13.4 % |       0.41 |     1140 |
| [`ext-3389-en.scored.json`](ext-3389-en.scored.json)       | 1.12.0.3389 | external data          | EN       | ok     |      6.6 % |       0.32 |     1165 |
| [`merged-3389-en.scored.json`](merged-3389-en.scored.json) | 1.12.0.3389 | **merged (catalogue)** | EN       | ok     |      6.6 % |       0.32 |     1166 |

The catalogue assets are the merged layout: weights inside `encoder.onnx` and `decoder.onnx`, as `uwp-constraints.md` §8 requires. They were published to `models-v1` on 2026-12-01, and their SHA-256 values are in `uwp/models/manifest.json`. The merged layout and the external data measure the same on the same package. `headroom_mb` 1150 is the merged peak above the probe's 30 MiB process (+1136), rounded up.

**One stalled run.** An earlier merged run on 3389 stopped after clip 4 run 0. There was no `.done` and no dump, and no device-removed or memory trace in the log. The probe never wrote a result, so there is no receipt for it. The preregistered tests on #555 isolated it: the external-data run passed on the same package and conditions, and a second merged run passed too. So the layout is not at fault, and the stall is intermittent: 1 of 3 runs, about 1 of 30 clip runs. #1059 tracks it, along with the timeout the `Transcriber` needs before any user-facing path uses it.

The Italian WER on the merged layout comes from the external-data run, the same weights.
