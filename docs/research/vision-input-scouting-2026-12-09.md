# Vision input scouting, 2026-12-09

A dated desk review of what image input to chat would cost today: the runtime, the candidate models and the two community forks that already wired it. Compared against upstream [b0c363f](https://github.com/gianlucamazza/xllama/commit/b0c363f) and the llama.cpp pin `8642541b2` (2026-10-28).

This review does not reopen [WS-G](../phase16-model-scouting.md#h167--ws-g-vision--vlm-surface-s-gate). That workstream closed on the surface budget, and its reopen condition is a new input path, not a better model. Nothing here was built, run or measured: no host smoke, no console number, no catalogue change.

Labels: **VERIFIED** was read in a source file, a diff or a Hub file listing. **CLAIM** is vendor or contributor text, not reproduced. **HYPOTHESIS** is this review's reading. A missing measurement is N/D.

## Summary

| Question                                   | Answer                                                                                                                                              |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Can the pinned llama.cpp do it?            | Yes on the host: `libmtmd` is already compiled by the Linux build and needs a link line. On the console it is N/D: about 59 sources never compiled. |
| Does a candidate fit the memory gate?      | Yes on bytes. Several pairs are under 1.2 GiB against the 3584 MiB gate; the smallest strong pair is 550.6 MiB.                                     |
| Is ONNX Runtime GenAI a cheaper route?     | Cheaper in build surfaces, with no verified small model. The only DirectML-documented VLM is in a size class that already runs out of GPU memory.   |
| Do the forks give a design to adopt?       | In part. The image decoding and the `image_url` request shape are reusable; the session, sampler and budget code conflict with the invariants.      |
| Does this change the H16.7 verdict?        | No. The five surfaces are a floor, and three more are named below.                                                                                  |
| What is the smallest next step, if bought? | A host-only opt-in build that links `mtmd` and answers one image through the CLI. It covers one surface of five and touches no UWP file.            |

## Runtime: llama.cpp mtmd at the pin

**What the pin carries (VERIFIED in `llama.cpp/tools/mtmd/`).**

- `mtmd.h` and `mtmd-helper.h` are the public API. Both are still marked experimental, with breaking changes expected.
- `mtmd` is a library target that links `ggml` and `llama` and must not link `llama-common`. Its sources are six core files plus 53 under `models/`.
- The projector list in `clip-impl.h` includes `lfm2`, `lfm3vl`, `qwen3vl_merger`, `gemma4v`, `idefics3`, `internvl`, `minicpmv4_7` and `paddleocr`.

**Host build (VERIFIED).** `CMakeLists.txt` forces `LLAMA_BUILD_TOOLS ON` for the LoRA tooling, and `llama.cpp/tools/CMakeLists.txt` adds the `mtmd` subdirectory, so the Linux build already compiles the library. Nothing in `src/`, `include/`, `tests/`, `scripts/` or `uwp/` links or references it. H16.7a's "mtmd/clip build integration" is therefore smaller on the host than its text suggests, and unchanged on UWP.

**Against [uwp-constraints.md](../uwp-constraints.md).**

| Constraint          | Finding                                                                                                                                                        | Label      |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| §1 no `mmap`        | The mmproj loads through `gguf_init_from_file` and `std::ifstream` reads into backend buffers.                                                                 | VERIFIED   |
| §3 no `dlopen`      | None in the mtmd sources.                                                                                                                                      | VERIFIED   |
| §2 sandboxed paths  | `mtmd_init_from_file` takes a plain path, so the mmproj sits under LocalState. Images can enter as buffers (`mtmd_helper_bitmap_init_from_buf`), with no file. | VERIFIED   |
| Subprocess          | `MTMD_VIDEO` defaults on and pulls in a subprocess header to run ffmpeg. It has to stay off on UWP.                                                            | VERIFIED   |
| §14b peak gate      | The mmproj is a second resident weight set beside the one resident model. Its peak on the console is N/D.                                                      | HYPOTHESIS |
| `WINAPI_FAMILY=APP` | Whether `stb_image.h`, `miniaudio.h` and the Windows includes compile for the app family is N/D until a UWP build tries.                                       | N/D        |
| Encoder device      | With `use_gpu` the encoder picks a GPU or IGPU backend. The D3D12 backend registers as IGPU, so the first console attempt would pass `use_gpu=false`.          | HYPOTHESIS |

**Context accounting (VERIFIED in `mtmd.h` and `mtmd-helper.cpp`).** `mtmd_tokenize` splits a prompt at the `<__media__>` marker into text and image chunks. An image chunk costs a model- and resolution-dependent number of KV slots, bounded by `image_min_tokens` and `image_max_tokens`, and it has no token ids, only a hash. Token-based prefix reuse (`prefix_snapshot.h`) and the token budget (`prompt_budget.h`) have no notion of such a chunk today.

**Upstream after the pin (VERIFIED on the upstream commit list, 2026-12-09).**

- 2026-11-08, #31865: `clip.h` and `clip.cpp` were removed and split into `mtmd-model.cpp`, `mtmd-subcontext.cpp` and `mtmd-graph.cpp`. A hand-maintained vcxproj source list written for this pin breaks at the next bump.
- The image part of `mtmd.h` shows only additions between the pin and master. No mmproj format break was found; stricter file validation landed on 2026-11-12.

## Runtime: ONNX Runtime GenAI

- **VERIFIED.** The pinned GenAI 0.14.1 header already exposes `OgaLoadImagesFromBuffers` and `OgaProcessorProcessImages`, and `OgaMultiModalProcessor` is wrapped in `ort_raii.h`. Today only `src/bridge/asr.cpp` uses it, for Whisper.
- **VERIFIED.** The 0.14.1 model types include `phi3v`, `gemma3`, `qwen2_5_vl`, `qwen3_vl` and `qwen3_5`. LFM2-VL support arrived in 0.17.0, and a GenAI version bump belongs to [vendor-lifecycle-plan.md](../vendor-lifecycle-plan.md).
- **VERIFIED.** DirectML is documented upstream only for the Phi-3 and Phi-3.5 vision exports, about 2.6 GB at int4. [uwp-constraints.md](../uwp-constraints.md) already records Phi-3.5-mini int4 as a GPU out-of-memory on Series S.
- **N/D.** No DirectML or CPU export of a small VLM was found and sized.

This route needs no new build surface and no patch, since the image preprocessor is inside the DLL. It has no candidate model, so it stays behind mtmd.

## Candidates

Sizes are MiB from the Hub file listings on 2026-12-09. Quality figures are vendor numbers from different suites and are not comparable across vendors. No independent evaluation was found.

| Candidate                                                       | LM + mmproj = sum       | Licence       | Projector on the pin | Reasoning      | Verdict                                                                  |
| --------------------------------------------------------------- | ----------------------- | ------------- | -------------------- | -------------- | ------------------------------------------------------------------------ |
| `qvac/VisionPsy2-850M-GGUF` (q4_k_m-imat, mmproj q8)            | 442.3 + 108.3 = 550.6   | Apache-2.0    | `qwen3vl_merger`     | off by default | first host smoke                                                         |
| `unsloth/Qwen3.5-0.8B-GGUF` mmproj-F16 on shipped `qwen35-0.8b` | 507.8 + 195.5 = 703.3   | Apache-2.0    | `qwen3vl_merger`     | capable        | control: one sidecar on a file already in the catalogue                  |
| `LiquidAI/LFM3-VL-2B-GGUF` (QAD-Q4_0, mmproj Q8_0)              | 1001.0 + 193.6 = 1194.6 | LFM Open v1.0 | `lfm3vl`             | on             | fallback: shipped vendor and renderer, pays the thinking tax             |
| `qvac/VisionPsy2-490M-GGUF`                                     | 233.0 + 108.3 = 341.3   | Apache-2.0    | `qwen3vl_merger`     | off            | defer: lower vendor score than the 850M                                  |
| `LiquidAI/LFM2.5-VL-450M-GGUF`                                  | 209.2 + 98.1 = 307.2    | LFM Open      | `lfm2`               | no             | defer: its card excludes fine OCR and knowledge tasks                    |
| `LiquidAI/LFM2.5-VL-1.6B-GGUF`                                  | 663.5 + 556.1 = 1219.6  | LFM Open      | `lfm2`               | no             | defer: superseded by LFM3-VL-2B at the same bytes                        |
| `unsloth/Qwen3.5-2B-GGUF`                                       | 1221.5 + 637.3 = 1858.8 | Apache-2.0    | `qwen3vl_merger`     | capable        | defer: 3.4× the bytes of the first pick                                  |
| `ggml-org/LFM3-Omni-2B-GGUF`                                    | 1048.7 + 483.4 = 1532.1 | LFM Open      | `lfm3vl`             | on             | defer: pays for an audio tower                                           |
| `ggml-org/gemma-4-E2B-it-GGUF` mmproj on shipped `gemma4-e2b`   | 2332.4 + 531.5 = 2863.9 | Apache-2.0    | `gemma4v`            | —              | reject: projected peak near the gate, lowest score in both vendor tables |
| `openbmb/MiniCPM-V-4.7-1B-gguf`                                 | 640.9 + 859.3 = 1500.2  | Apache-2.0    | `minicpmv4_7`        | variant        | reject: F16-only mmproj larger than the LM; text sibling failed H9       |
| `PaddlePaddle/PaddleOCR-VL-1.8-GGUF`                            | 892.4 + 840.9 = 1733.3  | Apache-2.0    | `paddleocr`          | no             | reject: OCR only, the shape H16.7a closed                                |
| SmolVLM2, InternVL3-1B, moondream2                              | —                       | Apache-2.0    | yes                  | no             | reject: 2025 generation; moondream2 ships F16 only at 3575.6             |

Notes on the first pick:

- **CLAIM.** Its vendor reports 69.30 on a 26-benchmark suite without reasoning, level with Qwen3.5-2B at a third of the bytes, and 68.62 for the Q4_K_M-imat file.
- **CLAIM.** Its card frames the release as research and educational. The publisher is new to this catalogue.
- **VERIFIED.** The LM architecture is `qwen35`, which the pin carries and which cannot context-shift.
- **HYPOTHESIS.** Its filename matches no `qwen3` dispatch substring, so it would fall to the ChatML default renderer. A host smoke settles that.
- **CLAIM.** Image tokens range from 64 to 16,384 per image, so a cap against `n_ctx` is required.

## Forks

[community-forks.md](../community-forks.md) describes two separate vision efforts. Both were read at the tips below; neither was built.

| Fork                                                         | Tip        | What it does                                                                                                                                   |
| ------------------------------------------------------------ | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| [Sco-a](https://github.com/Sco-a/xllama)                     | `097a19ef` | Real image embeddings in the chat context. OpenAI `image_url` parts on `/v1/chat/completions`, `data:` base64 only, one image, user turn only. |
| [SamirCharleston](https://github.com/SamirCharleston/xllama) | `c104faed` | A WinRT-only caption probe (`POST /v1/vision/caption`) with hard-coded model paths. Chat receives the caption as appended text.                |

Reuse against the invariants in [AGENTS.md](../../AGENTS.md#invariants):

| Piece (Sco-a unless noted)                                               | Verdict                                                                         |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| mtmd call sequence: bitmap from buffer, tokenize, evaluate chunks        | Reusable with changes. The best reference for the host smoke.                   |
| Image checks: PNG or JPEG magic, 6 MiB, 4096 px, 16 MP, header-only read | Reusable nearly as-is. Fits "LAN input is untrusted"; it has no tests.          |
| `image_url` on the existing chat route                                   | Reusable with changes. It avoids a new route.                                   |
| Separate process-global vision runtime with its own model and context    | Conflicts with one resident session: `SessionHub` does not own it.              |
| Its own decode loop and greedy sampler                                   | Conflicts with one sampler chain per backend.                                   |
| Budget by `n_ctx` comparison and a character cap                         | Conflicts with one budget home.                                                 |
| Memory admission that sizes the LM without the mmproj                    | Incomplete: the second weight set is not admitted.                              |
| mmproj bundled in the MSIX                                               | Conflicts with no model in the MSIX.                                            |
| Catalogue entry without host smoke or console bench                      | Conflicts with measured is not shipped.                                         |
| Caption as text (SamirCharleston)                                        | Keeps one session, but is WinRT-only with fixed paths. A design idea, not code. |

The only timing either fork states is a CLAIM with no device name and no receipt.

## What this means for H16.7

H16.7a counted five new C++ surfaces against a budget of one. That count is a floor. Read against the runtime, three items are missing from it:

1. Image chunks in the token budget and in prefix reuse.
2. The mmproj in pre-load memory admission.
3. `SessionHub` ownership of the `mtmd_context`, so that vision does not become a second resident session.

Two facts move in the other direction: the host half of the build surface is a link line, and a ChatML-family candidate may need no new renderer.

## Smallest next step

Proposed, not started. It needs a decision to reopen WS-G on a named input path first.

1. An opt-in CMake option, in the manner of `linux-ort`, that links `mtmd` and defines one macro.
2. One function that loads an mmproj, takes an image buffer and a prompt, and decodes through `sampler_chain.h`.
3. One CLI flag or an environment-gated doctest: image and prompt in, text out.

No patch, no API route, no catalogue entry and no UWP file. Run it on the first pick and the control, and record what the candidate table marks as HYPOTHESIS or N/D: the renderer that fires, the image token count, and the host peak with the mmproj loaded.

## Sources

- Repository: [phase16-model-scouting.md](../phase16-model-scouting.md), [model-matrix.md §I3](../model-matrix.md#i3-ssmrwkv--small-multimodal-desk), [uwp-constraints.md](../uwp-constraints.md), [community-forks.md](../community-forks.md), `uwp/models/manifest.json`, `uwp/packages.config`, `llama.cpp/tools/mtmd/` at the pin.
- llama.cpp: <https://github.com/ggml-org/llama.cpp/commits/master/tools/mtmd>
- ONNX Runtime GenAI: <https://github.com/microsoft/onnxruntime-genai/releases>, <https://onnxruntime.ai/docs/genai/tutorials/phi3-v.html>
- Hugging Face: [qvac/VisionPsy2-850M-GGUF](https://huggingface.co/qvac/VisionPsy2-850M-GGUF), [qvac/VisionPsy2-490M-GGUF](https://huggingface.co/qvac/VisionPsy2-490M-GGUF), [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF), [unsloth/Qwen3.5-2B-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF), [LiquidAI/LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF), [LiquidAI/LFM2.5-VL-450M-GGUF](https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF), [LiquidAI/LFM2.5-VL-1.6B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF), [ggml-org/LFM3-Omni-2B-GGUF](https://huggingface.co/ggml-org/LFM3-Omni-2B-GGUF), [ggml-org/gemma-4-E2B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF), [openbmb/MiniCPM-V-4.7-1B-gguf](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf), [PaddlePaddle/PaddleOCR-VL-1.8-GGUF](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF)
