// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <string>

#include "xllama/device_train.h"
#include "xllama/inference.h"
#include "xllama/inference_params.h"
#include "xllama/training_params.h"

#if defined(XLLAMA_UWP) && defined(XLLAMA_USE_ORT)
    #include "xllama/asr.h"
    #include "xllama/audio_pcm.h"

    #include <chrono>
    #include <string>
    #include <string_view>
#endif

namespace xllama::bridge {

// Thin wrappers kept for backward compatibility with existing UWP code.
using InferenceParams = xllama::InferenceParams;
using InferenceResult = xllama::InferenceResult;

inline InferenceResult run_inference(const InferenceParams& params) {
    return xllama::run_inference(params);
}

// Called from UWP App on a background thread (bench mode).
void main_loop();

// CPU memory-bandwidth micro-bench. Triggered by LocalFolder\membw.flag; writes
// membw-result.csv (+ .done marker) to LocalState. Pins the DRAM-bandwidth
// ceiling behind the bandwidth-bound decode number (see docs/benchmarks.md).
// The flag holds the operator-declared hardware name, as d3d12be.flag does:
// every probe row's host is declared_benchmark_host(hardware) (#1022), here
// with `-t1` on the single-thread row. The same holds for the probes below.
void run_membw(const std::string& hardware);

// Disk (NVMe) read-bandwidth micro-bench (SSD-inference assessment). Triggered
// by LocalFolder\diskbw.flag; writes diskbw-result.csv (+ .done) to LocalState.
// Pins the sandboxed file-read rate any weight-streaming scheme would divide by.
void run_diskbw(const std::string& hardware);

// Phase 15 W3 (#211): own D3D12 compute STREAM read (~1 GB VRAM) + checksum.
// Triggered by LocalFolder\gpubw.flag; writes gpubw-result.csv (+ .done).
// Kill criterion 100 GB/s is documented in docs/phase15-re-opt.md — not invented here.
void run_gpubw(const std::string& hardware);

// Phase 15 H6.2 (#228): Q4_K GEMV density probe (wave32 + naive A/B).
// Triggered by LocalFolder\gpugemv.flag; writes gpugemv-result.csv (+ .done even
// on partial PSO failure). Soft G2 40 GB/s packed, K1=8; not a product backend.
void run_gpugemv(const std::string& hardware);

// GGUF GPU decode probe D1 (docs/gguf-gpu-decode.md). inproc=false: headless
// gpustep.flag → gpustep-result.csv. inproc=true: gpustep-inproc.flag, run after
// the XAML window is up → gpustep-inproc-result.csv. Both write a .done marker.
void run_gpustep(bool inproc, const std::string& hardware);

// d3d12 ggml backend selftest (docs/gguf-gpu-decode.md, D2a). Triggered by
// LocalFolder\d3d12be.flag, with optional operator-declared hardware name.
// Writes d3d12be-result.csv (+ .done). llama builds only.
void run_d3d12_selftest(const std::string& hardware = {});

// d3d12 backend fault probe (docs/gguf-gpu-decode.md, #714). Triggered by
// LocalFolder\d3d12fault.flag: the optional operator-declared hardware name,
// then an optional weight size in MiB (#882; read_d3d12_fault_flag, 0 = the
// small weight, -1 = a size the probe records as its error). Stalls one
// submission on a queue the probe owns, then makes one CPU request on `model`.
// Writes d3d12fault-result.json (+ .done). llama builds only.
void run_d3d12_fault(const std::string& hardware, const std::string& model, int weight_mib);

// d3d12 queue probe (docs/gguf-gpu-decode.md, #941). Triggered by
// LocalFolder\d3d12queues.flag: the operator-declared hardware name on the
// first line, the sequence name on the second. Creates and releases command
// queues in that sequence's order on a device of its own, or, for an init
// sequence, on the d3d12 backend's device after its init through one stage.
// Loads no model. Writes d3d12queues-result.json (+ .done). llama builds only.
void run_d3d12_queues(const std::string& hardware, const std::string& sequence);

// Operator override for GGUF GPU layers in interactive sessions (GUI and LAN
// API): the value in LocalState\gguf_gpu_layers.txt, or
// kGgufGpuLayersKnobAbsent when there is no file. Callers combine it with the
// catalogue entry through resolve_gguf_gpu_layers (routing_policy.h, D3).
int gguf_gpu_layers_knob();
bool gguf_resident_flash_kv_enabled();

// Operator opt-out for hybrid prefix snapshots (GUI and LAN API): the value
// in LocalState\hybrid-prefix-snapshots.txt, or kPrefixSnapshotsKnobAbsent
// when there is no file. 0 disables snapshots; absent / non-zero keeps them.
int hybrid_prefix_snapshots_knob();

// Operator override for llama.cpp thread count in interactive GGUF sessions
// (GUI and LAN API): the value in LocalState\gguf_n_threads.txt, or
// kGgufNThreadsKnobAbsent when there is no file. Callers pass it through
// resolve_gguf_n_threads (session_spec.h). Absent, 0, or invalid keeps auto.
int gguf_n_threads_knob();

// Heap-ceiling probe. Triggered by LocalFolder\ramceil.flag; writes
// ramceil-result.csv (+ .done marker holding the stop reason) to LocalState.
// Measures how much heap the process can actually commit under GameOS — the
// number that decides which model quants are admissible, since GGUF weights
// are read into the heap and not mapped (see include/xllama/ramceil.h).
void run_ramceil(const std::string& hardware);

// Phase 16 WS-F (card H16.6): can an AppContainer app on GameOS capture audio?
// Triggered by LocalFolder\mic.flag; writes mic-result.json (+ .done) holding
// the WinRT status enums BY NAME, not a boolean — AccessDenied (sandbox says
// no) and DeviceNotAvailable (no headset plugged in) are different answers, and
// only the first is a verdict on WS-F. See docs/uwp-constraints.md.
void run_mic_probe();

// Diffusion pipeline (SD-Turbo on plain ORT DirectML). Triggered by
// LocalFolder\diffuse.flag (headless) or diffuse-inproc.flag (in-process
// experiment) — see diffuse.cpp for the model contract.
std::size_t run_diffuse();

// The image model run_diffuse loads: LocalState diffuse-model.txt, or
// diffusion::kDiffusionModel. Callers look up its catalogue headroom before the
// run (transient_job.h).
std::string diffusion_model_id();

// Logit-parity dump: greedy 1-token forward pass on the ORT backend, writing the
// last prefill-token logits to LocalState\logits.bin (+ .json sidecar, + a
// logits.done marker). Triggered by LocalFolder\logits.flag. Reads the raw prompt
// from prompt.txt and the model from model.txt (same config files as bench).
// scripts/validate-logit-parity.sh pulls the dump and diffs it against the
// llama.cpp golden via scripts/compare-logits.py.
void run_logits();

// Whisper ASR probe (#555, card H16.6a): loads the GenAI-format Whisper export
// named in LocalState\asr_model.txt, transcribes asr-clip<N>.wav from memory
// and writes asr-result.json (+ .done). Triggered by LocalFolder\asr.flag;
// driven by scripts/probe-asr.sh. Measurement only, not a product surface.
void run_asr_probe();

#if defined(XLLAMA_UWP) && defined(XLLAMA_USE_ORT)
// Whether the caller of transcribe_prepared already holds session_hub().mtx:
// the LAN route does, GUI dictation does not.
enum class HubLockHeld { No, Yes };

// The one transcription run behind POST /v1/audio/transcriptions and GUI
// dictation (ADR 0016). Input without speech returns an empty Transcript
// (ran_model false) and loads nothing: Whisper invents text on silence.
// Otherwise the resident chat model is released first when |model|'s measured
// headroom does not fit next to it (transient_job.h), |model| is loaded from
// LocalState and |input| transcribed in |language| with the optional |hint|
// within |budget|; a run past it comes back as Transcript::timed_out. The
// model is unloaded on return. The caller holds the compute permit, and
// hub.mtx when |hub_lock| says so. |who| prefixes the log line ("api",
// "dictation"). Throws std::runtime_error when the model cannot load or GenAI
// fails. The audio is never written anywhere.
::xllama::asr::Transcript transcribe_prepared(const std::string& model,
                                              const ::xllama::audio::AsrInput& input,
                                              std::string_view language, std::string_view hint,
                                              std::chrono::milliseconds budget,
                                              HubLockHeld hub_lock, const char* who);
#endif

// Single-op CPU-vs-DML repro (#111): loads LocalState\repro.onnx with a plain
// ORT CPU session and a DML session, feeds repro-input.bin and writes
// repro-out-cpu.bin / repro-out-dml.bin (+ repro.done marker). Triggered by
// LocalFolder\oprepro.flag; driven by scripts/validate-op-repro.sh. Used to
// isolate broken DML kernels (first target: (Skip)SimplifiedLayerNormalization
// -> MVN2 UseMean=false, the #91 root cause).
void run_oprepro();

// Lane B on-device training (ggml-opt partial FT). Triggered by
// LocalFolder\train.flag; reads the job from LocalState\training\job.json
// (paths inside the job are resolved relative to LocalState), runs
// prepare → train → export → evaluate in-process on the CPU, and writes
// <out_dir>\result.json plus a training\result.done marker. See
// docs/training-architecture.md Lane B and scripts/validate-console-training.sh
// device-train.
void run_train();

// Shared runner used by headless train.flag and the in-app personalize path
// (#116). Localizes relative job paths to LocalState, writes
// training/progress.json on each progress tick, and returns the engine result.
// Does NOT exit the process — safe to call while XAML is up.
// XLLAMA_DEVICE_TRAIN builds only; otherwise returns success=false.
xllama::TrainingResult run_train_job_localized(const xllama::TrainingJob& job,
                                               const xllama::DeviceTrainCallbacks& cb = {});

} // namespace xllama::bridge
