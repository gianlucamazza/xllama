// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/chat_prompt.h" // kDefaultSystemPrompt
#include "xllama/cli.h"
#include "xllama/inference.h"
#include "xllama/platform.h"
#include "xllama/session.h"
#ifdef XLLAMA_DEVICE_TRAIN
    #include "xllama/device_train.h"
#endif
#ifdef XLLAMA_BUILD_PROBES
    #include "xllama/diskbw.h"
    #include "xllama/gpubw.h"
    #include "xllama/gpugemv.h"
    #include "xllama/gpustep.h"
    #include "xllama/membw.h"
    #include "xllama/ramceil.h"
#endif
#include "xllama/train_render.h"
#include "xllama/training.h"
#ifdef XLLAMA_DEVICE_TRAIN
    #include "xllama/device_train.h"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    xllama::InferenceParams params;
    params.echo_stdout = true; // interactive CLI streams pieces as they decode
    if (!xllama::parse_cli_args(argc, argv, params))
        return 1;

    // --training-capabilities: RE-backed matrix (no model).
    if (params.run_training_capabilities) {
        const xllama::TrainingCapabilityInfo* caps = nullptr;
        const size_t n = xllama::training_capabilities(&caps);
        std::printf("xllama training capabilities (see docs/training-architecture.md)\n");
        std::printf("%-32s %-10s %-12s %s\n", "name", "available", "status", "reason");
        for (size_t i = 0; i < n; ++i) {
            const auto& c = caps[i];
            std::printf("%-32s %-10s %-12s %s\n", c.name, c.available ? "yes" : "no", c.status,
                        c.reason);
        }
        return 0;
    }

    // --embed: embedding smoke test (load model, embed inputs, report metrics).
    if (params.run_embed) {
        std::string err;
        xllama::SessionParams sp;
        sp.model_path = params.model_path;
        sp.n_ctx = params.n_ctx;
        sp.n_threads = params.n_threads;
        sp.n_batch = params.n_batch;
        sp.n_ubatch = params.n_ubatch;
        sp.backend = xllama::Backend::LlamaCpp;

        std::unique_ptr<xllama::Session> session = xllama::Session::create(sp, &err);
        if (!session) {
            std::fprintf(stderr, "embed FAIL: session create: %s\n", err.c_str());
            return 1;
        }

        std::printf("embed: model loaded, n_ctx=%d\n", session->context_length());

        bool all_ok = true;
        std::vector<std::vector<float>> embeddings;
        embeddings.reserve(params.embed_inputs.size());

        for (size_t i = 0; i < params.embed_inputs.size(); ++i) {
            const std::string& input = params.embed_inputs[i];
            xllama::EmbeddingParams ep;
            ep.input = input;
            ep.dimensions = params.embed_dimensions;
            ep.truncate = true;

            xllama::EmbeddingResult res = session->embed(ep);
            if (!res.success) {
                std::fprintf(stderr, "embed FAIL input[%zu]: %s\n", i, res.error_msg.c_str());
                all_ok = false;
                continue;
            }

            embeddings.push_back(res.embedding);

            // Compute L2 norm (should be ~1.0 after normalization)
            double norm2 = 0.0;
            for (float v : res.embedding)
                norm2 += static_cast<double>(v) * static_cast<double>(v);
            const double norm = std::sqrt(norm2);

            std::printf("embed[%zu]: width=%zu L2_norm=%.6f tokens=%d input_len=%zu\n", i,
                        res.embedding.size(), norm, res.n_tokens, input.size());

            if (std::abs(norm - 1.0) > 0.01) {
                std::fprintf(stderr, "embed WARN input[%zu]: L2 norm %.6f not close to 1.0\n", i,
                             norm);
            }
        }

        // Stability check: same input twice should produce identical or near-identical vectors
        if (embeddings.size() >= 2 && params.embed_inputs[0] == params.embed_inputs[1]) {
            const auto& e0 = embeddings[0];
            const auto& e1 = embeddings[1];
            if (e0.size() == e1.size()) {
                double dot = 0.0, norm0 = 0.0, norm1 = 0.0;
                for (size_t i = 0; i < e0.size(); ++i) {
                    dot += static_cast<double>(e0[i]) * static_cast<double>(e1[i]);
                    norm0 += static_cast<double>(e0[i]) * static_cast<double>(e0[i]);
                    norm1 += static_cast<double>(e1[i]) * static_cast<double>(e1[i]);
                }
                const double cosine = dot / (std::sqrt(norm0) * std::sqrt(norm1));
                std::printf("embed: stability (same input twice) cosine=%.6f\n", cosine);
                if (cosine < 0.999) {
                    std::fprintf(stderr, "embed FAIL: same input cosine %.6f < 0.999\n", cosine);
                    all_ok = false;
                }
            }
        }

        if (all_ok) {
            std::printf("embed PASS\n");
            return 0;
        } else {
            return 1;
        }
    }

    // --render-train-samples: tool training samples through the model's own
    // chat template and tokenizer (train_render.h), JSONL on stdout.
    if (!params.train_samples_path.empty()) {
        const xllama::TrainRenderSummary r = xllama::render_train_samples(
            params.model_path, params.train_samples_path, params.chat_thinking, std::cout);
        if (!r.ok) {
            std::fprintf(stderr, "render-train-samples FAIL: %s\n", r.error.c_str());
            return 1;
        }
        std::fprintf(stderr,
                     "render-train-samples PASS: samples=%zu tokens=%zu target_tokens=%zu\n",
                     r.samples, r.tokens, r.target_tokens);
        return 0;
    }

    // --validate-train-job: training pillar — parse + validate job JSON only.
    if (params.run_validate_train_job) {
        xllama::TrainingJob job;
        std::string err;
        if (!xllama::load_training_job_file(params.train_job_path, job, &err)) {
            std::fprintf(stderr, "validate-train-job FAIL: %s\n", err.c_str());
            return 1;
        }
        std::printf("validate-train-job PASS: %s\n",
                    xllama::format_training_job_summary(job).c_str());
        return 0;
    }

    // --train-job: partial_ft runs in-process (Lane B engine); lora_peft
    // shells out to the host exploration runner (PEFT + merge + eval).
    if (params.run_train_job) {
        xllama::TrainingJob job;
        std::string err;
        if (!xllama::load_training_job_file(params.train_job_path, job, &err)) {
            std::fprintf(stderr, "train-job validate FAIL: %s\n", err.c_str());
            return 1;
        }
#ifdef XLLAMA_DEVICE_TRAIN
        if (job.method == xllama::TrainMethod::PartialFt) {
            std::fprintf(stderr, "train-job: %s\n",
                         xllama::format_training_job_summary(job).c_str());
            xllama::DeviceTrainCallbacks cb;
            cb.on_status = [](const std::string& line) {
                std::fprintf(stderr, "train-job: %s\n", line.c_str());
            };
            const xllama::TrainingResult r = xllama::run_device_train_job(job, cb);
            if (!r.success) {
                std::fprintf(stderr, "train-job FAIL: %s\n", r.error_msg.c_str());
                return 1;
            }
            std::printf("train-job PASS: merged=%s last_loss=%.4f wall=%.1fs peak_ws=%zuMB\n",
                        r.merged_gguf_path.c_str(), r.last_loss, r.wall_seconds, r.peak_ws_mb);
            return 0;
        }
#endif
        const char* runner = std::getenv("XLLAMA_TRAIN_RUNNER");
        std::string cmd;
        if (runner && runner[0] != '\0') {
            cmd = std::string(runner) + " " + params.train_job_path;
        } else {
            // Default: repo-relative host runner (cwd expected = repo root).
            cmd = std::string("training/host/run_job.sh ") + params.train_job_path;
        }
        std::fprintf(stderr, "train-job: %s\n", xllama::format_training_job_summary(job).c_str());
        std::fprintf(stderr, "train-job: exec %s\n", cmd.c_str());
        const int rc = std::system(cmd.c_str());
        if (rc != 0) {
            std::fprintf(stderr, "train-job FAIL: runner exit %d\n", rc);
            return rc == -1 ? 1 : (rc >> 8);
        }
        return 0;
    }

#ifdef XLLAMA_BUILD_PROBES
    // --membw: model-free CPU memory-bandwidth micro-bench. Runs a single-thread
    // pass and a full-width pass so the ratio (scaling) is visible; prints the CSV
    // row so it can be appended to a results file.
    if (params.run_membw) {
        const xllama::MembwResult st = xllama::measure_membw(/*bytes=*/0x10000000, 5, 1);
        const xllama::MembwResult mt = xllama::measure_membw(/*bytes=*/0x10000000, 5, 0);
        std::printf("membw (best of 5, %zu MB buffer)\n", st.buffer_bytes / (1024 * 1024));
        std::printf("  1 thread : read %.1f  copy %.1f  triad %.1f GB/s\n", st.read_gbs,
                    st.copy_gbs, st.triad_gbs);
        std::printf("  %d threads: read %.1f  copy %.1f  triad %.1f GB/s\n", mt.threads,
                    mt.read_gbs, mt.copy_gbs, mt.triad_gbs);
        std::printf("%s%s", xllama::membw_csv_header(),
                    xllama::format_membw_row(mt, "host").c_str());
        return 0;
    }

    // --diskbw: disk read-bandwidth micro-bench. Sequential (bulk-load shape)
    // and random-block (MoE expert-fetch shape), 1 thread and 4 I/O threads,
    // over a 4 GiB incompressible test file. The test file is kept when
    // XLLAMA_DISKBW_KEEP=1 or when XLLAMA_DISKBW_FILE names a custom path
    // (reruns skip the ~4 GiB write; a custom path is never auto-deleted).
    if (params.run_diskbw) {
        const char* env_path = std::getenv("XLLAMA_DISKBW_FILE");
        const std::string path = env_path && env_path[0] ? env_path : "diskbw-test.bin";
        std::string err;
        if (!xllama::ensure_diskbw_file(path, xllama::kDiskbwDefaultFileBytes, &err)) {
            std::fprintf(stderr, "diskbw FAIL: %s\n", err.c_str());
            return 1;
        }
        const xllama::DiskbwResult runs[] = {
            xllama::measure_diskbw(path, xllama::kDiskbwDefaultFileBytes,
                                   xllama::kDiskbwSeqBlockBytes, /*random=*/false, 1, 3, true),
            xllama::measure_diskbw(path, xllama::kDiskbwDefaultFileBytes,
                                   xllama::kDiskbwSeqBlockBytes, /*random=*/false, 4, 3, true),
            xllama::measure_diskbw(path, xllama::kDiskbwDefaultFileBytes,
                                   xllama::kDiskbwRndBlockBytes, /*random=*/true, 1, 3, true),
            xllama::measure_diskbw(path, xllama::kDiskbwDefaultFileBytes,
                                   xllama::kDiskbwRndBlockBytes, /*random=*/true, 4, 3, true),
        };
        std::printf("%s", xllama::diskbw_csv_header());
        int rc = 0;
        for (const auto& r : runs) {
            if (!r.error_msg.empty()) {
                std::fprintf(stderr, "diskbw FAIL: %s\n", r.error_msg.c_str());
                rc = 1;
                continue;
            }
            std::printf("%s", xllama::format_diskbw_row(r, "host").c_str());
        }
        const char* keep = std::getenv("XLLAMA_DISKBW_KEEP");
        if (!env_path && !(keep && keep[0] == '1'))
            std::remove(path.c_str());
        return rc;
    }

    // --gpubw: Phase 15 W3 (#211). On Linux reports d3d12 unavailable (honest).
    if (params.run_gpubw) {
        // Small buffer on host CLI path: only exercises entry + CSV (no 1 GiB alloc).
        const xllama::GpubwResult r = xllama::measure_gpubw(/*bytes=*/1u << 20, /*iterations=*/1);
        std::printf("gpubw buffer=%zu MB read=%.2f GB/s checksum_ok=%d d3d12_ran=%d kill=%d\n",
                    r.buffer_bytes / (1024 * 1024), r.read_gbs, r.checksum_ok ? 1 : 0,
                    r.d3d12_ran ? 1 : 0, xllama::gpubw_passes_kill_gate(r) ? 1 : 0);
        if (!r.error_msg.empty())
            std::fprintf(stderr, "gpubw: %s\n", r.error_msg.c_str());
        std::printf("%s%s", xllama::gpubw_csv_header(),
                    xllama::format_gpubw_row(r, "host").c_str());
        return 0; // The Linux probe reports D3D12 availability in its CSV row.
    }

    // --gpugemv: Phase 15 H6.2 (#228). Host tiny-tile wave32 TDD (Linux: d3d12 unavailable).
    if (params.run_gpugemv) {
        const xllama::GpugemvResult r =
            xllama::measure_gpugemv(/*n=*/256, /*k=*/256, /*iterations=*/1);
        std::printf("gpugemv kernel=%s n=%d k=%d packed_gbs=%.2f max_abs_err=%.6g checksum_ok=%d "
                    "d3d12_ran=%d g1=%d g2=%d\n",
                    xllama::gpugemv_kernel_name(r.kernel), r.n, r.k, r.packed_gbs,
                    static_cast<double>(r.max_abs_err), r.checksum_ok ? 1 : 0, r.d3d12_ran ? 1 : 0,
                    xllama::gpugemv_passes_g1(r) ? 1 : 0, xllama::gpugemv_passes_g2(r) ? 1 : 0);
        if (!r.error_msg.empty())
            std::fprintf(stderr, "gpugemv: %s\n", r.error_msg.c_str());
        std::printf("%s%s", xllama::gpugemv_csv_header(),
                    xllama::format_gpugemv_row(r, "host").c_str());
        return 0;
    }

    // --gpustep: GGUF GPU decode probe D1. The host has no D3D12, so this prints
    // the cost model (projection, not a claim) and the unavailable caps row.
    if (params.run_gpustep) {
        const xllama::GpustepModelId ids[] = {xllama::GpustepModelId::Coder3B,
                                              xllama::GpustepModelId::Lfm12B,
                                              xllama::GpustepModelId::Lfm350M};
        std::printf("model,splits,matmuls,bytes_mb,step_ms_rt20,step_ms_rt50,step_ms_rt100 "
                    "(BW %.2f GB/s)\n",
                    xllama::kGpustepRowsBwGbs);
        for (auto id : ids) {
            const xllama::GpustepModel m = xllama::gpustep_model(id);
            std::printf("%s,%zu,%zu,%.1f,%.2f,%.2f,%.2f\n", m.name.c_str(), m.splits.size(),
                        xllama::gpustep_model_matmuls(m),
                        static_cast<double>(xllama::gpustep_model_bytes(m)) / 1e6,
                        xllama::gpustep_projected_step_ms(m, 20.0, xllama::kGpustepRowsBwGbs),
                        xllama::gpustep_projected_step_ms(m, 50.0, xllama::kGpustepRowsBwGbs),
                        xllama::gpustep_projected_step_ms(m, 100.0, xllama::kGpustepRowsBwGbs));
        }
        std::vector<xllama::GpustepRow> rows;
        xllama::measure_gpustep("host", &rows);
        std::printf("%s", xllama::gpustep_csv_header());
        for (const auto& r : rows)
            std::printf("%s", xllama::format_gpustep_row(r, "host").c_str());
        return 0;
    }

    // --gpubw-verdict <csv> / --gpugemv-verdict <csv>: the gates have one home
    // (gpubw.h, gpugemv.h); the console scripts call these instead of
    // restating the thresholds.
    if (!params.gpubw_verdict_csv.empty()) {
        std::ifstream in(params.gpubw_verdict_csv);
        if (!in) {
            std::fprintf(stderr, "gpubw-verdict: cannot read %s\n",
                         params.gpubw_verdict_csv.c_str());
            return 2;
        }
        std::printf("kill gate: read_gbs >= %.0f, checksum_ok, d3d12_ran\n",
                    xllama::kGpubwKillReadGbs);
        std::string line;
        int rows = 0, passed = 0;
        while (std::getline(in, line)) {
            xllama::GpubwResult r;
            if (!xllama::parse_gpubw_row(line, &r))
                continue;
            const bool ok = xllama::gpubw_passes_kill_gate(r);
            ++rows;
            passed += ok ? 1 : 0;
            std::printf("read_gbs=%.2f checksum_ok=%d d3d12_ran=%d => %s\n", r.read_gbs,
                        r.checksum_ok ? 1 : 0, r.d3d12_ran ? 1 : 0, ok ? "PASS" : "FAIL");
        }
        std::printf("rows=%d passed=%d\n", rows, passed);
        return rows > 0 && passed == rows ? 0 : 1;
    }
    if (!params.gpugemv_verdict_csv.empty()) {
        std::ifstream in(params.gpugemv_verdict_csv);
        if (!in) {
            std::fprintf(stderr, "gpugemv-verdict: cannot read %s\n",
                         params.gpugemv_verdict_csv.c_str());
            return 2;
        }
        std::printf("G1: checksum_ok, d3d12_ran, max_abs_err <= %g; G2: packed_gbs >= %.0f; "
                    "K1 below %.0f\n",
                    static_cast<double>(xllama::kGpugemvMaxAbsErrTol),
                    xllama::kGpugemvSoftPackedGbs, xllama::kGpugemvKillPackedGbs);
        std::vector<xllama::GpugemvResult> rows;
        std::string line;
        while (std::getline(in, line)) {
            xllama::GpugemvResult r;
            if (!xllama::parse_gpugemv_row(line, &r))
                continue;
            if (r.run_index >= 1 && r.run_index <= 3)
                std::printf("kernel=%s run_index=%d packed_gbs=%.2f max_abs_err=%g "
                            "checksum_ok=%d d3d12_ran=%d gpu_timestamp=%d => G1=%s G2=%s\n",
                            xllama::gpugemv_kernel_name(r.kernel), r.run_index, r.packed_gbs,
                            static_cast<double>(r.max_abs_err), r.checksum_ok ? 1 : 0,
                            r.d3d12_ran ? 1 : 0, r.gpu_timestamp ? 1 : 0,
                            xllama::gpugemv_passes_g1(r) ? "PASS" : "FAIL",
                            xllama::gpugemv_passes_g2(r) ? "PASS" : "FAIL");
            rows.push_back(std::move(r));
        }
        const xllama::GpugemvCampaign campaign = xllama::gpugemv_evaluate(rows);
        for (const auto& k : campaign.kernels)
            std::printf("median kernel=%s packed_gbs=%.2f g1_all3=%d ladder=%s\n",
                        xllama::gpugemv_kernel_name(k.kernel), k.median_packed_gbs,
                        k.g1_all3 ? 1 : 0, xllama::gpugemv_ladder_name(k.ladder));
        if (campaign.verdict == xllama::GpugemvLadder::NotAVerdict) {
            std::printf("campaign_verdict=NotAVerdict\n");
            return 1;
        }
        std::printf("campaign_verdict=%s kernel=%s\n",
                    xllama::gpugemv_ladder_name(campaign.verdict),
                    xllama::gpugemv_kernel_name(campaign.best));
        return 0;
    }

    // --gpustep-verdict <csv>: the D1 ladder has one home (gpustep.h); the
    // console script calls this instead of re-implementing it.
    if (!params.gpustep_verdict_csv.empty()) {
        std::ifstream in(params.gpustep_verdict_csv);
        if (!in) {
            std::fprintf(stderr, "gpustep-verdict: cannot read %s\n",
                         params.gpustep_verdict_csv.c_str());
            return 2;
        }
        std::vector<xllama::GpustepRow> rows;
        std::string line;
        while (std::getline(in, line)) {
            xllama::GpustepRow r;
            if (xllama::parse_gpustep_row(line, &r))
                rows.push_back(std::move(r));
        }
        const xllama::GpustepVerdict v = xllama::gpustep_evaluate(rows);
        std::printf("rows=%zu g1_headless=%d g1_inproc=%d\n", rows.size(), v.g1_headless ? 1 : 0,
                    v.g1_inproc ? 1 : 0);
        std::printf("D1a rt_best_us=%.1f (<= %.0f) %s\n", v.rt_best_us, xllama::kGpustepRtGateUs,
                    v.d1a ? "PASS" : "FAIL");
        std::printf("D1b step_sync_ms=%.2f (<= %.0f) %s; nosync_ms=%.2f\n", v.step_sync_ms,
                    xllama::kGpustepStepGateMs, v.d1b ? "PASS" : "FAIL", v.step_nosync_ms);
        std::printf("D1c heap=%s\n", v.d1c.c_str());
        std::printf("D1d inproc=%s\n", v.have_inproc ? (v.d1d ? "PASS" : "FAIL") : "missing");
        std::printf("ladder=%s\n", xllama::gpustep_ladder_name(v.ladder));
        return v.ladder == xllama::GpustepLadder::NotAVerdict ? 1 : 0;
    }

    // --ramceil: model-free heap-ceiling probe. Streams the CSV as it goes
    // rather than after the fact — on console the process can be killed mid
    // probe, and an unflushed summary would lose exactly the rows that matter.
    if (params.run_ramceil) {
        std::printf("%s", xllama::ramceil_csv_header());
        std::fflush(stdout);
        const xllama::RamCeilResult r =
            xllama::probe_ram_ceiling(256, 6144, 256, [](const xllama::RamCeilStep& s) {
                std::printf("%s", xllama::format_ramceil_row(s, "host").c_str());
                std::fflush(stdout);
            });
        std::fprintf(stderr, "ramceil: max committed %zu MB (start avail %zu MB, stop: %s)\n",
                     r.max_committed_mb, r.avail_phys_start_mb, r.stop_reason.c_str());
        return 0;
    }

#endif // XLLAMA_BUILD_PROBES

    // --chat: wrap the raw prompt with the model's chat template (ChatML,
    // Gemma, Llama-3, Phi-3 or Granite, selected by model name) and stop on
    // its stop token. Without this the CLI feeds the prompt verbatim and
    // generates to n_predict.
    if (params.chat_template) {
        // --system overrides it; the default matches the chat UI and the API
        // endpoint, because an empty system turn makes small instruct models
        // hallucinate the next role instead of answering (see api-server.cpp).
        xllama::apply_chat_template(params, params.system_prompt.empty()
                                                ? std::string(xllama::kDefaultSystemPrompt)
                                                : params.system_prompt);
    }

    auto res = xllama::run_inference(params);
    // Machine-readable line for scripts/bench-spec-w2.sh (and friends). Lives on
    // stderr next to the human log so token streaming on stdout stays clean.
    if (res.success) {
        const double decode_tps = (res.n_eval > 0 && res.t_eval_ms > 0)
                                      ? static_cast<double>(res.n_eval) / (res.t_eval_ms / 1000.0)
                                      : 0.0;
        std::fprintf(stderr,
                     "SPEC_STATS success=1 n_eval=%d t_eval_ms=%.1f decode_tok_s=%.2f "
                     "n_drafted=%d n_spec_accepted=%d peak_ws_mb=%zu prompt_lookup=%d\n",
                     res.n_eval, res.t_eval_ms, decode_tps, res.n_drafted, res.n_spec_accepted,
                     res.peak_ws_mb, params.prompt_lookup ? 1 : 0);
    } else {
        std::fprintf(stderr, "SPEC_STATS success=0 error=%s\n",
                     res.error_msg.empty() ? "(none)" : res.error_msg.c_str());
    }
    return res.success ? 0 : 1;
}
