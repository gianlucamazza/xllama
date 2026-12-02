// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// MainPageController: personalize training. Split out of MainPage.cpp (#549); shared
// includes and helpers are in mainpage-internal.h.

#include "mainpage-internal.h"
#include "xllama/model_write.h"

#include <ctime>

#ifdef XLLAMA_UWP

namespace xllama {

// ---------------------------------------------------------------------------
// Phase 11 personalize (#116) — train on samples.jsonl, publish merged GGUF
// ---------------------------------------------------------------------------

std::string MainPageController::ResolvePersonalizeBase(::xllama::TrainedBase* provenance) const {
    auto manifest = ::xllama::LoadModelManifest();
    // Prefer the operator-uploaded Lane B base (same path as device-train harness).
    // Its sidecar says where it came from (training/host/run_job.sh writes it).
    const std::wstring base_w = local_wpath(L"training\\base-f16.gguf");
    if (GetFileAttributesW(base_w.c_str()) != INVALID_FILE_ATTRIBUTES) {
        if (provenance)
            *provenance = ::xllama::personalize_base_provenance(
                ::xllama::kPersonalizeDefaultBase, nullptr,
                ::xllama::read_local_text(::xllama::kPersonalizeBaseSidecar));
        return ::xllama::kPersonalizeDefaultBase;
    }
    // Else a downloaded catalogue GGUF of a known shape, never a trained model
    // or an operator entry: training on those would hide where a model came from.
    auto usable = [](const ::xllama::ManifestEntry& e) {
        return e.origin == ::xllama::ModelOrigin::Catalogue && e.kind == L"gguf" &&
               ::xllama::guess_last_block_from_model_id(::xllama::wstring_to_utf8(e.name)) >= 0 &&
               ::xllama::IsModelProvisioned(e.name);
    };
    const ::xllama::ManifestEntry* pick = nullptr;
    if (const auto* e = ::xllama::FindManifestEntry(manifest, m_model_filename); e && usable(*e))
        pick = e;
    for (const auto& e : manifest)
        if (!pick && usable(e))
            pick = &e;
    if (!pick)
        return {};
    const std::string path = std::string("models/") + ::xllama::wstring_to_utf8(pick->name);
    if (provenance)
        *provenance = ::xllama::personalize_base_provenance(path, pick, {});
    return path;
}

std::vector<std::string> MainPageController::ReservedTrainIds() const {
    std::vector<std::string> ids;
    for (const ::xllama::ManifestEntry& e : CachedManifest())
        if (e.origin != ::xllama::ModelOrigin::Trained || !e.lora.empty())
            ids.push_back(::xllama::wstring_to_utf8(e.name));
    return ids;
}

bool MainPageController::PublishPersonalizedModel(const std::string& merged_gguf_path,
                                                  const ::xllama::TrainedModel& meta,
                                                  std::string* err) {
    auto permit = ModelDownloader::WriterGate().try_acquire();
    if (!permit.owns_lock()) {
        if (err)
            *err = "Another model write is in progress";
        return false;
    }
    const auto root = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
    if (!publish_personalized_model(std::filesystem::path(root.c_str()), meta,
                                    std::filesystem::u8path(merged_gguf_path), err))
        return false;
    InvalidateManifestCache(); // catalogue changed — StartInference reads the cache
    return true;
}

    #ifndef XLLAMA_STORE_SKU
winrt::fire_and_forget MainPageController::DeleteTrainedModel(::xllama::TrainedModel model) {
    auto self = shared_from_this();
    auto dispatcher = m_root.Dispatcher();
    const std::wstring id = ::xllama::utf8_to_wstring(model.id);
    const std::wstring display = ::xllama::utf8_to_wstring(model.display);
    // The model the app loads next (trained_model_in_use, the rule the removal
    // applies), refused before the confirmation.
    const std::string selected = ::xllama::wstring_to_utf8(m_model_filename);
    if (::xllama::trained_model_in_use(model.id, {"", selected})) {
        SetStatus(display + L" is the selected model. Select another model in Settings, then "
                            L"delete it.",
                  StatusKind::Error);
        co_return;
    }
    winrt::Windows::UI::Xaml::Controls::ContentDialog confirm;
    confirm.Title(winrt::box_value(L"Delete this trained model?"));
    winrt::Windows::UI::Xaml::Controls::TextBlock body;
    body.TextWrapping(TextWrapping::Wrap);
    body.MaxWidth(480);
    body.Text(display + L" (" + id + L"), " + std::to_wstring(model.model_bytes >> 20) +
              L" MB, trained " + ::xllama::utf8_to_wstring(model.created) +
              L". Deleting removes LocalState\\trained\\" + id +
              L" from the console. It cannot be undone.");
    confirm.Content(body);
    confirm.PrimaryButtonText(L"Delete");
    confirm.CloseButtonText(L"Keep it");
    // A on the pad keeps the model; Delete is a deliberate move.
    confirm.DefaultButton(winrt::Windows::UI::Xaml::Controls::ContentDialogButton::Close);
    confirm.XamlRoot(m_root.XamlRoot());
    ApTrackDialog(confirm);
    if (co_await confirm.ShowAsync() !=
        winrt::Windows::UI::Xaml::Controls::ContentDialogResult::Primary)
        co_return;

    SetStatus(L"Deleting " + display + L"...", StatusKind::Working);
    // hub.mtx keeps any surface from loading the model while its files go; a
    // LAN request or a pre-load can hold it for a while, so not on the UI thread.
    co_await winrt::resume_background();
    const std::filesystem::path local(
        winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path().c_str());
    std::string error;
    ::xllama::TrainedRemoval outcome;
    {
        auto& hub = ::xllama::session_hub();
        std::lock_guard<std::mutex> lock(hub.mtx);
        outcome = ::xllama::remove_trained_model(local, model.id, ModelDownloader::WriterGate(),
                                                 {hub.model, selected}, &error);
    }
    co_await winrt::resume_foreground(dispatcher);
    switch (outcome) {
    case ::xllama::TrainedRemoval::Removed:
        self->InvalidateManifestCache(); // the catalogue lost an entry
        log_output("[xllama] removed trained model " + model.id + "\n");
        self->SetStatus(L"Deleted " + display, StatusKind::Success);
        break;
    case ::xllama::TrainedRemoval::Resident:
        self->SetStatus(display + L" is loaded. Select another model in Settings, then delete it.",
                        StatusKind::Error);
        break;
    case ::xllama::TrainedRemoval::Selected:
        self->SetStatus(display + L" is the selected model. Select another model in Settings, "
                                  L"then delete it.",
                        StatusKind::Error);
        break;
    case ::xllama::TrainedRemoval::WriterBusy:
        self->SetStatus(L"Another model download or write is in progress. Try again when it ends.",
                        StatusKind::Error);
        break;
    case ::xllama::TrainedRemoval::NotFound:
    case ::xllama::TrainedRemoval::InvalidId:
        self->SetStatus(display + L" is no longer on the console.", StatusKind::Error);
        break;
    case ::xllama::TrainedRemoval::Failed:
        log_output("[xllama] removing trained model " + model.id + ": " + error + "\n");
        self->SetStatus(L"Could not delete " + display + L": " + ::xllama::utf8_to_wstring(error),
                        StatusKind::Error);
        break;
    }
}
    #endif // !XLLAMA_STORE_SKU

void MainPageController::StartPersonalizeTrain(std::wstring const& name) {
    if (m_is_running.load() || m_train_running.load() || m_diffuse_running.load()) {
        SetStatus(L"Busy — wait for the current job to finish", StatusKind::Error);
        return;
    }
    #ifndef XLLAMA_DEVICE_TRAIN
    SetStatus(L"This build has no on-device training engine", StatusKind::Error);
    return;
    #else
    const std::string samples = ::xllama::wstring_to_utf8(local_wpath(L"training\\samples.jsonl"));
    const ::xllama::PreferenceSampleCounts counts = ::xllama::count_preference_samples(samples);
    if (counts.usable(m_train_lan_samples) < 1) {
        // Say what is there, so samples left out are not mistaken for none.
        SetStatus(L"Nothing to train on: " +
                      ::xllama::utf8_to_wstring(
                          ::xllama::format_sample_counts(counts, m_train_lan_samples)) +
                      L". Like or Correct a reply first.",
                  StatusKind::Error);
        return;
    }
    // The model this run publishes as: its own id, so it replaces no other run.
    std::string target_err;
    const auto target = ::xllama::personalize_target(
        ::xllama::wstring_to_utf8(name), std::time(nullptr), ReservedTrainIds(), &target_err);
    if (!target) {
        SetStatus(L"Train setup failed: " + ::xllama::utf8_to_wstring(target_err),
                  StatusKind::Error);
        return;
    }
    ::xllama::TrainedBase base_provenance;
    const std::string base = ResolvePersonalizeBase(&base_provenance);
    if (base.empty()) {
        SetStatus(L"No base GGUF — place training\\base-f16.gguf first", StatusKind::Error);
        return;
    }

    ::xllama::PersonalizeSpec spec;
    spec.base_model = base;
    spec.dataset_path = ::xllama::kPersonalizeDefaultDataset;
    spec.out_dir = ::xllama::kPersonalizeDefaultOutDir;
    spec.include_lan_samples = m_train_lan_samples;
    spec.name = target->id;
    ::xllama::TrainingJob job;
    std::string err;
    if (!::xllama::build_personalize_job(spec, job, &err)) {
        SetStatus(L"Train setup failed: " + ::xllama::utf8_to_wstring(err), StatusKind::Error);
        return;
    }

    auto compute_permit = ::xllama::try_acquire_compute_job();
    if (!compute_permit) {
        SetStatus(L"Busy — another compute job is active", StatusKind::Error);
        return;
    }

    // Persist job.json for harness parity / debugging.
    CreateDirectoryW(local_wpath(L"training").c_str(), nullptr);
    ::xllama::write_local_text("training\\job.json", ::xllama::format_personalize_job_json(job));
    _wremove(local_wpath(L"training\\result.done").c_str());
    _wremove(local_wpath(L"training\\outcome.json").c_str());
    ::xllama::DeviceTrainProgress first;
    first.stage = ::xllama::TrainStage::Prepare;
    first.epochs = job.epochs;
    ::xllama::write_local_text("training\\progress.json",
                               ::xllama::format_train_progress_json(first));

    // Free chat RSS before train (Phase 10 peak gate ~1.2 GB).
    {
        auto& hub = ::xllama::session_hub();
        std::lock_guard<std::mutex> hub_lk(hub.mtx);
        hub.reset_locked();
    }
    m_kv_valid = false;

    m_train_abort.store(false);
    m_train_publish_failed.store(false);
    m_train_stopping = false;
    m_status_after_load.clear();
    m_train_running.store(true);
    SetRunning(true);
    SetTrainInputLocked(true);
    m_loadingBar.IsIndeterminate(false);
    m_loadingBar.Value(0);
    ShowTrainProgress(first);

    auto self = shared_from_this();
    auto dispatcher = m_root.Dispatcher();
    if (!m_train_timer) {
        m_train_timer = winrt::Windows::UI::Xaml::DispatcherTimer{};
        m_train_timer.Interval(std::chrono::seconds(1));
    } else {
        m_train_timer.Stop();
        m_train_timer.Tick(m_train_tick_token);
    }
    auto weak_self = std::weak_ptr<MainPageController>(self);
    m_train_tick_token = m_train_timer.Tick([weak_self](IInspectable const&, IInspectable const&) {
        if (auto s = weak_self.lock())
            s->TickTrainClock();
    });
    m_train_timer.Start();

    const int sample_count = counts.usable(m_train_lan_samples);
    const ::xllama::PersonalizeTarget run_target = *target;
    std::thread([self, dispatcher, job, compute_permit, base_provenance, sample_count,
                 run_target]() {
        (void)compute_permit;
        // Every way out of the worker ends in FinishTrain on the UI thread.
        const auto finish = [self, dispatcher](const ::xllama::TrainOutcome& outcome) {
            ::xllama::write_local_text("training\\outcome.json",
                                       ::xllama::format_train_outcome_json(outcome));
            ::xllama::log_output(std::string("[xllama] personalize: outcome ") +
                                 ::xllama::train_outcome_name(outcome.kind) + "\n");
            dispatcher.RunAsync(CoreDispatcherPriority::Normal,
                                [self, outcome]() { self->FinishTrain(outcome); });
        };
        const auto fail = [&finish](const std::string& reason) {
            ::xllama::TrainOutcome outcome;
            outcome.kind = ::xllama::TrainOutcomeKind::Failed;
            outcome.reason = reason;
            finish(outcome);
        };
        try {
            winrt::init_apartment(); // MTA
            ::xllama::DeviceTrainCallbacks cb;
            cb.abort_flag = &self->m_train_abort;
            cb.on_progress = [self, dispatcher](const ::xllama::DeviceTrainProgress& p) {
                dispatcher.RunAsync(CoreDispatcherPriority::Normal,
                                    [self, p]() { self->ShowTrainProgress(p); });
            };
            const ::xllama::TrainingResult r = ::xllama::bridge::run_train_job_localized(job, cb);

            // result.done for API / autopilot pollers
            ::xllama::write_local_text("training\\result.done", r.success ? "ok\n" : "fail\n");

            bool published = false;
            std::string pub_err;
            if (r.success) {
                // What the run was trained from and how, kept with the model.
                const ::xllama::TrainedModel meta = ::xllama::make_personalized_model(
                    run_target, base_provenance, ::xllama::utc_timestamp_now(), sample_count,
                    ::xllama::make_train_outcome(r, true, {}, job.max_retention_loss_increase));
                published = self->PublishPersonalizedModel(r.merged_gguf_path, meta, &pub_err);
                // The status bar is the only other place this outcome appears.
                ::xllama::log_output(
                    published ? std::string("[xllama] personalize: published\n")
                              : "[xllama] personalize: publish failed: " + pub_err + "\n");
                self->m_train_publish_failed.store(!published);
                if (published) {
                    auto& hub = ::xllama::session_hub();
                    std::lock_guard<std::mutex> hub_lk(hub.mtx);
                    hub.reset_locked();
                }
            }
            ::xllama::TrainOutcome outcome = ::xllama::make_train_outcome(
                r, published, pub_err, job.max_retention_loss_increase);
            if (published)
                outcome.model = run_target.id;
            finish(outcome);
        } catch (const std::exception& ex) {
            fail(ex.what());
        } catch (...) {
            fail("unknown exception");
        }
    }).detach();
    #endif
}

void MainPageController::ShowTrainProgress(const ::xllama::DeviceTrainProgress& p) {
    if (!m_train_running.load())
        return; // a snapshot queued before the run ended
    m_train_snapshot = p;
    m_train_snapshot_at = std::chrono::steady_clock::now();
    m_loadingBar.Value(100.0 * ::xllama::train_progress_fraction(p));
    if (!m_train_stopping)
        SetStatus(::xllama::utf8_to_wstring(::xllama::format_train_status(p)), StatusKind::Working);
}

void MainPageController::RequestTrainStop() {
    if (!m_train_running.load())
        return;
    m_train_abort.store(true);
    // The engine checks the flag between epochs, so the run goes on until this
    // epoch ends; the status says so and the progress line stops moving.
    m_train_stopping = true;
    SetStatus(L"Stopping after this epoch…", StatusKind::Info);
    m_cancelButton.IsEnabled(false);
}

void MainPageController::TickTrainClock() {
    if (!m_train_running.load() || m_train_stopping)
        return;
    ::xllama::DeviceTrainProgress p = m_train_snapshot;
    p.elapsed_s +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - m_train_snapshot_at)
            .count();
    SetStatus(::xllama::utf8_to_wstring(::xllama::format_train_status(p)), StatusKind::Working);
}

void MainPageController::FinishTrain(const ::xllama::TrainOutcome& outcome) {
    if (m_train_timer) {
        m_train_timer.Stop();
        m_train_timer.Tick(m_train_tick_token);
    }
    m_train_stopping = false;
    m_train_running.store(false);
    SetTrainInputLocked(false); // before SetRunning, which gives the prompt box the focus
    SetRunning(false);
    m_loadingBar.IsIndeterminate(true); // the state every other job starts from

    // A cancelled run and a run the retention gate refused are not errors:
    // nothing was changed and the user can go on.
    StatusKind kind = StatusKind::Error;
    switch (outcome.kind) {
    case ::xllama::TrainOutcomeKind::Published:
        kind = StatusKind::Success;
        break;
    case ::xllama::TrainOutcomeKind::RetentionRejected:
    case ::xllama::TrainOutcomeKind::Cancelled:
        kind = StatusKind::Info;
        break;
    case ::xllama::TrainOutcomeKind::PublishFailed:
    case ::xllama::TrainOutcomeKind::Failed:
        break;
    }
    if (outcome.kind == ::xllama::TrainOutcomeKind::Published) {
        m_model_filename = ::xllama::utf8_to_wstring(outcome.model);
        m_modelText.Text(m_model_filename);
        m_kv_valid = false;
        m_active_model.clear();
        SaveSettings();
        m_model_ready.store(false);
        m_runButton.IsEnabled(false);
    }
    const std::wstring sentence =
        ::xllama::utf8_to_wstring(::xllama::format_train_outcome(outcome));
    SetStatus(sentence, kind);
    if (outcome.kind == ::xllama::TrainOutcomeKind::Published) {
        // The model load that follows sets its own status; it ends on this
        // sentence instead of a bare "Ready".
        m_status_after_load = sentence;
        EnsureModelNamedAsync(m_model_filename, true);
    }
}

void MainPageController::SetReadyStatus() {
    if (m_status_after_load.empty()) {
        SetStatus(L"Ready", StatusKind::Success);
        return;
    }
    const std::wstring sentence = std::move(m_status_after_load);
    m_status_after_load.clear();
    SetStatus(sentence, StatusKind::Success);
}

void MainPageController::SetTrainInputLocked(bool locked) {
    m_promptInput.IsEnabled(!locked);
    m_promptInput.PlaceholderText(locked ? L"Training in progress: chat is back when it finishes"
                                         : kPromptPlaceholder);
    // The feedback buttons read m_train_running when they are built.
    RenderConversation();
}

} // namespace xllama

#endif // XLLAMA_UWP
