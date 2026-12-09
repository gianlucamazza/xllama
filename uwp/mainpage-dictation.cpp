// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// MainPageController: GUI push-to-talk dictation (speech-to-text P3, ADR 0016
// §7). Shared includes and helpers are in mainpage-internal.h; the decisions
// that need no console (setup state, insertion, outcome and status lines) are
// xllama/dictation.h, host-tested.
//
// Flow, all started on the UI thread:
//   1. Setup: no language or model chosen -> "Set up dictation" dialog. The
//      model not on the console -> download it (progress on the loading bar).
//      Consent not recorded yet -> the system prompt (request_mic_consent).
//      Each of these ends the press; the next press records.
//   2. Opening: MicRecorder::open blocks (up to kMicCallLimit per call), so it
//      runs on a worker thread, on the pinned microphone or the default.
//   3. Recording: a 250 ms timer shows seconds and level, and stops at
//      kAsrMaxSeconds. X released (hold) or A on Dictate (button) stops; B
//      discards.
//   4. Transcribing: with the compute permit, a worker prepares the audio and
//      runs the shared transcription (bridge::transcribe_prepared). Back on
//      the UI thread the text goes in at the caret. Nothing is sent.
// The audio lives in the recorder and the worker's memory only.

#include "mainpage-internal.h"

#ifdef XLLAMA_UWP

namespace xllama {

    #ifdef XLLAMA_GUI_DICTATION

namespace {

// Closing a recorder stops and closes its AudioGraph; keep that off the UI thread.
void release_recorder(std::shared_ptr<::xllama::bridge::MicRecorder> mic) {
    if (!mic)
        return;
    std::thread([mic = std::move(mic)]() mutable {
        winrt::init_apartment();
        try {
            mic.reset();
        } catch (...) {
        }
    }).detach();
}

// The catalogue entry of a transcription model, copied: the cached catalogue
// can be rebuilt while a download is awaited.
std::optional<::xllama::ManifestEntry>
transcription_entry(const std::vector<::xllama::ManifestEntry>& manifest, const std::string& id) {
    const ::xllama::ManifestEntry* e =
        ::xllama::FindManifestEntry(manifest, ::xllama::utf8_to_wstring(id));
    if (!e || !::xllama::role_is_transcription(::xllama::wstring_to_utf8(e->role)))
        return std::nullopt;
    return *e;
}

} // namespace

::xllama::DictationOutcome MainPageController::RunDictation(::xllama::audio::Pcm const& pcm,
                                                            std::string const& model,
                                                            std::string const& language) {
    ::xllama::DictationOutcome out;
    try {
        const auto input = ::xllama::audio::prepare_asr_input(pcm);
        if (!input) {
            out.result = ::xllama::DictationResult::TooLong;
        } else {
            // GUI dictation takes the default budget; the LocalState knob is
            // for the probe and the LAN route only (asr.h).
            const ::xllama::asr::Transcript tr = ::xllama::bridge::transcribe_prepared(
                model, *input, language, {}, ::xllama::asr::kTranscribeBudget,
                ::xllama::bridge::HubLockHeld::No, "dictation");
            out = ::xllama::dictation_outcome(tr);
            char line[160];
            snprintf(line, sizeof(line), "%.1f s of audio, %zu tokens, %.0f ms",
                     input->source_seconds(), tr.timings.tokens,
                     tr.timings.process_ms + tr.timings.generate_ms);
            log_output(std::string("[xllama] dictation: ") +
                       ::xllama::dictation_result_name(out.result) + " (" + line + ", model " +
                       model + ", language " + language + ")\n");
        }
    } catch (const std::exception& e) {
        out = {};
        out.result = ::xllama::DictationResult::Failed;
        out.detail = e.what();
        log_output(std::string("[xllama] dictation: failed: ") + e.what() + "\n");
    } catch (...) {
        out = {};
        out.result = ::xllama::DictationResult::Failed;
        log_output("[xllama] dictation: failed: unknown exception\n");
    }
    return out;
}

void MainPageController::SetDictationState(DictationState state) {
    m_dictation_state = state;
    m_dictation_busy.store(state != DictationState::Idle);
    const bool recording = state == DictationState::Recording;
    apply_dictate_bar_button(m_dictateButton, recording);
    // While a worker transcribes there is nothing to press.
    m_dictateButton.IsEnabled(state != DictationState::Transcribing);
}

winrt::fire_and_forget MainPageController::BeginDictation(bool hold) {
    auto self = shared_from_this();
    auto dispatcher = m_root.Dispatcher();
    if (m_dictation_state == DictationState::Recording) {
        if (!hold)
            StopDictation(); // the Dictate button toggles
        co_return;
    }
    if (m_dictation_state != DictationState::Idle || m_pane_open.load())
        co_return;
    if (m_is_running.load() || m_diffuse_running.load() || m_train_running.load()) {
        SetStatus(L"Busy — wait for the current job to finish", StatusKind::Error);
        co_return;
    }

    // How this one ends: releasing X, or a second press of Dictate. A release
    // that arrives before the microphone is open still counts.
    m_dictation_hold = hold;
    m_dictation_stop_on_open = false;

    // 1. No default language or model: the first press asks for both.
    if (!::xllama::dictation_configured(m_dictation_language, m_dictation_model)) {
        ShowDictationSetup();
        co_return;
    }
    const auto entry = transcription_entry(CachedManifest(), m_dictation_model);
    if (!entry) {
        SetStatus(L"The dictation model '" + ::xllama::utf8_to_wstring(m_dictation_model) +
                      L"' is not a speech-to-text model in the catalogue. Choose one in "
                      L"Settings.",
                  StatusKind::Error);
        co_return;
    }

    // The model on the console? The check reads the disk: not on the UI thread.
    SetDictationState(DictationState::Setup);
    std::vector<std::wstring> expected;
    for (const auto& f : entry->files)
        expected.push_back(f.filename);
    co_await winrt::resume_background();
    const bool present = ::xllama::IsModelProvisioned(entry->name, expected);
    co_await winrt::resume_foreground(dispatcher);
    if (!present) {
        if (entry->hf_base_url.empty() || entry->files.empty()) {
            SetDictationState(DictationState::Idle);
            SetStatus(L"The dictation model is not on the console and has no download.",
                      StatusKind::Error);
            co_return;
        }
        const std::wstring model_dir = local_wpath((L"models\\" + entry->name).c_str());
        std::error_code ec;
        std::filesystem::create_directories(model_dir, ec);
        const std::wstring size =
            ::xllama::format_download_size(::xllama::catalogue_entry_bytes(*entry));
        SetStatus(L"Downloading the dictation model" + (size.empty() ? L"" : L" (" + size + L")") +
                      L"...",
                  StatusKind::Working);
        m_loadingBar.IsIndeterminate(false);
        m_loadingBar.Value(0);
        m_loadingBar.Visibility(Visibility::Visible);
        auto dl_ok = std::make_shared<bool>(false);
        auto dl_err = std::make_shared<std::wstring>();
        co_await ModelDownloader::DownloadAsync(
            entry->hf_base_url, model_dir, entry->files, dispatcher,
            [self](uint64_t done, uint64_t total) {
                if (total > 0)
                    self->m_loadingBar.Value((double)done / (double)total * 100.0);
                self->SetStatus(L"Downloading the dictation model... " +
                                    std::to_wstring(done / (1024 * 1024)) + L" MB",
                                StatusKind::Working);
            },
            [dl_ok, dl_err](bool ok, std::wstring err) {
                *dl_ok = ok;
                *dl_err = std::move(err);
            });
        m_loadingBar.Visibility(Visibility::Collapsed);
        m_loadingBar.IsIndeterminate(true);
        SetDictationState(DictationState::Idle);
        if (!*dl_ok) {
            SetStatus(L"Dictation model download failed: " + *dl_err, StatusKind::Error);
            co_return;
        }
        log_output("[xllama] dictation: model " + m_dictation_model + " downloaded\n");
        SetStatus(L"Dictation is ready. Hold X, or press Dictate, and speak.", StatusKind::Success);
        co_return;
    }

    // Microphone consent. A refusal recorded earlier is final in Developer
    // Mode (App privacy cannot change it); a prompt the app can raise is
    // raised from here, the app window, once.
    const std::string access = ::xllama::bridge::mic_capability_access();
    if (const auto refusal = ::xllama::mic_access_refusal(access)) {
        SetDictationState(DictationState::Idle);
        log_output("[xllama] dictation: microphone access " + access + "\n");
        SetStatus(*refusal, StatusKind::Error);
        co_return;
    }
    if (access == "UserPromptRequired") {
        SetStatus(L"Asking for microphone access...", StatusKind::Working);
        std::weak_ptr<MainPageController> weak = weak_from_this();
        ::xllama::bridge::request_mic_consent([weak](const std::string& outcome) {
            auto s = weak.lock();
            if (!s)
                return;
            s->SetDictationState(DictationState::Idle);
            if (outcome == "Allowed") {
                s->SetStatus(L"Microphone allowed. Hold X, or press Dictate, and speak.",
                             StatusKind::Success);
            } else if (outcome == "Denied") {
                const auto refusal =
                    ::xllama::mic_access_refusal(::xllama::bridge::mic_capability_access());
                s->SetStatus(refusal ? *refusal : *::xllama::mic_access_refusal("DeniedByUser"),
                             StatusKind::Error);
            } else if (outcome == "NoDevice") {
                s->SetStatus(::xllama::mic_open_failure("Success", "DeviceNotAvailable", false),
                             StatusKind::Error);
            } else {
                s->SetStatus(L"The microphone access request failed (" +
                                 ::xllama::utf8_to_wstring(outcome) + L").",
                             StatusKind::Error);
            }
        });
        co_return;
    }

    // 2. Open the microphone off the UI thread.
    SetDictationState(DictationState::Opening);
    m_dictation_note.clear();
    const std::uint64_t generation = ++m_dictation_generation;
    SetStatus(L"Opening the microphone...", StatusKind::Working);
    const std::string pinned = m_dictation_device;
    std::thread([self, dispatcher, pinned, generation]() {
        winrt::init_apartment(); // MTA: AudioGraph waits block here, not on the UI
        auto mic = std::make_shared<::xllama::bridge::MicRecorder>();
        ::xllama::bridge::MicOpenResult opened;
        ::xllama::CaptureChoice choice;
        std::string error;
        bool device_listed = false;
        try {
            // Listing is needed only to find a pinned device (or to say it is gone).
            std::vector<::xllama::CaptureDevice> devices;
            if (!pinned.empty())
                devices = ::xllama::bridge::list_capture_devices();
            choice = ::xllama::choose_capture_device(devices, pinned);
            opened = mic->open(choice.id);
            if (opened.ok()) {
                mic->start();
            } else if (opened.input_status == "DeviceNotAvailable" ||
                       opened.graph_status == "DeviceNotAvailable") {
                // A muted headset microphone fails like a missing one (#1139);
                // the listing tells them apart for the status line.
                if (pinned.empty())
                    devices = ::xllama::bridge::list_capture_devices();
                device_listed = !devices.empty();
            }
        } catch (const winrt::hresult_error& e) {
            char b[32];
            snprintf(b, sizeof(b), "0x%08X", static_cast<std::uint32_t>(e.code().value));
            error = b;
        } catch (const std::exception& e) {
            error = e.what();
        } catch (...) {
            error = "unknown error";
        }
        // Moved through, so the last reference never ends on the UI thread.
        dispatcher.RunAsync(CoreDispatcherPriority::Normal,
                            [self, mic = std::move(mic), opened, choice, error, device_listed,
                             generation]() mutable {
                                self->OnMicOpened(std::move(mic), opened, choice, error,
                                                  device_listed, generation);
                            });
    }).detach();
}

void MainPageController::OnMicOpened(std::shared_ptr<::xllama::bridge::MicRecorder> mic,
                                     ::xllama::bridge::MicOpenResult opened,
                                     ::xllama::CaptureChoice choice, std::string error,
                                     bool device_listed, std::uint64_t generation) {
    if (generation != m_dictation_generation || m_dictation_state != DictationState::Opening) {
        release_recorder(std::move(mic)); // discarded while it opened
        return;
    }
    if (!error.empty() || !opened.ok()) {
        log_output("[xllama] dictation: microphone open failed (graph " + opened.graph_status +
                   ", input " + opened.input_status + (error.empty() ? "" : ", " + error) +
                   (device_listed ? ", a capture device is listed" : "") + ")\n");
        release_recorder(std::move(mic));
        SetDictationState(DictationState::Idle);
        SetStatus(error.empty()
                      ? ::xllama::mic_open_failure(opened.graph_status, opened.input_status,
                                                   device_listed)
                      : L"Cannot open the microphone (" + ::xllama::utf8_to_wstring(error) + L").",
                  StatusKind::Error);
        return;
    }
    m_mic = std::move(mic);
    m_dictation_started = std::chrono::steady_clock::now();
    if (choice.fell_back)
        m_dictation_note = L"The saved microphone is not connected; using the default.";
    SetDictationState(DictationState::Recording);
    log_output(std::string("[xllama] dictation: recording (") +
               (choice.id.empty() ? "default microphone" : "pinned microphone") +
               (choice.fell_back ? ", pinned one not found" : "") + ")\n");
    if (!m_dictation_timer) {
        m_dictation_timer = DispatcherTimer{};
        m_dictation_timer.Interval(std::chrono::milliseconds(250));
        std::weak_ptr<MainPageController> weak = weak_from_this();
        m_dictation_tick_token =
            m_dictation_timer.Tick([weak](IInspectable const&, IInspectable const&) {
                if (auto s = weak.lock())
                    s->TickDictation();
            });
    }
    m_dictation_timer.Start();
    if (m_dictation_stop_on_open) {
        StopDictation(); // X was released while the microphone opened
        return;
    }
    TickDictation();
}

void MainPageController::TickDictation() {
    if (m_dictation_state != DictationState::Recording || !m_mic)
        return;
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - m_dictation_started)
            .count();
    // The recorder keeps at most kAsrMaxSeconds; stop there rather than record
    // audio that would be dropped.
    if (seconds >= ::xllama::audio::kAsrMaxSeconds) {
        StopDictation();
        return;
    }
    std::wstring line =
        ::xllama::format_recording_status(seconds, m_mic->level(), m_dictation_hold);
    if (!m_dictation_note.empty())
        line = m_dictation_note + L" " + line;
    SetStatus(line, StatusKind::Working);
}

void MainPageController::OnDictationKeyDown(bool was_key_down) {
    if (was_key_down)
        return; // a held X repeats its KeyDown; only the first one starts
    BeginDictation(/*hold=*/true);
}

void MainPageController::OnDictateClick() {
    BeginDictation(/*hold=*/false);
}

void MainPageController::OnDictationKeyUp() {
    if (!m_dictation_hold)
        return;
    if (m_dictation_state == DictationState::Recording)
        StopDictation();
    else if (m_dictation_state == DictationState::Setup ||
             m_dictation_state == DictationState::Opening)
        m_dictation_stop_on_open = true; // stop as soon as the microphone is open
}

void MainPageController::StopDictation() {
    if (m_dictation_state != DictationState::Recording)
        return;
    if (m_dictation_timer)
        m_dictation_timer.Stop();
    auto mic = std::move(m_mic);
    m_mic = nullptr;
    // Transcription is a compute job like a chat turn or an image: one at a time.
    auto permit = ::xllama::try_acquire_compute_job();
    if (!permit) {
        release_recorder(std::move(mic));
        SetDictationState(DictationState::Idle);
        SetStatus(L"Busy — another compute job is active. The recording was discarded.",
                  StatusKind::Error);
        return;
    }
    m_dictation_last_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - m_dictation_started)
            .count();
    ++m_dictation_transcriptions;
    SetDictationState(DictationState::Transcribing);
    SetStatus(L"Transcribing...", StatusKind::Working);
    m_loadingBar.IsIndeterminate(true);
    m_loadingBar.Visibility(Visibility::Visible);
    auto self = shared_from_this();
    auto dispatcher = m_root.Dispatcher();
    std::thread([self, dispatcher, mic = std::move(mic), permit, model = m_dictation_model,
                 language = m_dictation_language]() mutable {
        winrt::init_apartment(); // MTA, as every worker that runs ORT
        ::xllama::audio::Pcm pcm;
        try {
            mic->stop();
            pcm = mic->take();
        } catch (...) {
            // An empty capture comes back as "no speech" below.
        }
        mic.reset();
        const ::xllama::DictationOutcome outcome = RunDictation(pcm, model, language);
        // The permit is released once the UI has the result, as an image's is.
        dispatcher.RunAsync(CoreDispatcherPriority::Normal,
                            [self, permit, outcome]() { self->FinishDictation(outcome); });
    }).detach();
}

bool MainPageController::DiscardDictation() {
    switch (m_dictation_state) {
    case DictationState::Recording:
        if (m_dictation_timer)
            m_dictation_timer.Stop();
        release_recorder(std::move(m_mic));
        m_mic = nullptr;
        break;
    case DictationState::Opening:
        ++m_dictation_generation; // OnMicOpened closes it when it arrives
        break;
    default:
        // Setup is a download or a system prompt with their own ends, and a
        // transcription cannot be interrupted (it has a time budget).
        return false;
    }
    SetDictationState(DictationState::Idle);
    ++m_dictation_discards;
    log_output("[xllama] dictation: discarded\n");
    SetStatus(L"Dictation discarded.");
    return true;
}

void MainPageController::FinishDictation(::xllama::DictationOutcome const& outcome) {
    SetDictationState(DictationState::Idle);
    m_dictation_last_outcome = outcome;
    ++m_dictation_finished;
    if (!m_is_running.load())
        m_loadingBar.Visibility(Visibility::Collapsed);
    if (outcome.result != ::xllama::DictationResult::Text) {
        SetStatus(::xllama::dictation_status(outcome),
                  outcome.result == ::xllama::DictationResult::NoSpeech ? StatusKind::Info
                                                                        : StatusKind::Error);
        return;
    }
    // At the caret, replacing a selection, and never sent: the user reads it
    // and presses Run.
    const ::xllama::DictationInsert ins = ::xllama::insert_dictation(
        std::wstring(m_promptInput.Text().c_str()),
        static_cast<std::size_t>(std::max(0, m_promptInput.SelectionStart())),
        static_cast<std::size_t>(std::max(0, m_promptInput.SelectionLength())),
        ::xllama::utf8_to_wstring(outcome.text));
    m_promptInput.Text(ins.text);
    m_promptInput.Select(static_cast<int32_t>(ins.caret), 0);
    SetStatus(::xllama::dictation_status(outcome), StatusKind::Success);
}

winrt::fire_and_forget MainPageController::ShowDictationSetup() {
    auto self = shared_from_this();
    // XAML shows one ContentDialog at a time; a second ShowAsync throws.
    if (m_pane_open.load())
        co_return;
    const auto models = ::xllama::transcription_models(CachedManifest());
    if (models.empty()) {
        SetStatus(L"The model catalogue has no speech-to-text model.", StatusKind::Error);
        co_return;
    }

    // No default: nothing is preselected unless the user chose it before.
    ComboBox languageBox;
    languageBox.Header(winrt::box_value(L"Language you will speak (Whisper code)"));
    languageBox.PlaceholderText(L"Choose a language");
    languageBox.HorizontalAlignment(HorizontalAlignment::Stretch);
    std::vector<std::string> codes;
    for (std::string_view code : ::xllama::asr::whisper_languages()) {
        languageBox.Items().Append(winrt::box_value(winrt::to_hstring(std::string(code))));
        codes.emplace_back(code);
    }
    for (size_t i = 0; i < codes.size(); ++i)
        if (codes[i] == m_dictation_language)
            languageBox.SelectedIndex(static_cast<int32_t>(i));

    winrt::Windows::UI::Xaml::Controls::ListView list;
    list.SelectionMode(ListViewSelectionMode::Single);
    list.MaxHeight(240);
    std::vector<std::string> ids;
    for (const auto* e : models) {
        TextBlock item;
        item.TextWrapping(TextWrapping::Wrap);
        item.Text(::xllama::format_transcription_choice_label(*e));
        list.Items().Append(item);
        ids.push_back(::xllama::wstring_to_utf8(e->name));
    }
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == m_dictation_model)
            list.SelectedIndex(static_cast<int32_t>(i));

    TextBlock intro;
    intro.TextWrapping(TextWrapping::Wrap);
    intro.Text(L"Dictation writes what you say into the prompt box; it never sends it. Nothing "
               L"is chosen for you: pick the language you will speak and a speech-to-text "
               L"model to download. A larger model is more accurate and uses more memory "
               L"while it transcribes. You can change both in Settings.");
    TextBlock modelHeader;
    modelHeader.Text(L"Speech-to-text model");
    auto choiceError = field_error_line();

    StackPanel body;
    body.Spacing(12);
    body.MaxWidth(560);
    body.Children().Append(intro);
    body.Children().Append(languageBox);
    body.Children().Append(modelHeader);
    body.Children().Append(list);
    body.Children().Append(choiceError);

    ContentDialog dlg;
    dlg.Title(winrt::box_value(L"Set up dictation"));
    dlg.Content(body);
    dlg.PrimaryButtonText(L"Save");
    dlg.CloseButtonText(L"Later");
    dlg.DefaultButton(ContentDialogButton::Primary);
    dlg.XamlRoot(m_root.XamlRoot());
    // Both choices or none: Save stays open with the reason under the list.
    dlg.PrimaryButtonClick(
        [languageBox, list, choiceError](ContentDialog const&,
                                         ContentDialogButtonClickEventArgs const& args) {
            if (languageBox.SelectedIndex() >= 0 && list.SelectedIndex() >= 0)
                return;
            args.Cancel(true);
            choiceError.Text(L"Choose a language and a model, or press Later.");
            choiceError.Visibility(Visibility::Visible);
        });
    ApTrackDialog(dlg);
    const auto result = co_await dlg.ShowAsync();
    const int lang = languageBox.SelectedIndex();
    const int model = list.SelectedIndex();
    if (result != ContentDialogResult::Primary || lang < 0 ||
        lang >= static_cast<int>(codes.size()) || model < 0 ||
        model >= static_cast<int>(ids.size())) {
        SetStatus(L"Dictation is not set up. Hold X or press Dictate when you want to.");
        co_return;
    }
    m_dictation_language = codes[static_cast<size_t>(lang)];
    m_dictation_model = ids[static_cast<size_t>(model)];
    SaveSettings();
    log_output("[xllama] dictation: set up, language " + m_dictation_language + ", model " +
               m_dictation_model + "\n");
    SetStatus(L"Dictation is set up. Hold X, or press Dictate, and speak.", StatusKind::Success);
    // Fetch the model now if it is missing (the next press would otherwise
    // start with the download); when it is there this asks for consent or
    // starts recording, as a press of Dictate does.
    BeginDictation(/*hold=*/false);
}

    #endif // XLLAMA_GUI_DICTATION

} // namespace xllama

#endif // XLLAMA_UWP
