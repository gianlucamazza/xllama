// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#ifdef XLLAMA_UWP

    #include "chat-history.h"
    #include "chat-markdown-view.h"
    #include "inference-bridge.h"
    #include "mic-capture.h"
    #include "model-downloader.h"
    #include "pch.h"
    #include "xllama/api_delete.h"
    #include "xllama/app_settings.h"
    #include "xllama/audio_pcm.h"
    #include "xllama/autopilot.h"
    #include "xllama/chat_prompt.h"
    #include "xllama/compute_admission.h"
    #include "xllama/content_filter.h"
    #include "xllama/dictation.h"
    #include "xllama/personalize.h"
    #include "xllama/session.h"
    #include "xllama/session_hub.h"
    #include "xllama/session_preload.h"

    #include <atomic>
    #include <chrono>
    #include <cstdint>
    #include <functional>
    #include <future>
    #include <memory>
    #include <mutex>
    #include <optional>
    #include <string>
    #include <vector>

    // GUI dictation (ADR 0016 §7): transcription needs ORT GenAI, and the Store
    // package declares no microphone.
    #if defined(XLLAMA_USE_ORT) && !defined(XLLAMA_STORE_SKU)
        #define XLLAMA_GUI_DICTATION 1
    #endif

namespace xllama {

enum class StatusKind { Info, Working, Success, Error };

// Plain C++ class that owns the UI tree.
// Not a WinRT runtimeclass — avoids the XAML metadata provider (IXamlMetadataProvider)
// and MarkupCompilePass2 entirely. The UI is built programmatically in BuildUI().
class MainPageController : public std::enable_shared_from_this<MainPageController> {
  public:
    MainPageController();
    void Init(); // must be called once after make_shared — wires handlers, loads model

    winrt::Windows::UI::Xaml::Controls::Page Root() const {
        return m_root;
    }

    // Autopilot: scripted validation of the real XAML UI (console has no human
    // input path in Dev Mode). No-op unless LocalState\autopilot.flag exists;
    // the flag is consumed, actions come from LocalState\autopilot.json, the
    // outcome lands in LocalState\autopilot-done.txt ("ok" | "error: ...").
    void StartAutopilotIfRequested(); // called from App::OnLaunched

  private:
    // First-run generative-AI disclosure (LocalState\disclaimer.accepted).
    winrt::fire_and_forget ShowDisclaimerIfNeeded();
    // After the notice: set up the chosen chat model, or, when none was ever
    // chosen, open the model choice. No model ships in the package and none is
    // a default; nothing downloads until the user picks one.
    void StartChosenModelOrAsk();
    // "Choose a model": the catalogue's chat models with size, measured
    // speed, and which copies are already in LocalState, the recommended one
    // preselected (model_recommendation.h). Download selects it; Later leaves
    // the app without a model.
    winrt::fire_and_forget ShowModelChoiceAsync();
    // UI thread: no chat model chosen yet. Run opens the model choice.
    void ShowNoModelStatus();
    // One parsed autopilot action and the rules a script must satisfy live in
    // include/xllama/autopilot.h: WinRT-free, so tests/test_autopilot.cpp can
    // cover the contract every console gate is written in without a console.
    using ApAction = ::xllama::AutopilotAction;
    static bool ApParseScript(const std::string& json_utf8, std::vector<ApAction>& out,
                              std::chrono::seconds& total_cap, std::string& err);
    void ApRun(std::vector<ApAction> actions, std::chrono::seconds total_cap);
    void ApDispatchSync(std::function<void()> fn); // sync hop to the UI thread (MTA-only)
    // Record the ContentDialog going on screen so the autopilot can screenshot a
    // pane and close it again, and so a second one cannot be opened underneath.
    // Called by every Show* coroutine right before ShowAsync().
    void ApTrackDialog(winrt::Windows::UI::Xaml::Controls::ContentDialog const& dlg);
    bool ApWaitAtomic(std::atomic<bool>& flag, bool want, std::chrono::seconds timeout);
    // focus/press: the real bottom-bar Button for a validated target name
    // (autopilot_bar_target_known). UI thread only.
    winrt::Windows::UI::Xaml::Controls::Button ApBarButton(const std::string& target) const;
    #ifndef XLLAMA_STORE_SKU
    // The address UI as one log line (lan_address_display.h); never the URL.
    // UI thread only.
    std::string ApAddressStateLine() const;
    #endif
    void BuildUI();
    void LoadModelName();
    bool SelectModel(const std::wstring& name);
    winrt::fire_and_forget EnsureModelAsync();
    // Report a failed chat-model setup and arm Run to retry it.
    void OnModelSetupFailed(std::wstring const& reason);
    // Provision one catalogue/USB/bundled model dir. When |set_app_ready| is true
    // (chat model), enables Run on success and may queue gpu_model download.
    winrt::fire_and_forget EnsureModelNamedAsync(std::wstring model_name,
                                                 bool set_app_ready = false);
    void EnsureGpuModelIfNeeded();
    // Load (and, for DML models, warm up — #130 §5e) the resident session
    // ahead of the first turn, so the first send pays prefill+decode only.
    // Call on the UI thread right after the model becomes Ready; the load
    // claims hub.preloading and the process-wide compute permit. A concurrent
    // first send waits (bounded, same window as the LAN API) instead of
    // failing busy, then takes the permit when preload releases it. When the
    // permit is busy instead (a LAN request, an image), the pre-load logs the
    // skip and runs again when the permit is released (session_preload.h).
    void PreloadSessionAsync();
    bool StartInference(std::wstring const& prompt);
    void OnRunClick(winrt::Windows::Foundation::IInspectable const&,
                    winrt::Windows::UI::Xaml::RoutedEventArgs const&);
    void OnCancelClick(winrt::Windows::Foundation::IInspectable const&,
                       winrt::Windows::UI::Xaml::RoutedEventArgs const&);
    void AppendOutput(std::wstring const& text);
    void SetStatus(std::wstring const& msg, StatusKind kind = StatusKind::Info);
    // "Ready" after a model load, or once the sentence a finished job left for
    // it: a published training run loads its model at once, and the load must
    // not replace the outcome before the user has read it.
    void SetReadyStatus();
    void SetRunning(bool running);
    void FlushTokenBuffer(); // flush m_token_buffer to RichTextBlock on UI thread

    // Multi-turn chat
    void NewChat();
    winrt::fire_and_forget ShowHistory();
    void LoadConversation(const std::string& id);
    void RenderConversation();
    // Post-turn finalize of the streamed paragraph (postprocessed text +
    // feedback controls) — no full conversation rebuild. RenderConversation
    // stays for history load and feedback-driven edits.
    void FinalizeStreamedTurn(const std::string& output_text);
    void AddUserParagraph(std::wstring const& text);
    // A turn that ended with nothing to show (refused, failed before the first
    // token, or never started): drop its user message and give the text back
    // to the prompt box (chat_turn_outcome.h).
    void WithdrawUnansweredTurn(std::wstring const& text);
    #ifndef XLLAMA_STORE_SKU
    void AppendFeedbackControls(winrt::Windows::UI::Xaml::Documents::Paragraph const& paragraph,
                                size_t assistant_index);
    bool SubmitFeedback(size_t assistant_index, const std::string& label,
                        const std::string& preferred_assistant = {}, std::string* err = nullptr);
    winrt::fire_and_forget ShowCorrectionDialog(size_t assistant_index);
    #endif
    // Everything a turn needs to build its prompt: the whole conversation. The
    // worker decides what fits, once, with the tokenizer of the model that will
    // generate (xllama::fit_prompt); nothing here drops a turn. The estimates
    // only bound work before a model is chosen: `chars_per_token` sizes the
    // prompt for routing (routing_prompt_tokens) and `estimated_tokens` (message
    // text only) predicts whether a backend that cannot shift its context would
    // overflow on a KV-reuse attempt.
    struct PromptPlan {
        std::string prompt;
        std::vector<xllama::ChatTurn> turns;
        int n_ctx = 0;
        double chars_per_token = 0.0;
        int estimated_tokens = 0;
    };
    PromptPlan BuildPromptPlan(const std::string& user_text) const;
    // Only the new turn's tokens, appended to the reused KV cache.
    std::string BuildDeltaPrompt(const std::string& user_text) const;
    // Per-architecture chat template for the current model (ChatML default, Gemma, ...).
    // Built on demand (reads m_model_filename); do not call from the worker thread.
    xllama::ChatFormat chat_format() const;
    void LoadSettings();
    void SaveSettings();
    xllama::AppSettings CurrentSettings() const;
    void ApplyDebugDashboard(bool enabled, bool persist_flag = true);
    void RefreshDebugDashboard();
    std::string DebugDashboardText(bool compact = false);
    void StartDebugDashboardTimer();
    void StopDebugDashboardTimer();
    winrt::fire_and_forget ShowSettings();
    #ifndef XLLAMA_STORE_SKU
    void ApplyApiSettings(bool enabled, int port);
    // LAN API panel (header, right): resolves the console IP once, then polls
    // xllama::api::server_status() and api::activity() every second.
    void StartApiPanel();
    void RefreshApiPanel();
    void RevealLanAddress();
    void HideLanAddress();
    void ToggleLanAddress();
    #endif
    // Phase 11 (#116): in-app personalization — train on samples.jsonl, publish
    // merged.gguf as a trained model of its own (#1076): |name| is what the user
    // typed in Settings, empty for a dated personalized-<UTC stamp> id.
    void StartPersonalizeTrain(std::wstring const& name = {});
    // The ids a run may not publish as (personalize_target): every catalogue
    // and override entry, and every trained LoRA adapter.
    std::vector<std::string> ReservedTrainIds() const;
    // UI thread. A progress snapshot from the engine, the 1 s clock between
    // snapshots, and the one place a run ends.
    void ShowTrainProgress(const ::xllama::DeviceTrainProgress& p);
    void TickTrainClock();
    void FinishTrain(const ::xllama::TrainOutcome& outcome);
    // UI thread. What Cancel does to a training run; the autopilot's
    // start_train timeout goes through it too, so both show the same thing.
    void RequestTrainStop();
    // Prompt box and feedback buttons are off while a run is in progress.
    void SetTrainInputLocked(bool locked);
    static constexpr const wchar_t* kPromptPlaceholder =
        L"Type your prompt here (gamepad A → opens keyboard)...";
    bool PublishPersonalizedModel(const std::string& merged_gguf_path,
                                  const ::xllama::TrainedModel& meta, std::string* err = nullptr);
    #ifndef XLLAMA_STORE_SKU
    // Settings (#1075): ask, then remove a model trained on this console
    // (remove_trained_model). Refuses the model the app has selected.
    winrt::fire_and_forget DeleteTrainedModel(::xllama::TrainedModel model);
    #endif
    // Settings (both SKUs): ask, then remove a downloaded catalogue model
    // (remove_downloaded_model). Refuses the loaded model and, in Developer
    // Mode, the catalogue base of a loaded trained adapter.
    winrt::fire_and_forget DeleteDownloadedModel(::xllama::DownloadedModel model);
    // LocalState-relative path of the base a run trains from, or empty; its
    // provenance goes in |provenance| (trained_model.h).
    std::string ResolvePersonalizeBase(::xllama::TrainedBase* provenance = nullptr) const;
    // Image generation UX: shows the last diffuse-out.png and runs SD-Turbo
    // in-process (plain ORT DML coexists with the XAML compositor).
    winrt::fire_and_forget ShowImageDialog();
    void StartDiffusion(::xllama::ComputeJobAdmission::Handle permit);
    void PollDiffuseProgress();
    void FinishDiffusion(bool published);
    #ifdef XLLAMA_GUI_DICTATION
    // GUI dictation (ADR 0016 §7, uwp/mainpage-dictation.cpp). Hold X records
    // until X is released; the Dictate button starts and stops with A. B
    // discards a recording. The transcript goes in at the prompt box's caret
    // and is never sent. Everything here runs on the UI thread unless noted.
    enum class DictationState {
        Idle,
        Setup,        // downloading the model or asking for microphone consent
        Opening,      // MicRecorder::open on a worker thread
        Recording,    // capturing; m_mic is set
        Transcribing, // a worker holds the compute permit
    };
    winrt::fire_and_forget BeginDictation(bool hold);
    // The pad and the Dictate button land here, and so does the autopilot,
    // so a scripted check runs the code a press runs. |was_key_down| is
    // KeyStatus().WasKeyDown: a held key repeats its KeyDown.
    void OnDictationKeyDown(bool was_key_down); // X pressed
    void OnDictationKeyUp();                    // X released
    void OnDictateClick();                      // A on Dictate
    void StopDictation();                       // Recording -> Transcribing
    // B: drop a recording, or one still opening. False when there was none.
    bool DiscardDictation();
    void OnMicOpened(std::shared_ptr<::xllama::bridge::MicRecorder> mic,
                     ::xllama::bridge::MicOpenResult opened, ::xllama::CaptureChoice choice,
                     std::string error, bool device_listed, std::uint64_t generation);
    void TickDictation();
    void FinishDictation(::xllama::DictationOutcome const& outcome);
    void SetDictationState(DictationState state);
    // "Set up dictation": the language and the transcription model, with no
    // default; Save writes both to settings.json.
    winrt::fire_and_forget ShowDictationSetup();
    // Worker thread: prepare |pcm| and transcribe it through the shared run
    // (inference-bridge.h). Never throws; the audio is never written.
    static ::xllama::DictationOutcome RunDictation(::xllama::audio::Pcm const& pcm,
                                                   std::string const& model,
                                                   std::string const& language);
    #endif
    bool SaveCurrentConversation(bool partial = false);
    // #170b: hand the KV of the conversation we are leaving to disk, off the UI
    // thread. Call BEFORE the switch clears m_kv_valid / m_active_model.
    // The next generate must wait (WaitKvSnapshotSave) so a follow-up turn cannot
    // mutate the resident session before the save has copied it — that race was
    // #216 (restored log line + full re-prefill under suite timing).
    void SaveKvSnapshotAsync();
    void WaitKvSnapshotSave();
    // Apply catalogue knobs for the selected model (n_predict default, …).
    // Call when the user or autopilot changes m_model_filename.
    void ApplyCatalogueModelKnobs(const std::wstring& model);
    // The sampling a turn on |model| uses: global < the model's catalogue
    // values < the user's (m_sampling).
    ::xllama::ResolvedSampling ModelSampling(const std::wstring& model) const;
    // Must be called from background thread; builds/rebuilds m_session if needed.
    bool EnsureSession(const std::string& model, std::string* err_out = nullptr);

    // UI controls (populated by BuildUI)
    winrt::Windows::UI::Xaml::Controls::Page m_root{nullptr};
    winrt::Windows::UI::Xaml::Controls::TextBlock m_modelText{nullptr};
    winrt::Windows::UI::Xaml::Controls::TextBlock m_statusText{nullptr};
    winrt::Windows::UI::Xaml::Controls::ProgressBar m_loadingBar{nullptr};
    winrt::Windows::UI::Xaml::Controls::ScrollViewer m_outputScroll{nullptr};
    winrt::Windows::UI::Xaml::Controls::TextBox m_promptInput{nullptr};
    winrt::Windows::UI::Xaml::Controls::RichTextBlock m_outputBody{nullptr};
    winrt::Windows::UI::Xaml::Documents::Paragraph m_currentParagraph{nullptr};
    // The reply being streamed (#851): its text so far and its paragraphs,
    // rendered from Markdown after the "Assistant: " label in m_currentParagraph.
    std::string m_reply_text;
    ::xllama::chat_view::ReplyView m_reply;
    // Width a code or table pane in the chat view may take.
    double ReplyWidth() const;
    winrt::Windows::UI::Xaml::Controls::TextBlock m_metricsText{nullptr};
    winrt::Windows::UI::Xaml::Controls::Border m_debugDashboardPanel{nullptr};
    winrt::Windows::UI::Xaml::Controls::TextBlock m_debugDashboardText{nullptr};
    winrt::Windows::UI::Xaml::DispatcherTimer m_debug_timer{nullptr};
    winrt::event_token m_debug_tick_token{};
    winrt::Windows::UI::Xaml::Controls::StackPanel m_apiPanel{nullptr};
    winrt::Windows::UI::Xaml::Controls::TextBlock m_apiEndpointText{nullptr};
    winrt::Windows::UI::Xaml::Controls::TextBlock m_apiAddressText{nullptr};
    winrt::Windows::UI::Xaml::Controls::TextBlock m_apiNowText{nullptr};
    winrt::Windows::UI::Xaml::Controls::TextBlock m_apiCountsText{nullptr};
    winrt::Windows::UI::Xaml::Controls::TextBlock m_apiErrorText{nullptr};
    winrt::Windows::UI::Xaml::DispatcherTimer m_api_timer{nullptr};
    winrt::event_token m_api_tick_token{};
    winrt::Windows::UI::Xaml::DispatcherTimer m_lan_address_timer{nullptr};
    winrt::event_token m_lan_address_tick_token{};
    std::wstring m_lan_ip; // cached console IPv4, resolved off the UI thread
    bool m_lan_address_revealed{false};
    winrt::Windows::UI::Xaml::Controls::Button m_runButton{nullptr};
    winrt::Windows::UI::Xaml::Controls::Button m_cancelButton{nullptr};
    winrt::Windows::UI::Xaml::Controls::Button m_newChatButton{nullptr};
    winrt::Windows::UI::Xaml::Controls::Button m_historyButton{nullptr};
    winrt::Windows::UI::Xaml::Controls::Button m_settingsButton{nullptr};
    winrt::Windows::UI::Xaml::Controls::Button m_imageButton{nullptr};
    // Bottom bar, between Image and Run: reveals the LAN address in the header.
    winrt::Windows::UI::Xaml::Controls::Button m_addressButton{nullptr};
    winrt::Windows::UI::Xaml::Controls::Button m_dictateButton{nullptr};
    winrt::Windows::UI::Xaml::DispatcherTimer m_flush_timer{nullptr};
    winrt::event_token m_flush_tick_token{};

    // The persistent inference session lives in xllama::session_hub() — one
    // process-wide owner shared with the LAN API ("never 2× model in RAM").
    // m_turn_session is a non-owning view set by EnsureSession, valid ONLY
    // while the current worker turn holds hub.mtx. m_kv_epoch is the
    // Session::kv_epoch() this conversation left the resident KV at: the next
    // continuation passes it as GenerateParams::expected_kv_epoch, so a KV that
    // the LAN API, a reload or a snapshot load rewrote in between is refused and
    // the turn re-prefills its own context. Written by the worker under hub.mtx,
    // read by SaveKvSnapshotAsync on the UI thread.
    ::xllama::Session* m_turn_session{nullptr};
    std::atomic<uint64_t> m_kv_epoch{0};

    // KV-cache reuse (continuous decoding) state.
    //   m_kv_reuse: feature toggle (settings.json "kv_reuse", default true).
    //   m_kv_valid: the session's persistent generator currently holds the KV for
    //               m_current through the last completed turn — the next turn can
    //               append only its delta. Cleared on new/loaded chat, settings
    //               change, abort, context eviction, or any generator failure.
    //   m_kv_last_ended_with_stop: whether the last turn stopped on <|im_end|>
    //               (already in KV) vs the n_predict cap (not) — drives the delta.
    bool m_kv_reuse{true};
    bool m_kv_valid{false};
    bool m_kv_last_ended_with_stop{false};
    // Outstanding #170b save: generate waits so the snapshot path is not
    // overwritten with a different conversation's KV (see SaveKvSnapshotAsync).
    std::mutex m_kv_save_mutex;
    std::future<void> m_kv_save_future;

    // Per-conversation CPU/GPU routing (Stage 3). The GPU (DML fp16) EP wins the
    // prefill of long prompts; the CPU EP wins decode. Routing is decided at a
    // conversation's first turn and sticky for its lifetime (the KV cache is
    // per-EP). m_routing: 0 = CPU only (default = current behaviour), 1 = GPU
    // only, 2 = auto (route by first-prompt length). m_active_model holds the
    // routed model dir for the current conversation.
    int m_routing{0};
    std::string m_gpu_model{::xllama::kDefaultGpuModel};
    std::wstring m_active_model;

    // Model-catalogue cache: LoadModelManifest re-reads and parses JSON from
    // disk, and StartInference needed it on the UI thread for every turn.
    // Invalidated on catalogue mutation (personalized-model publish); slow
    // paths that mutate keep calling LoadModelManifest directly.
    const std::vector<::xllama::ManifestEntry>& CachedManifest() const;
    void InvalidateManifestCache() {
        m_manifest_cached = false;
    }
    mutable std::vector<::xllama::ManifestEntry> m_manifest_cache;
    mutable bool m_manifest_cached{false};

    // Image generation: TAESD tiny VAE replaces the full VAE decoder in-place
    // under models\sd-turbo-fp16\vae_decoder\ (same UNet/text_encoder).
    bool m_diffuse_taesd{false};
    // Train on my feedback also takes samples sent over the LAN API (settings.json
    // train_on_lan_samples). Only Settings changes it; no LAN route does.
    bool m_train_lan_samples{false};
    // GUI dictation settings (settings.json). No default language or model:
    // empty until the setup dialog or Settings picks them. An empty device is
    // the system default microphone (mic_select.h). Kept in every build so a
    // save never drops them.
    std::string m_dictation_language;
    std::string m_dictation_model;
    std::string m_dictation_device;
    uint32_t m_diffuse_seed{0};      // persisted UI value; 0 = choose a random seed
    uint32_t m_last_diffuse_seed{0}; // concrete seed used by the active/last run

    // Serialize detached API lifecycle workers and discard stale requests so
    // rapid Settings changes cannot apply out of order.
    std::mutex m_api_settings_mutex;
    std::atomic<uint64_t> m_api_settings_generation{0};

    // Token streaming state (written from bg thread, flushed on UI thread via timer)
    std::mutex m_token_mutex;
    std::string m_token_buffer;
    std::atomic<int> m_tokens_received{0};
    // Turn start, i.e. the moment the user's message was submitted. Includes
    // model load and prefill, so it is NOT a decode-rate denominator (#130).
    std::chrono::steady_clock::time_point m_gen_start;
    // First token out. Prefill ends here, decode begins. The app streams, so
    // this is the latency the user actually feels — everything after it arrives
    // faster than anyone reads (33-59 tok/s against ~10 tok/s of reading).
    // Measured but never surfaced before #130; the live counter divided by
    // m_gen_start and so reported a decode rate diluted by prefill.
    std::chrono::steady_clock::time_point m_first_token_at;
    std::atomic<bool> m_first_token_seen{false};
    // UI-thread latch: the status line is flipped from "reading prompt" to
    // "generating" once, on the first flushed batch. Separate from
    // m_first_token_seen, which is written by the inference thread.
    bool m_status_flipped_to_generating{false};

    // Multi-turn chat state
    xllama::ui::ChatHistory m_history;
    xllama::ui::Conversation m_current;
    std::string m_system_prompt{::xllama::kDefaultSystemPrompt};

    // Autoscroll state: true while the user has not scrolled up during streaming
    bool m_at_bottom{true};

    // The sampling values the user chose (settings.json, Settings dialog). An
    // unset one takes the model's catalogue value, then the global default:
    // ModelSampling() resolves them the way the LAN API does (model_sampling.h).
    ::xllama::SamplingOverrides m_sampling;
    int m_n_predict{::xllama::kDefaultNPredict};
    // Settings reasoning_budget (#680): -1 = none. Applied per turn by
    // chat_reasoning_budget (reasoning_control.h).
    int m_reasoning_budget{::xllama::kReasoningBudgetOff};

    // Optional debug dashboard (Settings + LocalState\debug-dashboard.flag).
    // Off by default; the chat layout is unchanged while the panel is collapsed.
    bool m_debug_dashboard{false};
    std::optional<::xllama::InferenceResult> m_last_inference;
    std::optional<double> m_live_decode_tok_s;
    std::optional<int> m_live_tokens;

    std::atomic<bool> m_abort{false};
    #ifdef XLLAMA_STORE_SKU
    std::optional<::xllama::StreamContentFilter> m_stream_filter;
    #endif
    std::atomic<bool> m_is_running{false};
    std::atomic<bool> m_diffuse_running{false};
    std::atomic<bool> m_train_running{false};
    // A ContentDialog is on screen. XAML allows exactly one, and opening a
    // second throws inside a fire_and_forget — whose unhandled_exception()
    // calls std::terminate(). That is a silent process death with no
    // autopilot-done.txt, which from the host looks like a mute timeout, so the
    // autopilot checks this and refuses with a readable error instead.
    std::atomic<bool> m_pane_open{false};
    // ShowSettings is gathering its listing off the UI thread (UI thread only).
    bool m_settings_loading = false;
    winrt::Windows::UI::Xaml::Controls::ContentDialog m_ap_dialog{nullptr};
    // The open model choice, so a selection made elsewhere (Settings cannot be
    // open with it, but the autopilot's set_model can) closes it.
    winrt::Windows::UI::Xaml::Controls::ContentDialog m_model_choice{nullptr};
    std::atomic<bool> m_train_abort{false};
    // The last in-app train finished but its model was not published. Set
    // before m_train_running drops, so an autopilot waiter reads a settled value.
    std::atomic<bool> m_train_publish_failed{false};
    // Set once EnsureModelAsync lands a usable chat model (any source); the
    // autopilot driver gates its first action on this.
    std::atomic<bool> m_model_ready{false};
    // How each session pre-load ended (PreloadSessionAsync records it); the
    // autopilot's set_model waits for its selection's pre-load (#1123).
    ::xllama::PreloadOutcomes m_preload_outcomes;
    // UI thread: setting up the chat model failed (download, USB copy, not on
    // the console). Run is left enabled and retries the setup instead of
    // starting a turn that can only fail to load.
    bool m_model_setup_failed = false;
    winrt::Windows::UI::Xaml::DispatcherTimer m_diffuse_timer{nullptr};
    winrt::event_token m_diffuse_tick_token{};
    // A dictation is in progress (any state but Idle). Atomic for the
    // autopilot's busy checks; the state itself is UI-thread only.
    std::atomic<bool> m_dictation_busy{false};
    #ifdef XLLAMA_GUI_DICTATION
    DictationState m_dictation_state{DictationState::Idle};
    bool m_dictation_hold = false;         // started by holding X: releasing it stops
    bool m_dictation_stop_on_open = false; // X released while the mic was opening
    // Bumped by a discard, so a mic that finishes opening afterwards is closed.
    std::uint64_t m_dictation_generation = 0;
    std::shared_ptr<::xllama::bridge::MicRecorder> m_mic; // Recording only
    std::chrono::steady_clock::time_point m_dictation_started;
    std::wstring m_dictation_note; // shown before the meter, e.g. a pinned mic fallback
    winrt::Windows::UI::Xaml::DispatcherTimer m_dictation_timer{nullptr};
    winrt::event_token m_dictation_tick_token{};
    // What the autopilot's dictate_hold / dictate_discard read back (UI thread):
    // transcriptions started, dictations finished, recordings discarded, and
    // the last recording's length and outcome.
    std::uint64_t m_dictation_transcriptions = 0;
    std::uint64_t m_dictation_finished = 0;
    std::uint64_t m_dictation_discards = 0;
    double m_dictation_last_seconds = 0.0;
    ::xllama::DictationOutcome m_dictation_last_outcome;
    #endif
    // In-app training: the last snapshot and when it arrived, so the clock in
    // the status line moves between optimizer batches.
    winrt::Windows::UI::Xaml::DispatcherTimer m_train_timer{nullptr};
    winrt::event_token m_train_tick_token{};
    ::xllama::DeviceTrainProgress m_train_snapshot;
    std::chrono::steady_clock::time_point m_train_snapshot_at;
    bool m_train_stopping = false;    // Cancel was pressed; the epoch is finishing
    std::wstring m_status_after_load; // shown once by SetReadyStatus instead of "Ready"
    std::wstring m_model_filename;
};

} // namespace xllama

#endif // XLLAMA_UWP
