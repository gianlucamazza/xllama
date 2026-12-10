// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// MainPageController: settings load/save and dialog. Split out of MainPage.cpp (#549); shared
// includes and helpers are in mainpage-internal.h.

#include "mainpage-internal.h"

#include "xllama/api_auth.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>

#ifdef XLLAMA_UWP

namespace xllama {

    #ifdef XLLAMA_GUI_DICTATION
namespace {

// The microphones Settings lists, filled in after the dialog is up:
// list_capture_devices blocks up to kMicCallLimit, which the UI thread must
// not. |ids| holds the device id of every item after "System default".
winrt::fire_and_forget
fill_capture_devices(winrt::weak_ref<winrt::Windows::UI::Xaml::Controls::ComboBox> weak_box,
                     std::shared_ptr<std::vector<std::string>> ids, std::string pinned,
                     winrt::Windows::UI::Core::CoreDispatcher dispatcher) {
    co_await winrt::resume_background();
    std::string status;
    std::vector<::xllama::CaptureDevice> devices;
    try {
        devices = ::xllama::bridge::list_capture_devices(&status);
    } catch (...) {
        status = "error";
    }
    co_await winrt::resume_foreground(dispatcher);
    auto box = weak_box.get();
    if (!box)
        co_return; // the dialog closed first
    for (const auto& d : devices) {
        std::wstring name = ::xllama::utf8_to_wstring(d.name.empty() ? d.id : d.name);
        if (d.is_default)
            name += L" (current default)";
        if (!pinned.empty() && d.id == pinned) {
            // The saved microphone is item 1; give it its name.
            box.Items().SetAt(1, winrt::box_value(winrt::hstring(name)));
            continue;
        }
        box.Items().Append(winrt::box_value(winrt::hstring(name)));
        ids->push_back(d.id);
    }
    if (status != "ok")
        log_output("[xllama] dictation: microphone list " + status + "\n");
}

} // namespace
    #endif

// settings.json is xllama::AppSettings (app_settings.h): one parser, one writer,
// host-tested. These two functions only bind it to the controller's members.
xllama::AppSettings MainPageController::CurrentSettings() const {
    xllama::AppSettings s;
    s.system_prompt = m_system_prompt;
    s.model = ::xllama::wstring_to_utf8(std::wstring(m_model_filename));
    s.kv_reuse = m_kv_reuse;
    s.debug_dashboard = m_debug_dashboard;
    s.routing = m_routing;
    s.gpu_model = m_gpu_model;
    s.diffuse_taesd_vae = m_diffuse_taesd;
    #ifndef XLLAMA_STORE_SKU
    s.train_on_lan_samples = m_train_lan_samples;
    #endif
    s.diffuse_seed = m_diffuse_seed;
    s.sampling = m_sampling;
    s.n_predict = m_n_predict;
    s.reasoning_budget = m_reasoning_budget;
    s.dictation_language = m_dictation_language;
    s.dictation_model = m_dictation_model;
    s.dictation_device = m_dictation_device;
    return s;
}

void MainPageController::LoadSettings() {
    const std::optional<std::string> settings_text =
        ::xllama::read_local_file(::xllama::kSettingsFileName);
    if (const auto& text = settings_text) {
        const ::xllama::AppSettingsLoad loaded = ::xllama::parse_app_settings(*text);
        if (!loaded.error.empty())
            log_output("[xllama] settings: " + loaded.error + " — using defaults\n");
        for (const std::string& key : loaded.rejected)
            log_output("[xllama] settings: invalid " + key + " — using its default\n");
        const xllama::AppSettings& s = loaded.settings;
        m_system_prompt = s.system_prompt;
        m_kv_reuse = s.kv_reuse;
        m_debug_dashboard = s.debug_dashboard;
        m_routing = s.routing;
        m_gpu_model = s.gpu_model;
        m_diffuse_taesd = s.diffuse_taesd_vae;
    #ifndef XLLAMA_STORE_SKU
        m_train_lan_samples = s.train_on_lan_samples;
    #endif
        m_diffuse_seed = s.diffuse_seed;
        m_sampling = s.sampling;
        m_n_predict = s.n_predict;
        m_reasoning_budget = s.reasoning_budget;
        m_dictation_language = s.dictation_language;
        m_dictation_model = s.dictation_model;
        m_dictation_device = s.dictation_device;
    }

    // settings.json "model", else model.txt (UTF-8, read the same way as the
    // headless bench, local_knob.h). Empty is a real state: no model chosen,
    // and none is a default. DELETE /api/delete reads the same rule.
    m_model_filename = ::xllama::utf8_to_wstring(
        ::xllama::selected_model_id(settings_text, ::xllama::read_local_text("model.txt")));

    const std::wstring flag_w =
        ::xllama::utf8_to_wstring(std::string(::xllama::kDebugDashboardFlagName));
    const bool flag_present = std::filesystem::exists(local_wpath(flag_w.c_str()));
    m_debug_dashboard = ::xllama::debug_dashboard_opt_in(m_debug_dashboard, flag_present);
    #ifdef XLLAMA_STORE_SKU
    m_debug_dashboard = false;
    #endif
}

void MainPageController::SaveSettings() {
    if (!::xllama::write_local_text(::xllama::kSettingsFileName,
                                    ::xllama::format_app_settings(CurrentSettings())))
        log_output("[xllama] settings: cannot write settings.json\n");
    // Any settings change (system prompt, model, sampling) invalidates the KV
    // cache bound to the old settings — force a fresh generator next turn.
    m_kv_valid = false;
}

winrt::fire_and_forget MainPageController::ShowSettings() {
    auto self = shared_from_this();
    // m_settings_loading: a second press while the listing below runs off the
    // UI thread would open a second ContentDialog, which XAML refuses with a
    // throw inside this fire_and_forget (std::terminate, see m_pane_open).
    if (m_is_running.load() || m_pane_open.load() || m_settings_loading)
        co_return;
    m_settings_loading = true;

    // Catalogue, models\ listing and volume queries are file I/O: not on the
    // UI thread. One list_removable_downloaded_models call covers both the
    // model picker (complete copies) and the delete box (complete + leftover).
    auto dispatcher = m_root.Dispatcher();
    co_await winrt::resume_background();
    auto manifest = ::xllama::LoadModelManifest();
    const std::filesystem::path local_root(
        winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path().c_str());
    const std::vector<::xllama::DownloadedModel> removable =
        ::xllama::list_removable_downloaded_models(local_root);
    const std::uint64_t avail = ::xllama::volume_available_bytes(local_root);
    #ifndef XLLAMA_STORE_SKU
    const std::vector<::xllama::TrainedModel> trained_models =
        ::xllama::list_trained_models(local_root);
    #endif
    co_await winrt::resume_foreground(dispatcher);
    m_settings_loading = false;

    // --- Model selection ComboBox ---
    winrt::Windows::UI::Xaml::Controls::ComboBox modelBox;
    modelBox.Header(winrt::box_value(L"Model"));
    modelBox.FontSize(16);
    modelBox.HorizontalAlignment(HorizontalAlignment::Stretch);
    // Model list comes from the catalogue (models/manifest.json; LocalState
    // override wins). If the active model is not in the catalogue (e.g. a dir
    // uploaded via Device Portal under a custom name), append it so the current
    // selection is always representable.
    const auto on_disk_of = [&removable](std::wstring const& name) -> std::optional<std::uint64_t> {
        const std::string id = ::xllama::wstring_to_utf8(name);
        for (const auto& d : removable)
            if (d.id == id && !d.incomplete)
                return d.bytes;
        return std::nullopt;
    };
    std::vector<std::wstring> model_keys;
    std::vector<bool> model_is_gguf; // parallel to model_keys; gates the KV/routing UI
    #ifndef XLLAMA_STORE_SKU
    std::vector<std::wstring> model_lora_status; // Personalize / runtime LoRA only
    #endif
    // No model chosen: nothing is preselected, so Save cannot download one the
    // user did not pick.
    int model_sel = -1;
    const ::xllama::ManifestEntry* recommended = ::xllama::recommended_chat_model(manifest);
    for (auto const& e : manifest) {
        if (e.kind == L"diffusion")
            continue; // image models belong to the Image dialog, not the chat picker
        if (!::xllama::role_is_chat(::xllama::wstring_to_utf8(e.role)))
            continue; // embedding and transcription models are not chat models
        modelBox.Items().Append(winrt::box_value(winrt::hstring(
            ::xllama::format_model_choice_label(e, &e == recommended, on_disk_of(e.name)))));
        if (m_model_filename == e.name)
            model_sel = (int)model_keys.size();
        model_keys.push_back(e.name);
        model_is_gguf.push_back(e.kind == L"gguf");
    #ifndef XLLAMA_STORE_SKU
        if (e.lora.empty()) {
            model_lora_status.push_back(L"Runtime LoRA: none");
        } else {
            model_lora_status.push_back(L"Runtime LoRA: " + e.lora + L" (scale " +
                                        std::to_wstring(e.lora_scale) + L")");
        }
    #endif
    }
    if (!m_model_filename.empty() && !::xllama::FindManifestEntry(manifest, m_model_filename)) {
        std::wstring custom = m_model_filename + L" (custom)";
        if (on_disk_of(m_model_filename))
            custom += L" · downloaded";
        modelBox.Items().Append(winrt::box_value(winrt::hstring(custom)));
        model_sel = (int)model_keys.size();
        model_keys.push_back(m_model_filename);
        model_is_gguf.push_back(false);
    #ifndef XLLAMA_STORE_SKU
        model_lora_status.push_back(L"Runtime LoRA: unknown (custom model)");
    #endif
    }
    modelBox.PlaceholderText(L"Choose a model to download");
    modelBox.SelectedIndex(model_sel);

    #ifndef XLLAMA_STORE_SKU
    winrt::Windows::UI::Xaml::Controls::TextBlock loraStatus;
    loraStatus.TextWrapping(TextWrapping::Wrap);
    loraStatus.Opacity(0.7);
    if (model_sel >= 0 && model_sel < static_cast<int>(model_lora_status.size()))
        loraStatus.Text(model_lora_status[static_cast<size_t>(model_sel)]);
    #endif

    // --- System prompt TextBox ---
    winrt::Windows::UI::Xaml::Controls::TextBox sysPromptBox;
    prepare_pad_text_box(sysPromptBox);
    sysPromptBox.Text(::xllama::utf8_to_wstring(m_system_prompt));
    sysPromptBox.AcceptsReturn(true);
    sysPromptBox.TextWrapping(TextWrapping::Wrap);
    sysPromptBox.MinHeight(100);
    sysPromptBox.FontSize(16);
    sysPromptBox.IsFocusEngagementEnabled(true);
    sysPromptBox.Header(winrt::box_value(L"System prompt"));

    // --- Sampling sliders / number boxes ---
    auto make_slider = [](double val, double lo, double hi, double step,
                          const wchar_t* label) -> winrt::Windows::UI::Xaml::Controls::Slider {
        winrt::Windows::UI::Xaml::Controls::Slider s;
        s.Minimum(lo);
        s.Maximum(hi);
        s.StepFrequency(step);
        s.Value(val);
        s.Header(winrt::box_value(winrt::hstring(label)));
        s.HorizontalAlignment(HorizontalAlignment::Stretch);
        return s;
    };
    namespace lim = ::xllama::settings_limits; // the ranges settings.json enforces
    // Sampling: a slider shows the value a turn on the selected model uses
    // (model_sampling.h: global < model < user). Moving one makes it the user's
    // value; "Use the model's values" clears them. Only the user's values are
    // saved, so a model with its own values gets them unless the user chose.
    struct SamplingEdit {
        ::xllama::SamplingOverrides model; // the selected model's catalogue values
        ::xllama::SamplingOverrides user;  // what the user chose
        bool syncing = false;              // set while code moves a slider
    };
    auto edit = std::make_shared<SamplingEdit>();
    edit->user = m_sampling;
    auto model_values = [manifest](const std::wstring& name) {
        const auto* e = ::xllama::FindManifestEntry(manifest, name);
        return e ? e->sampling : ::xllama::SamplingOverrides{};
    };
    edit->model = model_values(m_model_filename);
    const ::xllama::ResolvedSampling shown = ::xllama::resolve_sampling(edit->model, edit->user);
    auto tempSlider = make_slider(shown.temperature, lim::kTemperatureMin, lim::kTemperatureMax,
                                  0.05, L"Temperature");
    auto topPSlider = make_slider(shown.top_p, lim::kTopPMin, lim::kTopPMax, 0.05, L"Top-p");
    auto repSlider = make_slider(shown.repetition_penalty, lim::kRepetitionPenaltyMin,
                                 lim::kRepetitionPenaltyMax, 0.05, L"Repetition penalty");

    // top_k and n_predict as simple Sliders (NumberBox not available in older SDK targets)
    auto topKSlider = make_slider(shown.top_k, lim::kTopKMin, lim::kTopKMax, 1.0, L"Top-k");

    // "Temperature (0–2): 0.1, model's value": the exact value (a slider snaps
    // to its step) and the layer it comes from.
    auto sampling_header = [](const wchar_t* label, double value, ::xllama::SamplingSource from) {
        char buf[32];
        const auto res = std::to_chars(buf, buf + sizeof(buf), static_cast<float>(value));
        const wchar_t* source = from == ::xllama::SamplingSource::User    ? L"your value"
                                : from == ::xllama::SamplingSource::Model ? L"model's value"
                                                                          : L"default";
        return winrt::box_value(
            winrt::hstring(std::wstring(label) + L": " +
                           ::xllama::utf8_to_wstring(std::string(buf, res.ptr)) + L", " + source));
    };
    auto refresh_sampling = [edit, tempSlider, topPSlider, topKSlider, repSlider,
                             sampling_header](bool move_sliders) {
        const ::xllama::ResolvedSampling r = ::xllama::resolve_sampling(edit->model, edit->user);
        if (move_sliders) {
            edit->syncing = true;
            tempSlider.Value(r.temperature);
            topPSlider.Value(r.top_p);
            topKSlider.Value(r.top_k);
            repSlider.Value(r.repetition_penalty);
            edit->syncing = false;
        }
        tempSlider.Header(
            sampling_header(L"Temperature (0–2)", r.temperature, r.temperature_source));
        topPSlider.Header(sampling_header(L"Top-p (0–1)", r.top_p, r.top_p_source));
        topKSlider.Header(sampling_header(L"Top-k (1–200)", r.top_k, r.top_k_source));
        repSlider.Header(sampling_header(L"Repetition penalty (1–2)", r.repetition_penalty,
                                         r.repetition_penalty_source));
    };
    refresh_sampling(false);
    auto on_user_move = [edit, refresh_sampling](auto set_user) {
        return [edit, refresh_sampling, set_user](winrt::Windows::Foundation::IInspectable const&,
                                                  winrt::Windows::UI::Xaml::Controls::Primitives::
                                                      RangeBaseValueChangedEventArgs const& args) {
            if (edit->syncing)
                return;
            set_user(edit->user, args.NewValue());
            refresh_sampling(false);
        };
    };
    tempSlider.ValueChanged(on_user_move(
        [](::xllama::SamplingOverrides& u, double v) { u.temperature = static_cast<float>(v); }));
    topPSlider.ValueChanged(on_user_move(
        [](::xllama::SamplingOverrides& u, double v) { u.top_p = static_cast<float>(v); }));
    topKSlider.ValueChanged(on_user_move(
        [](::xllama::SamplingOverrides& u, double v) { u.top_k = static_cast<int>(v); }));
    repSlider.ValueChanged(on_user_move([](::xllama::SamplingOverrides& u, double v) {
        u.repetition_penalty = static_cast<float>(v);
    }));
    winrt::Windows::UI::Xaml::Controls::Button samplingReset;
    samplingReset.Content(winrt::box_value(L"Use the model's sampling values"));
    samplingReset.Click([edit, refresh_sampling](winrt::Windows::Foundation::IInspectable const&,
                                                 winrt::Windows::UI::Xaml::RoutedEventArgs const&) {
        edit->user = {};
        refresh_sampling(true);
    });
    auto nPredSlider = make_slider(m_n_predict, lim::kNPredictMin, lim::kNPredictMax, 16.0,
                                   L"Max new tokens (16–2048)");

    // --- Reasoning budget (#680): off, or a token cap inside Max new tokens ---
    // Off is its own switch, not a slider position, so no value means "none".
    winrt::Windows::UI::Xaml::Controls::ToggleSwitch budgetToggle;
    budgetToggle.Header(winrt::box_value(L"Reasoning budget (thinking models)"));
    budgetToggle.OnContent(winrt::box_value(L"On: close the reasoning at the limit below"));
    budgetToggle.OffContent(winrt::box_value(L"Off: the model reasons until it answers"));
    budgetToggle.IsOn(m_reasoning_budget >= 0);
    auto budgetSlider =
        make_slider(m_reasoning_budget >= 0 ? m_reasoning_budget : 512, 0, lim::kReasoningBudgetMax,
                    16.0, L"Reasoning tokens (0–2032; counts inside Max new tokens)");
    budgetSlider.IsEnabled(budgetToggle.IsOn());
    // The sender, not a captured copy: the toggle must not own a reference to itself.
    budgetToggle.Toggled([budgetSlider](winrt::Windows::Foundation::IInspectable const& sender,
                                        winrt::Windows::UI::Xaml::RoutedEventArgs const&) {
        budgetSlider.IsEnabled(
            sender.as<winrt::Windows::UI::Xaml::Controls::ToggleSwitch>().IsOn());
    });

    // --- KV-cache reuse toggle (continuous decoding) ---
    winrt::Windows::UI::Xaml::Controls::ToggleSwitch kvToggle;
    kvToggle.Header(winrt::box_value(L"KV-cache reuse (faster multi-turn)"));
    kvToggle.OnContent(winrt::box_value(L"On"));
    kvToggle.OffContent(winrt::box_value(L"Off"));
    kvToggle.IsOn(m_kv_reuse);

    #ifndef XLLAMA_STORE_SKU
    winrt::Windows::UI::Xaml::Controls::ToggleSwitch debugToggle;
    debugToggle.Header(winrt::box_value(L"Debug dashboard (resident model, LAN, inference)"));
    debugToggle.OnContent(winrt::box_value(L"On"));
    debugToggle.OffContent(winrt::box_value(L"Off"));
    debugToggle.IsOn(m_debug_dashboard);
    #endif

    #ifndef XLLAMA_STORE_SKU
    // --- EP routing ComboBox (experimental; needs the DML fp16 model on device) ---
    winrt::Windows::UI::Xaml::Controls::ComboBox routingBox;
    routingBox.Header(winrt::box_value(L"EP routing (per conversation)"));
    routingBox.FontSize(16);
    routingBox.HorizontalAlignment(HorizontalAlignment::Stretch);
    routingBox.Items().Append(winrt::box_value(L"CPU only (default)"));
    routingBox.Items().Append(winrt::box_value(L"GPU only (DML)"));
    routingBox.Items().Append(winrt::box_value(L"Auto (long prompts → GPU)"));
    routingBox.SelectedIndex(m_routing >= 0 && m_routing <= 2 ? m_routing : 0);
    #endif

    #ifndef XLLAMA_STORE_SKU
    const bool api_enabled = std::filesystem::exists(local_wpath(L"api.flag"));
    // The port the server binds (api-server.h), not the raw file text.
    const int api_port =
        ::xllama::api::configured_api_port(::xllama::read_local_text("api-port.txt"));
    winrt::Windows::UI::Xaml::Controls::ToggleSwitch apiToggle;
    apiToggle.Header(winrt::box_value(L"LAN API (OpenAI-compatible)"));
    apiToggle.OnContent(winrt::box_value(L"On"));
    apiToggle.OffContent(winrt::box_value(L"Off"));
    apiToggle.IsOn(api_enabled);

    winrt::Windows::UI::Xaml::Controls::TextBox apiPortBox;
    prepare_pad_text_box(apiPortBox);
    apiPortBox.Header(winrt::box_value(L"LAN API port (1025–49151, except 11443)"));
    apiPortBox.Text(std::to_wstring(api_port));
    apiPortBox.IsEnabled(api_enabled);
    apiPortBox.InputScope([] {
        winrt::Windows::UI::Xaml::Input::InputScopeName name;
        name.NameValue(winrt::Windows::UI::Xaml::Input::InputScopeNameValue::Number);
        winrt::Windows::UI::Xaml::Input::InputScope scope;
        scope.Names().Append(name);
        return scope;
    }());
    // The port's validation line under the box (field_error_line, shared with
    // the Image seed). Valid means: the API is off, or typed_api_port accepts it.
    auto apiPortError = field_error_line();
    auto api_port_ok = [apiToggle](std::string const& text) {
        return !apiToggle.IsOn() || ::xllama::api::typed_api_port(text).has_value();
    };
    revalidate_on_edit(apiPortBox, apiPortError, api_port_ok);
    apiToggle.Toggled(
        [apiPortBox, apiPortError](IInspectable const& sender, RoutedEventArgs const&) {
            const bool on = sender.as<ToggleSwitch>().IsOn();
            apiPortBox.IsEnabled(on);
            if (!on) // nothing to bind: the port no longer blocks Save
                clear_field_error(apiPortError);
        });

    winrt::Windows::UI::Xaml::Controls::TextBlock apiStatus;
    apiStatus.TextWrapping(TextWrapping::Wrap);
    apiStatus.Opacity(0.7);
    const auto api_snapshot = ::xllama::api::server_status();
    const std::string lan_host = ::xllama::wstring_to_utf8(m_lan_ip);
    const int lan_port = api_snapshot.port;
    const bool lan_listening = api_snapshot.state == ::xllama::api::ServerState::Running;
    switch (api_snapshot.state) {
    case ::xllama::api::ServerState::Running:
        apiStatus.Text(::xllama::utf8_to_wstring(::xllama::format_lan_settings_listening()));
        break;
    case ::xllama::api::ServerState::Starting:
        apiStatus.Text(L"Status: starting. Trusted LAN only.");
        break;
    case ::xllama::api::ServerState::Error:
        apiStatus.Text(L"Status: error — " + ::xllama::utf8_to_wstring(api_snapshot.message));
        break;
    default:
        apiStatus.Text(L"Status: stopped. Trusted LAN only.");
        break;
    }
    auto apiAddress = make_lan_address_line(16);
    apiAddress.Opacity(0.7);
    Button showAddress;
    apply_address_dialog_button(showAddress, false);
    showAddress.FontSize(16);
    showAddress.MinHeight(40);
    showAddress.HorizontalAlignment(HorizontalAlignment::Left);
    showAddress.IsEnabled(lan_listening);
    struct SettingsLanReveal {
        bool requested = false;
        bool listening = false;
        int port = 0;
        std::string host;
        DispatcherTimer timer{nullptr};
        winrt::event_token tick_token{};
        Button button{nullptr};
        TextBlock address{nullptr};
    };
    auto reveal = std::make_shared<SettingsLanReveal>();
    auto weak_reveal = std::weak_ptr<SettingsLanReveal>(reveal);
    reveal->listening = lan_listening;
    reveal->port = lan_port;
    reveal->host = lan_host;
    reveal->button = showAddress;
    reveal->address = apiAddress;
    reveal->timer = DispatcherTimer{};
    reveal->timer.Interval(std::chrono::seconds(::xllama::kLanAddressRevealSeconds));
    auto apply_settings_address = [weak_reveal]() {
        auto r = weak_reveal.lock();
        if (!r)
            return;
        apply_address_dialog_button(r->button, r->requested);
        set_lan_address_line(r->address, r->listening && r->requested, r->host, r->port);
    };
    // Tick holds a weak_ptr, not reveal: a strong capture would cycle
    // shared_ptr -> timer -> Tick -> shared_ptr.
    reveal->tick_token = reveal->timer.Tick(
        [weak_reveal, apply_settings_address](IInspectable const&, IInspectable const&) {
            auto r = weak_reveal.lock();
            if (!r)
                return;
            r->requested = false;
            if (r->timer)
                r->timer.Stop();
            apply_settings_address();
        });
    showAddress.Click(
        [weak_reveal, apply_settings_address](IInspectable const&, RoutedEventArgs const&) {
            auto r = weak_reveal.lock();
            if (!r)
                return;
            if (::xllama::lan_address_after_button_press(r->requested)) {
                r->requested = true;
                if (r->timer) {
                    r->timer.Stop();
                    r->timer.Start();
                }
            } else {
                r->requested = false;
                if (r->timer)
                    r->timer.Stop();
            }
            apply_settings_address();
        });
    showAddress.LostFocus(
        [weak_reveal, apply_settings_address](IInspectable const&, RoutedEventArgs const&) {
            auto r = weak_reveal.lock();
            if (!r)
                return;
            r->requested = false;
            if (r->timer)
                r->timer.Stop();
            apply_settings_address();
        });

    // --- LAN API token (#1195, xllama/api_auth.h) ---
    // The buttons act at once, as Delete does: the file is written or removed
    // and the listener re-reads it (api::reload_token), so Save and Cancel do
    // not apply to it. The token is shown only on request, large enough to read
    // from a couch, and hidden again like the address.
    struct SettingsToken {
        bool shown = false;
        ::xllama::ApiTokenPolicy policy;
        DispatcherTimer timer{nullptr};
        winrt::event_token tick_token{};
        TextBlock status{nullptr};
        TextBlock text{nullptr};
        Button show{nullptr};
        Button make{nullptr};
        Button remove{nullptr};
    };
    auto token_ui = std::make_shared<SettingsToken>();
    auto weak_token = std::weak_ptr<SettingsToken>(token_ui);
    TextBlock tokenStatus;
    tokenStatus.TextWrapping(TextWrapping::Wrap);
    tokenStatus.Opacity(0.7);
    TextBlock tokenText;
    tokenText.FontSize(32);
    tokenText.FontFamily(winrt::Windows::UI::Xaml::Media::FontFamily(L"Consolas"));
    tokenText.TextWrapping(TextWrapping::Wrap);
    tokenText.IsTextSelectionEnabled(false);
    tokenText.Visibility(Visibility::Collapsed);
    winrt::Windows::UI::Xaml::Automation::AutomationProperties::SetLiveSetting(
        tokenText, winrt::Windows::UI::Xaml::Automation::Peers::AutomationLiveSetting::Polite);
    Button showToken;
    Button makeToken;
    Button removeToken;
    for (Button const& b : {showToken, makeToken, removeToken}) {
        b.FontSize(16);
        b.MinHeight(40);
        b.HorizontalAlignment(HorizontalAlignment::Left);
    }
    removeToken.Content(winrt::box_value(L"Remove token"));
    token_ui->status = tokenStatus;
    token_ui->text = tokenText;
    token_ui->show = showToken;
    token_ui->make = makeToken;
    token_ui->remove = removeToken;
    token_ui->timer = DispatcherTimer{};
    token_ui->timer.Interval(std::chrono::seconds(::xllama::kLanAddressRevealSeconds));
    // While the listener runs, the panel shows the policy it enforces; a file
    // changed since (a Device Portal upload) is named, not shown as in force.
    // While it is stopped, the file is what the next start applies.
    auto refresh_token = [weak_token](std::wstring const& note) {
        auto t = weak_token.lock();
        if (!t)
            return;
        const ::xllama::ApiTokenPolicy file = ::xllama::read_api_token_policy();
        const bool running =
            ::xllama::api::server_status().state == ::xllama::api::ServerState::Running;
        t->policy = running ? ::xllama::api::token_policy() : file;
        const bool on = t->policy.state == ::xllama::ApiTokenPolicy::State::On;
        if (!on)
            t->shown = false;
        std::wstring line =
            ::xllama::utf8_to_wstring(::xllama::api_token_settings_status(t->policy));
        if (running && (file.state != t->policy.state || file.token != t->policy.token))
            line += L" api-token.txt has changed since the API read it: Save applies it.";
        if (!note.empty())
            line = note + L" " + line;
        t->status.Text(line);
        t->text.Text(t->shown ? ::xllama::utf8_to_wstring(t->policy.token) : L"");
        t->text.Visibility(t->shown ? Visibility::Visible : Visibility::Collapsed);
        const wchar_t* show_label = t->shown ? L"Hide token" : L"Show token";
        t->show.Content(winrt::box_value(show_label));
        winrt::Windows::UI::Xaml::Automation::AutomationProperties::SetName(t->show, show_label);
        t->show.IsEnabled(on);
        const wchar_t* make_label = t->policy.state == ::xllama::ApiTokenPolicy::State::Off
                                        ? L"Make a token"
                                        : L"New token (the old one stops working)";
        t->make.Content(winrt::box_value(make_label));
        winrt::Windows::UI::Xaml::Automation::AutomationProperties::SetName(t->make, make_label);
        t->remove.IsEnabled(t->policy.state != ::xllama::ApiTokenPolicy::State::Off);
    };
    auto hide_token = [weak_token, refresh_token]() {
        auto t = weak_token.lock();
        if (!t || !t->shown)
            return;
        t->shown = false;
        if (t->timer)
            t->timer.Stop();
        refresh_token(L"");
    };
    auto reveal_token = [weak_token, refresh_token](std::wstring const& note) {
        auto t = weak_token.lock();
        if (!t)
            return;
        t->shown = true;
        if (t->timer) {
            t->timer.Stop();
            t->timer.Start();
        }
        refresh_token(note);
    };
    token_ui->tick_token = token_ui->timer.Tick(
        [hide_token](IInspectable const&, IInspectable const&) { hide_token(); });
    showToken.Click(
        [weak_token, hide_token, reveal_token](IInspectable const&, RoutedEventArgs const&) {
            auto t = weak_token.lock();
            if (!t)
                return;
            if (t->shown)
                hide_token();
            else
                reveal_token(L"");
        });
    showToken.LostFocus(
        [hide_token](IInspectable const&, RoutedEventArgs const&) { hide_token(); });
    makeToken.LostFocus(
        [hide_token](IInspectable const&, RoutedEventArgs const&) { hide_token(); });
    makeToken.Click([refresh_token, reveal_token](IInspectable const&, RoutedEventArgs const&) {
        std::array<std::uint8_t, ::xllama::kApiTokenRandomBytes> random{};
        const auto buffer =
            winrt::Windows::Security::Cryptography::CryptographicBuffer::GenerateRandom(
                static_cast<uint32_t>(random.size()));
        winrt::com_array<uint8_t> bytes;
        winrt::Windows::Security::Cryptography::CryptographicBuffer::CopyToByteArray(buffer, bytes);
        if (bytes.size() != random.size()) {
            refresh_token(L"No token made: the random source failed.");
            return;
        }
        std::copy(bytes.begin(), bytes.end(), random.begin());
        const std::string token = ::xllama::format_generated_api_token(random);
        if (!::xllama::write_api_token_file(token)) {
            refresh_token(L"No token made: api-token.txt could not be written.");
            return;
        }
        ::xllama::api::reload_token();
        log_output("[xllama] settings: API token made\n");
        reveal_token(L"New token in force.");
    });
    removeToken.Click([refresh_token](IInspectable const&, RoutedEventArgs const&) {
        if (!::xllama::remove_api_token_file()) {
            refresh_token(L"Not removed: api-token.txt could not be deleted.");
            return;
        }
        ::xllama::api::reload_token();
        log_output("[xllama] settings: API token removed\n");
        refresh_token(L"Token removed.");
    });
    refresh_token(L"");
    #endif // !XLLAMA_STORE_SKU

    // GGUF models: KV reuse works on a persistent llama_context; only EP routing
    // stays ORT-only (the llama.cpp UWP build is CPU-only). Wired live on the
    // model ComboBox. Labels show Series S Developer Mode (Game designation)
    // measured decode speed; Store (App-mode) speeds are not measured.
    #ifndef XLLAMA_STORE_SKU
    auto sync_backend_toggles = [kvToggle, routingBox, loraStatus, model_is_gguf,
                                 model_lora_status](int idx) {
        bool gguf = idx >= 0 && idx < (int)model_is_gguf.size() && model_is_gguf[idx];
        kvToggle.IsEnabled(true);
        routingBox.IsEnabled(!gguf);
        if (idx >= 0 && idx < static_cast<int>(model_lora_status.size()))
            loraStatus.Text(model_lora_status[static_cast<size_t>(idx)]);
    };
    #else
    auto sync_backend_toggles = [kvToggle](int idx) {
        (void)idx;
        kvToggle.IsEnabled(true);
    };
    #endif
    sync_backend_toggles(model_sel);
    modelBox.SelectionChanged(
        [sync_backend_toggles, edit, refresh_sampling, model_values,
         model_keys](winrt::Windows::Foundation::IInspectable const& sender,
                     winrt::Windows::UI::Xaml::Controls::SelectionChangedEventArgs const&) {
            auto box = sender.as<winrt::Windows::UI::Xaml::Controls::ComboBox>();
            const int idx = box.SelectedIndex();
            sync_backend_toggles(idx);
            // The values the user did not choose follow the newly picked model.
            if (idx >= 0 && idx < static_cast<int>(model_keys.size())) {
                edit->model = model_values(model_keys[static_cast<size_t>(idx)]);
                refresh_sampling(true);
            }
        });

    #ifndef XLLAMA_STORE_SKU
    // --- Phase 11 personalize (#116) ---
    const std::string samples_path =
        ::xllama::wstring_to_utf8(local_wpath(L"training\\samples.jsonl"));
    const ::xllama::PreferenceSampleCounts sample_counts =
        ::xllama::count_preference_samples(samples_path);
    const std::string base_hint = ResolvePersonalizeBase();
    winrt::Windows::UI::Xaml::Controls::TextBlock personalizeStatus;
    personalizeStatus.TextWrapping(TextWrapping::Wrap);
    personalizeStatus.Opacity(0.85);
    // The line follows the toggle below, so it always says what a run started
    // from this dialog would take.
    const auto personalize_line = [sample_counts, base_hint](bool include_lan) {
        std::wstring line =
            L"Personalize: " +
            ::xllama::utf8_to_wstring(::xllama::format_sample_counts(sample_counts, include_lan));
        if (base_hint.empty())
            line += L". Base GGUF missing — place training\\base-f16.gguf (or pick a "
                    L"SmolLM2 GGUF) before training.";
        else
            line += L". Base: " + ::xllama::utf8_to_wstring(base_hint);
        return line;
    };
    personalizeStatus.Text(personalize_line(m_train_lan_samples));

    // Samples sent over the LAN are whatever their sender wrote, and the LAN API
    // has no authentication, so training takes them only when the user says so.
    winrt::Windows::UI::Xaml::Controls::ToggleSwitch lanSamplesToggle;
    lanSamplesToggle.Header(winrt::box_value(
        L"Also train on samples sent over the LAN API (and samples saved before origins "
        L"were recorded)"));
    lanSamplesToggle.OnContent(winrt::box_value(L"On"));
    lanSamplesToggle.OffContent(winrt::box_value(L"Off — samples rated on the pad only"));
    lanSamplesToggle.IsOn(m_train_lan_samples);

    // Each run is a trained model of its own (#1076): the name typed here, or
    // personalized-<UTC stamp> when the box is empty (personalize_target).
    winrt::Windows::UI::Xaml::Controls::TextBox trainNameBox;
    prepare_pad_text_box(trainNameBox);
    trainNameBox.Header(winrt::box_value(
        L"Name of the next trained model (optional; a name already used replaces that model)"));
    trainNameBox.PlaceholderText(L"Empty: Personalized <date and time>");
    trainNameBox.MaxLength(static_cast<int32_t>(::xllama::kPersonalizeNameMax));
    auto trainNameError = field_error_line();
    const auto train_name_error = [reserved = ReservedTrainIds()](std::string const& text) {
        std::string err;
        return ::xllama::personalize_target(text, 0, reserved, &err) ? std::string() : err;
    };
    revalidate_on_edit(trainNameBox, trainNameError, [train_name_error](std::string const& text) {
        return train_name_error(text).empty();
    });

    // --- Models trained on this console (#1075) ---
    // One is picked here and deleted after a confirmation. A ContentDialog
    // cannot open another, so the button closes Settings with the pick and
    // DeleteTrainedModel asks.
    winrt::Windows::UI::Xaml::Controls::ComboBox trainedBox;
    trainedBox.Header(winrt::box_value(L"Models trained on this console"));
    trainedBox.FontSize(16);
    trainedBox.HorizontalAlignment(HorizontalAlignment::Stretch);
    for (const ::xllama::TrainedModel& t : trained_models)
        trainedBox.Items().Append(
            winrt::box_value(winrt::hstring(::xllama::utf8_to_wstring(t.display) + L" (" +
                                            ::xllama::utf8_to_wstring(t.id) + L")")));
    trainedBox.PlaceholderText(L"None");
    trainedBox.SelectedIndex(trained_models.empty() ? -1 : 0);
    trainedBox.IsEnabled(!trained_models.empty());
    winrt::Windows::UI::Xaml::Controls::Button deleteTrained;
    deleteTrained.Content(winrt::box_value(L"Delete trained model..."));
    deleteTrained.IsEnabled(!trained_models.empty());
    // The pick the button closes Settings with; -1 when it was not pressed.
    auto delete_trained = std::make_shared<int>(-1);
    #endif // !XLLAMA_STORE_SKU

    // --- Downloaded catalogue models (both SKUs) ---
    // One is picked here and deleted after a confirmation. A ContentDialog
    // cannot open another, so the button closes Settings with the pick and
    // DeleteDownloadedModel asks.
    winrt::Windows::UI::Xaml::Controls::ComboBox downloadedBox;
    downloadedBox.Header(winrt::box_value(L"Downloaded models"));
    downloadedBox.FontSize(16);
    downloadedBox.HorizontalAlignment(HorizontalAlignment::Stretch);
    for (const ::xllama::DownloadedModel& d : removable) {
        const auto* entry = ::xllama::FindManifestEntry(manifest, ::xllama::utf8_to_wstring(d.id));
        std::wstring line =
            entry && !entry->display.empty() ? entry->display : ::xllama::utf8_to_wstring(d.id);
        if (d.incomplete) {
            if (ModelDownloader::WriterGate().busy())
                line += L" · download in progress";
            else
                line += L" · incomplete";
        }
        const std::wstring size = ::xllama::format_download_size(d.bytes);
        if (!size.empty())
            line += L" · " + size;
        downloadedBox.Items().Append(winrt::box_value(winrt::hstring(line)));
    }
    downloadedBox.PlaceholderText(L"None");
    downloadedBox.SelectedIndex(removable.empty() ? -1 : 0);
    downloadedBox.IsEnabled(!removable.empty());
    winrt::Windows::UI::Xaml::Automation::AutomationProperties::SetName(downloadedBox,
                                                                        L"Downloaded models");
    winrt::Windows::UI::Xaml::Controls::TextBlock downloadedStorage;
    downloadedStorage.TextWrapping(TextWrapping::Wrap);
    downloadedStorage.Opacity(0.7);
    {
        const std::uint64_t used = ::xllama::downloaded_models_total_bytes(removable);
        std::wstring line = L"Used: ";
        line += used ? ::xllama::format_download_size(used) : L"none";
        const std::wstring free = ::xllama::format_download_size(avail);
        if (!free.empty())
            line += L". Free: " + free;
        line += L".";
        downloadedStorage.Text(line);
    }
    winrt::Windows::UI::Xaml::Automation::AutomationProperties::SetName(
        downloadedStorage, L"Storage used by downloaded models");
    winrt::Windows::UI::Xaml::Controls::Button deleteDownloaded;
    deleteDownloaded.Content(winrt::box_value(L"Delete downloaded model..."));
    deleteDownloaded.IsEnabled(!removable.empty());
    winrt::Windows::UI::Xaml::Automation::AutomationProperties::SetName(deleteDownloaded,
                                                                        L"Delete downloaded model");
    auto delete_downloaded = std::make_shared<int>(-1);

    #ifdef XLLAMA_GUI_DICTATION
    // --- Dictation (ADR 0016 §7): language, model and microphone. Unset ones
    // stay unset: no default is preselected.
    winrt::Windows::UI::Xaml::Controls::ComboBox dictLangBox;
    dictLangBox.Header(winrt::box_value(L"Dictation language"));
    dictLangBox.PlaceholderText(L"Not set (asked on the first dictation)");
    dictLangBox.HorizontalAlignment(HorizontalAlignment::Stretch);
    std::vector<std::string> dict_codes;
    for (std::string_view code : ::xllama::asr::whisper_languages()) {
        dictLangBox.Items().Append(winrt::box_value(winrt::to_hstring(std::string(code))));
        dict_codes.emplace_back(code);
    }
    for (size_t i = 0; i < dict_codes.size(); ++i)
        if (dict_codes[i] == m_dictation_language)
            dictLangBox.SelectedIndex(static_cast<int32_t>(i));

    winrt::Windows::UI::Xaml::Controls::ComboBox dictModelBox;
    dictModelBox.Header(winrt::box_value(L"Dictation model"));
    dictModelBox.PlaceholderText(L"Not set (asked on the first dictation)");
    dictModelBox.HorizontalAlignment(HorizontalAlignment::Stretch);
    std::vector<std::string> dict_models;
    for (const auto* e : ::xllama::transcription_models(manifest)) {
        dictModelBox.Items().Append(
            winrt::box_value(winrt::hstring(::xllama::format_transcription_choice_label(*e))));
        dict_models.push_back(::xllama::wstring_to_utf8(e->name));
    }
    if (!m_dictation_model.empty() &&
        std::find(dict_models.begin(), dict_models.end(), m_dictation_model) == dict_models.end()) {
        // Not in this catalogue (a LocalState override dropped it): keep it shown.
        dictModelBox.Items().Append(winrt::box_value(
            winrt::hstring(::xllama::utf8_to_wstring(m_dictation_model) + L" (not in catalogue)")));
        dict_models.push_back(m_dictation_model);
    }
    for (size_t i = 0; i < dict_models.size(); ++i)
        if (dict_models[i] == m_dictation_model)
            dictModelBox.SelectedIndex(static_cast<int32_t>(i));

    // Item 0 is the system default; a saved microphone is item 1 until the
    // list (read off the UI thread) gives it its name.
    winrt::Windows::UI::Xaml::Controls::ComboBox dictDeviceBox;
    dictDeviceBox.Header(winrt::box_value(L"Dictation microphone"));
    dictDeviceBox.HorizontalAlignment(HorizontalAlignment::Stretch);
    dictDeviceBox.Items().Append(winrt::box_value(L"System default"));
    auto dict_device_ids = std::make_shared<std::vector<std::string>>();
    if (!m_dictation_device.empty()) {
        dictDeviceBox.Items().Append(winrt::box_value(L"Saved microphone (not connected)"));
        dict_device_ids->push_back(m_dictation_device);
    }
    dictDeviceBox.SelectedIndex(m_dictation_device.empty() ? 0 : 1);
    fill_capture_devices(winrt::make_weak(dictDeviceBox), dict_device_ids, m_dictation_device,
                         m_root.Dispatcher());
    #endif // XLLAMA_GUI_DICTATION

    winrt::Windows::UI::Xaml::Controls::StackPanel panel;
    panel.Orientation(Orientation::Vertical);
    panel.Spacing(12);
    panel.Children().Append(modelBox);
    #ifndef XLLAMA_STORE_SKU
    panel.Children().Append(loraStatus);
    #endif
    panel.Children().Append(downloadedBox);
    panel.Children().Append(downloadedStorage);
    panel.Children().Append(deleteDownloaded);
    #ifndef XLLAMA_STORE_SKU
    panel.Children().Append(personalizeStatus);
    panel.Children().Append(lanSamplesToggle);
    panel.Children().Append(trainNameBox);
    panel.Children().Append(trainNameError);
    panel.Children().Append(trainedBox);
    panel.Children().Append(deleteTrained);
    #endif
    panel.Children().Append(sysPromptBox);
    panel.Children().Append(tempSlider);
    panel.Children().Append(topPSlider);
    panel.Children().Append(topKSlider);
    panel.Children().Append(repSlider);
    panel.Children().Append(samplingReset);
    panel.Children().Append(nPredSlider);
    panel.Children().Append(budgetToggle);
    panel.Children().Append(budgetSlider);
    panel.Children().Append(kvToggle);
    #ifndef XLLAMA_STORE_SKU
    panel.Children().Append(debugToggle);
    panel.Children().Append(routingBox);
    panel.Children().Append(apiToggle);
    panel.Children().Append(apiPortBox);
    panel.Children().Append(apiPortError);
    panel.Children().Append(apiStatus);
    panel.Children().Append(apiAddress);
    panel.Children().Append(showAddress);
    panel.Children().Append(tokenStatus);
    panel.Children().Append(tokenText);
    panel.Children().Append(showToken);
    panel.Children().Append(makeToken);
    panel.Children().Append(removeToken);
    #endif
    #ifdef XLLAMA_GUI_DICTATION
    panel.Children().Append(dictLangBox);
    panel.Children().Append(dictModelBox);
    panel.Children().Append(dictDeviceBox);
    #endif

    #ifdef XLLAMA_STORE_SKU
    // Policy 11.11.3: basic output filter on by default; off only after an
    // explicit age/consent opt-in persisted in LocalState.
    winrt::Windows::UI::Xaml::Controls::ToggleSwitch filterToggle;
    filterToggle.Header(
        winrt::box_value(L"Filter generated content (basic phrase list, not a classifier)"));
    filterToggle.OnContent(winrt::box_value(L"On"));
    filterToggle.OffContent(winrt::box_value(L"Off"));
    filterToggle.IsOn(::xllama::store_content_filter_enabled(
        true, ::xllama::read_local_text(std::string(::xllama::kMatureContentOptInFile))));
    panel.Children().Append(filterToggle);
    #endif

    // Store policy 11.16: a path to report inappropriate generative-AI output.
    // Opens the GitHub Issues form; internetClient is declared on both SKUs.
    winrt::Windows::UI::Xaml::Controls::HyperlinkButton reportLink;
    reportLink.Content(winrt::box_value(L"Report inappropriate generated content"));
    reportLink.NavigateUri(winrt::Windows::Foundation::Uri(
        L"https://github.com/gianlucamazza/xllama/issues/new?template=catalogue-report.yml"));
    panel.Children().Append(reportLink);

    winrt::Windows::UI::Xaml::Controls::ScrollViewer sv;
    sv.Content(panel);
    sv.MaxHeight(480);
    sv.VerticalScrollBarVisibility(ScrollBarVisibility::Auto);

    winrt::Windows::UI::Xaml::Controls::ContentDialog dlg;
    dlg.Title(winrt::box_value(L"Settings"));
    dlg.Content(sv);
    dlg.PrimaryButtonText(L"Save");
    dlg.CloseButtonText(L"Cancel");
    #ifndef XLLAMA_STORE_SKU
    dlg.SecondaryButtonText(L"Train on my feedback");
    const bool train_idle = !m_train_running.load();
    const auto can_train = [sample_counts, base_hint, train_idle](bool include_lan) {
        return sample_counts.usable(include_lan) > 0 && !base_hint.empty() && train_idle;
    };
    dlg.IsSecondaryButtonEnabled(can_train(m_train_lan_samples));
    // A weak reference: the dialog owns the toggle, so a strong one would keep
    // both alive after the dialog closes.
    lanSamplesToggle.Toggled([weak_dlg = winrt::make_weak(dlg), personalizeStatus, personalize_line,
                              can_train](IInspectable const& sender, RoutedEventArgs const&) {
        const bool on = sender.as<ToggleSwitch>().IsOn();
        personalizeStatus.Text(personalize_line(on));
        if (auto dialog = weak_dlg.get())
            dialog.IsSecondaryButtonEnabled(can_train(on));
    });
    deleteTrained.Click([weak_dlg = winrt::make_weak(dlg), trainedBox,
                         delete_trained](IInspectable const&, RoutedEventArgs const&) {
        *delete_trained = trainedBox.SelectedIndex();
        if (auto dialog = weak_dlg.get())
            dialog.Hide();
    });
    #endif // !XLLAMA_STORE_SKU
    deleteDownloaded.Click([weak_dlg = winrt::make_weak(dlg), downloadedBox,
                            delete_downloaded](IInspectable const&, RoutedEventArgs const&) {
        *delete_downloaded = downloadedBox.SelectedIndex();
        if (auto dialog = weak_dlg.get())
            dialog.Hide();
    });
    dlg.XamlRoot(m_root.XamlRoot());
    ApTrackDialog(dlg);
    #ifndef XLLAMA_STORE_SKU
    // An unusable port keeps the dialog open with the reason next to the box.
    // Checked after it closed, it used to end Save halfway: the model switch,
    // sampling and toggles above it applied, settings.json not written, and the
    // dialog gone with every edit in it.
    dlg.PrimaryButtonClick(
        [apiPortBox, apiPortError, api_port_ok](ContentDialog const&,
                                                ContentDialogButtonClickEventArgs const& args) {
            if (api_port_ok(::xllama::wstring_to_utf8(std::wstring(apiPortBox.Text().c_str()))))
                return;
            args.Cancel(true);
            refuse_field(apiPortBox, apiPortError,
                         L"The port must be a whole number from 1025 to 49151, except 11443. "
                         L"Change it or turn the LAN API off, then Save.");
        });
    // A name that makes no trained id keeps the dialog open with the reason.
    dlg.SecondaryButtonClick([trainNameBox, trainNameError,
                              train_name_error](ContentDialog const&,
                                                ContentDialogButtonClickEventArgs const& args) {
        const std::string why =
            train_name_error(::xllama::wstring_to_utf8(std::wstring(trainNameBox.Text().c_str())));
        if (why.empty())
            return;
        args.Cancel(true);
        refuse_field(trainNameBox, trainNameError, ::xllama::utf8_to_wstring(why));
    });
    dlg.Closed([reveal, token_ui](ContentDialog const&, ContentDialogClosedEventArgs const&) {
        reveal->requested = false;
        if (reveal->timer) {
            reveal->timer.Tick(reveal->tick_token);
            reveal->timer.Stop();
            reveal->timer = nullptr;
        }
        token_ui->shown = false;
        if (token_ui->timer) {
            token_ui->timer.Tick(token_ui->tick_token);
            token_ui->timer.Stop();
            token_ui->timer = nullptr;
        }
    });
    #endif

    auto result = co_await dlg.ShowAsync();
    // Delete was pressed: Settings closed without saving the other fields.
    if (*delete_downloaded >= 0 && *delete_downloaded < static_cast<int>(removable.size())) {
        self->DeleteDownloadedModel(removable[static_cast<size_t>(*delete_downloaded)]);
        co_return;
    }
    #ifndef XLLAMA_STORE_SKU
    if (*delete_trained >= 0 && *delete_trained < static_cast<int>(trained_models.size())) {
        self->DeleteTrainedModel(trained_models[static_cast<size_t>(*delete_trained)]);
        co_return;
    }
    if (result == winrt::Windows::UI::Xaml::Controls::ContentDialogResult::Secondary) {
        // In-process train (#116); does not require Save of other settings. The
        // sample choice is the exception: the run must use what the dialog showed,
        // and the choice is kept.
        if (self->m_train_lan_samples != lanSamplesToggle.IsOn()) {
            self->m_train_lan_samples = lanSamplesToggle.IsOn();
            self->SaveSettings();
        }
        self->StartPersonalizeTrain(std::wstring(trainNameBox.Text().c_str()));
        co_return;
    }
    #endif
    if (result != winrt::Windows::UI::Xaml::Controls::ContentDialogResult::Primary)
        co_return;

    // Read back values. System prompt is whatever the user left in the box —
    // no silent rewrite when the model role changes (that was string-equality
    // magic and fought the Settings field). API empty-system fill still uses
    // role → kCodingSystemPrompt (routing_policy / chat_prompt).
    self->m_system_prompt = ::xllama::wstring_to_utf8(std::wstring(sysPromptBox.Text().c_str()));
    int mi = modelBox.SelectedIndex();
    self->m_sampling = edit->user; // only what the user chose; the rest is the model's
    // Slider first — model switch may override with a catalogue n_predict
    // (#223). The slider still shows the previous model’s value
    // until Settings is reopened, so a stale read must not clobber the knob.
    self->m_n_predict = static_cast<int>(nPredSlider.Value());
    self->m_reasoning_budget = budgetToggle.IsOn() ? static_cast<int>(budgetSlider.Value())
                                                   : ::xllama::kReasoningBudgetOff;
    if (mi >= 0 && mi < (int)model_keys.size()) {
        std::wstring new_model = model_keys[mi];
        self->SelectModel(new_model);
    }
    self->m_kv_reuse = kvToggle.IsOn();
    #ifndef XLLAMA_STORE_SKU
    self->m_train_lan_samples = lanSamplesToggle.IsOn();
    self->ApplyDebugDashboard(debugToggle.IsOn());
    #endif
    #ifndef XLLAMA_STORE_SKU
    int selected_api_port = api_port;
    if (apiToggle.IsOn()) {
        // PrimaryButtonClick did not let Save close with an unusable port.
        if (const std::optional<int> typed = ::xllama::api::typed_api_port(
                ::xllama::wstring_to_utf8(std::wstring(apiPortBox.Text().c_str()))))
            selected_api_port = *typed;
    }
    #endif
    #ifdef XLLAMA_GUI_DICTATION
    // An unset choice stays unset; the first dictation asks for it.
    if (const int li = dictLangBox.SelectedIndex();
        li >= 0 && li < static_cast<int>(dict_codes.size()))
        self->m_dictation_language = dict_codes[static_cast<size_t>(li)];
    if (const int dm = dictModelBox.SelectedIndex();
        dm >= 0 && dm < static_cast<int>(dict_models.size()))
        self->m_dictation_model = dict_models[static_cast<size_t>(dm)];
    if (const int di = dictDeviceBox.SelectedIndex(); di == 0)
        self->m_dictation_device.clear();
    else if (di > 0 && di <= static_cast<int>(dict_device_ids->size()))
        self->m_dictation_device = (*dict_device_ids)[static_cast<size_t>(di - 1)];
    #endif
    #ifndef XLLAMA_STORE_SKU
    int ri = routingBox.SelectedIndex();
    self->m_routing = (ri >= ::xllama::settings_limits::kRoutingMin &&
                       ri <= ::xllama::settings_limits::kRoutingMax)
                          ? ri
                          : 0;
    // Routing is per-conversation: a change applies from the next new/loaded chat
    // (m_active_model stays fixed for the conversation in progress).
    #endif
    self->SaveSettings();
    #ifndef XLLAMA_STORE_SKU
    self->ApplyApiSettings(apiToggle.IsOn(), selected_api_port);
    #endif
    #ifdef XLLAMA_STORE_SKU
    const auto existing = ::xllama::parse_mature_content_opt_in(
        ::xllama::read_local_text(std::string(::xllama::kMatureContentOptInFile)));
    bool unfiltered = !filterToggle.IsOn();
    if (unfiltered && !existing.enabled) {
        winrt::Windows::UI::Xaml::Controls::ContentDialog confirm;
        confirm.Title(winrt::box_value(L"Turn off the content filter?"));
        winrt::Windows::UI::Xaml::Controls::TextBlock body;
        body.TextWrapping(winrt::Windows::UI::Xaml::TextWrapping::Wrap);
        body.MaxWidth(480);
        body.Text(L"The basic generated-content filter will be off. Confirm you "
                  L"are 18 or older and consent to unfiltered replies. You can "
                  L"turn the filter back on at any time. Report inappropriate "
                  L"generated content from Settings.");
        confirm.Content(body);
        confirm.PrimaryButtonText(L"I am 18 or older");
        confirm.CloseButtonText(L"Keep the filter on");
        confirm.XamlRoot(self->m_root.XamlRoot());
        ApTrackDialog(confirm);
        const auto choice = co_await confirm.ShowAsync();
        if (choice != winrt::Windows::UI::Xaml::Controls::ContentDialogResult::Primary)
            unfiltered = false;
    }
    std::string today;
    if (unfiltered && !existing.enabled) {
        SYSTEMTIME st{};
        GetSystemTime(&st);
        char buf[11];
        std::snprintf(buf, sizeof(buf), "%04u-%02u-%02u", static_cast<unsigned>(st.wYear),
                      static_cast<unsigned>(st.wMonth), static_cast<unsigned>(st.wDay));
        today = buf;
    }
    const std::string iso_day = ::xllama::mature_content_opt_in_date_for_save(
        unfiltered, existing.enabled, existing.confirmed_on, today);
    ::xllama::write_local_text(std::string(::xllama::kMatureContentOptInFile),
                               ::xllama::format_mature_content_opt_in(unfiltered, iso_day));
    #endif
}

winrt::fire_and_forget MainPageController::DeleteDownloadedModel(::xllama::DownloadedModel model) {
    auto self = shared_from_this();
    auto dispatcher = m_root.Dispatcher();
    const std::wstring id = ::xllama::utf8_to_wstring(model.id);
    const auto* entry = ::xllama::FindManifestEntry(CachedManifest(), id);
    const std::wstring display = entry && !entry->display.empty() ? entry->display : id;
    if (m_is_running.load() || m_train_running.load() || m_diffuse_running.load()) {
        SetStatus(L"Wait until chat, training or image generation ends, then delete.",
                  StatusKind::Error);
        co_return;
    }
    winrt::Windows::UI::Xaml::Controls::ContentDialog confirm;
    confirm.Title(winrt::box_value(L"Delete this model?"));
    winrt::Windows::UI::Xaml::Controls::TextBlock body;
    body.TextWrapping(TextWrapping::Wrap);
    body.MaxWidth(480);
    const std::wstring size = ::xllama::format_download_size(model.bytes);
    std::wstring text = display + L" (" + id + L")";
    if (model.incomplete)
        text += L", incomplete";
    if (!size.empty())
        text += L", " + size;
    text += L". Deleting removes LocalState\\models\\" + id +
            L" from the console. It cannot be undone.";
    body.Text(text);
    confirm.Content(body);
    confirm.PrimaryButtonText(L"Delete");
    confirm.CloseButtonText(L"Keep it");
    confirm.DefaultButton(winrt::Windows::UI::Xaml::Controls::ContentDialogButton::Close);
    confirm.XamlRoot(m_root.XamlRoot());
    ApTrackDialog(confirm);
    if (co_await confirm.ShowAsync() !=
        winrt::Windows::UI::Xaml::Controls::ContentDialogResult::Primary)
        co_return;
    if (m_is_running.load() || m_train_running.load() || m_diffuse_running.load()) {
        SetStatus(L"Wait until chat, training or image generation ends, then delete.",
                  StatusKind::Error);
        co_return;
    }

    SetStatus(L"Deleting " + display + L"...", StatusKind::Working);
    const bool was_selected = m_model_filename == id;
    // hub.mtx can be held for a whole chat turn, pre-load or LAN request, so
    // not on the UI thread. Resident (and a loaded adapter's base) is checked
    // under the lock below.
    co_await winrt::resume_background();
    const std::filesystem::path local(
        winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path().c_str());
    std::string error;
    ::xllama::DownloadedRemovalResult outcome;
    bool cleared_model_txt = true;
    {
        auto& hub = ::xllama::session_hub();
        std::lock_guard<std::mutex> lock(hub.mtx);
        std::string resident_base;
        const auto manifest = ::xllama::LoadModelManifest();
        if (const auto* loaded =
                ::xllama::FindManifestEntry(manifest, ::xllama::utf8_to_wstring(hub.model)))
            resident_base = ::xllama::wstring_to_utf8(::xllama::trained_adapter_base(*loaded));
        outcome = ::xllama::remove_downloaded_model(local, model.id, ModelDownloader::WriterGate(),
                                                    hub.model, resident_base, &error);
    }
    if (outcome.outcome == ::xllama::DownloadedRemoval::Removed && was_selected)
        cleared_model_txt = ::xllama::write_local_text("model.txt", "");
    co_await winrt::resume_foreground(dispatcher);
    switch (outcome.outcome) {
    case ::xllama::DownloadedRemoval::Removed: {
        log_output("[xllama] removed downloaded model " + model.id + "\n");
        const std::wstring freed = ::xllama::format_download_size(outcome.freed_bytes);
        self->SetStatus(L"Deleted " + display + (freed.empty() ? L"" : L" (" + freed + L")"),
                        StatusKind::Success);
        if (was_selected) {
            self->m_model_filename.clear();
            self->m_active_model.clear();
            self->m_kv_valid = false;
            self->m_model_ready.store(false);
            self->SaveSettings();
            if (!cleared_model_txt) {
                log_output("[xllama] removed downloaded model " + model.id +
                           " but could not clear model.txt\n");
                self->SetStatus(L"Deleted " + display +
                                    L". Could not clear model.txt; choose a model again.",
                                StatusKind::Error);
            }
            self->ShowNoModelStatus();
            self->ShowModelChoiceAsync();
        } else {
            self->ShowSettings();
        }
        break;
    }
    case ::xllama::DownloadedRemoval::Resident:
        self->SetStatus(display + L" is loaded. Switch to another model first, then delete it.",
                        StatusKind::Error);
        break;
    case ::xllama::DownloadedRemoval::ResidentBase:
        self->SetStatus(L"In use as the base of the loaded trained model. Select another model "
                        L"first.",
                        StatusKind::Error);
        break;
    case ::xllama::DownloadedRemoval::WriterBusy:
        self->SetStatus(L"Another model download or write is in progress. Try again when it ends.",
                        StatusKind::Error);
        break;
    case ::xllama::DownloadedRemoval::NotFound:
    case ::xllama::DownloadedRemoval::InvalidId:
        self->SetStatus(display + L" is no longer on the console.", StatusKind::Error);
        break;
    case ::xllama::DownloadedRemoval::Failed:
        log_output("[xllama] removing downloaded model " + model.id + ": " + error + "\n");
        self->SetStatus(L"Could not delete " + display + L": " + ::xllama::utf8_to_wstring(error),
                        StatusKind::Error);
        break;
    }
}

} // namespace xllama

#endif // XLLAMA_UWP
