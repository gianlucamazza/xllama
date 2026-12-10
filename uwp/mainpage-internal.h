// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Private to MainPage.cpp and the uwp/mainpage-*.cpp translation units (#549):
// the includes, using directives and small helpers every part of
// MainPageController shares. Nothing else includes it.
#pragma once

#ifdef XLLAMA_UWP

// clang-format off
#include "pch.h"
#include "MainPage.h"
// clang-format on

    #ifndef XLLAMA_STORE_SKU
        #include "api-server.h"
    #endif
    #include "chat-history.h"
    #include "inference-bridge.h"
    #include "xllama/api_delete.h"
    #include "xllama/app_settings.h"
    #include "xllama/cancel_policy.h"
    #include "xllama/chat_prompt.h"
    #include "xllama/chat_turn_outcome.h"
    #include "xllama/compute_admission.h"
    #include "xllama/content_filter.h"
    #include "xllama/debug_dashboard.h"
    #include "xllama/diffusion/request.h"
    #include "xllama/kv_store.h"
    #include "xllama/lan_address_display.h"
    #include "xllama/local_knob.h"
    #include "xllama/model_file_plan.h"
    #include "xllama/model_provision.h"
    #include "xllama/model_recommendation.h"
    #include "xllama/path_utils.h"
    #include "xllama/personalize.h"
    #include "xllama/platform.h"
    #include "xllama/preference_capture.h"
    #include "xllama/prompt_budget.h"
    #include "xllama/routing_policy.h"
    #include "xllama/session_preload.h"
    #include "xllama/stability_attribution.h"
    #include "xllama/training.h"
    #include "xllama/transient_job.h"
    #include "xllama/utf8_utils.h"

    #include <winrt/Windows.Data.Json.h>
    #include <winrt/Windows.Networking.Connectivity.h>
    #include <winrt/Windows.Networking.h>
    #include <winrt/Windows.UI.Xaml.Media.Imaging.h>
    #ifndef XLLAMA_STORE_SKU
        #include "xllama/api_activity.h"
    #endif

    #include <algorithm>
    #include <chrono>
    #include <cstdio>
    #include <ctime>
    #include <filesystem>
    #include <functional>
    #include <limits>
    #include <memory>
    #include <mutex>
    #include <optional>
    #include <string>
    #include <string_view>
    #include <thread>
    #include <vector>

using namespace winrt;
using namespace winrt::Windows::Foundation;
using namespace winrt::Windows::Storage;
using namespace winrt::Windows::UI::Core;
using namespace winrt::Windows::UI::Xaml;
using namespace winrt::Windows::UI::Xaml::Controls;
using namespace winrt::Windows::UI::Text;

namespace xllama {

// Wide LocalFolder path helper.
inline std::wstring local_wpath(const wchar_t* filename_w) {
    auto folder = ApplicationData::Current().LocalFolder();
    return std::wstring(folder.Path().c_str()) + L"\\" + filename_w;
}

// #170b: where per-conversation KV snapshots live. Created on demand by the
// save path; every reader tolerates its absence.
inline ::xllama::KvStore kv_store() {
    return ::xllama::KvStore{::xllama::wstring_to_utf8(local_wpath(L"kv"))};
}

// One home for a dialog field's validation message (Settings → LAN API port,
// Image → Seed): a red line directly under the field, collapsed until a submit
// is refused. Before this the seed only changed its header text in the normal
// style, and on the Series S (1.11.1.2785) the owner did not notice anything had
// happened; the port message stayed up after the value was corrected, until the
// next Save.
//
// Use: put field_error_line() in the panel right after the field, call
// revalidate_on_edit() once with the same core validator the submit uses, and
// on a refused submit cancel the dialog close and call refuse_field().
inline TextBlock field_error_line() {
    TextBlock line;
    line.TextWrapping(TextWrapping::Wrap);
    line.Foreground(winrt::Windows::UI::Xaml::Media::SolidColorBrush({255, 240, 80, 70}));
    line.Margin(ThicknessHelper::FromLengths(0, 4, 0, 0));
    line.Visibility(Visibility::Collapsed);
    return line;
}

inline void clear_field_error(TextBlock const& line) {
    line.Visibility(Visibility::Collapsed);
    line.Text(L"");
}

// Shows the message under the field and keeps the focus on the field.
inline void refuse_field(TextBox const& box, TextBlock const& line, std::wstring const& message) {
    line.Text(message);
    line.Visibility(Visibility::Visible);
    box.Focus(FocusState::Programmatic);
}

// Bottom-bar button content: a Segoe MDL2 Assets glyph (system font on Xbox)
// then the label. Every bar button but the icon-only Dictate (Settings, New, History, Image,
// Address, Run, Cancel) uses it, so they share one layout.
inline StackPanel make_icon_label(wchar_t glyph, std::wstring const& label) {
    StackPanel content;
    content.Orientation(Orientation::Horizontal);
    FontIcon icon;
    icon.FontFamily(winrt::Windows::UI::Xaml::Media::FontFamily(L"Segoe MDL2 Assets"));
    icon.Glyph(std::wstring(1, glyph));
    icon.FontSize(18);
    icon.Margin(ThicknessHelper::FromLengths(0, 0, 10, 0));
    TextBlock text;
    text.Text(label);
    text.VerticalAlignment(VerticalAlignment::Center);
    content.Children().Append(icon);
    content.Children().Append(text);
    return content;
}

// Segoe MDL2 Assets "View" (an eye) on the bottom-bar address button.
inline constexpr wchar_t kAddressGlyph = 0xE890;

inline std::wstring address_accessible_name(bool revealed) {
    return ::xllama::utf8_to_wstring(
        std::string(::xllama::lan_address_button_accessible_name(revealed)));
}

// Bottom-bar Address button: eye glyph plus the short label (Address / Hide);
// Narrator hears the full Show address / Hide address. Built once; refreshes
// only touch the label text, so the every-second panel refresh does not
// rebuild the button content.
inline void apply_address_bar_button(Button const& btn, bool revealed) {
    const std::wstring label =
        ::xllama::utf8_to_wstring(std::string(::xllama::lan_address_button_label(revealed)));
    auto content = btn.Content().try_as<StackPanel>();
    auto text = content && content.Children().Size() == 2
                    ? content.Children().GetAt(1).try_as<TextBlock>()
                    : TextBlock{nullptr};
    if (text) {
        if (std::wstring_view(text.Text()) != label)
            text.Text(label);
    } else {
        btn.Content(make_icon_label(kAddressGlyph, label));
    }
    winrt::Windows::UI::Xaml::Automation::AutomationProperties::SetName(
        btn, address_accessible_name(revealed));
}

// Settings dialog: a plain text button like the dialog's others ("Use the
// model's sampling values"), labelled with the full Show/Hide address name.
inline void apply_address_dialog_button(Button const& btn, bool revealed) {
    const std::wstring name = address_accessible_name(revealed);
    btn.Content(winrt::box_value(name));
    winrt::Windows::UI::Xaml::Automation::AutomationProperties::SetName(btn, name);
}

// Own line under the LAN API status. Wrap, never ellipsize. Narrator hears
// the URL when it appears (LiveSetting Polite + LiveRegionChanged).
inline TextBlock make_lan_address_line(double size) {
    TextBlock line;
    line.FontSize(size);
    line.TextWrapping(TextWrapping::Wrap);
    line.TextTrimming(TextTrimming::None);
    line.Visibility(Visibility::Collapsed);
    winrt::Windows::UI::Xaml::Automation::AutomationProperties::SetLiveSetting(
        line, winrt::Windows::UI::Xaml::Automation::Peers::AutomationLiveSetting::Polite);
    return line;
}

inline void set_lan_address_line(TextBlock const& line, bool revealed, std::string_view host,
                                 int port) {
    using winrt::Windows::UI::Xaml::Automation::Peers::AutomationEvents;
    using winrt::Windows::UI::Xaml::Automation::Peers::FrameworkElementAutomationPeer;
    if (!revealed) {
        line.Text(L"");
        line.Visibility(Visibility::Collapsed);
        return;
    }
    const auto url = ::xllama::utf8_to_wstring(::xllama::format_lan_address_url(host, port));
    const bool appeared =
        line.Visibility() != Visibility::Visible || std::wstring(line.Text().c_str()) != url;
    line.Text(url);
    line.Visibility(Visibility::Visible);
    if (!appeared)
        return;
    auto peer = FrameworkElementAutomationPeer::FromElement(line);
    if (!peer)
        peer = FrameworkElementAutomationPeer::CreatePeerForElement(line);
    if (peer)
        peer.RaiseAutomationEvent(AutomationEvents::LiveRegionChanged);
}

// On every edit, re-run `valid` on the text; the message goes away as soon as
// the value is valid and stays while it is not. Nothing is shown while typing
// before a refused submit. The handler reads the sender, so the box holds no
// reference to itself.
inline void revalidate_on_edit(TextBox const& box, TextBlock const& line,
                               std::function<bool(std::string const&)> valid) {
    box.TextChanged(
        [line, valid = std::move(valid)](IInspectable const& sender, TextChangedEventArgs const&) {
            if (line.Visibility() == Visibility::Collapsed)
                return;
            if (valid(::xllama::wstring_to_utf8(std::wstring(sender.as<TextBox>().Text().c_str()))))
                clear_field_error(line);
        });
}

// Bottom-bar Dictate button (GUI dictation): the microphone glyph alone, red
// while recording, so the bar keeps its width next to Address. Narrator hears
// "Dictate" / "Stop dictation"; the tooltip names hold X too. The status line
// says what A and B do while it records.
inline constexpr wchar_t kDictateGlyph = 0xE720; // Microphone

inline void apply_dictate_bar_button(Button const& btn, bool recording) {
    FontIcon icon;
    icon.FontFamily(winrt::Windows::UI::Xaml::Media::FontFamily(L"Segoe MDL2 Assets"));
    icon.Glyph(std::wstring(1, kDictateGlyph));
    icon.FontSize(18);
    if (recording)
        icon.Foreground(winrt::Windows::UI::Xaml::Media::SolidColorBrush({255, 240, 80, 70}));
    btn.Content(icon);
    const wchar_t* name = recording ? L"Stop dictation" : L"Dictate";
    winrt::Windows::UI::Xaml::Automation::AutomationProperties::SetName(btn, name);
    ToolTipService::SetToolTip(btn,
                               winrt::box_value(recording ? L"Stop dictation (A), discard (B)"
                                                          : L"Dictate (A), or hold X anywhere"));
}

inline std::wstring format_diffuse_stage(const std::string& stage) {
    if (stage == "start")
        return L"Starting image generation...";
    if (stage == "text_encoder")
        return L"Text encoder (GPU)...";
    if (stage.rfind("unet ", 0) == 0)
        return L"UNet " + ::xllama::utf8_to_wstring(stage.substr(5)) + L" (GPU)...";
    if (stage == "vae")
        return L"VAE decode (GPU)...";
    if (stage == "done")
        return L"Image ready — open [*] Image to view";
    if (stage == "cancelled")
        return L"Image generation cancelled";
    if (stage == "error")
        return L"Image generation failed — see xllama.log";
    return ::xllama::utf8_to_wstring(stage);
}

// Every editable box in this app is reached with a gamepad. Call this once on
// each TextBox, right after constructing it; it is the one place their shared
// pad behaviour lives.
//
// 1. The on-screen keyboard belongs to a deliberate A press, not to focus
//    arriving on its own. Without this, opening a dialog moves focus to its
//    first TextBox and the keyboard slides up over the dialog's own content:
//    measured, it covered the generated image in a Store listing screenshot and
//    the last third of the demo capture.
// 2. Focus that arrives from the pad or keyboard (not a pointer tap, which
//    places the caret itself) puts the caret at the end of the text, so typing
//    appends. A UWP TextBox otherwise leaves it at index 0: on the Series S the
//    chat prompt and every dialog field took input at the start (1.11.1.2785).
//    Microsoft's guidance is to set the selection to the text length on
//    GotFocus; FocusEngaged covers the engaged chat prompt.
inline void prepare_pad_text_box(winrt::Windows::UI::Xaml::Controls::TextBox const& box) {
    using winrt::Windows::UI::Xaml::FocusState;
    using winrt::Windows::UI::Xaml::Controls::TextBox;
    box.PreventKeyboardDisplayOnProgrammaticFocus(true);
    // The handlers use the sender, not a captured box: a box holding a strong
    // reference to itself in its own event would never be released.
    auto caret_to_end = [](TextBox const& b) {
        if (b.FocusState() == FocusState::Pointer)
            return;
        b.Select(static_cast<int32_t>(b.Text().size()), 0);
    };
    box.GotFocus([caret_to_end](winrt::Windows::Foundation::IInspectable const& sender,
                                winrt::Windows::UI::Xaml::RoutedEventArgs const&) {
        if (auto b = sender.try_as<TextBox>())
            caret_to_end(b);
    });
    box.FocusEngaged(
        [caret_to_end](winrt::Windows::UI::Xaml::Controls::Control const& sender,
                       winrt::Windows::UI::Xaml::Controls::FocusEngagedEventArgs const&) {
            if (auto b = sender.try_as<TextBox>())
                caret_to_end(b);
        });
}

    #ifndef XLLAMA_STORE_SKU
// The LAN API token actions (#1195): Settings' Make a token / Remove token and
// the autopilot api_token op call these, so a scripted check runs the same code
// as the buttons. Each writes or removes LocalState\api-token.txt, applies it
// to the listener (api::reload_token), and returns false with the reason in
// |why| when nothing changed. The token itself is never logged.
bool make_api_token(std::wstring& why);
bool remove_api_token(std::wstring& why);
    #endif

} // namespace xllama

#endif // XLLAMA_UWP
