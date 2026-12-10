// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// MainPageController: LAN API panel. Split out of MainPage.cpp (#549); shared
// includes and helpers are in mainpage-internal.h.

#include "mainpage-internal.h"

#include "xllama/api_auth.h"

#include <algorithm>
#include <array>
#include <cstdint>

#ifdef XLLAMA_UWP

namespace xllama {

    #ifndef XLLAMA_STORE_SKU

bool make_api_token(std::wstring& why) {
    using winrt::Windows::Security::Cryptography::CryptographicBuffer;
    std::array<std::uint8_t, ::xllama::kApiTokenRandomBytes> random{};
    winrt::com_array<uint8_t> bytes;
    CryptographicBuffer::CopyToByteArray(
        CryptographicBuffer::GenerateRandom(static_cast<uint32_t>(random.size())), bytes);
    if (bytes.size() != random.size()) {
        why = L"No token made: the random source failed.";
        return false;
    }
    std::copy(bytes.begin(), bytes.end(), random.begin());
    if (!::xllama::write_api_token_file(::xllama::format_generated_api_token(random))) {
        why = L"No token made: api-token.txt could not be written.";
        return false;
    }
    ::xllama::api::reload_token();
    log_output("[xllama] settings: API token made\n");
    return true;
}

bool remove_api_token(std::wstring& why) {
    if (!::xllama::remove_api_token_file()) {
        why = L"Not removed: api-token.txt could not be deleted.";
        return false;
    }
    ::xllama::api::reload_token();
    log_output("[xllama] settings: API token removed\n");
    return true;
}

// The console's LAN IPv4: the address on the adapter of the internet profile,
// else the first IPv4 host name. Empty if none (shown as a placeholder).
static std::wstring ResolveLanIpv4() {
    using namespace winrt::Windows::Networking;
    using namespace winrt::Windows::Networking::Connectivity;
    try {
        winrt::guid adapter{};
        bool have_adapter = false;
        if (auto profile = NetworkInformation::GetInternetConnectionProfile();
            profile && profile.NetworkAdapter()) {
            adapter = profile.NetworkAdapter().NetworkAdapterId();
            have_adapter = true;
        }
        std::wstring fallback;
        for (auto const& host : NetworkInformation::GetHostNames()) {
            if (host.Type() != HostNameType::Ipv4 || !host.IPInformation())
                continue;
            std::wstring ip(host.CanonicalName().c_str());
            auto nic = host.IPInformation().NetworkAdapter();
            if (have_adapter && nic && nic.NetworkAdapterId() == adapter)
                return ip;
            if (fallback.empty())
                fallback = ip;
        }
        return fallback;
    } catch (...) {
        return {};
    }
}

static std::wstring FormatSeconds(double seconds) {
    wchar_t buf[32];
    if (seconds < 60.0)
        swprintf(buf, 32, L"%.1fs", seconds);
    else
        swprintf(buf, 32, L"%dm%02ds", static_cast<int>(seconds) / 60,
                 static_cast<int>(seconds) % 60);
    return buf;
}

void MainPageController::StartApiPanel() {
    auto weak_self = weak_from_this();
    auto dispatcher = m_root.Dispatcher();
    // Host names are a synchronous WinRT query: resolve once, off the UI thread.
    std::thread([weak_self, dispatcher]() {
        winrt::init_apartment();
        std::wstring ip = ResolveLanIpv4();
        dispatcher.RunAsync(CoreDispatcherPriority::Normal, [weak_self, ip]() {
            if (auto s = weak_self.lock()) {
                s->m_lan_ip = ip;
                s->RefreshApiPanel();
            }
        });
    }).detach();

    m_api_timer = winrt::Windows::UI::Xaml::DispatcherTimer{};
    m_api_timer.Interval(std::chrono::seconds(1));
    m_api_tick_token = m_api_timer.Tick([weak_self](IInspectable const&, IInspectable const&) {
        if (auto s = weak_self.lock())
            s->RefreshApiPanel();
    });
    m_api_timer.Start();

    m_lan_address_timer = winrt::Windows::UI::Xaml::DispatcherTimer{};
    m_lan_address_timer.Interval(std::chrono::seconds(::xllama::kLanAddressRevealSeconds));
    m_lan_address_tick_token =
        m_lan_address_timer.Tick([weak_self](IInspectable const&, IInspectable const&) {
            if (auto s = weak_self.lock()) {
                // Tick always hides. Do not re-check elapsed seconds.
                s->HideLanAddress();
            }
        });
    RefreshApiPanel();
}

void MainPageController::RevealLanAddress() {
    m_lan_address_revealed = true;
    if (m_lan_address_timer) {
        m_lan_address_timer.Stop();
        m_lan_address_timer.Start();
    }
    RefreshApiPanel();
}

void MainPageController::HideLanAddress() {
    if (m_lan_address_timer)
        m_lan_address_timer.Stop();
    if (!m_lan_address_revealed)
        return;
    m_lan_address_revealed = false;
    RefreshApiPanel();
}

void MainPageController::ToggleLanAddress() {
    if (::xllama::lan_address_after_button_press(m_lan_address_revealed))
        RevealLanAddress();
    else
        HideLanAddress();
}

void MainPageController::RefreshApiPanel() {
    namespace Media = winrt::Windows::UI::Xaml::Media;
    const auto server = ::xllama::api::server_status();
    if (server.state == ::xllama::api::ServerState::Stopped) {
        m_apiPanel.Visibility(Visibility::Collapsed);
        m_lan_address_revealed = false;
        if (m_lan_address_timer)
            m_lan_address_timer.Stop();
        m_addressButton.IsEnabled(false);
        apply_address_bar_button(m_addressButton, false);
        return;
    }
    m_apiPanel.Visibility(Visibility::Visible);

    winrt::Windows::UI::Color color{255, 100, 220, 100}; // listening: green
    if (server.state == ::xllama::api::ServerState::Starting)
        color = {255, 240, 190, 60}; // amber
    else if (server.state == ::xllama::api::ServerState::Error)
        color = {255, 240, 80, 70}; // red
    const bool listening = server.state == ::xllama::api::ServerState::Running;
    if (!listening) {
        m_lan_address_revealed = false;
        if (m_lan_address_timer)
            m_lan_address_timer.Stop();
    }
    m_addressButton.IsEnabled(listening);
    apply_address_bar_button(m_addressButton, m_lan_address_revealed);
    const std::string host = ::xllama::wstring_to_utf8(m_lan_ip);
    m_apiEndpointText.Text(::xllama::utf8_to_wstring(std::string(::xllama::kLanApiIndicator)));
    m_apiEndpointText.Foreground(Media::SolidColorBrush(color));
    set_lan_address_line(m_apiAddressText, m_lan_address_revealed, host, server.port);

    const auto snap = ::xllama::api::activity().snapshot();
    if (server.state == ::xllama::api::ServerState::Error) {
        m_apiNowText.Text(::xllama::utf8_to_wstring(server.message));
    } else if (server.state == ::xllama::api::ServerState::Starting) {
        m_apiNowText.Text(L"starting...");
    } else if (snap.in_flight) {
        std::wstring now = L"\u25B6 " + ::xllama::utf8_to_wstring(snap.in_flight->endpoint);
        if (!snap.in_flight->model.empty())
            now += L" \u00B7 " + ::xllama::utf8_to_wstring(snap.in_flight->model);
        m_apiNowText.Text(now + L" \u00B7 " + FormatSeconds(snap.in_flight->elapsed_s));
    } else {
        m_apiNowText.Text(L"idle");
    }

    std::wstring counts = std::to_wstring(snap.requests) +
                          (snap.requests == 1 ? L" request" : L" requests") + L" \u00B7 " +
                          std::to_wstring(snap.busy) + L" busy";
    if (snap.last) {
        counts += L" \u00B7 last " + FormatSeconds(snap.last->elapsed_s);
        if (snap.last->prompt_tokens >= 0 && snap.last->completion_tokens >= 0)
            counts += L" " + std::to_wstring(snap.last->prompt_tokens) + L"\u2192" +
                      std::to_wstring(snap.last->completion_tokens) + L" tok";
    }
    m_apiCountsText.Text(counts);

    // The core keeps last_error only while the last outcome is a failure; a
    // later success clears it. It also fades after 10 minutes of no traffic.
    if (snap.last_error && snap.last_error->age_s < 600.0) {
        m_apiErrorText.Text(L"! " + ::xllama::utf8_to_wstring(snap.last_error->message) + L" (" +
                            FormatSeconds(snap.last_error->age_s) + L" ago)");
        m_apiErrorText.Visibility(Visibility::Visible);
    } else {
        m_apiErrorText.Visibility(Visibility::Collapsed);
    }
}

void MainPageController::ApplyApiSettings(bool enabled, int port) {
    if (enabled) {
        ::xllama::write_local_text("api-port.txt", std::to_string(port));
        ::xllama::write_local_text("api.flag", "enabled");
    } else {
        _wremove(local_wpath(L"api.flag").c_str());
    }

    SetStatus(enabled ? L"Starting LAN API..." : L"Stopping LAN API...", StatusKind::Working);
    auto self = shared_from_this();
    auto dispatcher = m_root.Dispatcher();
    const uint64_t generation = ++m_api_settings_generation;
    std::thread([self, dispatcher, enabled, port, generation]() {
        winrt::init_apartment();
        std::lock_guard<std::mutex> lifecycle_lock(self->m_api_settings_mutex);
        if (generation != self->m_api_settings_generation.load())
            return;
        if (enabled) {
            ::xllama::api::start_server(port);
            // A running listener on the same port is not restarted; Save still
            // applies an api-token.txt uploaded since it started (#1195).
            ::xllama::api::reload_token();
        } else
            ::xllama::api::stop_server();
        const auto status = ::xllama::api::server_status();
        dispatcher.RunAsync(CoreDispatcherPriority::Normal, [self, status, generation]() {
            if (generation != self->m_api_settings_generation.load())
                return;
            if (status.state == ::xllama::api::ServerState::Running) {
                self->SetStatus(L"LAN API listening on port " + std::to_wstring(status.port),
                                StatusKind::Success);
            } else if (status.state == ::xllama::api::ServerState::Stopped) {
                self->SetStatus(L"LAN API stopped", StatusKind::Success);
            } else {
                self->SetStatus(L"LAN API error: " + ::xllama::utf8_to_wstring(status.message),
                                StatusKind::Error);
            }
        });
    }).detach();
}

    #endif // !XLLAMA_STORE_SKU

} // namespace xllama

#endif // XLLAMA_UWP
