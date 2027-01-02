// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#ifdef XLLAMA_UWP

// clang-format off
// pch.h must be first: it includes <unknwn.h> before WinRT headers (COM IUnknown guard).
#include "pch.h"
#include "App.h"
#include "xllama/api_delete.h"
#include "xllama/personalize.h"
#include "MainPage.h"
#include "inference-bridge.h"
#include "mic-capture.h"
#include "xllama/compute_admission.h"
#include "model-downloader.h"
#include "xllama/transient_job.h"
#include "xllama/platform.h"
#include "xllama/capture_probe.h"
#include "native_capture.h"
#include <roapi.h> // RoInitialize — WinRT MTA (see wWinMain)
#ifndef XLLAMA_STORE_SKU
#include "api-server.h"
#include "xllama/benchmark_identity.h"
#include "xllama/app_settings.h"
#include "xllama/d3d12_fault_probe.h"
#include "xllama/local_knob.h"
#include "xllama/d3d12_queue_probe.h"
#include <winrt/Windows.Foundation.Metadata.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <system_error>
#endif
// clang-format on

    #include <thread>
    #include <utility>

    #ifndef XLLAMA_STORE_SKU
// Defined in the headless section below; also used by the in-process
// diffusion experiment in App::OnLaunched.
static std::wstring flag_path_if_present(const wchar_t* name);
        #ifdef XLLAMA_READER_PROBE
void run_held_reader_probe(const std::string& profile, ::xllama::ModelWriteGate& writers) noexcept;
        #endif
// The operator-declared hardware a probe flag holds (#1022), read before the
// flag is consumed. An unreadable or invalid flag gives "": the rows then say
// xbox-unknown (declared_benchmark_host).
static std::string read_flag_hardware(const std::wstring& path) {
    std::ifstream flag(std::filesystem::path(path), std::ios::binary);
    return ::xllama::read_benchmark_hardware_flag(flag);
}
    #endif

using namespace winrt;
using namespace winrt::Windows::ApplicationModel::Activation;
using namespace winrt::Windows::UI::Xaml;
using namespace winrt::Windows::Storage;

namespace winrt::xllama::implementation {

// ---------------------------------------------------------------------------
// File logger: writes to LocalFolder/xllama.log + OutputDebugString
// ---------------------------------------------------------------------------
FILE* g_log_fp = nullptr;

static void log_init() {
    try {
        auto folder = ApplicationData::Current().LocalFolder();
        std::wstring wpath(folder.Path().c_str());
        wpath += L"\\xllama.log";
        g_log_fp = _wfopen(wpath.c_str(), L"a");
    } catch (...) {
    }
}

// Prefix every entry with HH:MM:SS.mmm for post-mortem correlation.
static void log_write(const char* msg) {
    SYSTEMTIME st = {};
    GetSystemTime(&st);
    char ts[20];
    snprintf(ts, sizeof(ts), "%02u:%02u:%02u.%03u ", st.wHour, st.wMinute, st.wSecond,
             st.wMilliseconds);
    OutputDebugStringA(ts);
    OutputDebugStringA(msg);
    if (g_log_fp) {
        fputs(ts, g_log_fp);
        fputs(msg, g_log_fp);
        fflush(g_log_fp);
    }
}

    #ifndef XLLAMA_STORE_SKU
// ---------------------------------------------------------------------------
// Can the app record its own output?
//
// The demo pipeline reconstructs a video from Device Portal screenshots at 1 Hz
// (scripts/capture-demo-video.sh) — a slideshow, not a recording.
// AppRecordingManager is the alternative, and the argument for it is not
// smoothness: it hands frames to the SoC video encoder, whereas any software
// encoder inside this process would steal CPU from the very inference the demo
// exists to show — on a machine with ~6 usable cores and a livelock at 7-8
// (docs/uwp-constraints.md).
//
// MEASURED, 2026-07-30, console on 1.5.2.x Dev Mode:
//
//   [caprec] AppRecordingManager absent (Desktop contract not on this device)
//            GraphicsCaptureSession present=1
//
// So AppRecordingManager is not an option here at all, and the reason is the
// one the guard exists for: it lives in the Desktop extension contract, and
// AppxManifest.xml declaring the Windows.Desktop device family does not make
// that contract present on a given device. Reading CanRecord and its reason
// flags would need a Desktop Extension SDK reference in the vcxproj; one was
// added and then removed, because a projection for a type that is absent buys
// nothing. See the comment where that reference used to be.
//
// GraphicsCaptureSession IS present, which keeps self-capture open by a
// different route — one that would encode in-process rather than on the SoC
// video encoder, so the CPU-cost argument above applies to it and it needs its
// own measurement before anyone builds on it (#214).
//
// The probe stays because the answer is a property of the OS, not of this
// build: a GameOS update could make either line flip, and a demo pipeline
// planned around a stills slideshow should find that out from a log line rather
// than from someone guessing again.
//
// A structured runtime-presence probe lives in capture_probe.cpp
// (include/xllama/capture_probe.h). It does not activate a session or request
// consent; capture viability still requires a measured frame-pool and encoder.
// See docs/uwp-constraints.md §10b.1.
// ---------------------------------------------------------------------------
static void log_app_recording_probe() {
    using winrt::Windows::Foundation::Metadata::ApiInformation;

    char buf[256];
    try {
        snprintf(
            buf, sizeof(buf),
            "[caprec] AppRecordingManager present=%d"
            " GraphicsCaptureSession present=%d\n",
            ApiInformation::IsTypePresent(L"Windows.Media.AppRecording.AppRecordingManager") ? 1
                                                                                             : 0,
            ApiInformation::IsTypePresent(L"Windows.Graphics.Capture.GraphicsCaptureSession") ? 1
                                                                                              : 0);
        log_write(buf);
    } catch (winrt::hresult_error const& e) {
        snprintf(buf, sizeof(buf), "[caprec] hresult 0x%08X: %ls\n",
                 static_cast<unsigned>(e.code().value), e.message().c_str());
        log_write(buf);
    } catch (...) {
        log_write("[caprec] unknown exception\n");
    }
}

// ---------------------------------------------------------------------------
// Capacity and free space of the volume that holds LocalState.
//
// Models are written there, and on the console it is not the volume that the
// Dev Home storage allocation sizes: Device Portal reports DevelopmentFiles on
// D:, while LocalState resolves under Q:. A download that fails with "not
// enough space on the disk" is about this volume, so the boot log states it.
// ---------------------------------------------------------------------------
static void log_storage_probe() {
    char buf[256];
    try {
        const std::wstring local = ApplicationData::Current().LocalFolder().Path().c_str();
        std::error_code ec;
        const std::filesystem::space_info si = std::filesystem::space(local, ec);
        if (ec) {
            snprintf(buf, sizeof(buf), "[storage] LocalState volume: space query failed (%d)\n",
                     ec.value());
        } else {
            const unsigned long long mb = 1024ull * 1024ull;
            snprintf(buf, sizeof(buf),
                     "[storage] LocalState volume=%c: capacity_mb=%llu free_mb=%llu"
                     " available_mb=%llu\n",
                     local.empty() ? '?' : static_cast<char>(local[0]),
                     static_cast<unsigned long long>(si.capacity / mb),
                     static_cast<unsigned long long>(si.free / mb),
                     static_cast<unsigned long long>(si.available / mb));
        }
        log_write(buf);
    } catch (...) {
        log_write("[storage] LocalState volume: probe threw\n");
    }
}

// ---------------------------------------------------------------------------
// Resource allotment probe (#457). An Xbox title designated as an App gets a
// share of 2 to 4 cores; designated as a Game it gets exclusive cores, and
// only while it is in the foreground with focus. A 2.4x slower Series X run
// with the App designation is the reason this line exists: it states what the
// process was actually given. The expanded-resources entry points are looked
// up at run time, so a system without them reports "unavailable".
// ---------------------------------------------------------------------------
static void log_resource_probe() {
    char buf[256];
    try {
        int expanded = -1;
        long exclusive = -1;
        if (HMODULE m = LoadLibraryExW(L"api-ms-win-gaming-expandedresources-l1-1-0.dll", nullptr,
                                       LOAD_LIBRARY_SEARCH_SYSTEM32)) {
            using HasFn = HRESULT(WINAPI*)(BOOL*);
            using CountFn = HRESULT(WINAPI*)(ULONG*);
            if (auto has = reinterpret_cast<HasFn>(GetProcAddress(m, "HasExpandedResources"))) {
                BOOL v = FALSE;
                if (SUCCEEDED(has(&v)))
                    expanded = v ? 1 : 0;
            }
            if (auto count = reinterpret_cast<CountFn>(
                    GetProcAddress(m, "GetExpandedResourceExclusiveCpuCount"))) {
                ULONG n = 0;
                if (SUCCEEDED(count(&n)))
                    exclusive = static_cast<long>(n);
            }
        }
        const unsigned long long limit_mb = ::xllama::app_memory_limit_mb();
        char exp_text[16] = "unavailable";
        char excl_text[16] = "unavailable";
        if (expanded >= 0)
            snprintf(exp_text, sizeof(exp_text), "%d", expanded);
        if (exclusive >= 0)
            snprintf(excl_text, sizeof(excl_text), "%ld", exclusive);
        snprintf(buf, sizeof(buf),
                 "[resources] expanded=%s exclusive_cpus=%s logical_cpus=%u"
                 " app_memory_limit_mb=%llu\n",
                 exp_text, excl_text, std::thread::hardware_concurrency(), limit_mb);
        log_write(buf);
    } catch (...) {
        log_write("[resources] probe threw\n");
    }
}

// ---------------------------------------------------------------------------
// Is the audio-capture API surface even here? (Phase 16 WS-F, card H16.6)
//
// Separate from [caprec] on purpose. That probe answers "can the app record its
// own output"; this one answers "can the app hear the room", and they have
// different answers, different manifest costs and different consumers. Sharing
// a tag would make both log lines ambiguous to whoever greps for one of them.
//
// This is free — two IsTypePresent calls — and it is deliberately NOT the
// answer to WS-F. AudioGraph and MediaCapture are Universal contract types, so
// they are expected present even where capture is refused; §10b already records
// the same trap for GraphicsCaptureSession, which is present and unusable. The
// verdict comes from run_mic_probe's real 3-second capture. This line exists so
// that a future GameOS update removing the surface entirely is visible in an
// ordinary boot log rather than only in a probe nobody reran.
// ---------------------------------------------------------------------------
static void log_microphone_probe() {
    using winrt::Windows::Foundation::Metadata::ApiInformation;

    char buf[256];
    try {
        snprintf(buf, sizeof(buf),
                 "[mic] AudioGraph present=%d MediaCapture present=%d"
                 " (presence is not permission — see uwp-constraints.md)\n",
                 ApiInformation::IsTypePresent(L"Windows.Media.Audio.AudioGraph") ? 1 : 0,
                 ApiInformation::IsTypePresent(L"Windows.Media.Capture.MediaCapture") ? 1 : 0);
        log_write(buf);
    } catch (winrt::hresult_error const& e) {
        snprintf(buf, sizeof(buf), "[mic] hresult 0x%08X: %ls\n",
                 static_cast<unsigned>(e.code().value), e.message().c_str());
        log_write(buf);
    } catch (...) {
        log_write("[mic] unknown exception\n");
    }
}
    #endif

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

App::App() {
    log_init();
    log_write("[xllama] App::App()\n");

    // Xbox UX: disable mouse cursor mode, force dark theme
    RequiresPointerMode(ApplicationRequiresPointerMode::WhenRequested);
    RequestedTheme(ApplicationTheme::Dark);

    // Reveal focus highlight (Xbox only)
    if (winrt::Windows::System::Profile::AnalyticsInfo::VersionInfo().DeviceFamily() ==
        L"Windows.Xbox") {
        FocusVisualKind(winrt::Windows::UI::Xaml::FocusVisualKind::Reveal);
    }

    // Sound effects (controller focus/click cues)
    ElementSoundPlayer::State(ElementSoundPlayerState::On);

    // Catch unhandled exceptions in the XAML framework
    UnhandledException([](winrt::Windows::Foundation::IInspectable const&,
                          winrt::Windows::UI::Xaml::UnhandledExceptionEventArgs const& e) {
        char buf[256];
        snprintf(buf, sizeof(buf), "[xllama] UnhandledException: 0x%08X\n",
                 static_cast<unsigned>(e.Exception().value));
        if (g_log_fp) {
            fputs(buf, g_log_fp);
            fflush(g_log_fp);
        }
        OutputDebugStringA(buf);
        e.Handled(false); // let it propagate
    });

    log_write("[xllama] App::App() complete\n");
}

void App::OnLaunched(LaunchActivatedEventArgs const&) {
    log_write("[xllama] App::OnLaunched\n");

    try {
        // TV-safe area, once. By default (UseVisible) the Xbox shell already
        // keeps the page out of the TV-unsafe border, and BuildUI adds the
        // same 48/27 epx margin again: the store screenshots put the content
        // 96 epx from the sides and 54 epx from the top and bottom, a fifth of
        // the width spent on two borders. With UseCoreWindow the page spans
        // the screen and BuildUI's margin alone keeps text and controls inside
        // the safe area. Open ComboBoxes and context menus stay inside it on
        // their own (Designing for Xbox and TV, "Core window bounds").
        if (winrt::Windows::System::Profile::AnalyticsInfo::VersionInfo().DeviceFamily() ==
            L"Windows.Xbox") {
            namespace VM = winrt::Windows::UI::ViewManagement;
            const bool core_window = VM::ApplicationView::GetForCurrentView().SetDesiredBoundsMode(
                VM::ApplicationViewBoundsMode::UseCoreWindow);
            log_write(core_window ? "[xllama] bounds mode: UseCoreWindow\n"
                                  : "[xllama] bounds mode: UseCoreWindow refused\n");
        }
        if (!m_controller) {
            const auto root =
                winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
            std::string recovery_error;
            if (!::xllama::recover_trained_storage(std::filesystem::path(root.c_str()),
                                                   &recovery_error))
                ::xllama::log_output("[xllama] trained model recovery: " + recovery_error);
            recovery_error.clear();
            if (!::xllama::recover_downloaded_models(std::filesystem::path(root.c_str()),
                                                     &recovery_error))
                ::xllama::log_output("[xllama] downloaded model recovery: " + recovery_error);
            log_write("[xllama] building MainPageController\n");
            m_controller = std::make_shared<::xllama::MainPageController>();
            log_write("[xllama] MainPageController built\n");
            m_controller->Init();
            log_write("[xllama] MainPageController init done\n");
        }
        Window::Current().Content(m_controller->Root());
        log_write("[xllama] Window.Content set\n");
        Window::Current().Activate();
        log_write("[xllama] Window activated\n");

    #ifndef XLLAMA_STORE_SKU
        // After Activate(), so that if the Desktop contract ever appears the
        // status flags this could then read are answered against a live window
        // rather than an inactive one.
        log_app_recording_probe();
        log_microphone_probe();
        log_storage_probe();
        log_resource_probe();
        // GraphicsCapture runtime-presence probe — writes [gcprobe] line.
        // See include/xllama/capture_probe.h and docs/uwp-constraints.md §10b.1.
        ::xllama::probe_graphics_capture();

        auto native_capture_flag = flag_path_if_present(L"native-capture.flag");
        if (!native_capture_flag.empty()) {
            _wremove(native_capture_flag.c_str());
            ::xllama::start_native_capture(m_controller->Root());
        }

        // §7 experiment: the 887A0036 device conflict was measured with ORT
        // GenAI's Agility-factory device; diffuse.cpp uses plain ORT DML, whose
        // device may coexist with the compositor device the line above just
        // created. diffuse-inproc.flag runs the diffusion pipeline on a
        // background MTA thread INSIDE the XAML process to test exactly that.
        // Consumed before the run, same semantics as the headless flags.
        // Store SKU: research flags omitted (docs/store-edition.md).
        std::wstring inproc = flag_path_if_present(L"diffuse-inproc.flag");
        if (!inproc.empty()) {
            _wremove(inproc.c_str());
            auto compute_permit = ::xllama::try_acquire_compute_job();
            if (!compute_permit) {
                log_write("[xllama] diffuse-inproc skipped: another compute job is active\n");
            } else {
                log_write("[xllama] diffuse-inproc.flag detected -> in-process diffusion "
                          "(compositor alive)\n");
                std::thread([permit = std::move(compute_permit)] {
                    (void)permit;
                    winrt::init_apartment(); // MTA: run_diffuse uses ApplicationData
                    // Same residency rule as the Image dialog and the API (#548).
                    if (::xllama::make_room_for_transient_job(
                            ::xllama::session_hub(), ::xllama::bridge::diffusion_model_id(),
                            ::xllama::CatalogueHeadroomMb(::xllama::bridge::diffusion_model_id()),
                            ::xllama::working_set_mb(), ::xllama::app_memory_limit_mb()))
                        log_write("[xllama] diffuse-inproc: released the resident chat model\n");
                    ::xllama::bridge::run_diffuse();
                    ::xllama::log_output(
                        "[xllama] diffuse-inproc: run returned (result/error above; "
                        "XAML window still up)\n");
                }).detach();
            }
        }

        // D1d (docs/gguf-gpu-decode.md): the same probe with the compositor's
        // D3D12 device alive — chat and the LAN API live in this process.
        std::wstring gpustep_inproc = flag_path_if_present(L"gpustep-inproc.flag");
        if (!gpustep_inproc.empty()) {
            const std::string hardware = read_flag_hardware(gpustep_inproc);
            _wremove(gpustep_inproc.c_str());
            auto compute_permit = ::xllama::try_acquire_compute_job();
            if (!compute_permit) {
                log_write("[xllama] gpustep-inproc skipped: another compute job is active\n");
            } else {
                log_write(
                    "[xllama] gpustep-inproc.flag detected -> D1 probe in the XAML process\n");
                std::thread([permit = std::move(compute_permit), hardware] {
                    (void)permit;
                    winrt::init_apartment(); // MTA: resolve_local_path uses ApplicationData
                    ::xllama::bridge::run_gpustep(/*inproc=*/true, hardware);
                }).detach();
            }
        }

        // Microphone consent asked from this window (#1067): a headless probe
        // cannot raise the system prompt.
        ::xllama::bridge::start_mic_consent_if_requested();

        // LAN HTTP endpoint (OpenAI-compat), opt-in and default OFF: started
        // only when LocalState\api.flag exists. The flag is NOT consumed — the
        // server is persistent and coexists with the live XAML chat UI, unlike
        // the headless bench/diffuse flags. Runs on a detached MTA thread; the
        // Settings UI may later stop or rebind the listener. See api-server.cpp.
        const bool start_persisted_api = !flag_path_if_present(L"api.flag").empty();
        if (start_persisted_api) {
            log_write("[xllama] api.flag detected -> starting LAN HTTP endpoint\n");
            auto controller = m_controller;
            std::thread([controller] {
                winrt::init_apartment(); // MTA: WinRT sockets + ApplicationData
                ::xllama::api::run_server();
                // Preserve lifecycle ordering: an autopilot set_api action must
                // run after the persisted listener has finished binding.
                if (controller)
                    controller->StartAutopilotIfRequested();
            }).detach();
        } else if (m_controller) {
            m_controller->StartAutopilotIfRequested();
        }
    #else
        if (m_controller)
            m_controller->StartAutopilotIfRequested();
    #endif
    } catch (winrt::hresult_error const& e) {
        char buf[512];
        snprintf(buf, sizeof(buf), "[xllama] OnLaunched hresult 0x%08X: %ls\n",
                 static_cast<unsigned>(e.code().value), e.message().c_str());
        log_write(buf);
        throw;
    } catch (std::exception const& e) {
        char buf[512];
        snprintf(buf, sizeof(buf), "[xllama] OnLaunched std::exception: %s\n", e.what());
        log_write(buf);
        throw;
    } catch (...) {
        log_write("[xllama] OnLaunched unknown exception\n");
        throw;
    }
}

} // namespace winrt::xllama::implementation

    #ifndef XLLAMA_STORE_SKU
// ---------------------------------------------------------------------------
// Headless bench mode — no XAML, no compositor D3D12 device
//
// The XAML compositor (D3D11on12 on Xbox) creates a process-wide D3D12 device
// at Window.Activate(), before any OgaCreateModel. ORT GenAI's DML EP then
// creates its own device through the Agility SDK device factory
// (dml_helpers.cpp: CreateDeviceFactory(614) + factory->CreateDevice), which
// collides with the compositor's in-box-runtime device and throws 887A0036
// DXGI_ERROR_ALREADY_EXISTS. Running the bench without XAML leaves the process
// D3D12-clean so the DML EP can initialise.
//
// Entire headless path is Dev Mode / research only (not compiled into Store SKU).
// ---------------------------------------------------------------------------

// Returns the wide path of LocalFolder\<name> if it exists, empty otherwise.
// Requires an initialised COM apartment (ApplicationData). Any exception =>
// empty => normal interactive path.
static std::wstring flag_path_if_present(const wchar_t* name) {
    try {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder();
        std::wstring flag = std::wstring(folder.Path().c_str()) + L"\\" + name;
        DWORD attr = GetFileAttributesW(flag.c_str());
        if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY))
            return flag;
    } catch (...) {
    }
    return {};
}

// Minimal IFrameworkView: activates the CoreWindow (satisfies the PLM
// activation watchdog, dismisses the splash) without a swapchain/compositor,
// so no D3D12 device exists in-process. Same pattern as the UWP DX12 template.
// Runs `m_entry` (bench main_loop, run_diffuse, run_membw, run_logits or
// run_train) on an MTA thread, then
// exits the process — a D3D12-clean host for any DirectML workload.
struct HeadlessView
    : winrt::implements<HeadlessView, winrt::Windows::ApplicationModel::Core::IFrameworkViewSource,
                        winrt::Windows::ApplicationModel::Core::IFrameworkView> {
    std::function<void()> m_entry;
    const char* m_label = "headless";
    explicit HeadlessView(std::function<void()> entry, const char* label)
        : m_entry(std::move(entry)), m_label(label) {}

    winrt::Windows::ApplicationModel::Core::IFrameworkView CreateView() {
        return *this;
    }
    void Initialize(winrt::Windows::ApplicationModel::Core::CoreApplicationView const&) {}
    void Load(winrt::hstring const&) {}
    void Uninitialize() {}
    void SetWindow(winrt::Windows::UI::Core::CoreWindow const&) {}
    void Run() {
        auto window = winrt::Windows::UI::Core::CoreWindow::GetForCurrentThread();
        window.Activate();
        auto dispatcher = window.Dispatcher();
        std::thread([dispatcher, entry = m_entry, label = m_label]() {
            winrt::init_apartment(); // MTA: entry uses ApplicationData (WinRT)
            ::xllama::log_output(std::string("[xllama] headless ") + label + ": starting\n");
            entry();
            ::xllama::log_output(std::string("[xllama] headless ") + label + ": done, exiting\n");
            dispatcher.RunAsync(winrt::Windows::UI::Core::CoreDispatcherPriority::Normal, [] {
                winrt::Windows::ApplicationModel::Core::CoreApplication::Exit();
            });
        }).detach();
        dispatcher.ProcessEvents(
            winrt::Windows::UI::Core::CoreProcessEventsOption::ProcessUntilQuit);
    }
};
    #endif // !XLLAMA_STORE_SKU

// ---------------------------------------------------------------------------
// Entry point — Application::Start replaces CoreApplication::Run
// ---------------------------------------------------------------------------
int __stdcall wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    try {
        // WinRT apartment first (RoInitialize). C++/WinRT's init_apartment on
        // current headers only calls CoInitializeEx; MSVC UWP images still
        // import RoInitialize (CRT / other TUs). Xbox XAML activation needs a
        // real WinRT MTA — without it Start fails as 0x8027025b (gotcha 17).
        winrt::check_hresult(RoInitialize(RO_INIT_MULTITHREADED));
        winrt::init_apartment(); // CoInitializeEx MTA; pairs with RoInitialize
    #ifndef XLLAMA_STORE_SKU
        #ifdef XLLAMA_READER_PROBE
        const auto reader_flag = flag_path_if_present(L"moe-reader.flag");
        if (!reader_flag.empty()) {
            const auto profile = ::xllama::read_local_text("moe-reader.flag");
            if (_wremove(reader_flag.c_str()) != 0)
                return 1;
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [profile] {
                    run_held_reader_probe(profile, ::xllama::ModelDownloader::WriterGate());
                },
                "moe-reader"));
            return 0;
        }
        #endif
        // Consume each headless flag before the run so the next start is interactive.
        std::wstring diffuse_flag = flag_path_if_present(L"diffuse.flag");
        if (!diffuse_flag.empty()) {
            _wremove(diffuse_flag.c_str());
            ::xllama::log_output("[xllama] diffuse.flag detected -> headless diffusion mode\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                +[] { (void)::xllama::bridge::run_diffuse(); }, "diffuse"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring bench_flag = flag_path_if_present(L"bench.flag");
        if (!bench_flag.empty()) {
            _wremove(bench_flag.c_str());
            ::xllama::log_output("[xllama] bench.flag detected -> headless bench mode\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::main_loop, "bench"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring membw_flag = flag_path_if_present(L"membw.flag");
        if (!membw_flag.empty()) {
            const std::string hardware = read_flag_hardware(membw_flag);
            _wremove(membw_flag.c_str());
            ::xllama::log_output("[xllama] membw.flag detected -> headless membw mode\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_membw(hardware); }, "membw"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring diskbw_flag = flag_path_if_present(L"diskbw.flag");
        if (!diskbw_flag.empty()) {
            const std::string hardware = read_flag_hardware(diskbw_flag);
            _wremove(diskbw_flag.c_str());
            ::xllama::log_output("[xllama] diskbw.flag detected -> headless diskbw mode\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_diskbw(hardware); }, "diskbw"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring gpubw_flag = flag_path_if_present(L"gpubw.flag");
        if (!gpubw_flag.empty()) {
            const std::string hardware = read_flag_hardware(gpubw_flag);
            _wremove(gpubw_flag.c_str());
            ::xllama::log_output("[xllama] gpubw.flag detected -> headless gpubw mode (#211)\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_gpubw(hardware); }, "gpubw"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring gpugemv_flag = flag_path_if_present(L"gpugemv.flag");
        if (!gpugemv_flag.empty()) {
            const std::string hardware = read_flag_hardware(gpugemv_flag);
            _wremove(gpugemv_flag.c_str());
            ::xllama::log_output(
                "[xllama] gpugemv.flag detected -> headless Q4_K GEMV mode (#228)\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_gpugemv(hardware); }, "gpugemv"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring d3d12be_flag = flag_path_if_present(L"d3d12be.flag");
        if (!d3d12be_flag.empty()) {
            const std::string hardware = read_flag_hardware(d3d12be_flag);
            if (_wremove(d3d12be_flag.c_str()) != 0) {
                ::xllama::log_output("[xllama] d3d12be: could not consume d3d12be.flag\n");
                return 1;
            }
            ::xllama::log_output("[xllama] d3d12be.flag detected -> headless d3d12 backend "
                                 "selftest\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_d3d12_selftest(hardware); }, "d3d12be"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring d3d12fault_flag = flag_path_if_present(L"d3d12fault.flag");
        if (!d3d12fault_flag.empty()) {
            std::ifstream flag(std::filesystem::path(d3d12fault_flag), std::ios::binary);
            const ::xllama::D3d12FaultFlag request = ::xllama::read_d3d12_fault_flag(flag);
            flag.close();
            if (_wremove(d3d12fault_flag.c_str()) != 0) {
                ::xllama::log_output("[xllama] d3d12fault: could not consume d3d12fault.flag\n");
                return 1;
            }
            ::xllama::log_output("[xllama] d3d12fault.flag detected -> headless d3d12 fault "
                                 "probe\n");
            // The CPU check runs on the chat model the user chose. No model is a
            // default, so the probe refuses rather than pick one.
            std::string model;
            if (const auto text = ::xllama::read_local_file(::xllama::kSettingsFileName))
                model = ::xllama::parse_app_settings(*text).settings.model;
            if (model.empty())
                model = ::xllama::read_local_text("model.txt");
            if (model.empty()) {
                ::xllama::log_output("[xllama] d3d12fault: no chat model chosen (settings.json "
                                     "model or model.txt) - refusing to pick one\n");
                return 1;
            }
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [request, model] {
                    ::xllama::bridge::run_d3d12_fault(request.hardware, model, request.weight_mib);
                },
                "d3d12fault"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring d3d12queues_flag = flag_path_if_present(L"d3d12queues.flag");
        if (!d3d12queues_flag.empty()) {
            std::ifstream flag(std::filesystem::path(d3d12queues_flag), std::ios::binary);
            const ::xllama::D3d12QueueFlag request = ::xllama::read_d3d12_queue_flag(flag);
            flag.close();
            if (_wremove(d3d12queues_flag.c_str()) != 0) {
                ::xllama::log_output("[xllama] d3d12queues: could not consume d3d12queues.flag\n");
                return 1;
            }
            ::xllama::log_output("[xllama] d3d12queues.flag detected -> headless d3d12 queue "
                                 "probe\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [request] {
                    ::xllama::bridge::run_d3d12_queues(request.hardware, request.sequence);
                },
                "d3d12queues"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring gpustep_flag = flag_path_if_present(L"gpustep.flag");
        if (!gpustep_flag.empty()) {
            const std::string hardware = read_flag_hardware(gpustep_flag);
            _wremove(gpustep_flag.c_str());
            ::xllama::log_output(
                "[xllama] gpustep.flag detected -> headless GGUF GPU decode probe D1\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_gpustep(/*inproc=*/false, hardware); },
                "gpustep"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring ramceil_flag = flag_path_if_present(L"ramceil.flag");
        if (!ramceil_flag.empty()) {
            const std::string hardware = read_flag_hardware(ramceil_flag);
            _wremove(ramceil_flag.c_str());
            ::xllama::log_output("[xllama] ramceil.flag detected -> headless heap-ceiling probe\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_ramceil(hardware); }, "ramceil"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring mic_flag = flag_path_if_present(L"mic.flag");
        if (!mic_flag.empty()) {
            _wremove(mic_flag.c_str());
            ::xllama::log_output("[xllama] mic.flag detected -> headless mic capture probe\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::run_mic_probe, "mic"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring logits_flag = flag_path_if_present(L"logits.flag");
        if (!logits_flag.empty()) {
            _wremove(logits_flag.c_str());
            ::xllama::log_output("[xllama] logits.flag detected -> headless logit-parity dump\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::run_logits, "logits"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring asr_flag = flag_path_if_present(L"asr.flag");
        if (!asr_flag.empty()) {
            _wremove(asr_flag.c_str());
            ::xllama::log_output("[xllama] asr.flag detected -> headless Whisper ASR probe\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::run_asr_probe, "asr"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring oprepro_flag = flag_path_if_present(L"oprepro.flag");
        if (!oprepro_flag.empty()) {
            _wremove(oprepro_flag.c_str());
            ::xllama::log_output("[xllama] oprepro.flag detected -> single-op CPU-vs-DML repro\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::run_oprepro, "oprepro"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring train_flag = flag_path_if_present(L"train.flag");
        if (!train_flag.empty()) {
            _wremove(train_flag.c_str());
            ::xllama::log_output(
                "[xllama] train.flag detected -> headless device training (Lane B)\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::run_train, "train"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
    #endif // !XLLAMA_STORE_SKU
        // Keep the MTA from init_apartment() through Application::Start.
        // XAML requires the *first* Application access to come from the MTA
        // (uwp-crossbuild gotcha 17 / hello-uwp). Do NOT uninit_apartment()
        // here: MSVC's UWP CRT often holds a residual RoInitialize MTA so a
        // mistaken uninit still left the thread apartmented; clang + store
        // CRT /MT has no such residual, uninit leaves no apartment, and
        // Start dies as winrt::hresult_wrong_thread → 0x8027025b on Xbox.
        winrt::Windows::UI::Xaml::Application::Start(
            [](auto&&) { winrt::make<winrt::xllama::implementation::App>(); });
    } catch (winrt::hresult_error const& e) {
        char buf[256];
        snprintf(buf, sizeof(buf), "[xllama] wWinMain exception: 0x%08X\n",
                 static_cast<unsigned>(e.code().value));
        OutputDebugStringA(buf);
        if (winrt::xllama::implementation::g_log_fp) {
            fputs(buf, winrt::xllama::implementation::g_log_fp);
            fflush(winrt::xllama::implementation::g_log_fp);
        }
    } catch (std::exception const& e) {
        char buf[512];
        snprintf(buf, sizeof(buf), "[xllama] wWinMain std::exception: %s\n", e.what());
        OutputDebugStringA(buf);
        if (winrt::xllama::implementation::g_log_fp) {
            fputs(buf, winrt::xllama::implementation::g_log_fp);
            fflush(winrt::xllama::implementation::g_log_fp);
        }
    } catch (...) {
        OutputDebugStringA("[xllama] wWinMain: unknown exception\n");
    }
    return 0;
}

#endif // XLLAMA_UWP
