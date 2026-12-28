// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "art.h"
#include "scene.h"
#include "xllama/platform.h"

#include <array>
#include <chrono>
#include <deque>
#include <fstream>
#include <memory>
#include <string>

// clang-format off
#include <windows.h>
#include <shellapi.h>
#include <d2d1.h>
#include <dwrite.h>
#include <wrl/client.h>
#include <xinput.h>
#include <grdk.h>
#include <XGameRuntimeInit.h>
// clang-format on

namespace {
using namespace xllama::lantern_gate;
using Microsoft::WRL::ComPtr;

class View {
    ComPtr<ID2D1Factory> factory_;
    ComPtr<IDWriteFactory> write_;
    ComPtr<ID2D1HwndRenderTarget> target_;
    ComPtr<ID2D1SolidColorBrush> brush_;
    ComPtr<ID2D1Bitmap> bitmap_;
    ComPtr<IDWriteTextFormat> title_, body_, label_;
    Art background_, frame_;
    static constexpr unsigned gold = 0xf0bf68, white = 0xfaf0d6, muted = 0x9cb7bf, teal = 0x76dec2;
    void box(float x, float y, float w, float h, unsigned color) {
        brush_->SetColor(D2D1::ColorF(color));
        target_->FillRectangle(D2D1::RectF(x, y, x + w, y + h), brush_.Get());
    }
    void text(std::string_view s, float x, float y, float w, float h, unsigned color,
              IDWriteTextFormat* font) {
        const auto line = xllama::utf8_to_wstring(std::string(s));
        brush_->SetColor(D2D1::ColorF(color));
        target_->DrawText(line.data(), static_cast<UINT32>(line.size()), font,
                          D2D1::RectF(x, y, x + w, y + h), brush_.Get(),
                          D2D1_DRAW_TEXT_OPTIONS_CLIP);
    }
    void hud(const Scene& scene, bool pad) {
        const auto& world = scene.world;
        const bool finished = world.quest() == Quest::Finished;
        const bool questions = scene.panel == Panel::Questions;
        box(960, 0, 480, 900, 0x101e2b);
        box(960, 0, 3, 900, 0xab844b);
        box(972, 12, 2, 876, 0x344653);
        box(1426, 12, 2, 876, 0x344653);
        for (float y : {12.f, 886.f})
            box(972, y, 456, 2, 0x344653);
        auto label = [&](std::string_view s, float y, unsigned color) {
            text(s, 1008, y, 390, 32, color, label_.Get());
        };
        auto paragraph = [&](std::string_view s, float y, unsigned color) {
            text(s, 1008, y, 390, 120, color, body_.Get());
        };
        label("NIGHT WATCH     /     01", 48, gold);
        text("The Lantern Gate", 1006, 85, 402, 76, white, title_.Get());
        for (float y : {167.f, 383.f, 710.f})
            box(1008, y, 384, 2, 0x354956);
        label(finished ? "JOURNEY COMPLETE" : "OBJECTIVE", 195, teal);
        paragraph(world.objective(), 234, white);
        box(1008, 333, 14, 14, world.has_key() ? gold : 0x435363);
        text(world.has_key()     ? "Brass key"
             : world.gate_open() ? "Gate open"
                                 : "No key",
             1036, 325, 355, 42, gold, body_.Get());

        if (finished) {
            label("DAWN ROAD", 419, gold);
            paragraph("The gate swings wide. Far below, the harbour bells ring out.", 467, white);
        } else if (questions || scene.panel == Panel::Reply) {
            label("MARA     /     NIGHT WATCH", 419, gold);
            if (questions) {
                for (int i = 0; i < 3; ++i) {
                    const bool selected = i == scene.choice;
                    float y = 471.f + 66 * i;
                    if (selected) {
                        box(1003, y - 9, 392, 55, 0x29484b);
                        box(1003, y - 9, 4, 55, teal);
                    }
                    text(Scene::questions[i], 1020, y, 370, 52, selected ? white : muted,
                         body_.Get());
                }
            } else
                text(scene.reply(), 1008, 465, 390, 186, white, body_.Get());
        } else if (scene.panel == Panel::Locked) {
            label("NORTH GATE", 419, gold);
            paragraph("The brass lock won't turn. Ask Mara about the missing key.", 467, white);
        } else {
            label("COURTYARD", 419, gold);
            paragraph("Mara keeps watch beside the north gate. Approach her to ask a question.",
                      465, muted);
        }
        label(scene.source(), 665, muted);
        if (finished) {
            label(pad ? "A     Play again" : "ENTER     Play again", 742, white);
        } else if (scene.panel == Panel::Explore) {
            label(pad ? "LEFT STICK     Move" : "WASD / ARROWS     Move", 742, white);
            label(pad ? "A     Interact" : "E / ENTER     Interact", 784, white);
            label(pad ? "B     Close dialogue" : "ESC     Close dialogue", 826, white);
        } else {
            if (scene.panel == Panel::Reply)
                label(pad ? "LEFT STICK     Walk away" : "WASD / ARROWS     Walk away", 742, white);
            if (questions)
                label(pad ? "D-PAD     Choose" : "UP / DOWN     Choose", 742, white);
            label(pad ? "A     Continue" : "E / ENTER     Continue", 784, white);
            label(pad ? "B     Close" : "ESC     Close", 826, white);
        }
        if (scene.panel == Panel::Explore && world.interaction() != Action::None) {
            const char* action = "";
            switch (world.interaction()) {
            case Action::Talk:
                action = "Talk to Mara";
                break;
            case Action::TakeKey:
                action = "Take brass key";
                break;
            case Action::Locked:
                action = "Inspect lock";
                break;
            case Action::Unlock:
                action = "Unlock gate";
                break;
            case Action::Restart:
                action = "Play again";
                break;
            default:
                break;
            }
            box(330, 820, 300, 58, 0x101e2b);
            box(330, 820, 4, 58, gold);
            text(std::string(pad ? "A    " : "E    ") + action, 356, 831, 270, 45, white,
                 body_.Get());
        }
        if (!finished && scene.panel == Panel::Explore &&
            !(world.player().y == 1 && std::abs(world.player().x - Courtyard::mara.x) <= 1)) {
            box(571, 126, 102, 31, 0x101e2b);
            text("MARA", 591, 128, 88, 30, gold, label_.Get());
        }
    }

  public:
    bool init(HWND window) {
        background_.landscape();
        RECT rc{};
        GetClientRect(window, &rc);
        auto font = [&](const wchar_t* name, float size, DWRITE_FONT_WEIGHT weight,
                        IDWriteTextFormat** out) {
            return SUCCEEDED(
                write_->CreateTextFormat(name, nullptr, weight, DWRITE_FONT_STYLE_NORMAL,
                                         DWRITE_FONT_STRETCH_NORMAL, size, L"en-us", out));
        };
        return SUCCEEDED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED,
                                           factory_.ReleaseAndGetAddressOf())) &&
               SUCCEEDED(DWriteCreateFactory(
                   DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory),
                   reinterpret_cast<IUnknown**>(write_.ReleaseAndGetAddressOf()))) &&
               font(L"Georgia", 41, DWRITE_FONT_WEIGHT_BOLD, title_.ReleaseAndGetAddressOf()) &&
               font(L"Segoe UI", 25, DWRITE_FONT_WEIGHT_NORMAL, body_.ReleaseAndGetAddressOf()) &&
               font(L"Segoe UI", 20, DWRITE_FONT_WEIGHT_BOLD, label_.ReleaseAndGetAddressOf()) &&
               SUCCEEDED(factory_->CreateHwndRenderTarget(
                   D2D1::RenderTargetProperties(),
                   D2D1::HwndRenderTargetProperties(window, D2D1::SizeU(rc.right, rc.bottom)),
                   target_.ReleaseAndGetAddressOf())) &&
               SUCCEEDED(target_->CreateSolidColorBrush(D2D1::ColorF(0u),
                                                        brush_.ReleaseAndGetAddressOf())) &&
               SUCCEEDED(
                   target_->CreateBitmap(D2D1::SizeU(Art::width, Art::height),
                                         D2D1::BitmapProperties(D2D1::PixelFormat(
                                             DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_IGNORE)),
                                         bitmap_.ReleaseAndGetAddressOf()));
    }

    bool draw(HWND window, const Scene& scene, int tick, int x, int y, bool pad) {
        RECT rc{};
        GetClientRect(window, &rc);
        const auto old = target_->GetPixelSize();
        if (old.width != UINT32(rc.right) || old.height != UINT32(rc.bottom)) {
            if (FAILED(target_->Resize(D2D1::SizeU(rc.right, rc.bottom))))
                return false;
        }
        frame_ = background_;
        frame_.frame(scene.world, tick, x, y);
        if (FAILED(bitmap_->CopyFromMemory(nullptr, frame_.pixels.data(), Art::width * 4)))
            return false;
        auto size = target_->GetSize();
        float s = std::min(size.width / 1440, size.height / 900);
        target_->BeginDraw();
        target_->Clear(D2D1::ColorF(0x080f19));
        target_->SetTransform(
            D2D1::Matrix3x2F(s, 0, 0, s, (size.width - 1440 * s) / 2, (size.height - 900 * s) / 2));
        target_->DrawBitmap(bitmap_.Get(), D2D1::RectF(0, 0, 960, 900), 1,
                            D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR);
        hud(scene, pad);
        return SUCCEEDED(target_->EndDraw());
    }
};

// Consume a press and its release on separate ticks even when a slow
// render frame contains both messages. The scene handles held-key repeat.
struct Keyboard {
    std::array<bool, 256> held{};
    std::deque<std::pair<WPARAM, bool>> changes;

    void record(const MSG& msg) {
        if (msg.message == WM_KILLFOCUS) {
            changes.clear();
            held.fill(false);
        } else if (msg.wParam < held.size() &&
                   (msg.message == WM_KEYUP ||
                    (msg.message == WM_KEYDOWN && !(msg.lParam & (1L << 30))))) {
            changes.emplace_back(msg.wParam, msg.message == WM_KEYDOWN);
        }
    }

    Input read(bool& pad) {
        if (!changes.empty()) {
            const auto [vk, down] = changes.front();
            held[vk] = down;
            changes.pop_front();
        }
        auto key = [this](int vk) { return held[vk]; };
        int x = int(key('D') || key(VK_RIGHT)) - int(key('A') || key(VK_LEFT));
        int y = int(key('S') || key(VK_DOWN)) - int(key('W') || key(VK_UP));
        Input in{Direction::Still, y, key('E') || key(VK_RETURN), key(VK_ESCAPE)};
        if (x || y || in.confirm || in.cancel) {
            pad = false;
            if (x || y)
                in.move = std::abs(x) > std::abs(y) ? (x > 0 ? Direction::East : Direction::West)
                                                    : (y > 0 ? Direction::South : Direction::North);
        } else {
            XINPUT_STATE state{};
            if (XInputGetState(0, &state) == ERROR_SUCCESS) {
                const auto& g = state.Gamepad;
                in = controller_input(
                    g.sThumbLX, g.sThumbLY, (g.wButtons & XINPUT_GAMEPAD_DPAD_UP) != 0,
                    (g.wButtons & XINPUT_GAMEPAD_DPAD_DOWN) != 0,
                    (g.wButtons & XINPUT_GAMEPAD_A) != 0, (g.wButtons & XINPUT_GAMEPAD_B) != 0);
                if (in.move != Direction::Still || in.confirm || in.cancel || in.menu)
                    pad = true;
            } else
                pad = false;
        }
        return in;
    }
};

LRESULT CALLBACK procedure(HWND window, UINT message, WPARAM w, LPARAM l) {
    if (message == WM_DESTROY) {
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(window, message, w, l);
}

int play(HINSTANCE instance, const std::string& path, Trace* trace) {
    WNDCLASSW cls{};
    cls.hInstance = instance;
    cls.lpszClassName = L"LanternGate";
    cls.lpfnWndProc = procedure;
    cls.hCursor = LoadCursor(nullptr, IDC_ARROW);
    if (!RegisterClassW(&cls))
        return 1;
    const int width = std::min(1200, GetSystemMetrics(SM_CXSCREEN) * 9 / 10);
    const int height = std::min(width * 5 / 8, GetSystemMetrics(SM_CYSCREEN) * 8 / 10);
    RECT bounds{0, 0, height * 8 / 5, height};
    AdjustWindowRect(&bounds, WS_OVERLAPPEDWINDOW, FALSE);
    HWND window = CreateWindowW(cls.lpszClassName, L"The Lantern Gate", WS_OVERLAPPEDWINDOW,
                                CW_USEDEFAULT, CW_USEDEFAULT, bounds.right - bounds.left,
                                bounds.bottom - bounds.top, nullptr, nullptr, instance, nullptr);
    auto view = std::make_unique<View>();
    if (!window || !view->init(window))
        return 1;
    ShowWindow(window, SW_SHOW);
    using Clock = std::chrono::steady_clock;
    auto last = Clock::now();
    constexpr double dt = 1.0 / 60;
    double elapsed = 0;
    xllama::SessionHub hub;
    std::unique_ptr<xllama::Dialogue> dialogue;
    if (!path.empty()) {
        xllama::SessionParams params;
        params.model_path = path;
        params.n_ctx = 1024;
        params.n_threads = 3;
        dialogue = std::make_unique<xllama::Dialogue>(hub, params, 36);
    }
    Scene scene(dialogue.get(), trace);
    Keyboard keyboard;
    bool pad = false;
    int tick = 0, x = Art::sx(Courtyard::spawn), y = Art::sy(Courtyard::spawn);
    for (;;) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                scene.close(Clock::now());
                return 0;
            }
            keyboard.record(msg);
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        auto now = Clock::now();
        elapsed += std::min(0.1, std::chrono::duration<double>(now - last).count());
        last = now;
        if (IsIconic(window) || GetForegroundWindow() != window) {
            if (trace)
                trace->pause(now);
            keyboard = {};
            elapsed = 0;
            Sleep(25);
            continue;
        }
        if (elapsed < dt) {
            Sleep(1);
            continue;
        }
        while (elapsed >= dt) {
            const Input input = keyboard.read(pad);
            const bool replay = scene.world.quest() == Quest::Finished;
            scene.tick(input, Clock::now());
            int dx = Art::sx(scene.world.player()) - x, dy = Art::sy(scene.world.player()) - y;
            x += replay ? dx : std::clamp(dx, -4, 4);
            y += replay ? dy : std::clamp(dy, -4, 4);
            elapsed -= dt;
            tick = (tick + 1) % 9600;
        }
        if (view->draw(window, scene, tick, x, y, pad)) {
            scene.drawn(Clock::now());
        } else {
            if (trace)
                trace->pause(Clock::now());
            view = std::make_unique<View>();
            if (!view->init(window))
                return 1;
        }
    }
}
} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    int argc = 0;
    auto args = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!args)
        return 1;
    bool standalone = false;
    bool tracing = false;
    bool valid = true;
    std::wstring model;
    for (int i = 1; i < argc; ++i) {
        const std::wstring_view arg(args[i]);
        if (arg == L"--standalone")
            standalone = true;
        else if (arg == L"--trace")
            tracing = true;
        else if (arg == L"--model" && i + 1 < argc && model.empty()) {
            model = args[++i];
            valid = model.size() > 5 && _wcsicmp(model.c_str() + model.size() - 5, L".gguf") == 0 &&
                    model.find_first_of(L"/\\") != 0 && model.find(L"://") == std::wstring::npos;
        } else {
            valid = false;
            break;
        }
    }
    LocalFree(args);
    if (!valid) {
        MessageBoxW(
            nullptr,
            L"Usage: xllama-lantern-gate.exe [--standalone] [--trace] [--model local-file.gguf]",
            L"The Lantern Gate", MB_ICONERROR);
        return 2;
    }
    if (!standalone && FAILED(XGameRuntimeInitialize())) {
        MessageBoxW(nullptr, L"Gaming Services unavailable. Run with --standalone to play offline.",
                    L"The Lantern Gate", MB_ICONERROR);
        return 1;
    }
    const auto start = Trace::Clock::now();
    std::unique_ptr<Trace> trace;
    if (tracing)
        trace = std::make_unique<Trace>(start);
    const int status = play(instance, xllama::wstring_to_utf8(model), trace.get());
    if (trace) {
        const auto run = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count());
        std::ofstream out("lantern-" + std::to_string(run) + ".csv");
        trace->write(out, run, Trace::Clock::now(), xllama::peak_working_set_mb());
        out.close();
        if (!out)
            MessageBoxW(nullptr, L"Could not save the trace in the working directory.",
                        L"The Lantern Gate", MB_ICONWARNING);
    }
    if (!standalone)
        XGameRuntimeUninitialize();
    if (status)
        MessageBoxW(nullptr, L"Unable to create the Direct2D window.", L"The Lantern Gate",
                    MB_ICONERROR);
    return status;
}
