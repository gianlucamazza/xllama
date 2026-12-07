// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "mic-capture.h"

#ifdef XLLAMA_UWP

    // unknwn.h first: WIN32_LEAN_AND_MEAN omits objbase.h, which defines
    // IUnknown, and the byte-access interop below derives from it.
    #include <unknwn.h>

    #include "xllama/local_knob.h"
    #include "xllama/path_utils.h"
    #include "xllama/platform.h"
    #include "xllama/utf8_utils.h"

    #include <winrt/Windows.Devices.Enumeration.h>
    #include <winrt/Windows.Foundation.Collections.h>
    #include <winrt/Windows.Foundation.Metadata.h>
    #include <winrt/Windows.Foundation.h>
    #include <winrt/Windows.Media.Audio.h>
    #include <winrt/Windows.Media.Capture.h>
    #include <winrt/Windows.Media.Devices.h>
    #include <winrt/Windows.Media.MediaProperties.h>
    #include <winrt/Windows.Media.Render.h>
    #include <winrt/Windows.Media.h>
    #include <winrt/Windows.Security.Authorization.AppCapabilityAccess.h>

    #include <algorithm>
    #include <cmath>
    #include <cstdio>
    #include <filesystem>
    #include <mutex>
    #include <optional>

namespace xllama::bridge {

namespace {

// C++/WinRT does not project the byte-access interop, and AudioFrame samples
// are only reachable through it.
struct __declspec(uuid("5b0d3235-4dba-4d44-865e-8f1d0e4fd04d")) __declspec(novtable)
IMemoryBufferByteAccessXll : ::IUnknown {
    virtual HRESULT __stdcall GetBuffer(uint8_t** value, uint32_t* capacity) = 0;
};

// The result of |op| if it completes within |limit|; nullopt after cancelling
// it otherwise. An operation that failed or was cancelled throws from
// GetResults, as .get() would.
template <typename Op>
auto finish_within(Op const& op, std::chrono::milliseconds limit)
    -> std::optional<decltype(op.GetResults())> {
    using winrt::Windows::Foundation::AsyncStatus;
    const auto status =
        op.wait_for(std::chrono::duration_cast<winrt::Windows::Foundation::TimeSpan>(limit));
    if (status == AsyncStatus::Started) {
        op.Cancel();
        return std::nullopt;
    }
    return op.GetResults();
}

const char* graph_status_name(winrt::Windows::Media::Audio::AudioGraphCreationStatus s) {
    using S = winrt::Windows::Media::Audio::AudioGraphCreationStatus;
    switch (s) {
    case S::Success:
        return "Success";
    case S::DeviceNotAvailable:
        return "DeviceNotAvailable";
    case S::FormatNotSupported:
        return "FormatNotSupported";
    case S::UnknownFailure:
        return "UnknownFailure";
    }
    return "Unrecognised";
}

const char* input_status_name(winrt::Windows::Media::Audio::AudioDeviceNodeCreationStatus s) {
    using S = winrt::Windows::Media::Audio::AudioDeviceNodeCreationStatus;
    switch (s) {
    case S::Success:
        return "Success";
    case S::DeviceNotAvailable:
        return "DeviceNotAvailable";
    case S::FormatNotSupported:
        return "FormatNotSupported";
    case S::UnknownFailure:
        return "UnknownFailure";
    case S::AccessDenied:
        return "AccessDenied";
    }
    return "Unrecognised";
}

} // namespace

namespace {

winrt::fire_and_forget run_mic_consent(MicConsentDone done) {
    using namespace winrt::Windows::Media::Capture;
    // The caller's (UI) context: |done| runs there whatever thread the
    // initialisation completes on.
    winrt::apartment_context ui;
    std::string outcome;
    try {
        MediaCapture capture;
        MediaCaptureInitializationSettings settings;
        settings.StreamingCaptureMode(StreamingCaptureMode::Audio);
        settings.MediaCategory(MediaCategory::Speech);
        // Started on the UI thread: this is where the system asks the user.
        co_await capture.InitializeAsync(settings);
        outcome = "Allowed";
        capture.Close();
    } catch (winrt::hresult_error const& e) {
        const auto hr = static_cast<std::uint32_t>(e.code().value);
        if (hr == 0x80070005u) // E_ACCESSDENIED: the user or the system said no
            outcome = "Denied";
        else if (hr == 0xC00DABE0u) // MF_E_NO_CAPTURE_DEVICES_AVAILABLE
            outcome = "NoDevice";
        else {
            char b[32];
            snprintf(b, sizeof(b), "error 0x%08X", hr);
            outcome = b;
        }
    } catch (...) {
        outcome = "error unknown";
    }
    co_await ui;
    log_output("[mic] consent: " + outcome + " (access now " + mic_capability_access() + ")\n");
    if (done)
        done(outcome);
}

} // namespace

void request_mic_consent(MicConsentDone done) {
    run_mic_consent(std::move(done));
}

std::string mic_capability_access() {
    using winrt::Windows::Foundation::Metadata::ApiInformation;
    using namespace winrt::Windows::Security::Authorization::AppCapabilityAccess;
    try {
        if (!ApiInformation::IsTypePresent(
                L"Windows.Security.Authorization.AppCapabilityAccess.AppCapability"))
            return "Unsupported";
        switch (AppCapability::Create(L"microphone").CheckAccess()) {
        case AppCapabilityAccessStatus::Allowed:
            return "Allowed";
        case AppCapabilityAccessStatus::DeniedByUser:
            return "DeniedByUser";
        case AppCapabilityAccessStatus::DeniedBySystem:
            return "DeniedBySystem";
        case AppCapabilityAccessStatus::UserPromptRequired:
            return "UserPromptRequired";
        case AppCapabilityAccessStatus::NotDeclaredByApp:
            return "NotDeclaredByApp";
        }
        return "Unrecognised";
    } catch (winrt::hresult_error const& e) {
        char b[32];
        snprintf(b, sizeof(b), "error 0x%08X", static_cast<std::uint32_t>(e.code().value));
        return b;
    }
}

void start_mic_consent_if_requested() {
    const std::filesystem::path flag(utf8_to_wstring(resolve_local_path("mic-consent.flag")));
    std::error_code ec;
    if (!std::filesystem::exists(flag, ec))
        return;
    std::filesystem::remove(flag, ec); // consumed, as every LocalState flag
    log_output("[mic] mic-consent.flag detected -> asking for microphone consent\n");
    const std::string before = mic_capability_access();
    request_mic_consent([before](const std::string& outcome) {
        const std::string access = "access before=" + before + " after=" + mic_capability_access();
        write_local_receipt("mic-consent-result.txt", outcome + "\r\n" + access + "\r\n",
                            "done\r\n", ReceiptMarker::Always);
    });
}

std::vector<CaptureDevice> list_capture_devices(std::string* status) {
    using namespace winrt::Windows::Devices::Enumeration;
    using winrt::Windows::Media::Devices::AudioDeviceRole;
    using winrt::Windows::Media::Devices::MediaDevice;
    std::vector<CaptureDevice> out;
    if (status)
        *status = "ok";
    try {
        const std::wstring def(MediaDevice::GetDefaultAudioCaptureId(AudioDeviceRole::Default));
        const auto found = finish_within(
            DeviceInformation::FindAllAsync(MediaDevice::GetAudioCaptureSelector()), kMicCallLimit);
        if (!found) {
            if (status)
                *status = "Timeout";
            return out;
        }
        for (const auto& d : *found) {
            CaptureDevice c;
            c.id = wstring_to_utf8(std::wstring(d.Id()));
            c.name = wstring_to_utf8(std::wstring(d.Name()));
            c.is_default = !def.empty() && std::wstring(d.Id()) == def;
            out.push_back(std::move(c));
        }
    } catch (...) {
        // An enumeration failure lists nothing; the default endpoint still
        // opens without a device id.
        out.clear();
        if (status)
            *status = "error";
    }
    return out;
}

struct MicRecorder::Impl {
    winrt::Windows::Media::Audio::AudioGraph graph{nullptr};
    winrt::Windows::Media::Audio::AudioDeviceInputNode input{nullptr};
    winrt::Windows::Media::Audio::AudioFrameOutputNode output{nullptr};
    winrt::event_token quantum{};
    bool subscribed = false;

    mutable std::mutex mu;
    std::uint32_t sample_rate = 0;
    std::uint32_t channels = 0;
    std::size_t max_samples = 0; // kAsrMaxSeconds of interleaved samples
    std::vector<float> samples;
    double sum_sq = 0.0;
    std::uint64_t count = 0;
    double peak = 0.0;
    float last_level = 0.0f;

    void on_quantum() {
        using winrt::Windows::Media::AudioBufferAccessMode;
        try {
            auto frame = output.GetFrame();
            auto buffer = frame.LockBuffer(AudioBufferAccessMode::Read);
            auto ref = buffer.CreateReference();
            uint8_t* data = nullptr;
            uint32_t cap = 0;
            if (FAILED(ref.as<IMemoryBufferByteAccessXll>()->GetBuffer(&data, &cap)))
                return;
            const float* f = reinterpret_cast<const float*>(data);
            const std::size_t n = cap / sizeof(float);
            double s2 = 0.0, pk = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double v = static_cast<double>(f[i]);
                s2 += v * v;
                pk = std::max(pk, std::fabs(v));
            }
            std::lock_guard<std::mutex> lk(mu);
            const std::size_t room =
                max_samples > samples.size() ? max_samples - samples.size() : 0;
            samples.insert(samples.end(), f, f + std::min(n, room));
            sum_sq += s2;
            count += n;
            peak = std::max(peak, pk);
            last_level = n ? static_cast<float>(std::sqrt(s2 / static_cast<double>(n))) : 0.0f;
        } catch (...) {
            // A throw here would cross the audio thread and end the process;
            // losing one quantum is the better failure.
        }
    }

    void close() {
        if (graph) {
            try {
                graph.Stop();
                if (subscribed)
                    graph.QuantumStarted(quantum);
                graph.Close();
            } catch (...) {
            }
        }
        subscribed = false;
        output = nullptr;
        input = nullptr;
        graph = nullptr;
    }
};

MicRecorder::MicRecorder() : impl_(std::make_unique<Impl>()) {}

MicRecorder::~MicRecorder() {
    impl_->close();
}

MicOpenResult MicRecorder::open(const std::string& device_id) {
    using namespace winrt::Windows::Media::Audio;
    using winrt::Windows::Devices::Enumeration::DeviceInformation;
    using winrt::Windows::Media::Capture::MediaCategory;
    using winrt::Windows::Media::Render::AudioRenderCategory;

    impl_->close();
    MicOpenResult r;
    AudioGraphSettings settings(AudioRenderCategory::Speech);
    const auto created = finish_within(AudioGraph::CreateAsync(settings), kMicCallLimit);
    if (!created) {
        r.graph_status = "Timeout";
        return r;
    }
    const auto& graph_result = *created;
    r.graph_status = graph_status_name(graph_result.Status());
    if (graph_result.Status() != AudioGraphCreationStatus::Success)
        return r;
    impl_->graph = graph_result.Graph();
    const auto props = impl_->graph.EncodingProperties();
    r.sample_rate = props.SampleRate();
    r.channels = props.ChannelCount();

    // The input node is where a microphone consent prompt would wait.
    std::optional<CreateAudioDeviceInputNodeResult> node;
    if (device_id.empty()) {
        node = finish_within(impl_->graph.CreateDeviceInputNodeAsync(MediaCategory::Speech),
                             kMicCallLimit);
    } else {
        const auto device = finish_within(
            DeviceInformation::CreateFromIdAsync(winrt::to_hstring(device_id)), kMicCallLimit);
        if (device)
            node = finish_within(
                impl_->graph.CreateDeviceInputNodeAsync(MediaCategory::Speech, props, *device),
                kMicCallLimit);
    }
    if (!node) {
        r.input_status = "Timeout";
        impl_->close();
        return r;
    }
    const auto& in_result = *node;
    r.input_status = input_status_name(in_result.Status());
    if (in_result.Status() != AudioDeviceNodeCreationStatus::Success) {
        impl_->close();
        return r;
    }
    impl_->input = in_result.DeviceInputNode();
    impl_->output = impl_->graph.CreateFrameOutputNode();
    impl_->input.AddOutgoingConnection(impl_->output);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->sample_rate = r.sample_rate;
        impl_->channels = r.channels;
        impl_->max_samples = static_cast<std::size_t>(audio::kAsrMaxSeconds * r.sample_rate) *
                             std::max<std::uint32_t>(r.channels, 1);
        impl_->samples.clear();
        impl_->samples.reserve(impl_->max_samples);
        impl_->sum_sq = 0.0;
        impl_->count = 0;
        impl_->peak = 0.0;
        impl_->last_level = 0.0f;
    }
    Impl* impl = impl_.get();
    impl_->quantum = impl_->graph.QuantumStarted(
        [impl](AudioGraph const&, winrt::Windows::Foundation::IInspectable const&) {
            impl->on_quantum();
        });
    impl_->subscribed = true;
    return r;
}

void MicRecorder::start() {
    if (impl_->graph)
        impl_->graph.Start();
}

void MicRecorder::stop() {
    if (impl_->graph)
        impl_->graph.Stop();
}

audio::Pcm MicRecorder::take() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    audio::Pcm pcm;
    pcm.sample_rate = static_cast<int>(impl_->sample_rate);
    pcm.channels = static_cast<int>(impl_->channels);
    pcm.samples = std::move(impl_->samples);
    impl_->samples.clear();
    return pcm;
}

std::uint64_t MicRecorder::samples() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->count;
}

double MicRecorder::rms() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->count ? std::sqrt(impl_->sum_sq / static_cast<double>(impl_->count)) : -1.0;
}

double MicRecorder::peak() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->count ? impl_->peak : -1.0;
}

float MicRecorder::level() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->last_level;
}

} // namespace xllama::bridge

#endif // XLLAMA_UWP
