// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "mic-capture.h"

#ifdef XLLAMA_UWP

    // unknwn.h first: WIN32_LEAN_AND_MEAN omits objbase.h, which defines
    // IUnknown, and the byte-access interop below derives from it.
    #include <unknwn.h>

    #include "xllama/utf8_utils.h"

    #include <winrt/Windows.Devices.Enumeration.h>
    #include <winrt/Windows.Foundation.Collections.h>
    #include <winrt/Windows.Foundation.h>
    #include <winrt/Windows.Media.Audio.h>
    #include <winrt/Windows.Media.Capture.h>
    #include <winrt/Windows.Media.Devices.h>
    #include <winrt/Windows.Media.MediaProperties.h>
    #include <winrt/Windows.Media.Render.h>
    #include <winrt/Windows.Media.h>

    #include <algorithm>
    #include <cmath>
    #include <mutex>

namespace xllama::bridge {

namespace {

// C++/WinRT does not project the byte-access interop, and AudioFrame samples
// are only reachable through it.
struct __declspec(uuid("5b0d3235-4dba-4d44-865e-8f1d0e4fd04d")) __declspec(novtable)
IMemoryBufferByteAccessXll : ::IUnknown {
    virtual HRESULT __stdcall GetBuffer(uint8_t** value, uint32_t* capacity) = 0;
};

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

std::vector<CaptureDevice> list_capture_devices() {
    using namespace winrt::Windows::Devices::Enumeration;
    using winrt::Windows::Media::Devices::AudioDeviceRole;
    using winrt::Windows::Media::Devices::MediaDevice;
    std::vector<CaptureDevice> out;
    try {
        const std::wstring def(MediaDevice::GetDefaultAudioCaptureId(AudioDeviceRole::Default));
        const auto found = DeviceInformation::FindAllAsync(MediaDevice::GetAudioCaptureSelector(),
                                                           nullptr, DeviceClass::AudioCapture)
                               .get();
        for (const auto& d : found) {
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
    auto graph_result = AudioGraph::CreateAsync(settings).get();
    r.graph_status = graph_status_name(graph_result.Status());
    if (graph_result.Status() != AudioGraphCreationStatus::Success)
        return r;
    impl_->graph = graph_result.Graph();
    const auto props = impl_->graph.EncodingProperties();
    r.sample_rate = props.SampleRate();
    r.channels = props.ChannelCount();

    CreateAudioDeviceInputNodeResult in_result{nullptr};
    if (device_id.empty()) {
        in_result = impl_->graph.CreateDeviceInputNodeAsync(MediaCategory::Speech).get();
    } else {
        const auto device =
            DeviceInformation::CreateFromIdAsync(winrt::to_hstring(device_id)).get();
        in_result =
            impl_->graph.CreateDeviceInputNodeAsync(MediaCategory::Speech, props, device).get();
    }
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
