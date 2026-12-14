// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/model_recommendation.h"

#include "xllama/routing_policy.h"
#include "xllama/utf8_utils.h"

#include <cstdio>

namespace xllama {

std::uint64_t catalogue_entry_bytes(const ManifestEntry& e) {
    std::uint64_t total = 0;
    for (const ModelFile& f : e.files)
        total += f.approx_bytes;
    return total;
}

const ManifestEntry* recommended_chat_model(const std::vector<ManifestEntry>& entries) {
    for (const ManifestEntry& e : entries) {
        if (!e.recommended || e.kind == L"diffusion")
            continue;
        if (!role_is_chat(wstring_to_utf8(e.role)))
            continue;
        return &e;
    }
    return nullptr;
}

std::wstring format_download_size(std::uint64_t bytes) {
    if (bytes == 0)
        return {};
    char buf[32];
    if (bytes >= 1000000000ULL)
        std::snprintf(buf, sizeof buf, "~%.2f GB", static_cast<double>(bytes) / 1e9);
    else
        std::snprintf(buf, sizeof buf, "~%.0f MB", static_cast<double>(bytes) / 1e6);
    return utf8_to_wstring(buf);
}

std::wstring format_model_choice_label(const ManifestEntry& e, bool recommended,
                                       std::optional<std::uint64_t> on_disk_bytes) {
    static const std::wstring sep = L" · ";
    std::wstring out = e.display.empty() ? e.name : e.display;
    const std::wstring size = format_download_size(catalogue_entry_bytes(e));
    if (!size.empty())
        out += sep + size;
#ifndef XLLAMA_STORE_SKU
    if (e.measured.decode_tps > 0) {
        char buf[48];
        std::snprintf(buf, sizeof buf, "%.1f tok/s on Series S", e.measured.decode_tps);
        out += sep + utf8_to_wstring(buf);
    }
#endif // !XLLAMA_STORE_SKU
    if (on_disk_bytes) {
        out += sep + L"downloaded";
        if (size.empty() && *on_disk_bytes > 0)
            out += sep + format_download_size(*on_disk_bytes);
    }
    if (e.origin == ModelOrigin::Trained && !e.lora.empty())
        out += sep + L"LoRA adapter on " + e.base; // an adapter always names its base
    else if (e.origin == ModelOrigin::Trained)
        out += sep + (e.base.empty() ? std::wstring(L"trained on this console")
                                     : L"trained from " + e.base);
    if (recommended)
        out += sep + L"Recommended to start";
    else if (e.suggested_for == "balanced_chat")
        out += sep + L"Balanced chat";
    else if (e.suggested_for == "larger_chat")
        out += sep + L"Larger chat model";
    else if (e.suggested_for == "coding")
        out += sep + L"Coding";
    return out;
}

} // namespace xllama
