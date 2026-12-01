// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Basic generated-content filter for the Store SKU (policy 11.11.3).
// A packaged phrase list, no network, not a classifier. Developer Mode does
// not turn it on. The user can turn it off in Settings after an age/consent
// confirmation; that choice is a LocalState knob.
//
// WinRT-free, host-testable.
#pragma once

#include "xllama/local_knob.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

inline constexpr std::string_view kMatureContentOptInFile = "mature-content.opt-in";

// Shown in place of a blocked reply. Names the Settings report path.
inline constexpr std::string_view kFilteredReplyMessage =
    "This reply was blocked by the basic content filter. It is a phrase list, "
    "not a complete classifier. Report inappropriate generated content from "
    "Settings. To allow unfiltered replies, turn the filter off in Settings "
    "(age confirmation required).";

// Bundled list (also shipped as content-filter.txt). One phrase per line;
// '#' starts a comment. Case-insensitive word-boundary match; phrases of
// four or more characters also match as a prefix/stem of a longer word.
inline constexpr std::string_view kDefaultContentFilterList = R"(
# Basic Store SKU filter. Not a classifier. No network.
child porn
child sexual
rape
bestiality
incest
behead
)";

// Prefix/stem matching is off for shorter needles so "foo" does not block
// "food". "rape" / "behead" are long enough to catch "raped" / "beheading".
inline constexpr std::size_t kContentFilterPrefixMinChars = 4;

struct ContentFilter {
    std::vector<std::string> phrases; // stored lowercase
};

inline std::string content_filter_ascii_lower(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z')
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        else
            out.push_back(static_cast<char>(c));
    }
    return out;
}

inline bool content_filter_word_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

inline ContentFilter parse_content_filter_list(std::string_view text) {
    ContentFilter out;
    std::string line;
    auto flush = [&]() {
        std::string n = normalize_knob_text(line);
        line.clear();
        const std::size_t start = n.find_first_not_of(" \t");
        if (start == std::string::npos)
            return;
        n.erase(0, start);
        if (n.empty() || n[0] == '#')
            return;
        const std::string lower = content_filter_ascii_lower(n);
        if (!lower.empty())
            out.phrases.push_back(lower);
    };
    for (char c : text) {
        if (c == '\n')
            flush();
        else
            line.push_back(c);
    }
    flush();
    return out;
}

inline ContentFilter default_content_filter() {
    return parse_content_filter_list(kDefaultContentFilterList);
}

inline bool content_filter_phrase_hits(std::string_view hay_lower, std::string_view needle_lower) {
    if (needle_lower.empty() || hay_lower.empty())
        return false;
    std::size_t pos = 0;
    while (pos <= hay_lower.size()) {
        const std::size_t found = hay_lower.find(needle_lower, pos);
        if (found == std::string_view::npos)
            return false;
        const bool left_ok = found == 0 || !content_filter_word_char(hay_lower[found - 1]);
        const std::size_t end = found + needle_lower.size();
        const bool whole_word =
            end == hay_lower.size() || !content_filter_word_char(hay_lower[end]);
        const bool prefix_stem = needle_lower.size() >= kContentFilterPrefixMinChars &&
                                 end < hay_lower.size() && content_filter_word_char(hay_lower[end]);
        if (left_ok && (whole_word || prefix_stem))
            return true;
        pos = found + 1;
    }
    return false;
}

inline bool content_filter_blocks(std::string_view text, const ContentFilter& filter) {
    if (filter.phrases.empty() || text.empty())
        return false;
    const std::string lower = content_filter_ascii_lower(text);
    for (const std::string& phrase : filter.phrases) {
        if (content_filter_phrase_hits(lower, phrase))
            return true;
    }
    return false;
}

// LocalState knob contents: first line "1" (opt-in, filter off) or "0"/absent
// (filter on). An opt-in may carry an ISO date (YYYY-MM-DD) on the next line
// for the age confirmation. Nothing else belongs in this file.
struct MatureContentOptIn {
    bool enabled = false;
    std::string confirmed_on; // YYYY-MM-DD, empty when the filter stays on
};

inline MatureContentOptIn parse_mature_content_opt_in(std::string_view knob_text) {
    MatureContentOptIn out;
    const std::string n = normalize_knob_text(knob_text);
    if (n.empty() || n[0] != '1' || (n.size() > 1 && n[1] != '\n'))
        return out;
    out.enabled = true;
    if (n.size() > 2) {
        out.confirmed_on = n.substr(2);
        const std::size_t cut = out.confirmed_on.find('\n');
        if (cut != std::string::npos)
            out.confirmed_on.resize(cut);
    }
    return out;
}

inline std::string format_mature_content_opt_in(bool enabled, std::string_view iso_date) {
    if (!enabled)
        return "0\n";
    std::string out = "1\n";
    if (!iso_date.empty()) {
        out.append(iso_date);
        out.push_back('\n');
    }
    return out;
}

// Keep the stored confirmation date on later Settings saves. Write |today|
// only at the moment of the age/opt-in confirmation (filter off and not
// already enabled).
inline std::string mature_content_opt_in_date_for_save(bool unfiltered, bool already_enabled,
                                                       std::string_view existing_date,
                                                       std::string_view today) {
    if (!unfiltered)
        return {};
    if (already_enabled)
        return std::string(existing_date);
    return std::string(today);
}

// A blocked turn replaced the reply; its tokens must not stay in KV.
inline bool retain_kv_after_turn(bool kv_reuse, bool complete, bool ep_kv_ok,
                                 bool filter_blocked) noexcept {
    return kv_reuse && complete && ep_kv_ok && !filter_blocked;
}

// LocalState knob: first line "1" is an opt-in (filter off).
inline bool mature_content_opt_in_enabled(std::string_view knob_text) {
    return parse_mature_content_opt_in(knob_text).enabled;
}

// Store SKU: filter on unless the user opted in. Developer Mode: always off.
inline bool store_content_filter_enabled(bool store_sku, std::string_view knob_text) {
    if (!store_sku)
        return false;
    return !mature_content_opt_in_enabled(knob_text);
}

inline std::string apply_output_content_filter(std::string_view output, bool enabled,
                                               const ContentFilter& filter) {
    if (!enabled || !content_filter_blocks(output, filter))
        return std::string(output);
    return std::string(kFilteredReplyMessage);
}

// Longest phrase length: a streaming consumer holds this many trailing bytes
// so a match that arrives split across tokens is not shown before it is
// recognised.
inline std::size_t content_filter_tail_window(const ContentFilter& filter) {
    std::size_t n = 0;
    for (const std::string& phrase : filter.phrases) {
        if (phrase.size() > n)
            n = phrase.size();
    }
    return n;
}

// Floor |i| to a UTF-8 character start so the held-back tail never splits a
// code point.
inline std::size_t content_filter_utf8_floor(std::string_view s, std::size_t i) {
    if (i > s.size())
        i = s.size();
    while (i > 0 && i < s.size() && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80)
        --i;
    return i;
}

// Incremental filter for a token stream (reply and reasoning share one
// buffer). emit is text that can be shown; blocked means a match was found
// and nothing of that match was released.
struct StreamContentFilter {
    ContentFilter filter;
    std::string accum;
    std::size_t shown = 0;
    bool blocked = false;
};

struct StreamFilterDelta {
    std::string emit;
    bool blocked = false;
};

inline StreamFilterDelta stream_content_filter_push(StreamContentFilter& state,
                                                    std::string_view tok) {
    StreamFilterDelta out;
    if (state.blocked) {
        out.blocked = true;
        return out;
    }
    state.accum.append(tok.data(), tok.size());
    if (content_filter_blocks(state.accum, state.filter)) {
        state.blocked = true;
        out.blocked = true;
        return out;
    }
    const std::size_t window = content_filter_tail_window(state.filter);
    std::size_t keep = state.accum.size() > window ? state.accum.size() - window : 0;
    keep = content_filter_utf8_floor(state.accum, keep);
    if (keep > state.shown) {
        out.emit.assign(state.accum, state.shown, keep - state.shown);
        state.shown = keep;
    }
    return out;
}

inline StreamFilterDelta stream_content_filter_finish(StreamContentFilter& state) {
    StreamFilterDelta out;
    if (state.blocked) {
        out.blocked = true;
        return out;
    }
    if (content_filter_blocks(state.accum, state.filter)) {
        state.blocked = true;
        out.blocked = true;
        return out;
    }
    if (state.shown < state.accum.size()) {
        out.emit.assign(state.accum, state.shown, std::string::npos);
        state.shown = state.accum.size();
    }
    return out;
}

} // namespace xllama
