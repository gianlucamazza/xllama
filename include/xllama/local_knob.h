// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// LocalState operator files: the one place that reads, writes and parses them.
//
// Knobs (`gguf_gpu_layers.txt`, `d3d12-rope.txt`, `diffuse-steps.txt`, …),
// headless inputs (`prompt.txt`, `model.txt`) and job progress files used to
// be read by nine copies with different trim rules and `atoi`, which turned
// "auto" or "6 threads" into 0 or 6. 0 is a real setting for some knobs
// (gguf_gpu_layers.txt = all layers on the CPU), so a typo silently changed
// placement. Knob, input and job-status files now go through these helpers
// on every surface. settings.json (MainPage's own serializer) is an output with
// its own writer.
//
// Probe receipts (a result file plus its `.done` completion marker) are written
// here too: the sequence "open, write, close, then write the marker" was copied
// by hand at every probe, each copy with its own answer to a failed body. A
// receipt whose rows must reach the disk as they are measured (ramceil,
// gpugemv) keeps its own stream for the body and takes only the marker from
// here.
//
// Contract:
//  - A name is a path relative to LocalState (UTF-8, may contain `\\`
//    subdirectories); on Linux it resolves relative to the working directory
//    (resolve_local_path), which is what host tests use.
//  - Text is read as bytes, CRLF becomes LF, and trailing spaces and line
//    ends are dropped. Leading whitespace and interior text are kept.
//  - An integer knob is a whole decimal integer with optional surrounding
//    whitespace, or it is absent; anything else is the documented fallback.
#pragma once

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace xllama {

// A whole decimal integer ([+-]digits) with optional surrounding whitespace,
// in the range of long long; anything else is nullopt.
inline std::optional<long long> parse_knob_i64(std::string_view text) {
    constexpr std::string_view kSpace = " \t\r\n";
    const std::size_t first = text.find_first_not_of(kSpace);
    if (first == std::string_view::npos)
        return std::nullopt;
    const std::size_t last = text.find_last_not_of(kSpace);
    const std::string s(text.substr(first, last - first + 1));
    // strtoll accepts leading whitespace and a "0x" prefix only with base 0;
    // base 10 plus the end check below leaves exactly [+-]digits.
    const char c0 = s[0];
    if (!(c0 == '+' || c0 == '-' || (c0 >= '0' && c0 <= '9')))
        return std::nullopt;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE)
        return std::nullopt;
    return v;
}

// parse_knob_i64 limited to int.
inline std::optional<int> parse_knob_int(std::string_view text) {
    const std::optional<long long> v = parse_knob_i64(text);
    if (!v || *v < INT_MIN || *v > INT_MAX)
        return std::nullopt;
    return static_cast<int>(*v);
}

inline int parse_knob_int_or(std::string_view text, int fallback) {
    return parse_knob_int(text).value_or(fallback);
}

// The text normalisation read_local_file applies to raw file bytes.
inline std::string normalize_knob_text(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\r' && i + 1 < raw.size() && raw[i + 1] == '\n')
            continue;
        out.push_back(raw[i]);
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' '))
        out.pop_back();
    return out;
}

// Contents of LocalState/|name|, normalised; nullopt when it cannot be opened.
std::optional<std::string> read_local_file(const std::string& name);

// Raw bytes of LocalState/|name| (a WAV clip): no normalisation, which would
// corrupt PCM. nullopt when it cannot be opened or a read fails.
std::optional<std::string> read_local_bytes(const std::string& name);

// read_local_file, with an absent file as "".
std::string read_local_text(const std::string& name);

// read_local_text, with an absent or empty file as |fallback|.
std::string read_local_text_or(const std::string& name, const std::string& fallback);

// Replace LocalState/|name| with |bytes| exactly (no normalisation). False when
// the file cannot be created or fully written.
bool write_local_text(const std::string& name, std::string_view bytes);

// |text| with each LF written as CR LF: the bytes text-mode stdio put on the
// console's disk. The probe receipts that were written that way keep their
// line ends through this; like the CRT it does not look at what precedes an LF.
inline std::string crlf_line_ends(std::string_view text) {
    std::string out;
    out.reserve(text.size() + text.size() / 16);
    for (const char c : text) {
        if (c == '\n')
            out.push_back('\r');
        out.push_back(c);
    }
    return out;
}

// A receipt is a result file plus a completion marker beside it. The console
// drivers wait for the marker and then fetch the body
// (scripts/console-headless-run.sh), so the marker must be the last thing
// written and must never stand beside a body that is not this run's.
inline std::string receipt_marker_name(const std::string& name) {
    return name + ".done";
}

// When write_local_receipt writes the marker.
enum class ReceiptMarker {
    AfterBody, // only after the body was written completely
    Always,    // also after a failed body: for a probe whose driver must not
               // wait out its timeout, and reads a missing marker as "the process died"
};

// Write LocalState/|name| and then LocalState/|name|.done, both as exact bytes.
// The marker of an earlier run is removed first, so a failed body leaves none
// (AfterBody) or this run's (Always). True when both files were written
// completely.
bool write_local_receipt(const std::string& name, std::string_view body, std::string_view marker,
                         ReceiptMarker when = ReceiptMarker::AfterBody);

// Write only LocalState/|name|.done, for a body that is streamed row by row by
// its own writer (a probe that may be killed mid-run keeps the rows it flushed).
bool write_local_marker(const std::string& name, std::string_view marker);

// Integer knob: |fallback| when absent or unparsable.
int read_local_int(const std::string& name, int fallback);

// Integer knob bounded to [lo, hi]: |fallback| when absent, unparsable or
// outside the range.
int read_local_int_in(const std::string& name, int fallback, int lo, int hi);

} // namespace xllama
