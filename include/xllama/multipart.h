// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// multipart/form-data (RFC 7578) for the LAN API's upload routes
// (POST /v1/audio/transcriptions). WinRT-free so the host suite tests it; the
// transport hands it the body it already framed (http_framing.h).
//
// Strict on structure, because the body is untrusted: a boundary from the
// Content-Type, every part opened by "--boundary" CRLF and closed by the
// final "--boundary--", a Content-Disposition of form-data with a quoted
// name on every part, and no field name twice. The parts point into the body
// (no copy), so the body must outlive them.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

inline constexpr std::size_t kMultipartMaxParts = 16;

struct MultipartPart {
    std::string name;
    std::string filename;     // empty for a plain field
    std::string content_type; // empty when the part sends none
    std::string_view data;
};

// The boundary of a "multipart/form-data; boundary=..." Content-Type, quoted
// or not. nullopt with |error| set for another media type or a missing,
// empty or over-long (> 70 characters, RFC 2046) boundary.
std::optional<std::string> multipart_boundary(std::string_view content_type,
                                              std::string* error = nullptr);

// The parts of |body|, in order. nullopt with |error| set when the body does
// not follow the rules above.
std::optional<std::vector<MultipartPart>>
parse_multipart(std::string_view body, std::string_view boundary, std::string* error = nullptr);

// The part named |name|, or nullptr.
const MultipartPart* find_part(const std::vector<MultipartPart>& parts, std::string_view name);

} // namespace xllama
