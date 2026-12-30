// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <string_view>

namespace xllama {

// ---------------------------------------------------------------------------
// UTF-8 <-> wide string conversions. Windows: UTF-16 through the Win32 API.
// Elsewhere wchar_t holds UTF-32. Invalid input becomes U+FFFD on both, as
// MultiByteToWideChar does without MB_ERR_INVALID_CHARS.
// ---------------------------------------------------------------------------

std::wstring utf8_to_wstring(const std::string& s);
std::string wstring_to_utf8(const std::wstring& w);

// The text ends inside a UTF-8 sequence: a lead byte whose continuation bytes
// have not all arrived.
inline bool ends_in_partial_utf8(std::string_view text) {
    std::size_t n = 0; // continuation bytes at the end
    for (auto it = text.rbegin(); it != text.rend() && n < 4; ++it) {
        const auto c = static_cast<unsigned char>(*it);
        if ((c & 0xC0) == 0x80) {
            ++n;
            continue;
        }
        std::size_t need = 0;
        if ((c & 0xE0) == 0xC0)
            need = 1;
        else if ((c & 0xF0) == 0xE0)
            need = 2;
        else if ((c & 0xF8) == 0xF0)
            need = 3;
        return n < need;
    }
    return false;
}

} // namespace xllama
