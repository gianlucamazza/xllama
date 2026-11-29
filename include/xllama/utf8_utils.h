// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

namespace xllama {

// ---------------------------------------------------------------------------
// UTF-8 <-> wide string conversions. Windows: UTF-16 through the Win32 API.
// Elsewhere wchar_t holds UTF-32. Invalid input becomes U+FFFD on both, as
// MultiByteToWideChar does without MB_ERR_INVALID_CHARS.
// ---------------------------------------------------------------------------

std::wstring utf8_to_wstring(const std::string& s);
std::string wstring_to_utf8(const std::wstring& w);

} // namespace xllama
