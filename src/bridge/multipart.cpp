// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/multipart.h"

#include <algorithm>
#include <cctype>

namespace xllama {

namespace {

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
        s.remove_suffix(1);
    return s;
}

bool fail(std::string* error, const char* why) {
    if (error)
        *error = why;
    return false;
}

// The value of parameter |key| in a header value such as
// "form-data; name=\"file\"; filename=\"a;b.wav\"": the key is matched
// case-insensitively, the value is a token or a quoted string (backslash
// escapes a character inside quotes). nullopt when absent or malformed.
std::optional<std::string> parameter(std::string_view header, std::string_view key) {
    std::size_t i = header.find(';');
    while (i != std::string_view::npos && i < header.size()) {
        ++i; // past ';'
        while (i < header.size() && (header[i] == ' ' || header[i] == '\t'))
            ++i;
        const std::size_t eq = header.find('=', i);
        if (eq == std::string_view::npos)
            return std::nullopt;
        const std::string name = lower(trim(header.substr(i, eq - i)));
        i = eq + 1;
        while (i < header.size() && (header[i] == ' ' || header[i] == '\t'))
            ++i;
        std::string value;
        if (i < header.size() && header[i] == '"') {
            ++i;
            bool closed = false;
            while (i < header.size()) {
                const char c = header[i++];
                if (c == '\\' && i < header.size()) {
                    value += header[i++];
                } else if (c == '"') {
                    closed = true;
                    break;
                } else {
                    value += c;
                }
            }
            if (!closed)
                return std::nullopt;
            i = header.find(';', i);
        } else {
            const std::size_t end = header.find(';', i);
            value = std::string(trim(header.substr(
                i, end == std::string_view::npos ? std::string_view::npos : end - i)));
            i = end;
        }
        if (name == key)
            return value;
    }
    return std::nullopt;
}

} // namespace

std::optional<std::string> multipart_boundary(std::string_view content_type, std::string* error) {
    const std::size_t semi = content_type.find(';');
    if (lower(trim(content_type.substr(0, semi))) != "multipart/form-data") {
        fail(error, "Content-Type must be multipart/form-data");
        return std::nullopt;
    }
    auto boundary = parameter(content_type, "boundary");
    if (!boundary || boundary->empty() || boundary->size() > 70) {
        fail(error, "multipart/form-data needs a boundary of 1 to 70 characters");
        return std::nullopt;
    }
    return boundary;
}

std::optional<std::vector<MultipartPart>>
parse_multipart(std::string_view body, std::string_view boundary, std::string* error) {
    const std::string delim = "--" + std::string(boundary);
    const std::string next_delim = "\r\n" + delim;
    std::vector<MultipartPart> parts;
    // The first delimiter starts the body (a preamble is not used by clients).
    if (body.substr(0, delim.size()) != delim) {
        fail(error, "multipart body does not start with its boundary");
        return std::nullopt;
    }
    std::size_t pos = delim.size();
    while (true) {
        if (body.substr(pos, 2) == "--")
            break; // the closing delimiter
        if (body.substr(pos, 2) != "\r\n") {
            fail(error, "malformed multipart boundary line");
            return std::nullopt;
        }
        pos += 2;
        const std::size_t head_end = body.find("\r\n\r\n", pos);
        if (head_end == std::string_view::npos) {
            fail(error, "multipart part without a header end");
            return std::nullopt;
        }
        MultipartPart part;
        bool disposition = false;
        std::size_t line = pos;
        while (line < head_end) {
            std::size_t eol = body.find("\r\n", line);
            if (eol == std::string_view::npos || eol > head_end)
                eol = head_end;
            const std::string_view field = body.substr(line, eol - line);
            line = eol + 2;
            const std::size_t colon = field.find(':');
            if (colon == std::string_view::npos || colon == 0) {
                fail(error, "malformed multipart part header");
                return std::nullopt;
            }
            const std::string key = lower(trim(field.substr(0, colon)));
            const std::string_view value = trim(field.substr(colon + 1));
            if (key == "content-disposition") {
                if (lower(trim(value.substr(0, value.find(';')))) != "form-data") {
                    fail(error, "multipart part is not form-data");
                    return std::nullopt;
                }
                auto name = parameter(value, "name");
                if (!name || name->empty()) {
                    fail(error, "multipart part without a name");
                    return std::nullopt;
                }
                part.name = *name;
                part.filename = parameter(value, "filename").value_or("");
                disposition = true;
            } else if (key == "content-type") {
                part.content_type = std::string(value);
            }
        }
        if (!disposition) {
            fail(error, "multipart part without Content-Disposition");
            return std::nullopt;
        }
        const std::size_t data_start = head_end + 4;
        const std::size_t data_end = body.find(next_delim, data_start);
        if (data_end == std::string_view::npos) {
            fail(error, "multipart part is not closed by its boundary");
            return std::nullopt;
        }
        part.data = body.substr(data_start, data_end - data_start);
        if (find_part(parts, part.name)) {
            fail(error, "multipart field sent twice");
            return std::nullopt;
        }
        if (parts.size() == kMultipartMaxParts) {
            fail(error, "too many multipart fields");
            return std::nullopt;
        }
        parts.push_back(std::move(part));
        pos = data_end + next_delim.size();
    }
    return parts;
}

const MultipartPart* find_part(const std::vector<MultipartPart>& parts, std::string_view name) {
    const auto it = std::find_if(parts.begin(), parts.end(),
                                 [&](const MultipartPart& p) { return p.name == name; });
    return it == parts.end() ? nullptr : &*it;
}

} // namespace xllama
