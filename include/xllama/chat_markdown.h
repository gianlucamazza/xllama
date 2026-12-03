// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

// How the console chat view shows a reply (#851). Models write Markdown; the
// view used to print it raw (`**title**`, `---`, `*italic*`). A reply is parsed
// with md4c (vendor/md4c, CommonMark plus GitHub tables, strikethrough and task
// lists; raw HTML off) into display blocks the UWP view turns into XAML.
//
// The rendered subset is a default the owner can change: bold, italic,
// strikethrough, inline code, headings, rules, bullet/numbered/task lists,
// block quotes, fenced and indented code (verbatim, never reformatted) and
// tables. Nothing becomes an active element: a link shows its text and then its
// URL in parentheses, an image its alt text and URL, and raw HTML its source
// text. A line break in the reply stays a line break. A fence whose info word
// is markdown or md (any case), outside any other fence, is not code: small
// models fence a whole answer that way and nest a ```python block inside, so
// its content is parsed as Markdown and its closer is the bare fence left open
// once the inner fences pair up (not CommonMark's first bare fence).
//
// The LAN API never goes through this: it returns the model's text unchanged.
// WinRT-free; host-tested in tests/test_chat_markdown.cpp.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// Run style bits.
enum : std::uint8_t {
    kMdBold = 1,
    kMdItalic = 2,
    kMdCode = 4,
    kMdStrike = 8,
};

struct MdRun {
    std::string text; // UTF-8; "\n" is a line break
    std::uint8_t style = 0;
    bool operator==(const MdRun& o) const {
        return text == o.text && style == o.style;
    }
};

enum class MdBlockKind {
    Paragraph,
    Heading,  // level 1..6
    ListItem, // level = nesting depth from 1; marker "•", "3.", "☐" or "☑"
    Code,     // code = the text verbatim, lang = the fence's info word
    Rule,
    Table, // rows; the first is the header
};

struct MdBlock {
    MdBlockKind kind = MdBlockKind::Paragraph;
    int level = 0;
    int quote = 0; // block-quote depth
    std::string marker;
    std::vector<MdRun> runs;
    std::string code;
    std::string lang;
    std::vector<std::vector<std::string>> rows;
    bool operator==(const MdBlock& o) const {
        return kind == o.kind && level == o.level && quote == o.quote && marker == o.marker &&
               runs == o.runs && code == o.code && lang == o.lang && rows == o.rows;
    }
    bool operator!=(const MdBlock& o) const {
        return !(*this == o);
    }
};

// The display blocks of a finished reply.
std::vector<MdBlock> chat_markdown_blocks(std::string_view text);

// The text to parse for a reply that is still streaming, so markup never
// shows mid-token and then disappears. It closes a code fence the reply has
// opened, hides a delimiter run at the end that the next token decides
// (`*`, `**`, `` ` ``, `~~`, `_`) and a link still being typed (`[text` or
// `[text](part`), and closes the emphasis and code spans the open paragraph
// has started, innermost first. Applied to the finished reply it may differ
// only at its end; the view renders the finished reply with
// chat_markdown_blocks on the text itself.
std::string chat_markdown_streaming_view(std::string_view partial);

// What a reader sees, without styles: runs, code and table cells in order,
// blocks separated by "\n". For tests and logs.
std::string chat_markdown_visible_text(const std::vector<MdBlock>& blocks);

} // namespace xllama
