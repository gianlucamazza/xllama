// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// chat_markdown.h: how the console chat view shows a reply (#851).

#include "xllama/chat_markdown.h"

#include <doctest/doctest.h>

#include <string>
#include <vector>

using namespace xllama;

namespace {

std::string visible(std::string_view md) {
    return chat_markdown_visible_text(chat_markdown_blocks(md));
}

} // namespace

TEST_CASE("chat markdown: emphasis, code spans and strikethrough become styled runs") {
    const auto blocks = chat_markdown_blocks("Plain **bold** *italic* `code` ~~old~~ ***both***");
    REQUIRE(blocks.size() == 1);
    CHECK(blocks[0].kind == MdBlockKind::Paragraph);
    const std::vector<MdRun> want{
        {"Plain ", 0}, {"bold", kMdBold},
        {" ", 0},      {"italic", kMdItalic},
        {" ", 0},      {"code", kMdCode},
        {" ", 0},      {"old", kMdStrike},
        {" ", 0},      {"both", static_cast<std::uint8_t>(kMdBold | kMdItalic)}};
    CHECK(blocks[0].runs == want);
}

TEST_CASE("chat markdown: the issue's reply shows no markup characters") {
    // #851 acceptance: **title**, --- and *italic*.
    const auto blocks = chat_markdown_blocks("**Title**\n\n---\n\nSome *italic* text.");
    REQUIRE(blocks.size() == 3);
    CHECK(blocks[1].kind == MdBlockKind::Rule);
    const std::string seen = visible("**Title**\n\n---\n\nSome *italic* text.");
    CHECK(seen == "Title\n---\nSome italic text."); // the rule is a line, not text
    CHECK(chat_markdown_visible_text({blocks[0], blocks[2]}).find('*') == std::string::npos);
}

TEST_CASE("chat markdown: headings, quotes and line breaks") {
    const auto blocks = chat_markdown_blocks("# One\n### Three\n> quoted\n> line\n\nfirst\nsecond");
    REQUIRE(blocks.size() == 4);
    CHECK(blocks[0].kind == MdBlockKind::Heading);
    CHECK(blocks[0].level == 1);
    CHECK(blocks[1].level == 3);
    CHECK(blocks[2].quote == 1);
    CHECK(blocks[2].runs[0].text == "quoted\nline");
    // A line break in a reply stays a line break.
    CHECK(blocks[3].runs[0].text == "first\nsecond");
}

TEST_CASE("chat markdown: bullet, numbered, nested and task lists") {
    const auto blocks =
        chat_markdown_blocks("- a\n  - nested\n- b\n\n3. three\n4. four\n\n- [ ] todo\n- [x] done");
    REQUIRE(blocks.size() == 7);
    CHECK(blocks[0].marker == "\xE2\x80\xA2");
    CHECK(blocks[0].level == 1);
    CHECK(blocks[1].level == 2);
    CHECK(blocks[1].runs[0].text == "nested");
    CHECK(blocks[3].marker == "3.");
    CHECK(blocks[4].marker == "4.");
    CHECK(blocks[5].marker == "\xE2\x98\x90");
    CHECK(blocks[6].marker == "\xE2\x98\x91");
    CHECK(blocks[6].runs[0].text == "done");
}

TEST_CASE("chat markdown: a code fence is kept verbatim, with its language") {
    const std::string md = "```cpp\nint *p = **q; // `x`\n  indented\n```\nafter";
    const auto blocks = chat_markdown_blocks(md);
    REQUIRE(blocks.size() == 2);
    CHECK(blocks[0].kind == MdBlockKind::Code);
    CHECK(blocks[0].lang == "cpp");
    CHECK(blocks[0].code == "int *p = **q; // `x`\n  indented");
    CHECK(blocks[1].runs[0].text == "after");
}

TEST_CASE("chat markdown: an unbalanced or spaced asterisk stays text") {
    CHECK(visible("2 * 3 = 6") == "2 * 3 = 6");
    CHECK(visible("a *b") == "a *b");
    CHECK(visible("snake_case_name") == "snake_case_name");
}

TEST_CASE("chat markdown: links, images and HTML are shown as text, never active") {
    CHECK(visible("see [the docs](https://x.example/d)") == "see the docs (https://x.example/d)");
    CHECK(visible("<https://x.example>") == "https://x.example");
    CHECK(visible("[https://x.example](https://x.example)") == "https://x.example");
    CHECK(visible("![a robot](robot.png)") == "a robot (robot.png)");
    CHECK(visible("<b>bold</b> <script>x()</script>") == "<b>bold</b> <script>x()</script>");
}

TEST_CASE("chat markdown: tables keep their cells; entities are decoded") {
    const auto blocks = chat_markdown_blocks("| a | **b** |\n|---|---|\n| 1 | 2 |");
    REQUIRE(blocks.size() == 1);
    CHECK(blocks[0].kind == MdBlockKind::Table);
    CHECK(blocks[0].rows == std::vector<std::vector<std::string>>{{"a", "b"}, {"1", "2"}});
    CHECK(visible("a &amp; b &#x263A; &bogus;") == "a & b \xE2\x98\xBA &bogus;");
}

namespace {

// Every prefix a stream can show, at code point boundaries.
std::vector<std::string> prefixes(const std::string& s) {
    std::vector<std::string> out;
    for (std::size_t i = 1; i <= s.size(); ++i)
        if (i == s.size() || (static_cast<unsigned char>(s[i]) & 0xC0) != 0x80)
            out.push_back(s.substr(0, i));
    return out;
}

bool shows_markup(const std::string& seen) {
    for (const char* m : {"*", "`", "~~", "[", "](", "_"})
        if (seen.find(m) != std::string::npos)
            return true;
    return false;
}

} // namespace

TEST_CASE("chat markdown: a streamed reply never shows markup mid-token") {
    const std::vector<std::string> replies = {
        "Here is **bold text** and *some italic* words.",
        "Use `std::vector` with ***strong emphasis*** and ~~gone~~ please.",
        "## Steps\n\n1. **First** step\n2. *Second* step\n\n- [docs](https://x.example) here",
        "Intro\n\n```python\nprint('**x**')\n```\n\nDone with __underline__ and _em_.",
        "> **Note:** quoted *advice*\n\nEnd.",
    };
    for (const std::string& reply : replies) {
        CAPTURE(reply);
        for (const std::string& part : prefixes(reply)) {
            CAPTURE(part);
            const std::string view = chat_markdown_streaming_view(part);
            const auto blocks = chat_markdown_blocks(view);
            std::string seen;
            for (const MdBlock& b : blocks)
                if (b.kind != MdBlockKind::Code) // a code block is verbatim by design
                    seen += chat_markdown_visible_text({b}) + "\n";
            CHECK_FALSE(shows_markup(seen));
        }
        // The finished reply renders as the plain parse does.
        CHECK(chat_markdown_blocks(chat_markdown_streaming_view(reply)) ==
              chat_markdown_blocks(reply));
    }
}

TEST_CASE("chat markdown: the streaming view closes an open fence and keeps it verbatim") {
    const std::string view = chat_markdown_streaming_view("Text\n\n```js\nlet a = '*';");
    const auto blocks = chat_markdown_blocks(view);
    REQUIRE(blocks.size() == 2);
    CHECK(blocks[1].kind == MdBlockKind::Code);
    CHECK(blocks[1].code == "let a = '*';");
    // A literal asterisk in plain text does not get closed into italics.
    CHECK(chat_markdown_visible_text(chat_markdown_blocks(chat_markdown_streaming_view("2 * 3"))) ==
          "2 * 3");
}
