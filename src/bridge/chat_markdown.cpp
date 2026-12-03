// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/chat_markdown.h"

#include "md4c.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace xllama {
namespace {

constexpr unsigned kParseFlags = MD_FLAG_NOHTML | MD_FLAG_TABLES | MD_FLAG_STRIKETHROUGH |
                                 MD_FLAG_TASKLISTS | MD_FLAG_HARD_SOFT_BREAKS;

void append_utf8(std::string& out, unsigned long cp) {
    if (cp == 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
        cp = 0xFFFD;
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// An entity as the reader means it; one this does not know stays as written.
std::string decode_entity(std::string_view e) {
    static const struct {
        const char* name;
        const char* text;
    } kNamed[] = {{"&amp;", "&"},
                  {"&lt;", "<"},
                  {"&gt;", ">"},
                  {"&quot;", "\""},
                  {"&apos;", "'"},
                  {"&nbsp;", "\xC2\xA0"},
                  {"&copy;", "\xC2\xA9"},
                  {"&mdash;", "\xE2\x80\x94"},
                  {"&ndash;", "\xE2\x80\x93"}};
    for (const auto& n : kNamed)
        if (e == n.name)
            return n.text;
    if (e.size() > 3 && e[1] == '#') {
        const bool hex = e[2] == 'x' || e[2] == 'X';
        const std::string digits(e.substr(hex ? 3 : 2, e.size() - (hex ? 4 : 3)));
        char* end = nullptr;
        const unsigned long cp = std::strtoul(digits.c_str(), &end, hex ? 16 : 10);
        if (!digits.empty() && end && *end == '\0') {
            std::string out;
            append_utf8(out, cp);
            return out;
        }
    }
    return std::string(e);
}

std::string attribute_text(const MD_ATTRIBUTE& a) {
    return a.text ? std::string(a.text, a.size) : std::string();
}

struct Builder {
    std::vector<MdBlock> blocks;
    int current = -1; // index of the block receiving text, or -1
    int quote = 0;
    struct List {
        bool ordered = false;
        unsigned next = 1;
    };
    std::vector<List> lists;
    bool in_item = false; // inside an LI whose own block may still take a paragraph
    std::vector<std::uint8_t> styles{0};
    struct Link {
        std::string target;
        bool autolink = false;
        std::string text;
    };
    std::vector<Link> links;
    bool in_cell = false;

    MdBlock& open(MdBlockKind kind) {
        MdBlock b;
        b.kind = kind;
        b.quote = quote;
        blocks.push_back(std::move(b));
        current = static_cast<int>(blocks.size()) - 1;
        return blocks.back();
    }

    MdBlock& target() {
        if (current < 0) {
            MdBlock& b = open(MdBlockKind::Paragraph);
            b.level = static_cast<int>(lists.size());
        }
        return blocks[static_cast<std::size_t>(current)];
    }

    void add(const std::string& text) {
        if (text.empty())
            return;
        for (Link& l : links)
            l.text += text;
        MdBlock& b = target();
        if (b.kind == MdBlockKind::Code) {
            b.code += text;
            return;
        }
        if (b.kind == MdBlockKind::Table) {
            if (in_cell && !b.rows.empty() && !b.rows.back().empty())
                b.rows.back().back() += text == "\n" ? std::string(" ") : text;
            return;
        }
        const std::uint8_t style = styles.back();
        if (!b.runs.empty() && b.runs.back().style == style)
            b.runs.back().text += text;
        else
            b.runs.push_back(MdRun{text, style});
    }
};

int enter_block(MD_BLOCKTYPE type, void* detail, void* user) {
    Builder& b = *static_cast<Builder*>(user);
    switch (type) {
    case MD_BLOCK_QUOTE:
        ++b.quote;
        b.current = -1;
        break;
    case MD_BLOCK_UL:
        b.lists.push_back({false, 1});
        b.current = -1;
        break;
    case MD_BLOCK_OL:
        b.lists.push_back({true, static_cast<const MD_BLOCK_OL_DETAIL*>(detail)->start});
        b.current = -1;
        break;
    case MD_BLOCK_LI: {
        const auto* li = static_cast<const MD_BLOCK_LI_DETAIL*>(detail);
        MdBlock& item = b.open(MdBlockKind::ListItem);
        item.level = static_cast<int>(b.lists.size());
        if (li->is_task)
            item.marker = (li->task_mark == 'x' || li->task_mark == 'X') ? "\xE2\x98\x91"  // ☑
                                                                         : "\xE2\x98\x90"; // ☐
        else if (!b.lists.empty() && b.lists.back().ordered)
            item.marker = std::to_string(b.lists.back().next++) + ".";
        else
            item.marker = "\xE2\x80\xA2"; // •
        b.in_item = true;
        break;
    }
    case MD_BLOCK_HR:
        b.open(MdBlockKind::Rule);
        b.current = -1;
        break;
    case MD_BLOCK_H:
        b.open(MdBlockKind::Heading).level =
            static_cast<int>(static_cast<const MD_BLOCK_H_DETAIL*>(detail)->level);
        break;
    case MD_BLOCK_CODE: {
        MdBlock& code = b.open(MdBlockKind::Code);
        code.lang = attribute_text(static_cast<const MD_BLOCK_CODE_DETAIL*>(detail)->lang);
        code.level = static_cast<int>(b.lists.size());
        break;
    }
    case MD_BLOCK_P:
        // A list item's first paragraph is the item itself.
        if (b.in_item && b.current >= 0 &&
            b.blocks[static_cast<std::size_t>(b.current)].kind == MdBlockKind::ListItem &&
            b.blocks[static_cast<std::size_t>(b.current)].runs.empty())
            break;
        b.open(MdBlockKind::Paragraph).level = static_cast<int>(b.lists.size());
        break;
    case MD_BLOCK_TABLE:
        b.open(MdBlockKind::Table);
        break;
    case MD_BLOCK_TR:
        if (b.current >= 0)
            b.blocks[static_cast<std::size_t>(b.current)].rows.emplace_back();
        break;
    case MD_BLOCK_TH:
    case MD_BLOCK_TD:
        if (b.current >= 0 && !b.blocks[static_cast<std::size_t>(b.current)].rows.empty())
            b.blocks[static_cast<std::size_t>(b.current)].rows.back().emplace_back();
        b.in_cell = true;
        break;
    default: // DOC, THEAD, TBODY, HTML (off), extensions not enabled
        break;
    }
    return 0;
}

int leave_block(MD_BLOCKTYPE type, void*, void* user) {
    Builder& b = *static_cast<Builder*>(user);
    switch (type) {
    case MD_BLOCK_QUOTE:
        --b.quote;
        b.current = -1;
        break;
    case MD_BLOCK_UL:
    case MD_BLOCK_OL:
        if (!b.lists.empty())
            b.lists.pop_back();
        b.current = -1;
        break;
    case MD_BLOCK_LI:
        b.in_item = false;
        b.current = -1;
        break;
    case MD_BLOCK_CODE:
        if (b.current >= 0) {
            std::string& code = b.blocks[static_cast<std::size_t>(b.current)].code;
            if (!code.empty() && code.back() == '\n')
                code.pop_back();
        }
        b.current = -1;
        break;
    case MD_BLOCK_H:
    case MD_BLOCK_P:
    case MD_BLOCK_TABLE:
        b.in_item = false;
        b.current = -1;
        break;
    case MD_BLOCK_TH:
    case MD_BLOCK_TD:
        b.in_cell = false;
        break;
    default:
        break;
    }
    return 0;
}

int enter_span(MD_SPANTYPE type, void* detail, void* user) {
    Builder& b = *static_cast<Builder*>(user);
    std::uint8_t style = b.styles.back();
    switch (type) {
    case MD_SPAN_EM:
        style |= kMdItalic;
        break;
    case MD_SPAN_STRONG:
        style |= kMdBold;
        break;
    case MD_SPAN_CODE:
        style |= kMdCode;
        break;
    case MD_SPAN_DEL:
        style |= kMdStrike;
        break;
    case MD_SPAN_A: {
        const auto* a = static_cast<const MD_SPAN_A_DETAIL*>(detail);
        b.links.push_back({attribute_text(a->href), a->is_autolink != 0, {}});
        break;
    }
    case MD_SPAN_IMG:
        b.links.push_back(
            {attribute_text(static_cast<const MD_SPAN_IMG_DETAIL*>(detail)->src), false, {}});
        break;
    default:
        break;
    }
    b.styles.push_back(style);
    return 0;
}

int leave_span(MD_SPANTYPE type, void*, void* user) {
    Builder& b = *static_cast<Builder*>(user);
    if (b.styles.size() > 1)
        b.styles.pop_back();
    if ((type == MD_SPAN_A || type == MD_SPAN_IMG) && !b.links.empty()) {
        Builder::Link link = std::move(b.links.back());
        b.links.pop_back();
        // Shown, never followed: the target goes after the text as plain text.
        if (!link.autolink && !link.target.empty() && link.target != link.text)
            b.add(" (" + link.target + ")");
    }
    return 0;
}

int on_text(MD_TEXTTYPE type, const MD_CHAR* text, MD_SIZE size, void* user) {
    Builder& b = *static_cast<Builder*>(user);
    switch (type) {
    case MD_TEXT_NULLCHAR:
        b.add("\xEF\xBF\xBD");
        break;
    case MD_TEXT_BR:
    case MD_TEXT_SOFTBR:
        b.add("\n");
        break;
    case MD_TEXT_ENTITY:
        b.add(decode_entity(std::string_view(text, size)));
        break;
    default:
        b.add(std::string(text, size));
        break;
    }
    return 0;
}

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool is_word(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) != 0 ||
           (static_cast<unsigned char>(c) & 0x80) != 0;
}

// A code fence line (CommonMark: up to 3 spaces, then 3 or more ` or ~; a
// backtick fence's info string holds no backtick). |line| has no "\n".
struct Fence {
    char ch = 0;
    std::size_t len = 0;
    std::string_view info; // trimmed
    bool bare() const {
        return info.empty();
    }
};

bool parse_fence(std::string_view line, Fence& f) {
    std::size_t i = 0;
    while (i < line.size() && i < 3 && line[i] == ' ')
        ++i;
    if (i >= line.size() || (line[i] != '`' && line[i] != '~'))
        return false;
    const char c = line[i];
    std::size_t n = 0;
    while (i + n < line.size() && line[i + n] == c)
        ++n;
    if (n < 3)
        return false;
    std::string_view info = line.substr(i + n);
    if (c == '`' && info.find('`') != std::string_view::npos)
        return false;
    const std::size_t b = info.find_first_not_of(" \t\r");
    info = b == std::string_view::npos ? std::string_view{} : info.substr(b);
    const std::size_t e = info.find_last_not_of(" \t\r");
    info = e == std::string_view::npos ? std::string_view{} : info.substr(0, e + 1);
    f = Fence{c, n, info};
    return true;
}

bool closes(const Fence& open, const Fence& f) {
    return f.bare() && f.ch == open.ch && f.len >= open.len;
}

// "```markdown" / "```md", any case: the model fenced its whole answer.
bool is_markdown_info(std::string_view info) {
    const std::string_view word = info.substr(0, info.find_first_of(" \t"));
    auto same = [&](std::string_view w) {
        return word.size() == w.size() &&
               std::equal(word.begin(), word.end(), w.begin(), [](char a, char b) {
                   return std::tolower(static_cast<unsigned char>(a)) == b;
               });
    };
    return same("markdown") || same("md");
}

// Small models often fence a whole answer as ```markdown and nest a ```python
// fence inside it, so CommonMark closes the wrapper at the inner block's
// closer and opens an empty block at the wrapper's own. The reader wants the
// answer, not its source: a markdown/md fence outside any other fence is
// dropped and its content is parsed as Markdown. Its closer is found the way
// the model meant it: the inner fences pair up (an opener, then a bare fence
// that closes it), and a bare fence left open after the last pair is the
// wrapper's own closer. Without one, the wrapper runs to the end of the reply
// (still streaming, or never closed).
std::string unwrap_markdown_fences(std::string_view text) {
    std::vector<std::string_view> lines; // each with its "\n", if any
    for (std::size_t pos = 0; pos < text.size();) {
        const std::size_t nl = text.find('\n', pos);
        const std::size_t end = nl == std::string_view::npos ? text.size() : nl + 1;
        lines.push_back(text.substr(pos, end - pos));
        pos = end;
    }
    auto fence_at = [&](std::size_t k, Fence& f) {
        std::string_view l = lines[k];
        if (!l.empty() && l.back() == '\n')
            l.remove_suffix(1);
        return parse_fence(l, f);
    };

    std::string out;
    out.reserve(text.size());
    std::vector<bool> drop(lines.size(), false);
    bool in_fence = false;
    Fence outer;
    for (std::size_t k = 0; k < lines.size(); ++k) {
        if (drop[k])
            continue;
        Fence f;
        const bool is_fence = fence_at(k, f);
        if (in_fence) {
            if (is_fence && closes(outer, f))
                in_fence = false;
        } else if (is_fence && is_markdown_info(f.info)) {
            bool inner_open = false;
            Fence inner;
            std::size_t inner_at = 0;
            for (std::size_t j = k + 1; j < lines.size(); ++j) {
                Fence g;
                if (drop[j] || !fence_at(j, g))
                    continue;
                if (!inner_open) {
                    inner_open = true;
                    inner = g;
                    inner_at = j;
                } else if (closes(inner, g)) {
                    inner_open = false;
                }
            }
            if (inner_open && closes(f, inner))
                drop[inner_at] = true;
            continue; // the opener goes; its content is scanned as Markdown
        } else if (is_fence) {
            in_fence = true;
            outer = f;
        }
        out.append(lines[k]);
    }
    return out;
}

} // namespace

std::vector<MdBlock> chat_markdown_blocks(std::string_view raw) {
    const std::string unwrapped = unwrap_markdown_fences(raw);
    const std::string_view text = unwrapped;
    Builder builder;
    MD_PARSER parser{};
    parser.abi_version = 0;
    parser.flags = kParseFlags;
    parser.enter_block = enter_block;
    parser.leave_block = leave_block;
    parser.enter_span = enter_span;
    parser.leave_span = leave_span;
    parser.text = on_text;
    if (md_parse(text.data(), static_cast<MD_SIZE>(text.size()), &parser, &builder) != 0) {
        // md4c fails only on allocation; show the reply as it came.
        MdBlock plain;
        plain.runs.push_back(MdRun{std::string(raw), 0});
        return {plain};
    }
    return builder.blocks;
}

std::string chat_markdown_streaming_view(std::string_view partial) {
    std::string s = unwrap_markdown_fences(partial);

    // A fence line still being typed: its info string ("mark…" → "markdown")
    // decides what it is, so it waits for its newline.
    {
        const std::size_t nl = s.rfind('\n');
        const std::size_t last = nl == std::string::npos ? 0 : nl + 1;
        Fence f;
        if (last < s.size() && parse_fence(std::string_view(s).substr(last), f))
            s.erase(last);
    }

    // An open code fence: everything after it is verbatim, so close it and stop.
    {
        bool in_fence = false;
        char fence_char = 0;
        std::size_t fence_len = 0;
        std::size_t pos = 0;
        while (pos <= s.size()) {
            const std::size_t end = std::min(s.find('\n', pos), s.size());
            std::size_t i = pos;
            while (i < end && i - pos < 3 && s[i] == ' ')
                ++i;
            if (i < end && (s[i] == '`' || s[i] == '~')) {
                const char c = s[i];
                std::size_t n = 0;
                while (i + n < end && s[i + n] == c)
                    ++n;
                const std::string_view rest(s.data() + i + n, end - i - n);
                if (n >= 3) {
                    if (!in_fence && (c == '~' || rest.find('`') == std::string_view::npos)) {
                        in_fence = true;
                        fence_char = c;
                        fence_len = n;
                    } else if (in_fence && c == fence_char && n >= fence_len &&
                               rest.find_first_not_of(" \t\r") == std::string_view::npos &&
                               end < s.size()) {
                        in_fence = false; // a closing fence counts once its line is complete
                    }
                }
            }
            if (end == s.size())
                break;
            pos = end + 1;
        }
        if (in_fence) {
            // A closing fence still being typed ("`", "``") is not code.
            const std::size_t nl = s.rfind('\n');
            const std::size_t last = nl == std::string::npos ? 0 : nl + 1;
            const std::size_t mark = s.find_first_not_of(' ', last);
            if (mark != std::string::npos &&
                s.find_first_not_of(fence_char, mark) == std::string::npos)
                s.erase(last);
            if (!s.empty() && s.back() != '\n')
                s += '\n';
            s.append(fence_len, fence_char);
            return s;
        }
    }

    // The open paragraph: after the last blank line.
    std::size_t para = 0;
    for (std::size_t p = s.find("\n\n"); p != std::string::npos; p = s.find("\n\n", p + 1))
        para = p + 2;

    // A delimiter run at the very end: the next token decides what it is.
    while (s.size() > para && std::strchr("*_`~", s.back()) != nullptr)
        s.pop_back();

    // A link or image still being typed.
    {
        const std::size_t line = s.rfind('\n') == std::string::npos ? 0 : s.rfind('\n') + 1;
        const std::size_t from = std::max(line, para);
        const std::size_t open = s.rfind('[');
        if (open != std::string::npos && open >= from) {
            const std::size_t close = s.find(']', open);
            const bool bang = open > from && s[open - 1] == '!';
            if (close == std::string::npos) {
                s.erase(open, 1);
                if (bang)
                    s.erase(open - 1, 1);
            } else if (close + 1 == s.size()) { // "[text]": a link only if "(" follows
                s.erase(close, 1);
                s.erase(open, 1);
                if (bang)
                    s.erase(open - 1, 1);
            } else if (s.compare(close, 2, "](") == 0 && s.find(')', close) == std::string::npos) {
                s.erase(close);
                s.erase(open, 1);
                if (bang)
                    s.erase(open - 1, 1);
            }
        }
    }

    // Spans the open paragraph has started: close them, innermost first.
    struct Open {
        std::string closer;
    };
    std::vector<Open> open;
    std::size_t code_len = 0; // >0 while inside a code span of that many backticks
    for (std::size_t i = para; i < s.size();) {
        const char c = s[i];
        if (c == '`') {
            std::size_t n = 0;
            while (i + n < s.size() && s[i + n] == '`')
                ++n;
            if (code_len == 0)
                code_len = n;
            else if (n == code_len)
                code_len = 0;
            i += n;
            continue;
        }
        if (code_len != 0 || (c != '*' && c != '_' && c != '~')) {
            ++i;
            continue;
        }
        std::size_t n = 0;
        while (i + n < s.size() && s[i + n] == c)
            ++n;
        const char prev = i > 0 ? s[i - 1] : '\n';
        const char next = i + n < s.size() ? s[i + n] : '\n';
        std::size_t j = i;
        while (j > 0 && (s[j - 1] == ' ' || s[j - 1] == '\t'))
            --j;
        const bool line_start = j == 0 || s[j - 1] == '\n';
        std::string run(n, c);
        bool can_open = !is_space(next);
        bool can_close = !is_space(prev);
        if (c == '_') { // intraword underscores are text (snake_case)
            can_open = can_open && !is_word(prev);
            can_close = can_close && !is_word(next);
        }
        if (c == '~' && n != 2) { // only ~~ is strikethrough
            can_open = can_close = false;
        }
        if (c == '*' && n == 1 && line_start && next == ' ') { // a bullet
            can_open = can_close = false;
        }
        // Closing: the run consumes this character's openers, most recent
        // first, while its length lasts (`***` closes both `*` and `**`).
        std::size_t left = n;
        if (can_close) {
            while (left > 0 && !open.empty() && open.back().closer[0] == c &&
                   open.back().closer.size() <= left) {
                left -= open.back().closer.size();
                open.pop_back();
            }
        }
        if (left == n && can_open && n <= 3) {
            if (c == '~') {
                open.push_back({run});
            } else if (n == 3) {
                open.push_back({std::string(2, c)});
                open.push_back({std::string(1, c)});
            } else {
                open.push_back({run});
            }
        }
        i += n;
    }
    if (code_len != 0 || !open.empty()) {
        // A closer must follow text to count as one.
        while (s.size() > para && is_space(s.back()))
            s.pop_back();
        if (code_len != 0)
            s.append(code_len, '`');
        for (std::size_t k = open.size(); k-- > 0;)
            s += open[k].closer;
    }
    return s;
}

std::string chat_markdown_visible_text(const std::vector<MdBlock>& blocks) {
    std::string out;
    for (const MdBlock& b : blocks) {
        if (!out.empty())
            out += '\n';
        switch (b.kind) {
        case MdBlockKind::Code:
            out += b.code;
            break;
        case MdBlockKind::Rule:
            out += "---";
            break;
        case MdBlockKind::Table:
            for (std::size_t r = 0; r < b.rows.size(); ++r) {
                if (r)
                    out += '\n';
                for (std::size_t c = 0; c < b.rows[r].size(); ++c)
                    out += (c ? " | " : "") + b.rows[r][c];
            }
            break;
        default:
            if (!b.marker.empty())
                out += b.marker + " ";
            for (const MdRun& r : b.runs)
                out += r.text;
            break;
        }
    }
    return out;
}

} // namespace xllama
