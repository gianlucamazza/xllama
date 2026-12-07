// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// clang-format off
#include "pch.h"
// clang-format on

#ifdef XLLAMA_UWP

    #include "chat-markdown-view.h"

    #include "xllama/utf8_utils.h"

    #include <algorithm>

namespace xllama::chat_view {
namespace {

using namespace winrt::Windows::UI::Xaml;
using namespace winrt::Windows::UI::Xaml::Controls;
using namespace winrt::Windows::UI::Xaml::Documents;
namespace Media = winrt::Windows::UI::Xaml::Media;

constexpr double kIndentPerLevel = 28.0;
constexpr double kIndentPerQuote = 24.0;
constexpr double kCodeFontSize = 18.0;

Media::SolidColorBrush code_brush() {
    return Media::SolidColorBrush({255, 230, 192, 123}); // amber, readable on the dark page
}

Media::SolidColorBrush dim_brush() {
    return Media::SolidColorBrush({255, 160, 168, 176});
}

void append_runs(InlineCollection const& inlines, const std::vector<MdRun>& runs) {
    for (const MdRun& run : runs) {
        std::size_t from = 0;
        while (from <= run.text.size()) {
            const std::size_t nl = run.text.find('\n', from);
            const std::size_t end = nl == std::string::npos ? run.text.size() : nl;
            if (end > from) {
                Run r;
                r.Text(utf8_to_wstring(run.text.substr(from, end - from)));
                if (run.style & kMdBold)
                    r.FontWeight(winrt::Windows::UI::Text::FontWeights::Bold());
                if (run.style & kMdItalic)
                    r.FontStyle(winrt::Windows::UI::Text::FontStyle::Italic);
                if (run.style & kMdStrike)
                    r.TextDecorations(winrt::Windows::UI::Text::TextDecorations::Strikethrough);
                if (run.style & kMdCode)
                    r.Foreground(code_brush());
                inlines.Append(r);
            }
            if (nl == std::string::npos)
                break;
            inlines.Append(LineBreak());
            from = nl + 1;
        }
    }
}

// Code points, for padding table columns in a monospace pane.
std::size_t columns(const std::string& s) {
    return static_cast<std::size_t>(std::count_if(
        s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
}

std::string table_text(const std::vector<std::vector<std::string>>& rows) {
    std::vector<std::size_t> width;
    for (const auto& row : rows)
        for (std::size_t c = 0; c < row.size(); ++c) {
            if (width.size() <= c)
                width.push_back(0);
            width[c] = std::max(width[c], columns(row[c]));
        }
    std::string out;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        if (r)
            out += '\n';
        for (std::size_t c = 0; c < rows[r].size(); ++c) {
            if (c)
                out += "  \xE2\x94\x82  "; // │
            out += rows[r][c];
            if (c + 1 < rows[r].size())
                out.append(width[c] - columns(rows[r][c]), ' ');
        }
        if (r == 0 && rows.size() > 1) { // a rule under the header
            out += '\n';
            for (std::size_t c = 0; c < width.size(); ++c) {
                if (c)
                    out += "\xE2\x94\x80\xE2\x94\x80\xE2\x94\xBC\xE2\x94\x80\xE2\x94\x80"; // ──┼──
                for (std::size_t k = 0; k < width[c]; ++k)
                    out += "\xE2\x94\x80"; // ─
            }
        }
    }
    return out;
}

// Verbatim monospace text in a bordered pane that scrolls sideways.
InlineUIContainer code_pane(const std::string& text, const std::string& label, double width) {
    StackPanel stack;
    if (!label.empty()) {
        TextBlock tag;
        tag.Text(utf8_to_wstring(label));
        tag.FontSize(14);
        tag.Foreground(dim_brush());
        tag.Margin(ThicknessHelper::FromLengths(0, 0, 0, 4));
        stack.Children().Append(tag);
    }
    TextBlock code;
    code.Text(utf8_to_wstring(text));
    code.FontFamily(Media::FontFamily(L"Consolas"));
    code.FontSize(kCodeFontSize);
    code.TextWrapping(TextWrapping::NoWrap);
    code.IsTextSelectionEnabled(true);
    ScrollViewer scroll;
    scroll.HorizontalScrollBarVisibility(ScrollBarVisibility::Auto);
    scroll.HorizontalScrollMode(ScrollMode::Enabled);
    scroll.VerticalScrollBarVisibility(ScrollBarVisibility::Disabled);
    scroll.VerticalScrollMode(ScrollMode::Disabled);
    scroll.Content(code);
    stack.Children().Append(scroll);
    Border pane;
    pane.Background(Media::SolidColorBrush({40, 255, 255, 255}));
    pane.CornerRadius(CornerRadiusHelper::FromUniformRadius(4));
    pane.Padding(ThicknessHelper::FromLengths(12, 8, 12, 8));
    pane.Margin(ThicknessHelper::FromLengths(0, 4, 0, 4));
    pane.Width(std::max(240.0, width));
    pane.Child(stack);
    InlineUIContainer container;
    container.Child(pane);
    return container;
}

Paragraph make_paragraph(const MdBlock& b, double width) {
    Paragraph p;
    const double indent = kIndentPerLevel * b.level + kIndentPerQuote * b.quote;
    p.Margin(ThicknessHelper::FromLengths(indent, b.kind == MdBlockKind::Heading ? 8 : 2, 0, 2));
    if (b.quote > 0)
        p.Foreground(dim_brush());
    switch (b.kind) {
    case MdBlockKind::Heading:
        // Modest at 10 feet: the body is 20 px.
        p.FontSize(b.level <= 1 ? 26 : b.level == 2 ? 24 : 22);
        p.FontWeight(winrt::Windows::UI::Text::FontWeights::Bold());
        append_runs(p.Inlines(), b.runs);
        break;
    case MdBlockKind::ListItem: {
        Run marker;
        marker.Text(utf8_to_wstring(b.marker) + L" ");
        p.Inlines().Append(marker);
        append_runs(p.Inlines(), b.runs);
        break;
    }
    case MdBlockKind::Rule: {
        Run rule;
        rule.Text(std::wstring(32, L'\x2500'));
        rule.Foreground(dim_brush());
        p.Inlines().Append(rule);
        break;
    }
    case MdBlockKind::Code:
        p.Inlines().Append(code_pane(b.code, b.lang, width - indent));
        break;
    case MdBlockKind::Table:
        p.Inlines().Append(code_pane(table_text(b.rows), {}, width - indent));
        break;
    case MdBlockKind::Paragraph:
        append_runs(p.Inlines(), b.runs);
        break;
    }
    return p;
}

bool joins_label(const MdBlock& b) {
    return b.kind == MdBlockKind::Paragraph && b.level == 0 && b.quote == 0;
}

} // namespace

void ReplyView::start(Paragraph const& label) {
    reset();
    m_label = label;
    m_label_inlines = label.Inlines().Size();
}

void ReplyView::show(RichTextBlock const& body, std::vector<MdBlock> blocks, double width) {
    if (!m_label)
        return;
    std::size_t keep = 0;
    while (keep < m_shown.size() && keep < blocks.size() && m_shown[keep] == blocks[keep])
        ++keep;
    if (keep == m_shown.size() && keep == blocks.size())
        return; // nothing changed
    // Drop what changed: the label's own runs when the first block changed,
    // and every paragraph from the first changed block on.
    if (keep == 0 && m_joined)
        while (m_label.Inlines().Size() > m_label_inlines)
            m_label.Inlines().RemoveAtEnd();
    const std::size_t joined = m_joined ? 1 : 0;
    const std::size_t keep_extra = keep > joined ? keep - joined : 0;
    for (std::size_t k = m_extra.size(); k-- > keep_extra;) {
        uint32_t index = 0;
        if (body.Blocks().IndexOf(m_extra[k], index))
            body.Blocks().RemoveAt(index);
    }
    if (keep_extra < m_extra.size())
        m_extra.erase(m_extra.begin() + static_cast<std::ptrdiff_t>(keep_extra), m_extra.end());

    std::size_t i = keep;
    if (keep == 0) {
        m_joined = !blocks.empty() && joins_label(blocks[0]);
        if (m_joined) {
            append_runs(m_label.Inlines(), blocks[0].runs);
            i = 1;
        }
    }
    uint32_t anchor = 0;
    body.Blocks().IndexOf(m_label, anchor);
    for (; i < blocks.size(); ++i) {
        Paragraph p = make_paragraph(blocks[i], width);
        body.Blocks().InsertAt(anchor + 1 + static_cast<uint32_t>(m_extra.size()), p);
        m_extra.push_back(p);
    }
    m_shown = std::move(blocks);
}

Paragraph ReplyView::last() const {
    return m_extra.empty() ? m_label : m_extra.back();
}

} // namespace xllama::chat_view

#endif // XLLAMA_UWP
