// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The console chat view of a reply (#851): the display blocks of
// xllama/chat_markdown.h as RichTextBlock paragraphs. The view is 10-foot:
// headings are only a little larger than the 20 px body, code and tables are
// monospace at 18 px in a pane that scrolls sideways instead of wrapping, and
// nothing is a link or a button. A reply's blocks follow its "Assistant: "
// label; a plain first paragraph shares the label's line.
#pragma once

#ifdef XLLAMA_UWP

// clang-format off
#include "pch.h"
// clang-format on

    #include "xllama/chat_markdown.h"

    #include <vector>

namespace xllama::chat_view {

// One reply's paragraphs in the output RichTextBlock, kept in step with the
// reply's display blocks. show() replaces only the paragraphs whose block
// changed, so a streamed reply rebuilds its last block, not the whole reply.
class ReplyView {
  public:
    // |label| holds the "Assistant: " run(s) and is already in |body|.
    void start(winrt::Windows::UI::Xaml::Documents::Paragraph const& label);
    void show(winrt::Windows::UI::Xaml::Controls::RichTextBlock const& body,
              std::vector<MdBlock> blocks, double width);
    // The reply's last paragraph (the label's when the reply has one block
    // sharing it): where controls after the reply go.
    winrt::Windows::UI::Xaml::Documents::Paragraph last() const;
    bool active() const {
        return static_cast<bool>(m_label);
    }
    void reset() {
        *this = ReplyView{};
    }

  private:
    winrt::Windows::UI::Xaml::Documents::Paragraph m_label{nullptr};
    uint32_t m_label_inlines = 0;
    bool m_joined = false; // the first block's runs are in m_label
    std::vector<MdBlock> m_shown;
    std::vector<winrt::Windows::UI::Xaml::Documents::Paragraph> m_extra;
};

} // namespace xllama::chat_view

#endif // XLLAMA_UWP
