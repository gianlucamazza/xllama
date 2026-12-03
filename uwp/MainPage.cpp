// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#ifdef XLLAMA_UWP

    #include "mainpage-internal.h"
    #include "xllama/catalogue.h"

namespace xllama {

// ---------------------------------------------------------------------------
// BuildUI — assembles the UI tree programmatically.
// Equivalent to MainPage.xaml without requiring MarkupCompilePass2 or
// IXamlMetadataProvider metadata for xllama types.
// ---------------------------------------------------------------------------

void MainPageController::BuildUI() {
    m_root = Page();

    // ---- outer grid (3 rows: header / body / footer) ----
    Grid outerGrid;
    // Xbox TV-safe area (5% of 960x540 epx). This is the only inset: App::OnLaunched
    // sets UseCoreWindow so the shell does not add its own on top.
    outerGrid.Margin(ThicknessHelper::FromLengths(48, 27, 48, 27));

    RowDefinition rowAuto1;
    rowAuto1.Height(GridLengthHelper::Auto());
    RowDefinition rowStar;
    rowStar.Height(GridLengthHelper::FromValueAndType(1, GridUnitType::Star));
    RowDefinition rowAuto2;
    rowAuto2.Height(GridLengthHelper::Auto());
    outerGrid.RowDefinitions().Append(rowAuto1);
    outerGrid.RowDefinitions().Append(rowStar);
    outerGrid.RowDefinitions().Append(rowAuto2);

    // ---- Row 0: header (left: chat model + status + progress; right: LAN API) ----
    Grid header;
    Grid::SetRow(header, 0);
    ColumnDefinition headerMain;
    headerMain.Width(GridLengthHelper::FromValueAndType(1, GridUnitType::Star));
    ColumnDefinition headerApi;
    headerApi.Width(GridLengthHelper::Auto());
    header.ColumnDefinitions().Append(headerMain);
    header.ColumnDefinitions().Append(headerApi);
    StackPanel headerLeft;
    Grid::SetColumn(headerLeft, 0);

    m_modelText = TextBlock();
    m_modelText.FontSize(28);
    m_modelText.FontWeight(FontWeights::SemiBold());
    m_modelText.Text(L"xllama");

    // 10-foot: 18pt at full or near-full opacity reads from the couch; the old
    // 14pt / 0.7 status line did not.
    m_statusText = TextBlock();
    m_statusText.FontSize(18);
    m_statusText.Opacity(0.85);
    m_statusText.Margin(ThicknessHelper::FromLengths(0, 4, 0, 0));
    // Errors carry the next step ("shorten it, or lower Max new tokens in
    // Settings", a load failure's reason); on one line they were cut at the
    // column edge.
    m_statusText.TextWrapping(TextWrapping::Wrap);
    m_statusText.MaxLines(3);
    m_statusText.Text(L"Loading model...");

    m_loadingBar = ProgressBar();
    m_loadingBar.IsIndeterminate(true);
    m_loadingBar.Visibility(Visibility::Collapsed);
    m_loadingBar.Margin(ThicknessHelper::FromLengths(0, 8, 0, 0));

    headerLeft.Children().Append(m_modelText);
    headerLeft.Children().Append(m_statusText);
    headerLeft.Children().Append(m_loadingBar);
    header.Children().Append(headerLeft);

    // LAN API panel: hidden while the endpoint is stopped (and in the Store SKU,
    // which has no endpoint). Lines: on/off indicator, the address on its own
    // wrapping line when revealed (the bottom bar's Address button), current
    // request, counters, last error.
    m_apiPanel = StackPanel();
    Grid::SetColumn(m_apiPanel, 1);
    m_apiPanel.Margin(ThicknessHelper::FromLengths(32, 0, 0, 0));
    // Effective pixels: the Xbox shell lays apps out at 960x540 (2x scale). Cap
    // the panel at half the width so a long error never squeezes the chat model
    // and status out of the left column (seen on-console before this cap).
    m_apiPanel.MaxWidth(480);
    m_apiPanel.Visibility(Visibility::Collapsed);
    auto api_line = [](double size, double opacity) {
        TextBlock line;
        line.FontSize(size);
        line.Opacity(opacity);
        line.HorizontalAlignment(HorizontalAlignment::Right);
        line.TextAlignment(TextAlignment::Right);
        line.TextTrimming(TextTrimming::CharacterEllipsis);
        return line;
    };
    m_apiEndpointText = api_line(20, 1.0);
    m_apiEndpointText.FontWeight(FontWeights::SemiBold());

    m_apiAddressText = make_lan_address_line(20);
    m_apiAddressText.HorizontalAlignment(HorizontalAlignment::Right);
    m_apiAddressText.TextAlignment(TextAlignment::Right);

    m_apiNowText = api_line(18, 1.0);
    m_apiCountsText = api_line(16, 0.85);
    m_apiErrorText = api_line(16, 1.0);
    m_apiErrorText.TextWrapping(TextWrapping::Wrap);
    m_apiErrorText.MaxLines(2);
    m_apiErrorText.Foreground(winrt::Windows::UI::Xaml::Media::SolidColorBrush({255, 240, 80, 70}));
    m_apiErrorText.Visibility(Visibility::Collapsed);
    m_apiPanel.Children().Append(m_apiEndpointText);
    m_apiPanel.Children().Append(m_apiAddressText);
    m_apiPanel.Children().Append(m_apiNowText);
    m_apiPanel.Children().Append(m_apiCountsText);
    m_apiPanel.Children().Append(m_apiErrorText);
    header.Children().Append(m_apiPanel);

    // ---- Row 1: the debug dashboard (when on), then the scroll area (prompt
    // input + output text). The panel has its own row above the scrolling body:
    // inside it, the body scrolled to keep the prompt box in view and cut the
    // panel's first rows off, and after a turn it scrolled away (#1040).
    Grid bodyGrid;
    Grid::SetRow(bodyGrid, 1);
    bodyGrid.Margin(ThicknessHelper::FromLengths(0, 24, 0, 0));
    RowDefinition dashboardRow;
    dashboardRow.Height(GridLengthHelper::Auto());
    RowDefinition scrollRow;
    scrollRow.Height(GridLengthHelper::FromValueAndType(1, GridUnitType::Star));
    bodyGrid.RowDefinitions().Append(dashboardRow);
    bodyGrid.RowDefinitions().Append(scrollRow);

    m_outputScroll = ScrollViewer();
    Grid::SetRow(m_outputScroll, 1);
    m_outputScroll.VerticalScrollBarVisibility(ScrollBarVisibility::Auto);
    // IsFocusEngagementEnabled intentionally NOT set on ScrollViewer — only set on the
    // inner TextBox to avoid requiring two A-presses to engage text input on Xbox.

    StackPanel bodyStack;

    // Optional debug dashboard: collapsed by default, and a collapsed panel
    // takes no height, so the chat layout is unchanged until Settings (or
    // debug-dashboard.flag) opts in.
    m_debugDashboardPanel = Border();
    Grid::SetRow(m_debugDashboardPanel, 0);
    m_debugDashboardPanel.Visibility(Visibility::Collapsed);
    m_debugDashboardPanel.Margin(ThicknessHelper::FromLengths(0, 0, 0, 16));
    m_debugDashboardPanel.Padding(ThicknessHelper::FromLengths(16, 8, 16, 8));
    m_debugDashboardPanel.BorderThickness(ThicknessHelper::FromLengths(1, 1, 1, 1));
    m_debugDashboardPanel.BorderBrush(
        winrt::Windows::UI::Xaml::Media::SolidColorBrush({255, 70, 90, 100}));
    m_debugDashboardPanel.Background(
        winrt::Windows::UI::Xaml::Media::SolidColorBrush({200, 14, 18, 24}));
    // The compact rows (format_debug_dashboard_compact): one line each, so the
    // panel's height is fixed and the chat below keeps most of the body.
    m_debugDashboardText = TextBlock();
    m_debugDashboardText.FontFamily(winrt::Windows::UI::Xaml::Media::FontFamily(L"Consolas"));
    m_debugDashboardText.FontSize(14);
    m_debugDashboardText.TextWrapping(TextWrapping::NoWrap);
    m_debugDashboardText.Text(L"");
    m_debugDashboardPanel.Child(m_debugDashboardText);
    bodyGrid.Children().Append(m_debugDashboardPanel);

    m_promptInput = TextBox();
    m_promptInput.PlaceholderText(kPromptPlaceholder);
    m_promptInput.AcceptsReturn(true);
    m_promptInput.TextWrapping(TextWrapping::Wrap);
    m_promptInput.MinHeight(120);
    m_promptInput.IsSpellCheckEnabled(false);
    m_promptInput.FontSize(18);
    // Focus returns here after every generation (SetRunning), which is right for
    // the pad — the next prompt is one A press away. What was not intended is
    // the side effect: on Xbox an editable TextBox receiving focus opens the
    // on-screen keyboard, so the keyboard reappeared over the answer the user
    // had just waited for, and stayed for the rest of the session.
    //
    // Found by looking at demo footage rather than by using the app: the
    // keyboard covers the UI from the first completed answer onward, in half of
    // the captured video and over the image viewer in a Store screenshot.
    // Pressing A still opens it, because that is user interaction, not
    // programmatic focus.
    prepare_pad_text_box(m_promptInput);
    m_promptInput.IsFocusEngagementEnabled(true);
    {
        using namespace winrt::Windows::UI::Xaml::Input;
        InputScopeName sname;
        sname.NameValue(InputScopeNameValue::Chat);
        InputScope scope;
        scope.Names().Append(sname);
        m_promptInput.InputScope(scope);
    }

    // RichTextBlock: O(1) per-token append via Paragraph.Inlines (vs O(n²) TextBlock.Text)
    m_outputBody = RichTextBlock();
    m_outputBody.TextWrapping(TextWrapping::Wrap);
    m_outputBody.FontFamily(winrt::Windows::UI::Xaml::Media::FontFamily(L"Consolas"));
    m_outputBody.FontSize(20);
    m_outputBody.Margin(ThicknessHelper::FromLengths(0, 16, 0, 0));
    m_outputBody.IsTextSelectionEnabled(true);
    m_currentParagraph = winrt::Windows::UI::Xaml::Documents::Paragraph();
    m_outputBody.Blocks().Append(m_currentParagraph);

    bodyStack.Children().Append(m_promptInput);
    bodyStack.Children().Append(m_outputBody);
    m_outputScroll.Content(bodyStack);

    // ---- Row 2: footer (metrics + buttons) ----
    Grid footer;
    Grid::SetRow(footer, 2);
    footer.Margin(ThicknessHelper::FromLengths(0, 16, 0, 0));

    // Two rows: metrics above, buttons below. Sharing one row, the icon buttons
    // left ~135 px for the metrics, which truncated "0.1s to first token" (seen
    // on-console).
    RowDefinition metricsRow;
    metricsRow.Height(GridLengthHelper::Auto());
    RowDefinition buttonsRow;
    buttonsRow.Height(GridLengthHelper::Auto());
    footer.RowDefinitions().Append(metricsRow);
    footer.RowDefinitions().Append(buttonsRow);

    m_metricsText = TextBlock();
    m_metricsText.FontSize(16);
    m_metricsText.Opacity(0.85);
    m_metricsText.Margin(ThicknessHelper::FromLengths(0, 0, 0, 8));
    m_metricsText.TextTrimming(TextTrimming::CharacterEllipsis);
    Grid::SetRow(m_metricsText, 0);

    StackPanel btnPanel;
    btnPanel.Orientation(Orientation::Horizontal);
    btnPanel.HorizontalAlignment(HorizontalAlignment::Right);
    Grid::SetRow(btnPanel, 1);

    // Segoe MDL2 Assets glyphs (system font on Xbox) instead of ASCII stand-ins,
    // via make_icon_label. Bar width at 2x scale (960 epx, 48 epx side
    // margins): five 100-epx buttons, the icon-only Dictate at 56, Run and
    // Cancel at 104, and 12-epx gaps take 848 of 864 epx, so the bar fits with
    // Cancel and no tightening. Without dictation (the Store SKU has neither
    // Image, Address nor Dictate) it is narrower.
    m_settingsButton = Button();
    m_settingsButton.Content(make_icon_label(0xE713, L"Settings"));
    m_settingsButton.MinWidth(100);
    m_settingsButton.Margin(ThicknessHelper::FromLengths(0, 0, 12, 0));

    m_newChatButton = Button();
    m_newChatButton.Content(make_icon_label(0xE710, L"New"));
    m_newChatButton.MinWidth(100);
    m_newChatButton.Margin(ThicknessHelper::FromLengths(0, 0, 12, 0));

    m_historyButton = Button();
    m_historyButton.Content(make_icon_label(0xE81C, L"History"));
    m_historyButton.MinWidth(100);
    m_historyButton.Margin(ThicknessHelper::FromLengths(0, 0, 12, 0));

    #ifndef XLLAMA_STORE_SKU
    m_imageButton = Button();
    m_imageButton.Content(make_icon_label(0xEB9F, L"Image"));
    m_imageButton.MinWidth(100);
    m_imageButton.Margin(ThicknessHelper::FromLengths(0, 0, 12, 0));

    // LAN address reveal: enabled only while the API listens (RefreshApiPanel).
    m_addressButton = Button();
    apply_address_bar_button(m_addressButton, false);
    m_addressButton.MinWidth(100);
    m_addressButton.Margin(ThicknessHelper::FromLengths(0, 0, 12, 0));
    m_addressButton.IsEnabled(false);
    #endif

    #ifdef XLLAMA_GUI_DICTATION
    // Hold X anywhere does the same; this is the A-press way (A starts, A
    // again stops, B discards).
    // Icon only, so the bar still fits next to Address (width note above).
    m_dictateButton = Button();
    apply_dictate_bar_button(m_dictateButton, /*recording=*/false);
    m_dictateButton.MinWidth(56);
    m_dictateButton.Margin(ThicknessHelper::FromLengths(0, 0, 12, 0));
    #endif

    m_runButton = Button();
    m_runButton.Content(make_icon_label(0xE768, L"Run"));
    m_runButton.MinWidth(104);
    m_runButton.Margin(ThicknessHelper::FromLengths(0, 0, 12, 0));
    m_runButton.IsEnabled(false); // disabled until EnsureModelAsync confirms model is ready

    m_cancelButton = Button();
    // E711 (Cancel, an X): the Stop square E71A read as an empty checkbox on TV.
    m_cancelButton.Content(make_icon_label(0xE711, L"Cancel"));
    m_cancelButton.IsEnabled(false);
    m_cancelButton.MinWidth(104);

    btnPanel.Children().Append(m_settingsButton);
    btnPanel.Children().Append(m_newChatButton);
    btnPanel.Children().Append(m_historyButton);
    #ifndef XLLAMA_STORE_SKU
    btnPanel.Children().Append(m_imageButton);
    btnPanel.Children().Append(m_addressButton); // pad order: Image -> Address -> Run
    #endif
    #ifdef XLLAMA_GUI_DICTATION
    btnPanel.Children().Append(m_dictateButton);
    #endif
    btnPanel.Children().Append(m_runButton);
    btnPanel.Children().Append(m_cancelButton);

    footer.Children().Append(m_metricsText);
    footer.Children().Append(btnPanel);

    // ---- wire grid ----
    outerGrid.Children().Append(header);
    bodyGrid.Children().Append(m_outputScroll);
    outerGrid.Children().Append(bodyGrid);
    outerGrid.Children().Append(footer);

    m_root.Content(outerGrid);

    // Dark theme fallback on desktop (Xbox inherits from Application)
    m_root.RequestedTheme(ElementTheme::Dark);
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

MainPageController::MainPageController() {
    BuildUI();
}

// ---------------------------------------------------------------------------
// Init — must be called once after make_shared (shared_from_this is valid here)
// ---------------------------------------------------------------------------

void MainPageController::Init() {
    auto self = weak_from_this();
    m_runButton.Click([self](IInspectable const&, RoutedEventArgs const&) {
        if (auto s = self.lock()) {
            if (s->m_model_filename.empty()) {
                // No model chosen yet: Run is the way back to the choice.
                s->ShowModelChoiceAsync();
                return;
            }
            if (s->m_model_setup_failed) {
                // Retry the chat model's setup; the prompt stays in the box.
                s->m_runButton.IsEnabled(false);
                s->SetStatus(L"Setting up the model again...", StatusKind::Working);
                s->EnsureModelAsync();
                return;
            }
            auto prompt = s->m_promptInput.Text();
            if (prompt.empty()) {
                s->SetStatus(L"Enter a prompt first");
                return;
            }
            s->m_promptInput.Text(L""); // clear immediately so the user sees the send action
            s->StartInference(std::wstring(prompt.c_str()));
        }
    });
    m_cancelButton.Click([self](IInspectable const&, RoutedEventArgs const&) {
        if (auto s = self.lock())
            s->OnCancelClick(nullptr, RoutedEventArgs{});
    });
    m_settingsButton.Click([self](IInspectable const&, RoutedEventArgs const&) {
        if (auto s = self.lock())
            s->ShowSettings();
    });
    m_newChatButton.Click([self](IInspectable const&, RoutedEventArgs const&) {
        if (auto s = self.lock())
            s->NewChat();
    });
    m_historyButton.Click([self](IInspectable const&, RoutedEventArgs const&) {
        if (auto s = self.lock())
            s->ShowHistory();
    });
    #ifndef XLLAMA_STORE_SKU
    m_imageButton.Click([self](IInspectable const&, RoutedEventArgs const&) {
        if (auto s = self.lock())
            s->ShowImageDialog();
    });
    #endif
    #ifdef XLLAMA_GUI_DICTATION
    m_dictateButton.Click([self](IInspectable const&, RoutedEventArgs const&) {
        if (auto s = self.lock())
            s->OnDictateClick();
    });
    #endif

    // B button (gamepad Back). On Xbox an unhandled BackRequested is the shell's
    // cue to suspend the app and return to Home, so a B press anywhere outside a
    // ContentDialog used to drop the user out of a running chat with no warning.
    // We therefore mark EVERY BackRequested handled: B cancels a running job and
    // otherwise does nothing. Leaving the app stays on the Xbox (Guide) button,
    // which the shell owns and we cannot intercept.
    // Do not "simplify" this by only handling the running case — that reinstates
    // the accidental exit.
    // Cancelling goes through OnCancelClick and must keep going through it:
    // SetRunning() is called by inference, image generation AND on-device
    // training, so m_is_running says "a job is running", not "text is running".
    // Aborting inline here would set m_abort — which only the text loop reads —
    // and disable the Cancel button while an image or an epoch kept going.
    auto nav = winrt::Windows::UI::Core::SystemNavigationManager::GetForCurrentView();
    nav.BackRequested(
        [self](IInspectable const&, winrt::Windows::UI::Core::BackRequestedEventArgs const& e) {
            e.Handled(true); // suppress the shell exit even if the page is gone
            if (auto s = self.lock())
                s->OnCancelClick(nullptr, RoutedEventArgs{});
        });

    // Gamepad keys: View = clear output, Y = jump to prompt
    m_root.KeyDown(
        [self](IInspectable const&, winrt::Windows::UI::Xaml::Input::KeyRoutedEventArgs const& e) {
            auto s = self.lock();
            if (!s)
                return;
            using VK = winrt::Windows::System::VirtualKey;
            switch (e.Key()) {
            case VK::GamepadView:
                s->m_outputBody.Blocks().Clear();
                s->m_currentParagraph = winrt::Windows::UI::Xaml::Documents::Paragraph();
                s->m_outputBody.Blocks().Append(s->m_currentParagraph);
                // A reply still streaming goes on in the cleared view, from here.
                s->m_reply_text.clear();
                s->m_reply.start(s->m_currentParagraph);
                s->m_metricsText.Text(L"");
                s->m_last_inference.reset();
                s->m_live_decode_tok_s.reset();
                s->m_live_tokens.reset();
                if (s->m_debug_dashboard)
                    s->RefreshDebugDashboard();
                s->SetStatus(L"Ready");
                e.Handled(true);
                break;
            case VK::GamepadY:
                s->m_promptInput.Focus(FocusState::Programmatic);
                e.Handled(true);
                break;
            default:
                break;
            }
        });

    #ifdef XLLAMA_GUI_DICTATION
    // Hold X to dictate: record while X is down, transcribe on release.
    // handledEventsToo, as the History list does, so a focused control that
    // marks the key handled (a ListView, a button) cannot swallow the press or,
    // worse, the release that ends the recording. A held key repeats its
    // KeyDown; only the first one starts.
    m_root.AddHandler(UIElement::KeyDownEvent(),
                      winrt::box_value(winrt::Windows::UI::Xaml::Input::KeyEventHandler(
                          [self](IInspectable const&,
                                 winrt::Windows::UI::Xaml::Input::KeyRoutedEventArgs const& e) {
                              if (e.Key() != winrt::Windows::System::VirtualKey::GamepadX)
                                  return;
                              e.Handled(true);
                              if (auto s = self.lock())
                                  s->OnDictationKeyDown(e.KeyStatus().WasKeyDown);
                          })),
                      true);
    m_root.AddHandler(UIElement::KeyUpEvent(),
                      winrt::box_value(winrt::Windows::UI::Xaml::Input::KeyEventHandler(
                          [self](IInspectable const&,
                                 winrt::Windows::UI::Xaml::Input::KeyRoutedEventArgs const& e) {
                              if (e.Key() != winrt::Windows::System::VirtualKey::GamepadX)
                                  return;
                              e.Handled(true);
                              if (auto s = self.lock())
                                  s->OnDictationKeyUp();
                          })),
                      true);
    #endif

    // Smart autoscroll: track whether the user is at the bottom of the scroll view.
    // Auto-scroll is suppressed while the user has manually scrolled up during streaming.
    m_outputScroll.ViewChanged(
        [self](IInspectable const&,
               winrt::Windows::UI::Xaml::Controls::ScrollViewerViewChangedEventArgs const&) {
            if (auto s = self.lock()) {
                double sv = s->m_outputScroll.ScrollableHeight();
                double vo = s->m_outputScroll.VerticalOffset();
                s->m_at_bottom = (sv - vo < 24.0);
            }
        });

    // Start with focus on Run button
    m_runButton.Focus(FocusState::Programmatic);

    // Init chat history and settings
    {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder();
        std::string chats_dir =
            ::xllama::wstring_to_utf8(std::wstring(folder.Path().c_str()) + L"\\chats");
        m_history.SetDir(chats_dir);
        m_history.LoadIndex();
    }
    LoadSettings();
    ApplyDebugDashboard(m_debug_dashboard, /*persist_flag=*/false);

    // First launch: Before you start, then the model choice. No model ships in
    // the package and none is a default, so nothing downloads before the user
    // picks one. Later launches skip the notice and set up the chosen model.
    if (std::filesystem::exists(local_wpath(L"disclaimer.accepted")))
        StartChosenModelOrAsk();
    else
        ShowDisclaimerIfNeeded();
    #ifndef XLLAMA_STORE_SKU
    m_addressButton.Click([self](IInspectable const&, RoutedEventArgs const&) {
        if (auto s = self.lock())
            s->ToggleLanAddress();
    });
    m_addressButton.LostFocus([self](IInspectable const&, RoutedEventArgs const&) {
        if (auto s = self.lock())
            s->HideLanAddress();
    });
    StartApiPanel();
    #endif
}

// ---------------------------------------------------------------------------
// UI helpers (must be called on UI thread)
// ---------------------------------------------------------------------------

double MainPageController::ReplyWidth() const {
    const double width = m_outputBody ? m_outputBody.ActualWidth() : 0.0;
    return width > 0 ? width - 24 : 1500.0;
}

void MainPageController::AppendOutput(std::wstring const& text) {
    // The reply is re-rendered from Markdown as it grows (#851): the streaming
    // view closes what the next token decides, so no markup shows mid-token,
    // and ReplyView replaces only the paragraphs whose block changed.
    m_reply_text += ::xllama::wstring_to_utf8(text);
    if (!m_reply.active())
        m_reply.start(m_currentParagraph);
    m_reply.show(
        m_outputBody,
        ::xllama::chat_markdown_blocks(::xllama::chat_markdown_streaming_view(m_reply_text)),
        ReplyWidth());
    if (m_at_bottom)
        m_outputScroll.ChangeView(nullptr, m_outputScroll.ScrollableHeight(), nullptr);
}

void MainPageController::FlushTokenBuffer() {
    std::string batch;
    {
        std::lock_guard<std::mutex> lk(m_token_mutex);
        batch = std::move(m_token_buffer);
    }
    if (!batch.empty())
        AppendOutput(::xllama::utf8_to_wstring(batch));

    // Live tok/s counter. Measured from the FIRST TOKEN, not from turn start:
    // m_gen_start precedes model load and prefill, and on a long prompt prefill
    // is several seconds, so dividing by it under-reported the decode rate by
    // more than half (#130). n - 1 tokens have been produced since the stamp.
    int n = m_tokens_received.load();
    if (n > 0 && !m_status_flipped_to_generating) {
        m_status_flipped_to_generating = true;
        SetStatus(L"generating", StatusKind::Working);
    }
    if (n > 1 && m_first_token_seen.load(std::memory_order_acquire)) {
        double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - m_first_token_at)
                .count();
        if (elapsed > 0.2) {
            wchar_t buf[80];
            swprintf_s(buf, L"~%.0f tok/s  ·  %d tok", (n - 1) / elapsed, n);
            m_metricsText.Text(buf);
            m_live_decode_tok_s = (n - 1) / elapsed;
            m_live_tokens = n;
            if (m_debug_dashboard)
                RefreshDebugDashboard();
        }
    }
}

void MainPageController::SetStatus(std::wstring const& msg, StatusKind kind) {
    namespace Media = winrt::Windows::UI::Xaml::Media;
    switch (kind) {
    case StatusKind::Working:
        m_statusText.Foreground(Media::SolidColorBrush({255, 80, 190, 255})); // accent blue
        m_statusText.Opacity(1.0);
        m_statusText.Text(L">> " + msg);
        break;
    case StatusKind::Success:
        m_statusText.Foreground(Media::SolidColorBrush({255, 100, 220, 100})); // green
        m_statusText.Opacity(1.0);
        m_statusText.Text(L"> " + msg);
        break;
    case StatusKind::Error:
        m_statusText.Foreground(Media::SolidColorBrush({255, 240, 80, 70})); // red
        m_statusText.Opacity(1.0);
        m_statusText.Text(L"! " + msg);
        break;
    default: // Info
        m_statusText.ClearValue(TextBlock::ForegroundProperty());
        m_statusText.Opacity(0.85);
        m_statusText.Text(msg);
        break;
    }
}

void MainPageController::SetRunning(bool running) {
    m_is_running.store(running);
    m_runButton.IsEnabled(!running);
    m_cancelButton.IsEnabled(running);
    m_loadingBar.Visibility(running ? Visibility::Visible : Visibility::Collapsed);
    if (!running) {
        m_at_bottom = true; // re-enable autoscroll for next generation
        if (m_flush_timer && m_flush_timer.IsEnabled()) {
            m_flush_timer.Stop();
            FlushTokenBuffer(); // drain any remaining tokens
        }
        m_promptInput.Focus(FocusState::Programmatic); // return focus to prompt after inference
    }
}

// ---------------------------------------------------------------------------
// Multi-turn chat helpers
// ---------------------------------------------------------------------------

void MainPageController::AddUserParagraph(std::wstring const& text) {
    using namespace winrt::Windows::UI::Xaml::Documents;
    namespace Media = winrt::Windows::UI::Xaml::Media;

    // "You:" label in bold
    Paragraph p;
    Run label;
    label.Text(L"You: ");
    label.FontWeight(winrt::Windows::UI::Text::FontWeights::Bold());
    p.Inlines().Append(label);
    Run content;
    content.Text(text);
    p.Inlines().Append(content);
    m_outputBody.Blocks().Append(p);

    // Empty separator paragraph
    m_outputBody.Blocks().Append(Paragraph());

    // "Assistant:" label paragraph; the streamed reply's blocks follow it
    // (#851), a plain first paragraph on the label's line.
    m_currentParagraph = Paragraph();
    Run alabel;
    alabel.Text(L"Assistant: ");
    alabel.FontWeight(winrt::Windows::UI::Text::FontWeights::Bold());
    m_currentParagraph.Inlines().Append(alabel);
    m_outputBody.Blocks().Append(m_currentParagraph);
    m_reply_text.clear();
    m_reply.start(m_currentParagraph);
}

winrt::fire_and_forget MainPageController::ShowDisclaimerIfNeeded() {
    auto self = shared_from_this();
    if (std::filesystem::exists(local_wpath(L"disclaimer.accepted")))
        co_return;

    // Yield once so XamlRoot is attached after Window.Content/Activate.
    co_await winrt::resume_foreground(m_root.Dispatcher());

    winrt::Windows::UI::Xaml::Controls::TextBlock body;
    body.TextWrapping(winrt::Windows::UI::Xaml::TextWrapping::Wrap);
    #ifdef XLLAMA_STORE_SKU
    body.Text(L"xllama runs language models on this device. Your prompts and replies "
              L"are processed on the console and are not sent to the developer. No model "
              L"comes with the app: after this notice you choose one, and the app "
              L"connects to the internet to download model files from Hugging Face only "
              L"when you choose a model. The download request shows your IP address "
              L"and the model you chose to the service that hosts the file. If you open "
              L"\"Report inappropriate generated content\" in Settings, your browser "
              L"opens a public GitHub page, and anything you submit there is visible on "
              L"GitHub. Generated text can be inaccurate, biased, or inappropriate. "
              L"Independent project, not affiliated with or endorsed by Microsoft.");
    #else
    body.Text(L"xllama runs language and image models on this device. Your prompts and "
              L"replies are processed on the console and are not sent to the developer. "
              L"The app connects to the internet to download model files only when you "
              L"start a download; the download request shows your IP address and the "
              L"model you chose to the service that hosts the file. If you turn on the "
              L"LAN API in Settings, other devices on your network can send prompts to "
              L"this console and read the replies. If you open \"Report inappropriate "
              L"generated content\" in Settings, your browser opens a public GitHub "
              L"page, and anything you submit there is visible on GitHub. Generated "
              L"text and images can be inaccurate, biased, or inappropriate. Independent "
              L"project, not affiliated with or endorsed by Microsoft.");
    #endif
    body.MaxWidth(520);

    // 720p TV-safe (~648 px high after 10 % overscan) leaves ~480 px after the
    // title and I understand button. Scroll rather than clip or shorten. The
    // TextBlock is not a tab stop, so the ScrollViewer itself must be; otherwise
    // the pad cannot move focus onto it and the end of the notice is unreachable.
    // ContentDialog still opens on the Primary button (DefaultButton); D-pad up
    // or the right stick then scrolls the text.
    winrt::Windows::UI::Xaml::Controls::ScrollViewer sv;
    sv.Content(body);
    sv.MaxHeight(400);
    sv.VerticalScrollBarVisibility(winrt::Windows::UI::Xaml::Controls::ScrollBarVisibility::Auto);
    sv.HorizontalScrollBarVisibility(
        winrt::Windows::UI::Xaml::Controls::ScrollBarVisibility::Disabled);
    sv.ZoomMode(winrt::Windows::UI::Xaml::Controls::ZoomMode::Disabled);
    sv.IsTabStop(true);
    sv.UseSystemFocusVisuals(true);
    sv.XYFocusKeyboardNavigation(
        winrt::Windows::UI::Xaml::Input::XYFocusKeyboardNavigationMode::Enabled);

    winrt::Windows::UI::Xaml::Controls::ContentDialog dlg;
    dlg.Title(winrt::box_value(L"Before you start"));
    dlg.Content(sv);
    dlg.PrimaryButtonText(L"I understand");
    dlg.DefaultButton(winrt::Windows::UI::Xaml::Controls::ContentDialogButton::Primary);
    dlg.XamlRoot(m_root.XamlRoot());
    ApTrackDialog(dlg);
    co_await dlg.ShowAsync();
    ::xllama::write_local_text("disclaimer.accepted", "1\n");
    StartChosenModelOrAsk();
}

} // namespace xllama

#endif // XLLAMA_UWP
