// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#ifdef XLLAMA_UWP

    // <windows.h> must come before winrt headers; wWinMain uses HINSTANCE/PWSTR.
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    // WIN32_LEAN_AND_MEAN omits objbase.h (which includes unknwn.h). winrt/base.h
    // has a static_assert requiring IUnknown to be defined first, so include it
    // explicitly before any C++/WinRT header.
    #include <unknwn.h>

    #include <winrt/Windows.ApplicationModel.Activation.h>
    #include <winrt/Windows.ApplicationModel.Core.h>
    #include <winrt/Windows.Foundation.Collections.h>
    #include <winrt/Windows.Foundation.h>
    #include <winrt/Windows.Security.Cryptography.Core.h>
    #include <winrt/Windows.Security.Cryptography.h>
    #include <winrt/Windows.Storage.Streams.h>
    #include <winrt/Windows.Storage.h>
    #include <winrt/Windows.System.Profile.h>
    #include <winrt/Windows.System.h>
    #include <winrt/Windows.UI.Core.h>
    #include <winrt/Windows.UI.Text.h>
    #include <winrt/Windows.UI.ViewManagement.h>
    #include <winrt/Windows.UI.Xaml.Automation.Peers.h>
    #include <winrt/Windows.UI.Xaml.Automation.Provider.h>
    #include <winrt/Windows.UI.Xaml.Automation.h>
    #include <winrt/Windows.UI.Xaml.Controls.Primitives.h>
    #include <winrt/Windows.UI.Xaml.Controls.h>
    #include <winrt/Windows.UI.Xaml.Documents.h>
    #include <winrt/Windows.UI.Xaml.Input.h>
    #include <winrt/Windows.UI.Xaml.Interop.h>
    #include <winrt/Windows.UI.Xaml.Markup.h>
    #include <winrt/Windows.UI.Xaml.Media.h>
    #include <winrt/Windows.UI.Xaml.Navigation.h>
    #include <winrt/Windows.UI.Xaml.h>
    #include <winrt/Windows.Web.Http.Filters.h>
    #include <winrt/Windows.Web.Http.Headers.h>
    #include <winrt/Windows.Web.Http.h>
    #include <winrt/base.h>
#endif // XLLAMA_UWP
