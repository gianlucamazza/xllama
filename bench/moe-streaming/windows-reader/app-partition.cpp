// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <winapifamily.h>
#if WINAPI_FAMILY != WINAPI_FAMILY_APP || WINAPI_FAMILY_PARTITION(WINAPI_PARTITION_DESKTOP)
    #error "The Reader must compile under the UWP app API partition"
#endif

// Check the exact same translation unit under the application API partition.
#include "uwp/windows_held_reader.cpp"
