# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# Cross toolchain for scripts/check-win-link.sh: clang-cl and lld-link against
# a local xwin splat (MSVC CRT + Windows SDK). It links the Windows test
# harnesses on Linux so an unresolved or duplicate symbol shows up before CI.
# It produces nothing that ships; MSVC remains the reference compiler.
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)

if(NOT DEFINED XWIN_ROOT)
    set(XWIN_ROOT "$ENV{UWP_XWIN_ROOT}")
endif()
if(NOT XWIN_ROOT)
    set(XWIN_ROOT "$ENV{HOME}/.cache/uwp-crossbuild/xwin")
endif()
# try_compile projects must see the same splat.
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES XWIN_ROOT)

# XLLAMA_LLVM_SUFFIX selects versioned tools, for example "-19" on a runner
# whose default Clang is older than the MSVC STL accepts.
set(_sfx "$ENV{XLLAMA_LLVM_SUFFIX}")
set(CMAKE_C_COMPILER "clang-cl${_sfx}")
set(CMAKE_CXX_COMPILER "clang-cl${_sfx}")
set(CMAKE_LINKER "lld-link${_sfx}")
set(CMAKE_AR "llvm-lib${_sfx}")
set(CMAKE_RC_COMPILER "llvm-rc${_sfx}")
set(CMAKE_MT "llvm-mt${_sfx}")
set(CMAKE_C_COMPILER_TARGET x86_64-pc-windows-msvc)
set(CMAKE_CXX_COMPILER_TARGET x86_64-pc-windows-msvc)

set(_xwin_includes
    "/imsvc ${XWIN_ROOT}/crt/include /imsvc ${XWIN_ROOT}/sdk/include/ucrt \
/imsvc ${XWIN_ROOT}/sdk/include/um /imsvc ${XWIN_ROOT}/sdk/include/shared \
/imsvc ${XWIN_ROOT}/sdk/include/winrt")
set(CMAKE_C_FLAGS_INIT "${_xwin_includes}")
set(CMAKE_CXX_FLAGS_INIT "${_xwin_includes} /EHsc")
set(_xwin_libs
    "/libpath:${XWIN_ROOT}/crt/lib/x86_64 /libpath:${XWIN_ROOT}/sdk/lib/um/x86_64 \
/libpath:${XWIN_ROOT}/sdk/lib/ucrt/x86_64")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${_xwin_libs}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${_xwin_libs}")

# The splat has the release CRT only.
set(CMAKE_TRY_COMPILE_CONFIGURATION Release)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreadedDLL)

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
