# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)
project(reader_verification LANGUAGES CXX)
enable_testing()
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(candidate "${root}/build/reader-candidate")
set(adapter "${candidate}/src/bridge/uwp/windows_held_reader.cpp")
add_executable(contributor-smoke "${candidate}/tests/windows/held-reader/smoke.cpp" "${adapter}")
add_executable(reader-lifetime lifetime.cpp)
foreach(target IN ITEMS contributor-smoke reader-lifetime)
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_include_directories(${target} PRIVATE "${candidate}/src/bridge" "${candidate}/include"
        "${root}/include" "${root}/llama.cpp/ggml/include")
    target_link_libraries(${target} PRIVATE bcrypt)
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES TIMEOUT 45)
endforeach()
