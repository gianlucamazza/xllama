cmake_minimum_required(VERSION 3.22)
project(xllama LANGUAGES CXX C)

# The language is C++17 on every build (AGENTS.md; the UWP projects set
# stdcpp17). cxx_std_17 below is only a minimum: without this a compiler whose
# default is newer (GCC 16 defaults to gnu++20) builds another dialect, where
# for example std::filesystem::u8path is deprecated and -Werror fails a build
# that CI on an older default never sees.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ------------------------------------------------------------------
# Options
# ------------------------------------------------------------------
set(XLLAMA_TARGET "linux" CACHE STRING "Build target: linux, gdk-pc or uwp")
set_property(CACHE XLLAMA_TARGET PROPERTY STRINGS linux gdk-pc uwp)

option(XLLAMA_BUILD_TESTS    "Build unit tests" OFF)
option(XLLAMA_ENABLE_ASAN    "Enable AddressSanitizer" OFF)
option(XLLAMA_ENABLE_UBSAN   "Enable UndefinedBehaviourSanitizer" OFF)
option(XLLAMA_WARNINGS_AS_ERRORS "Treat compiler warnings in xllama's own sources as errors (the linux-test preset sets ON)" OFF)
option(XLLAMA_ENABLE_ORT "Also build the ONNX Runtime GenAI backend (CPU), as the unified UWP package does" OFF)
set(XLLAMA_ORT_GENAI_ROOT "" CACHE PATH "ONNX Runtime GenAI prefix with include/ort_genai_c.h and lib/libonnxruntime-genai.so (scripts/fetch-ort-genai.py)")
option(XLLAMA_BUILD_PROBES   "Build benchmarking probes (membw, diskbw, gpubw, gpugemv, gpustep, ramceil)" ON)
option(XLLAMA_ENABLE_MOE_STREAMING "Experimental: stream routed MoE experts from the GGUF on the CPU (#480; needs scripts/apply-moe-patches.sh)" OFF)

# ------------------------------------------------------------------
# Target selection
# ------------------------------------------------------------------
if(XLLAMA_TARGET STREQUAL "uwp")
    message(FATAL_ERROR
        "XLLAMA_TARGET=uwp is not supported via CMake directly.\n"
        "UWP packaging requires MSVC and the Windows SDK.\n"
        "On Windows, run: .\\scripts\\build-uwp.ps1\n"
        "See docs/uwp-constraints.md for details.")
endif()

if(XLLAMA_TARGET STREQUAL "gdk-pc")
    if(NOT WIN32 OR NOT MSVC OR NOT MSVC_CXX_ARCHITECTURE_ID STREQUAL "x64")
        message(FATAL_ERROR "gdk-pc requires a Windows x64 MSVC-compatible toolchain")
    endif()
    set(XLLAMA_GDK_GAMEKIT "" CACHE PATH "Microsoft.GDK.PC GRDK/GameKit directory")
    if(NOT EXISTS "${XLLAMA_GDK_GAMEKIT}/Include/grdk.h" OR
       NOT EXISTS "${XLLAMA_GDK_GAMEKIT}/Include/XGameRuntimeInit.h" OR
       NOT EXISTS "${XLLAMA_GDK_GAMEKIT}/Lib/amd64/xgameruntime.lib")
        message(FATAL_ERROR "Set XLLAMA_GDK_GAMEKIT to GRDK/GameKit from Microsoft.GDK.PC")
    endif()
    if(XLLAMA_ENABLE_ORT OR XLLAMA_ENABLE_MOE_STREAMING OR XLLAMA_BUILD_TESTS OR
       XLLAMA_ENABLE_ASAN OR XLLAMA_ENABLE_UBSAN)
        message(FATAL_ERROR "gdk-pc supports the GGUF core, smoke and Lantern Gate demo")
    endif()
    set(XLLAMA_BUILD_PROBES OFF)
    set(XLLAMA_HOST_TOOLS OFF)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
    add_compile_options(/utf-8 /bigobj)
elseif(NOT XLLAMA_TARGET STREQUAL "linux")
    message(FATAL_ERROR "Unknown XLLAMA_TARGET '${XLLAMA_TARGET}'. Valid values: linux, gdk-pc, uwp.")
else()
    set(XLLAMA_HOST_TOOLS ON)
endif()

message(STATUS "xllama: building for target=${XLLAMA_TARGET}")

# ------------------------------------------------------------------
# llama.cpp sub-project
# ------------------------------------------------------------------
# ISA baseline. The old LLAMA_NATIVE/LLAMA_AVX2/... spellings are inert here:
# llama.cpp maps deprecated vars only when truthy, and the AVX2/F16C/FMA ones
# have no GGML_* mapping at all — set the GGML_* vars directly.
option(XLLAMA_NATIVE_OPT "Tune ggml for the build host CPU (-march=native) instead of portable AVX2" OFF)
if(XLLAMA_NATIVE_OPT)
    set(GGML_NATIVE       ON  CACHE BOOL "" FORCE)
else()
    set(GGML_NATIVE       OFF CACHE BOOL "" FORCE)
    set(GGML_AVX2         ON  CACHE BOOL "" FORCE)
    set(GGML_F16C         ON  CACHE BOOL "" FORCE)
    set(GGML_FMA          ON  CACHE BOOL "" FORCE)
endif()
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  ${XLLAMA_HOST_TOOLS} CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
# Host tooling (LoRA merge, quantize, …). Subdirectory mode defaults these OFF
# (LLAMA_STANDALONE=OFF); force ON so scripts/lora-spike can build llama-export-lora.
set(LLAMA_BUILD_COMMON    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     ${XLLAMA_HOST_TOOLS} CACHE BOOL "" FORCE)

# Every build compiles the patched pin (patches/README.md): host tests must run
# the llama.cpp source the console ships. Configure checks, never applies, so
# the submodule is only modified by an explicit scripts/apply-llama-patches.sh.
file(GLOB XLLAMA_LLAMA_PATCHES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/patches/0*-*.patch")
execute_process(
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/apply-llama-patches.sh" --check
    RESULT_VARIABLE XLLAMA_PATCH_CHECK
    OUTPUT_VARIABLE XLLAMA_PATCH_CHECK_OUT
    ERROR_VARIABLE XLLAMA_PATCH_CHECK_OUT)
if(NOT XLLAMA_PATCH_CHECK EQUAL 0)
    message(FATAL_ERROR "${XLLAMA_PATCH_CHECK_OUT}"
                        "llama.cpp patches are not applied. Run: scripts/apply-llama-patches.sh")
endif()
message(STATUS "${XLLAMA_PATCH_CHECK_OUT}")

# The optional MoE patches (patches/moe/) change ggml's CPU MUL_MAT_ID and the
# llama loader. Their presence must match the option both ways, so an ordinary
# build never compiles them and a streaming build never silently lacks them.
file(GLOB XLLAMA_MOE_PATCHES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/patches/moe/*.patch")
if(XLLAMA_ENABLE_MOE_STREAMING)
    set(XLLAMA_MOE_PATCH_MODE --check)
    set(XLLAMA_MOE_PATCH_HINT "XLLAMA_ENABLE_MOE_STREAMING=ON needs the MoE patches. Run: scripts/apply-moe-patches.sh")
else()
    set(XLLAMA_MOE_PATCH_MODE --check-absent)
    set(XLLAMA_MOE_PATCH_HINT "llama.cpp carries the optional MoE patches. Configure with -DXLLAMA_ENABLE_MOE_STREAMING=ON, or run: scripts/apply-moe-patches.sh --revert")
endif()
execute_process(
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/apply-moe-patches.sh" ${XLLAMA_MOE_PATCH_MODE}
    RESULT_VARIABLE XLLAMA_MOE_PATCH_CHECK
    OUTPUT_VARIABLE XLLAMA_MOE_PATCH_CHECK_OUT
    ERROR_VARIABLE XLLAMA_MOE_PATCH_CHECK_OUT)
if(NOT XLLAMA_MOE_PATCH_CHECK EQUAL 0)
    message(FATAL_ERROR "${XLLAMA_MOE_PATCH_CHECK_OUT}" "${XLLAMA_MOE_PATCH_HINT}")
endif()
message(STATUS "${XLLAMA_MOE_PATCH_CHECK_OUT}")

# Set directory options before creating targets so llama-common, llama and the
# ggml C/C++ backends receive the same instrumentation as their callers.
if(XLLAMA_ENABLE_ASAN OR XLLAMA_ENABLE_UBSAN)
    add_compile_options(-fno-omit-frame-pointer)
endif()
if(XLLAMA_ENABLE_ASAN)
    add_compile_options(-fsanitize=address)
    add_link_options(-fsanitize=address)
endif()
if(XLLAMA_ENABLE_UBSAN)
    add_compile_options(-fsanitize=undefined)
    add_link_options(-fsanitize=undefined)
endif()

add_subdirectory(llama.cpp)

# md4c (vendor/md4c, pinned in vendor/md4c/SHA256SUMS): the Markdown parser of
# the console chat view (#851). Third-party C, built with its own flags like
# llama.cpp; xllama includes it as a system header.
add_library(md4c STATIC vendor/md4c/md4c.c)
target_include_directories(md4c SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/vendor/md4c)
set_target_properties(md4c PROPERTIES C_STANDARD 99 POSITION_INDEPENDENT_CODE ON)

# ------------------------------------------------------------------
# xllama library (shared between CLI and UWP)
# ------------------------------------------------------------------
add_library(xllama STATIC
    src/bridge/inference.cpp
    src/bridge/tensor_capture_eval.cpp
    src/bridge/session.cpp
    src/bridge/dialogue.cpp
    src/bridge/session_llama.cpp
    src/bridge/session_ort.cpp
    src/bridge/asr.cpp
    src/bridge/embedding.cpp
    src/bridge/rerank.cpp
    src/bridge/kv_store.cpp
    src/bridge/bench.cpp
    src/bridge/platform.cpp
    src/bridge/path_utils.cpp
    src/bridge/local_knob.cpp
    src/bridge/app_settings.cpp
    src/bridge/model_sampling.cpp
    src/bridge/utf8_utils.cpp
    src/bridge/chat_prompt.cpp
    src/bridge/prompt_budget.cpp
    src/bridge/memory_admission.cpp
    src/bridge/api_discovery.cpp
    src/bridge/api_ollama.cpp
    src/bridge/api_chat_wire.cpp
    src/bridge/api_request_fields.cpp
    src/bridge/reasoning_budget.cpp
    src/bridge/reasoning_control.cpp
    src/bridge/response_format.cpp
    src/bridge/thinking_split.cpp
    src/bridge/tool_budget.cpp
    src/bridge/moe_streaming.cpp
    src/bridge/http_framing.cpp
    src/bridge/api_auth.cpp
    src/bridge/api_host.cpp
    src/bridge/api_origin.cpp
    src/bridge/multipart.cpp
    src/bridge/api_transcription.cpp
    src/bridge/api_rerank.cpp
    src/bridge/api_delete.cpp
    src/bridge/audio_pcm.cpp
    src/bridge/mic_select.cpp
    src/bridge/dictation.cpp
    src/bridge/sse.cpp
    src/bridge/stop_sequence_filter.cpp
    src/bridge/tool_transcript.cpp
    src/bridge/tool_request.cpp
    src/bridge/tool_template.cpp
    src/bridge/train_render.cpp
    src/bridge/training.cpp
    src/bridge/device_train.cpp
    src/bridge/preference_capture.cpp
    src/bridge/personalize.cpp
    src/bridge/chat_markdown.cpp
    src/bridge/trained_model.cpp
    src/bridge/autopilot.cpp
    src/bridge/capture_probe.cpp
    src/bridge/catalogue.cpp
    src/bridge/model_recommendation.cpp
    src/bridge/d3d12_capabilities.cpp
    src/bridge/d3d12_compute.cpp
    src/bridge/d3d12_fault_probe.cpp
    src/bridge/d3d12_q8_quant.cpp
    src/bridge/d3d12_queue_probe.cpp
    src/bridge/ggml_d3d12_buffers.cpp
    src/bridge/ggml_d3d12_device.cpp
    src/bridge/ggml_d3d12_emulation.cpp
    src/bridge/ggml_d3d12_graph.cpp
    src/bridge/ggml_d3d12_init.cpp
    src/bridge/ggml_d3d12_report.cpp
    src/bridge/ggml_d3d12_rules.cpp
    src/bridge/ggml_d3d12_selftest.cpp
    src/bridge/ggml_d3d12_stub.cpp
)

# q8_K nearest_int is a separate fp32 product plus ggml's magic add. Contracting
# that into an FMA is a different value; keep the two operations distinct.
if(MSVC)
    set_source_files_properties(src/bridge/d3d12_q8_quant.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
else()
    set_source_files_properties(src/bridge/d3d12_q8_quant.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# Optional benchmarking probes (membw, diskbw, gpubw, gpugemv, gpustep, ramceil)
if(XLLAMA_ENABLE_MOE_STREAMING)
    target_compile_definitions(xllama PUBLIC XLLAMA_MOE_STREAMING=1)
    target_sources(xllama PRIVATE src/bridge/moe_expert_stream.cpp)
endif()

if(XLLAMA_BUILD_PROBES)
    target_compile_definitions(xllama PUBLIC XLLAMA_BUILD_PROBES=1)
    target_sources(xllama PRIVATE
        src/bridge/membw.cpp
        src/bridge/diskbw.cpp
        src/bridge/gpubw.cpp
        src/bridge/gpugemv.cpp
        src/bridge/gpustep.cpp
        src/bridge/ramceil.cpp
    )
endif()

target_compile_features(xllama PUBLIC cxx_std_17)

# Warnings for xllama's own sources only: llama.cpp and ggml keep their flags.
# The linux-test preset (required CI) sets XLLAMA_WARNINGS_AS_ERRORS=ON.
if(MSVC)
    set(XLLAMA_WARNING_FLAGS /W3)
else()
    set(XLLAMA_WARNING_FLAGS -Wall -Wextra)
endif()
if(XLLAMA_WARNINGS_AS_ERRORS)
    list(APPEND XLLAMA_WARNING_FLAGS "$<IF:$<BOOL:${MSVC}>,/WX,-Werror>")
endif()
target_compile_options(xllama PRIVATE ${XLLAMA_WARNING_FLAGS})
# Upstream headers (llama, ggml, llama-common's jinja) are included as system
# headers so their own warnings do not count against xllama. GCC and Clang drop
# a -I that duplicates an -isystem directory.
foreach(upstream llama llama-common ggml)
    get_target_property(upstream_includes ${upstream} INTERFACE_INCLUDE_DIRECTORIES)
    if(upstream_includes)
        target_include_directories(xllama SYSTEM PRIVATE ${upstream_includes})
    endif()
endforeach()

target_include_directories(xllama PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(xllama PRIVATE md4c)
# The d3d12 ggml backend implements ggml-backend-impl.h, which ggml keeps internal.
if(WIN32)
    target_include_directories(xllama SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/ggml/src)
endif()
# AOT DXIL blobs for Phase 15 gpubw (#211) / gpugemv (#228); host builds do not link D3D12.
target_include_directories(xllama PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/generated
)

# llama-common renders and parses GGUF chat templates for client-side tool
# proposals. The HTTP server stays off: this is not llama.cpp/tools/server.
# llama-common is listed first so its references to libllama resolve.
# vendor::hash (llama.cpp/vendor/hash): SHA-256 of a training dataset.
target_link_libraries(xllama PRIVATE llama-common vendor::hash PUBLIC llama)

if(XLLAMA_TARGET STREQUAL "gdk-pc")
    target_compile_definitions(xllama PUBLIC XLLAMA_USE_LLAMA=1 _GAMING_DESKTOP=1)
    target_compile_definitions(xllama PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_include_directories(xllama SYSTEM PUBLIC "${XLLAMA_GDK_GAMEKIT}/Include")
    target_link_libraries(xllama PRIVATE d3d12 dxgi dxguid)
    add_executable(xllama-gdk-smoke tests/gdk-pc/smoke.cpp)
    target_compile_definitions(xllama-gdk-smoke PRIVATE _CRT_SECURE_NO_WARNINGS)
    add_executable(xllama-lantern-gate WIN32 demo/lantern-gate/main.cpp)
    set_target_properties(xllama-lantern-gate PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/lantern-gate")
    target_compile_definitions(xllama-lantern-gate PRIVATE NOMINMAX UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
    target_link_libraries(xllama-lantern-gate PRIVATE d2d1 dwrite xinput)

    function(xllama_gdk_app target directory)
        target_link_libraries(${target} PRIVATE xllama
            "${XLLAMA_GDK_GAMEKIT}/Lib/amd64/xgameruntime.lib")
        set(assets ${ARGN} "${CMAKE_CURRENT_SOURCE_DIR}/${directory}/MicrosoftGame.config"
            "${CMAKE_CURRENT_SOURCE_DIR}/uwp/Assets/StoreLogo.png"
            "${CMAKE_CURRENT_SOURCE_DIR}/uwp/Assets/Square150x150Logo.png"
            "${CMAKE_CURRENT_SOURCE_DIR}/uwp/Assets/Square44x44Logo.png")
        set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${assets})
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${assets}
                "$<TARGET_FILE_DIR:${target}>" VERBATIM)
    endfunction()
    xllama_gdk_app(xllama-gdk-smoke tests/gdk-pc)
    xllama_gdk_app(xllama-lantern-gate demo/lantern-gate
        "${CMAKE_CURRENT_SOURCE_DIR}/demo/lantern-gate/Play.cmd")
    return()
endif()

target_sources(xllama PRIVATE src/bridge/cli.cpp)
target_compile_definitions(xllama PUBLIC
    XLLAMA_LINUX=1
    XLLAMA_USE_LLAMA=1
    XLLAMA_DEVICE_TRAIN=1
)

# Unified build: both backends, chosen per model at runtime (Session::backend_for),
# as in the UWP package. Linux links the upstream CPU release of the ORT GenAI
# version the package pins (uwp/packages.config); DirectML stays UWP-only.
if(XLLAMA_ENABLE_ORT)
    if(NOT XLLAMA_ORT_GENAI_ROOT)
        message(FATAL_ERROR "XLLAMA_ENABLE_ORT needs XLLAMA_ORT_GENAI_ROOT; run scripts/fetch-ort-genai.py")
    endif()
    find_path(XLLAMA_ORT_GENAI_INCLUDE ort_genai_c.h PATHS "${XLLAMA_ORT_GENAI_ROOT}/include"
              NO_DEFAULT_PATH REQUIRED)
    find_library(XLLAMA_ORT_GENAI_LIB onnxruntime-genai PATHS "${XLLAMA_ORT_GENAI_ROOT}/lib"
                 NO_DEFAULT_PATH REQUIRED)
    target_include_directories(xllama SYSTEM PUBLIC ${XLLAMA_ORT_GENAI_INCLUDE})
    target_link_libraries(xllama PUBLIC ${XLLAMA_ORT_GENAI_LIB})
    target_compile_definitions(xllama PUBLIC XLLAMA_USE_ORT=1)
endif()

# ------------------------------------------------------------------
# xllama-cli
# ------------------------------------------------------------------
add_executable(xllama-cli src/main.cpp)

target_link_libraries(xllama-cli PRIVATE xllama)

target_compile_options(xllama-cli PRIVATE
    -fno-omit-frame-pointer
    ${XLLAMA_WARNING_FLAGS}
)

set_target_properties(xllama-cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ------------------------------------------------------------------
# Install
# ------------------------------------------------------------------
install(TARGETS xllama-cli xllama
    RUNTIME DESTINATION bin
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
)

# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------
if(XLLAMA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    enable_testing()
    add_subdirectory(tests)
endif()

message(STATUS "xllama: xllama-cli target configured — build with: cmake --build . -j")
