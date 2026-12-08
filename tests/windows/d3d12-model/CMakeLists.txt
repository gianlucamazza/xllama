cmake_minimum_required(VERSION 3.22)
project(xllama_model_logit_test LANGUAGES C CXX)

set(root "${CMAKE_CURRENT_LIST_DIR}/../../..")
set(bridge "${root}/src/bridge")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
set(GGML_NATIVE OFF CACHE BOOL "")
set(GGML_OPENMP OFF CACHE BOOL "")
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "")
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "")
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "")
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "")
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "")
set(LLAMA_BUILD_APP OFF CACHE BOOL "")
add_subdirectory("${root}/llama.cpp" llama-build)
add_executable(model-logits capture.cpp "${bridge}/tensor_capture_eval.cpp")
target_compile_features(model-logits PRIVATE cxx_std_17)
target_compile_definitions(model-logits PRIVATE XLLAMA_USE_LLAMA=1)
target_include_directories(model-logits PRIVATE "${root}/include" "${bridge}" "${root}/llama.cpp/vendor")
target_link_libraries(model-logits PRIVATE llama ggml-cpu)

if(WIN32)
    target_sources(model-logits PRIVATE ../common/warp_device.cpp
        "${bridge}/ggml_d3d12_init.cpp" "${bridge}/ggml_d3d12_buffers.cpp"
        "${bridge}/ggml_d3d12_graph.cpp" "${bridge}/ggml_d3d12_device.cpp"
        "${bridge}/ggml_d3d12_selftest.cpp" "${bridge}/d3d12_q8_quant.cpp" "${bridge}/d3d12_compute.cpp"
        "${bridge}/ggml_d3d12_rules.cpp" "${bridge}/ggml_d3d12_emulation.cpp"
        "${bridge}/ggml_d3d12_report.cpp" "${bridge}/ggml_d3d12_stub.cpp"
        "${bridge}/platform.cpp" "${bridge}/path_utils.cpp" "${bridge}/local_knob.cpp")
    if(EXISTS "${bridge}/d3d12_capabilities.cpp")
        target_sources(model-logits PRIVATE "${bridge}/d3d12_capabilities.cpp")
    endif()
    target_compile_definitions(model-logits PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_include_directories(model-logits PRIVATE "${root}/shaders/generated" "${root}/llama.cpp/ggml/src"
        "${CMAKE_CURRENT_LIST_DIR}/../common")
    target_link_libraries(model-logits PRIVATE d3d12 dxgi)
endif()
set_target_properties(model-logits PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/capture"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/capture")

# #833: the bench CSV's D3D12 columns through the real run_inference and
# write_bench_csv, with the bridge sources those two reach under
# XLLAMA_USE_LLAMA. Built on both runners: WARP must fill the four cells, the
# Linux CPU arm (no D3D12 device) must leave them empty.
add_executable(bench-row bench-row.cpp
    "${bridge}/inference.cpp" "${bridge}/tensor_capture_eval.cpp" "${bridge}/bench.cpp"
    "${bridge}/chat_prompt.cpp"
    "${bridge}/memory_admission.cpp"
    "${bridge}/thinking_split.cpp" "${bridge}/prompt_budget.cpp" "${bridge}/reasoning_budget.cpp"
    "${bridge}/ggml_d3d12_init.cpp" "${bridge}/ggml_d3d12_buffers.cpp"
    "${bridge}/ggml_d3d12_graph.cpp" "${bridge}/ggml_d3d12_device.cpp"
    "${bridge}/ggml_d3d12_selftest.cpp" "${bridge}/d3d12_q8_quant.cpp"
    "${bridge}/ggml_d3d12_rules.cpp" "${bridge}/ggml_d3d12_emulation.cpp"
    "${bridge}/ggml_d3d12_report.cpp" "${bridge}/ggml_d3d12_stub.cpp"
    "${bridge}/platform.cpp" "${bridge}/path_utils.cpp" "${bridge}/local_knob.cpp")
target_compile_features(bench-row PRIVATE cxx_std_17)
target_compile_definitions(bench-row PRIVATE XLLAMA_USE_LLAMA=1)
target_include_directories(bench-row PRIVATE "${root}/include" "${bridge}" "${root}/llama.cpp/vendor")
target_link_libraries(bench-row PRIVATE llama ggml-cpu)
if(WIN32)
    target_sources(bench-row PRIVATE ../common/warp_device.cpp "${bridge}/d3d12_compute.cpp"
        "${bridge}/d3d12_capabilities.cpp")
    target_compile_definitions(bench-row PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_include_directories(bench-row PRIVATE "${root}/shaders/generated" "${root}/llama.cpp/ggml/src"
        "${CMAKE_CURRENT_LIST_DIR}/../common")
    target_link_libraries(bench-row PRIVATE d3d12 dxgi)
endif()
set_target_properties(bench-row PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/capture"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/capture")
