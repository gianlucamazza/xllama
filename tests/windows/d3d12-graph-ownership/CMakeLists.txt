cmake_minimum_required(VERSION 3.22)
project(xllama_graph_ownership_test LANGUAGES C CXX)

if(NOT WIN32)
    message(FATAL_ERROR "This fixture requires Windows, WARP and the D3D12 debug layer")
endif()

set(root "${CMAKE_CURRENT_LIST_DIR}/../../..")
set(bridge "${root}/src/bridge")
set(ggml_root "${root}/llama.cpp/ggml")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
set(GGML_NATIVE OFF CACHE BOOL "")
set(GGML_OPENMP OFF CACHE BOOL "")
set(GGML_BUILD_TESTS OFF CACHE BOOL "")
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "")
add_subdirectory("${ggml_root}" ggml)

# graph.cpp hands the backend a WARP device and a queue it can block, then reads
# what the backend still holds through ggml_d3d12_internal.h.
add_executable(graph-ownership-test graph.cpp ../common/warp_device.cpp
    "${bridge}/ggml_d3d12_init.cpp" "${bridge}/ggml_d3d12_buffers.cpp"
    "${bridge}/ggml_d3d12_graph.cpp" "${bridge}/ggml_d3d12_device.cpp"
    "${bridge}/ggml_d3d12_selftest.cpp" "${bridge}/d3d12_q8_quant.cpp" "${bridge}/d3d12_compute.cpp"
    "${bridge}/ggml_d3d12_rules.cpp" "${bridge}/ggml_d3d12_emulation.cpp"
    "${bridge}/ggml_d3d12_report.cpp" "${bridge}/ggml_d3d12_stub.cpp"
    "${bridge}/platform.cpp" "${bridge}/path_utils.cpp" "${bridge}/local_knob.cpp")
if(EXISTS "${bridge}/d3d12_capabilities.cpp")
    target_sources(graph-ownership-test PRIVATE "${bridge}/d3d12_capabilities.cpp")
endif()
target_compile_features(graph-ownership-test PRIVATE cxx_std_17)
target_compile_definitions(graph-ownership-test PRIVATE XLLAMA_USE_LLAMA=1 NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_include_directories(graph-ownership-test PRIVATE "${root}/include" "${bridge}"
    "${CMAKE_CURRENT_LIST_DIR}/../common"
    "${root}/shaders/generated" "${ggml_root}/src" "${root}/llama.cpp/vendor")
target_link_libraries(graph-ownership-test PRIVATE ggml ggml-cpu d3d12 dxgi)

enable_testing()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-state")
# No knob files: graph.cpp passes its options (ggml_d3d12_set_options). The
# d3d12-cache harness keeps the file path, so both ways in stay covered.
add_test(NAME d3d12-graph-ownership COMMAND graph-ownership-test)
add_test(NAME d3d12-graph-ownership-uninstrumented
    COMMAND graph-ownership-test --no-dispatch-timing)
set_tests_properties(d3d12-graph-ownership d3d12-graph-ownership-uninstrumented PROPERTIES TIMEOUT 60
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-state")
