cmake_minimum_required(VERSION 3.22)
project(xllama_cache_graph_test LANGUAGES C CXX)

set(root "${CMAKE_CURRENT_LIST_DIR}/../../..")
set(ggml_root "${root}/llama.cpp/ggml")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
set(GGML_NATIVE OFF CACHE BOOL "")
set(GGML_OPENMP OFF CACHE BOOL "")
set(GGML_BUILD_TESTS OFF CACHE BOOL "")
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "")
add_subdirectory("${ggml_root}" ggml)

set(bridge "${root}/src/bridge")
add_executable(cache-graph-test cache.cpp ../common/warp_device.cpp
    "${bridge}/ggml_d3d12_init.cpp" "${bridge}/ggml_d3d12_buffers.cpp"
    "${bridge}/ggml_d3d12_graph.cpp" "${bridge}/ggml_d3d12_device.cpp"
    "${bridge}/ggml_d3d12_selftest.cpp" "${bridge}/d3d12_q8_quant.cpp" "${bridge}/d3d12_compute.cpp"
    "${bridge}/ggml_d3d12_rules.cpp" "${bridge}/ggml_d3d12_emulation.cpp"
    "${bridge}/ggml_d3d12_report.cpp" "${bridge}/ggml_d3d12_stub.cpp"
    "${bridge}/platform.cpp" "${bridge}/path_utils.cpp" "${bridge}/local_knob.cpp")
if(EXISTS "${bridge}/d3d12_capabilities.cpp")
    target_sources(cache-graph-test PRIVATE "${bridge}/d3d12_capabilities.cpp")
endif()
target_compile_features(cache-graph-test PRIVATE cxx_std_17)
target_compile_definitions(cache-graph-test PRIVATE XLLAMA_USE_LLAMA=1 NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_include_directories(cache-graph-test PRIVATE "${root}/include" "${bridge}" "${root}/shaders/generated"
    "${CMAKE_CURRENT_LIST_DIR}/../common"
    "${ggml_root}/src" "${root}/llama.cpp/vendor")
target_link_libraries(cache-graph-test PRIVATE ggml ggml-cpu d3d12 dxgi)
# cache.cpp hands the backend a WARP device (ggml_d3d12_set_device). All buffer,
# shader, graph, quantization and fence code comes from the normal sources.

enable_testing()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-state")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/test-state/d3d12-bias-add.txt" "1\n")
add_test(NAME d3d12-cache-graph COMMAND cache-graph-test)
# The harness also runs the full selftest (the Q8_0 signing proof), so the
# timeout covers software-rasterized matmuls, not just the cache graphs.
set_tests_properties(d3d12-cache-graph PROPERTIES TIMEOUT 600
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-state")
