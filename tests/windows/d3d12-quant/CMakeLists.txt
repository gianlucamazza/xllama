cmake_minimum_required(VERSION 3.22)
project(xllama_quant_shader_test LANGUAGES CXX)

set(root "${CMAKE_CURRENT_LIST_DIR}/../../..")
add_executable(quant-shader-test quant.cpp
    "${root}/tests/windows/common/warp_device.cpp"
    "${root}/src/bridge/d3d12_compute.cpp"
    "${root}/src/bridge/d3d12_q8_quant.cpp")
target_compile_features(quant-shader-test PRIVATE cxx_std_17)
target_include_directories(quant-shader-test PRIVATE "${root}/src/bridge" "${root}/shaders/generated"
    "${root}/include" "${root}/tests/windows/common")
target_link_libraries(quant-shader-test PRIVATE d3d12 dxgi)
enable_testing()
add_test(NAME quant-shader-parity
    COMMAND quant-shader-test "${root}/tests/fixtures/q8_quant_activations")
set_tests_properties(quant-shader-parity PROPERTIES TIMEOUT 120)
