cmake_minimum_required(VERSION 3.22)
project(xllama_probe_ownership LANGUAGES CXX)

if(NOT WIN32)
    message(FATAL_ERROR "This fixture needs Windows, WARP and the D3D12 debug layer")
endif()

set(root "${CMAKE_CURRENT_LIST_DIR}/../../..")
add_executable(probe-ownership ownership.cpp "${root}/src/bridge/d3d12_compute.cpp")
target_compile_features(probe-ownership PRIVATE cxx_std_17)
target_include_directories(probe-ownership PRIVATE "${root}/src/bridge" "${root}/include")
target_link_libraries(probe-ownership PRIVATE d3d12 dxgi)

enable_testing()
add_test(NAME warp-probe-ownership COMMAND probe-ownership)
set_tests_properties(warp-probe-ownership PROPERTIES TIMEOUT 60)
