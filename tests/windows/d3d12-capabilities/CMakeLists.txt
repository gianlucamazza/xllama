cmake_minimum_required(VERSION 3.22)
project(xllama_d3d12_capabilities_test LANGUAGES CXX)

if(NOT WIN32)
    message(FATAL_ERROR "This reference test requires the Windows desktop SDK and WARP")
endif()

set(root "${CMAKE_CURRENT_LIST_DIR}/../../..")
add_executable(d3d12-capabilities-test capabilities.cpp "${root}/src/bridge/d3d12_capabilities.cpp")
target_compile_features(d3d12-capabilities-test PRIVATE cxx_std_17)
target_compile_definitions(d3d12-capabilities-test PRIVATE XLLAMA_USE_LLAMA=1)
target_include_directories(d3d12-capabilities-test PRIVATE "${root}/include" "${root}/src/bridge"
                           "${root}/llama.cpp/vendor")
target_link_libraries(d3d12-capabilities-test PRIVATE dxgi)

enable_testing()
add_test(NAME warp-device-capabilities COMMAND d3d12-capabilities-test)
