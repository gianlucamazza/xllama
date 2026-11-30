# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT

function(check_probe expected_output)
    execute_process(COMMAND "${CLI}" ${ARGN} RESULT_VARIABLE status
                    OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 10)
    if(PROBES_ENABLED)
        if(NOT status STREQUAL "0" OR NOT output MATCHES "${expected_output}")
            message(FATAL_ERROR "${ARGN} exited ${status}: ${output}${error}")
        endif()
    elseif(NOT status STREQUAL "1" OR NOT error MATCHES "benchmark probes are disabled")
        message(FATAL_ERROR "${ARGN} exited ${status}: ${output}${error}")
    endif()
    if(error MATCHES "SPEC_STATS|no .gguf file in model dir")
        message(FATAL_ERROR "${ARGN} entered model inference: ${error}")
    endif()
endfunction()

execute_process(COMMAND "${CLI}" --help RESULT_VARIABLE status OUTPUT_VARIABLE help TIMEOUT 10)
if(NOT status STREQUAL "0" OR NOT help MATCHES "--gpu-layers")
    message(FATAL_ERROR "inference help unavailable: ${help}")
endif()
if((PROBES_ENABLED AND NOT help MATCHES "--gpubw") OR
   (NOT PROBES_ENABLED AND help MATCHES "--gpubw"))
    message(FATAL_ERROR "--help disagrees with XLLAMA_BUILD_PROBES=${PROBES_ENABLED}")
endif()

check_probe("gpubw buffer=.*d3d12_ran=0" --gpubw)
check_probe("gpugemv kernel=.*d3d12_ran=0" --gpugemv)
check_probe("caps,-,host,[^\n]*d3d12 unavailable" --gpustep)
check_probe("rows=[1-9][0-9]* g1_headless=" --gpustep-verdict
            "${CMAKE_CURRENT_LIST_DIR}/../bench/results/phase15-gpustep-d1.csv")
check_probe("read_gbs=119.07 checksum_ok=1 d3d12_ran=1 => PASS\nrows=1 passed=1" --gpubw-verdict
            "${CMAKE_CURRENT_LIST_DIR}/../bench/results/phase15-gpubw.csv")
check_probe("median kernel=rows packed_gbs=143.06 g1_all3=1 ladder=K3.*campaign_verdict=K3 kernel=rows"
            --gpugemv-verdict "${CMAKE_CURRENT_LIST_DIR}/../bench/results/phase15-gpugemv-h63.csv")

if(PROBES_ENABLED)
    set(archive "${CMAKE_CURRENT_LIST_DIR}/../bench/results/phase15-gpustep-d1.csv")
    file(STRINGS "${archive}" header LIMIT_COUNT 1)
    set(receipt "${CMAKE_CURRENT_BINARY_DIR}/gpustep-incomplete.csv")
    file(WRITE "${receipt}" "${header}\n")
    execute_process(COMMAND "${CLI}" --gpustep-verdict "${receipt}" TIMEOUT 10
                    RESULT_VARIABLE status OUTPUT_VARIABLE output)
    file(REMOVE "${receipt}")
    if(NOT status STREQUAL "1" OR NOT output MATCHES "ladder=NotAVerdict")
        message(FATAL_ERROR "incomplete GPU-step evidence returned ${status}: ${output}")
    endif()
    # A receipt with no row is not a pass for the other two gates either.
    foreach(probe gpubw gpugemv)
        file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/../bench/results/phase15-${probe}.csv" header
             LIMIT_COUNT 1)
        set(receipt "${CMAKE_CURRENT_BINARY_DIR}/${probe}-incomplete.csv")
        file(WRITE "${receipt}" "${header}\n")
        execute_process(COMMAND "${CLI}" --${probe}-verdict "${receipt}" TIMEOUT 10
                        RESULT_VARIABLE status OUTPUT_VARIABLE output)
        file(REMOVE "${receipt}")
        if(NOT status STREQUAL "1")
            message(FATAL_ERROR "empty ${probe} evidence returned ${status}: ${output}")
        endif()
    endforeach()
endif()
