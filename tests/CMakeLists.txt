# Exercise the same usage requirements as an application linking the static core.
add_executable(test-sdk-consumer test_sdk_consumer.cpp)
target_link_libraries(test-sdk-consumer PRIVATE xllama)
add_test(NAME test-sdk-consumer COMMAND test-sdk-consumer)

add_executable(lantern-review ../demo/lantern-gate/review.cpp)
target_link_libraries(lantern-review PRIVATE xllama)
add_test(NAME lantern-route COMMAND lantern-review)

# The ```cpp example blocks of docs/sdk/ compile and link against the same
# target (scripts/sdk-doc-examples.py). A whole program is its own executable;
# runs of statements share one, built but not run: they need models on disk.
# Editing a Markdown file under docs/sdk/ reconfigures, so the build follows it.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
file(GLOB XLLAMA_SDK_DOCS CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/docs/sdk/*.md")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${XLLAMA_SDK_DOCS} "${PROJECT_SOURCE_DIR}/scripts/sdk-doc-examples.py")
execute_process(
    COMMAND ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/scripts/sdk-doc-examples.py"
            "${CMAKE_CURRENT_BINARY_DIR}/sdk-doc-examples"
    OUTPUT_VARIABLE XLLAMA_SDK_EXAMPLES
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE XLLAMA_SDK_EXAMPLES_RESULT)
if(NOT XLLAMA_SDK_EXAMPLES_RESULT EQUAL 0)
    message(FATAL_ERROR "scripts/sdk-doc-examples.py failed")
endif()
string(REPLACE "\n" ";" XLLAMA_SDK_EXAMPLES "${XLLAMA_SDK_EXAMPLES}")
set(XLLAMA_SDK_FRAGMENTS "${CMAKE_CURRENT_SOURCE_DIR}/sdk_doc_examples_main.cpp")
foreach(example IN LISTS XLLAMA_SDK_EXAMPLES)
    get_filename_component(example_name "${example}" NAME_WE)
    if(example_name MATCHES "^main_")
        string(REPLACE "_" "-" target "sdk-doc-${example_name}")
        add_executable(${target} "${example}")
        target_link_libraries(${target} PRIVATE xllama)
        target_compile_options(${target} PRIVATE ${XLLAMA_WARNING_FLAGS})
    else()
        list(APPEND XLLAMA_SDK_FRAGMENTS "${example}")
    endif()
endforeach()
add_executable(sdk-doc-fragments ${XLLAMA_SDK_FRAGMENTS})
target_link_libraries(sdk-doc-fragments PRIVATE xllama)
# A fragment may end with values the reader's code goes on to use.
target_compile_options(sdk-doc-fragments PRIVATE ${XLLAMA_WARNING_FLAGS}
                       -Wno-unused-variable -Wno-unused-but-set-variable)

include(FetchContent)

FetchContent_Declare(
    doctest
    GIT_REPOSITORY https://github.com/doctest/doctest.git
    GIT_TAG v2.4.11
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(doctest)

add_executable(xllama-tests
    test_main.cpp
    test_tmpdir.cpp
    test_cli.cpp
    test_utf8.cpp
    test_path.cpp
    test_bench.cpp
    test_audio_pcm.cpp
    test_mic_select.cpp
    test_dictation.cpp
    test_multipart.cpp
    test_api_transcription.cpp
    test_api_rerank.cpp
    test_rerank.cpp
    test_api_delete.cpp
    test_latency_stats.cpp
    test_session.cpp
    test_dialogue.cpp
    test_lantern_gate.cpp
    test_kv_store.cpp
    test_atomic_file.cpp
    test_download_retry.cpp
    ../uwp/chat-history.cpp
    test_chat_history.cpp
    test_diffusion.cpp
    test_stability_attribution.cpp
    test_routing_policy.cpp
    test_cancel_policy.cpp
    test_chat_turn_outcome.cpp
    test_abort_reason.cpp
    test_sampling.cpp
    test_decode_loop.cpp
    test_inference_progress.cpp
    test_local_knob.cpp
    test_receipt_format.cpp
    test_chat_prompt.cpp
    test_prompt_budget.cpp
    test_session_spec.cpp
    test_session_ort.cpp
    test_asr.cpp
    test_api_policy.cpp
    test_api_sampling.cpp
    test_http_framing.cpp
    test_api_auth.cpp
    test_api_host.cpp
    test_api_origin.cpp
    test_api_route.cpp
    test_sse.cpp
    test_stop_filter.cpp
    test_tool_proposal.cpp
    test_tool_budget.cpp
    test_manifest_merge.cpp
    test_ggml_d3d12.cpp
    test_d3d12_barrier_ranges.cpp
    test_d3d12_fusion_ownership.cpp
    test_d3d12_rms_norm.cpp
    test_d3d12_flash_reference.cpp
    test_d3d12_shader_model.cpp
    test_d3d12_submission.cpp
    test_d3d12_fault_probe.cpp
    test_d3d12_q8_quant.cpp
    test_d3d12_queue_probe.cpp
    test_model_provision.cpp
    test_model_file_plan.cpp
    test_moe_resident_operator.cpp
    test_moe_streaming.cpp
    test_moe_expert_cache.cpp
    test_model_write.cpp
    test_logit_parity.cpp
    test_tensor_capture.cpp
    test_training.cpp
    test_transient_job.cpp
    test_device_train.cpp
    test_json_utils.cpp
    test_app_settings.cpp
    test_model_sampling.cpp
    test_preference_capture.cpp
    test_prefix_snapshot.cpp
    test_context_shift.cpp
    test_memory_admission.cpp
    test_granite_hybrid_snapshot.cpp
    test_personalize.cpp
    test_chat_markdown.cpp
    test_trained_model.cpp
    test_api_config.cpp
    test_lan_address_display.cpp
    test_api_activity.cpp
    test_api_discovery.cpp
    test_api_ollama.cpp
    test_api_chat_wire.cpp
    test_api_request_fields.cpp
    test_reasoning_budget.cpp
    test_reasoning_control.cpp
    test_response_format.cpp
    test_session_residency.cpp
    test_llama_patches.cpp
    test_thinking_split.cpp
    test_debug_dashboard.cpp
    test_compute_admission.cpp
    test_session_preload.cpp
    test_api_connection.cpp
    test_api_failure.cpp
    test_api_pull.cpp
    test_embedding.cpp
    test_autopilot.cpp
    test_speculative.cpp
    test_capture_probe.cpp
    test_catalogue.cpp
    test_model_recommendation.cpp
    test_content_filter.cpp
)

if(XLLAMA_ENABLE_MOE_STREAMING)
    target_sources(xllama-tests PRIVATE test_moe_expert_stream.cpp)
    # The two arms of the full-checkpoint parity campaign (bench/moe-streaming).
    foreach(arm resident-reference streamed-capture)
        add_executable(moe-${arm} "${PROJECT_SOURCE_DIR}/bench/moe-streaming/${arm}.cpp")
        target_include_directories(moe-${arm} SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/llama.cpp/vendor")
        target_link_libraries(moe-${arm} PRIVATE xllama llama-common)
        set_target_properties(moe-${arm} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    endforeach()
endif()

if(XLLAMA_BUILD_PROBES)
    target_sources(xllama-tests PRIVATE
        test_membw.cpp
        test_diskbw.cpp
        test_gpubw.cpp
        test_gpugemv.cpp
        test_gpustep.cpp
        test_ramceil.cpp
        test_probe_host.cpp
    )
endif()

add_test(NAME test-cli-probes COMMAND "${CMAKE_COMMAND}"
    "-DCLI=$<TARGET_FILE:xllama-cli>" "-DPROBES_ENABLED=${XLLAMA_BUILD_PROBES}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/test_cli_probes.cmake")

target_link_libraries(xllama-tests PRIVATE xllama doctest::doctest)

# Diffusion tests use the vendored nlohmann/json to load golden vectors, and are
# pointed at the in-repo golden file + CLIP tokenizer assets via compile defs.
target_include_directories(xllama-tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/vendor)
target_compile_definitions(xllama-tests PRIVATE
    GOLDEN_JSON_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../diffusion/golden_vectors.json"
    CLIP_TOKENIZER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../diffusion/clip_tokenizer"
    PARITY_GOLDEN_BIN="${CMAKE_CURRENT_SOURCE_DIR}/golden/logits-smol-short.bin"
    LLAMA_TEMPLATES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/models/templates"
    LLAMA_VOCAB_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/models"
    LLAMA_PATCHES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../patches"
    MANIFEST_JSON_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../uwp/models/manifest.json"
    CONTENT_FILTER_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../uwp/content-filter.txt"
    CONTENT_FILTER_HEADER_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../include/xllama/content_filter.h"
    MAINPAGE_CPP_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../uwp/MainPage.cpp"
    MAINPAGE_IMAGE_CPP_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../uwp/mainpage-image.cpp"
    SETTINGS_MODERN_JSON_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../bench/configs/settings-modern.json"
    CONTEXT_DEPTH_SPEC_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../bench/eval/context-depth.json"
    XLLAMA_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

add_test(NAME xllama-tests COMMAND xllama-tests)

# The host xllama library is the Developer Mode edition. The Store SKU omits
# tok/s from format_model_choice_label; compile that translation unit again
# with XLLAMA_STORE_SKU so the host suite covers both labels. The extra object
# defines the four model_recommendation symbols, so the archive member is not
# pulled in.
add_executable(xllama-tests-store-sku
    test_main.cpp
    test_model_recommendation.cpp
    "${PROJECT_SOURCE_DIR}/src/bridge/model_recommendation.cpp")
target_link_libraries(xllama-tests-store-sku PRIVATE xllama doctest::doctest)
target_compile_definitions(xllama-tests-store-sku PRIVATE
    XLLAMA_STORE_SKU=1
    MANIFEST_JSON_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../uwp/models/manifest.json")
target_compile_options(xllama-tests-store-sku PRIVATE ${XLLAMA_WARNING_FLAGS})
add_test(NAME xllama-tests-store-sku COMMAND xllama-tests-store-sku)

# Inject scripted llama_process results only into this Linux executable.
add_executable(test-decode-faults test_main.cpp test_decode_faults.cpp)
target_link_libraries(test-decode-faults PRIVATE xllama doctest::doctest)
foreach(symbol llama_process llama_batch_ext_init llama_batch_ext_free llama_batch_ext_add_token
               llama_batch_ext_set_pos llama_batch_ext_set_output_logits llama_sampler_sample llama_vocab_is_eog llama_token_to_piece
               llama_n_batch llama_get_memory llama_memory_seq_pos_max llama_memory_seq_rm
               llama_synchronize llama_memory_clear llama_set_abort_callback)
    target_link_options(test-decode-faults PRIVATE "LINKER:--wrap=${symbol}")
endforeach()
add_test(NAME test-decode-faults COMMAND test-decode-faults)

# The queue is synthetic. The scheduler, CPU SCALE, weight callbacks and checked
# xLlama entry points are the ones in this checkout, also in shallow CI clones.
# The test includes src/bridge/ggml_d3d12_transfer.h, the file the backend
# itself includes, so it follows the backend without a build step.
add_executable(test-d3d12-weight-transfer test_d3d12_weight_transfer.cpp)
target_compile_features(test-d3d12-weight-transfer PRIVATE cxx_std_17)
target_compile_options(test-d3d12-weight-transfer PRIVATE -UNDEBUG)
target_include_directories(test-d3d12-weight-transfer PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/src/bridge"
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/llama.cpp/include" "${PROJECT_SOURCE_DIR}/llama.cpp/ggml/src")
target_link_libraries(test-d3d12-weight-transfer PRIVATE ggml ggml-cpu ggml-base)
add_test(NAME test-d3d12-weight-transfer COMMAND test-d3d12-weight-transfer)
set_tests_properties(test-d3d12-weight-transfer PROPERTIES TIMEOUT 30)

# Isolate payload lifetime accounting from the main runner. The CI fixture is a tiny hybrid GGUF.
add_executable(test-state-restore-memory test_state_restore_memory.cpp)
target_link_libraries(test-state-restore-memory PRIVATE xllama)

# Keep replacement operator new/delete for allocation-failure tests out of the shared test runner.
add_executable(test-admission-allocation test_admission_allocation.cpp)
target_compile_features(test-admission-allocation PRIVATE cxx_std_17)
target_include_directories(test-admission-allocation PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(test-admission-allocation PRIVATE ggml-base)
add_test(NAME test-admission-allocation COMMAND test-admission-allocation)

# Invoked by run-cpu-smoke.py with a verified model and an independent oracle.
add_executable(xllama-cpu-smoke cpu_smoke.cpp)
target_include_directories(xllama-cpu-smoke PRIVATE ${PROJECT_SOURCE_DIR}/llama.cpp/vendor)
target_link_libraries(xllama-cpu-smoke PRIVATE xllama)

# run-cpu-smoke.py provides its pinned GGUF for this public Session regression.
add_executable(test-context-admission test_context_admission.cpp)
target_link_libraries(test-context-admission PRIVATE xllama)
target_link_options(test-context-admission PRIVATE "LINKER:--wrap=llama_init_from_model"
                    "LINKER:--wrap=_ZN6xllama19app_memory_limit_mbEv")

# CMakeLists.txt and uwp/xllama.vcxproj must compile the same src/bridge sources.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    add_test(NAME check-bridge-sources
             COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/check-bridge-sources.py)
    # Unit tests of check-coherence.py's heading-anchor and bench/results checks.
    add_test(NAME check-doc-layout
             COMMAND ${Python3_EXECUTABLE} -m unittest tests/test_doc_layout.py
             WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
endif()
