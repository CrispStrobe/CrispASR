cmake_minimum_required(VERSION 3.18)
project(spec_granite_ggml LANGUAGES C CXX)

# Standalone, test-only build against the repository's existing ggml pin.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(GGML_SOURCE "${ROOT}/ggml" CACHE PATH "CrispASR ggml submodule")
add_subdirectory("${GGML_SOURCE}" ggml)
add_library(spec-granite-ggml SHARED granite.cpp frontend.cpp decode.cpp
    "${ROOT}/src/core/mel.cpp" "${ROOT}/src/core/gguf_loader.cpp")
target_include_directories(spec-granite-ggml PRIVATE "${ROOT}/src" "${GGML_SOURCE}/src")
target_link_libraries(spec-granite-ggml PRIVATE ggml)
enable_testing()
add_executable(test-granite-decode test-decode.cpp decode.cpp)
target_include_directories(test-granite-decode PRIVATE "${ROOT}/src")
target_link_libraries(test-granite-decode PRIVATE ggml)
add_test(NAME granite-decode COMMAND test-granite-decode)
add_executable(test-granite-frontend test-frontend.cpp)
target_link_libraries(test-granite-frontend PRIVATE spec-granite-ggml)
add_test(NAME granite-frontend COMMAND test-granite-frontend)

# Manual diagnostic only: a native build without dispatched variants cannot
# establish cross-ISA parity. No automatic extra hosted job.
add_executable(spec-granite-isa-probe isa_probe.cpp)
target_include_directories(spec-granite-isa-probe PRIVATE "${GGML_SOURCE}/src")
target_link_libraries(spec-granite-isa-probe PRIVATE ggml)

add_executable(test-granite-depthwise test-depthwise.cpp)
target_include_directories(test-granite-depthwise PRIVATE "${ROOT}/src")
target_link_libraries(test-granite-depthwise PRIVATE ggml)
add_test(NAME granite-depthwise COMMAND test-granite-depthwise)

# Manual, memory-bounded real-weight diagnostic; no extra hosted job.
add_executable(spec-granite-decoder-block-probe EXCLUDE_FROM_ALL decoder_block_probe.cpp)
target_include_directories(spec-granite-decoder-block-probe PRIVATE "${ROOT}/src" "${GGML_SOURCE}/src")
target_link_libraries(spec-granite-decoder-block-probe PRIVATE ggml)
add_executable(spec-granite-decoder-head-probe EXCLUDE_FROM_ALL decoder_head_probe.cpp)
target_include_directories(spec-granite-decoder-head-probe PRIVATE "${GGML_SOURCE}/src")
target_link_libraries(spec-granite-decoder-head-probe PRIVATE ggml)

# Linux GNU-linker diagnostic only: same native graph and VNNI dispatch, but
# the plain Q8_0 VNNI SGEMM returns false to exercise the vec_dot fallback.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND GGML_LLAMAFILE)
    add_executable(spec-granite-decoder-sgemm-q8-fallback-probe EXCLUDE_FROM_ALL
        decoder_block_probe.cpp sgemm_q8_fallback.cpp)
    target_include_directories(spec-granite-decoder-sgemm-q8-fallback-probe PRIVATE "${ROOT}/src" "${GGML_SOURCE}/src")
    target_link_libraries(spec-granite-decoder-sgemm-q8-fallback-probe PRIVATE ggml)
    target_link_options(spec-granite-decoder-sgemm-q8-fallback-probe PRIVATE "-Wl,--wrap=llamafile_sgemm_avx512vnni")
endif()

add_executable(test-granite-q8-policy test-q8-policy.cpp)
target_include_directories(test-granite-q8-policy PRIVATE "${ROOT}/src")
target_link_libraries(test-granite-q8-policy PRIVATE ggml)
add_test(NAME granite-q8-policy COMMAND test-granite-q8-policy)

# Separate manual timing binary, so a replay can retain its pinned executable.
add_executable(spec-granite-decoder-block-bench EXCLUDE_FROM_ALL decoder_block_probe.cpp)
target_include_directories(spec-granite-decoder-block-bench PRIVATE "${ROOT}/src" "${GGML_SOURCE}/src")
target_link_libraries(spec-granite-decoder-block-bench PRIVATE ggml)
