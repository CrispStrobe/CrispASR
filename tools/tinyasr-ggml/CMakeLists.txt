cmake_minimum_required(VERSION 3.16)
project(crispasr_tinyasr_ggml LANGUAGES C CXX)

set(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(GGML_BUILD_TESTS OFF CACHE BOOL "Disable dependency tests" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "Disable dependency examples" FORCE)
add_subdirectory("${ROOT}/ggml" ggml)
find_package(Threads REQUIRED)
add_library(tinyasr-diff-common STATIC
    "${ROOT}/examples/cli/crispasr_diff.cpp" "${ROOT}/src/core/gguf_loader.cpp")
target_include_directories(tinyasr-diff-common PUBLIC
    "${ROOT}/src" "${ROOT}/examples/cli" PRIVATE "${ROOT}/ggml/src")
target_link_libraries(tinyasr-diff-common PUBLIC ggml Threads::Threads ${CMAKE_DL_LIBS})
add_executable(tinyasr-frontend-diff frontend.cpp "${ROOT}/src/core/kaldi_fbank.cpp")
target_link_libraries(tinyasr-frontend-diff PRIVATE tinyasr-diff-common)
add_executable(tinyasr-zipformer-layer0-diff zipformer-layer0.cpp)
target_link_libraries(tinyasr-zipformer-layer0-diff PRIVATE tinyasr-diff-common)
