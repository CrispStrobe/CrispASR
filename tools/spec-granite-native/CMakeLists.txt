cmake_minimum_required(VERSION 3.18)
project(spec_granite_native LANGUAGES C CXX)

# Qualification only, deliberately outside the CrispASR build and ggml ABI.
if(NOT DEFINED TRANSCRIBE_SOURCE)
    message(FATAL_ERROR "Set TRANSCRIBE_SOURCE to the reviewed transcribe.cpp checkout")
endif()
set(TRANSCRIBE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_METAL OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_VULKAN OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_CUDA OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_HIP OFF CACHE BOOL "" FORCE)
add_subdirectory("${TRANSCRIBE_SOURCE}" upstream)
# The pinned project assumes it is top-level and exports CMAKE_SOURCE_DIR/include.
# Supply the actual public header directory to both the library and probe.
target_include_directories(transcribe PUBLIC "$<BUILD_INTERFACE:${TRANSCRIBE_SOURCE}/include>")
add_executable(spec-granite-native probe.cpp)
target_compile_features(spec-granite-native PRIVATE cxx_std_17)
target_link_libraries(spec-granite-native PRIVATE transcribe)
set_target_properties(spec-granite-native PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
