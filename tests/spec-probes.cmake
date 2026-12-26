# Used by .github/workflows/{cohere-v2-spec,spec-external,spec-granite-ggml}.yml only. A file of its
# own, so that they do not have to run for every new test in CMakeLists.txt.
#
# Opt-in resident benchmark library; no dependency on unrelated backends.
if(UNIX AND NOT EMSCRIPTEN)
    add_library(spec-external-probe SHARED EXCLUDE_FROM_ALL spec-external-probe.cpp)
    target_link_libraries(spec-external-probe PRIVATE cohere_v2 qwen3_asr parakeet)
    target_compile_features(spec-external-probe PRIVATE cxx_std_17)
    set_target_properties(spec-external-probe PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
    add_library(cohere-v2-spec-probe SHARED EXCLUDE_FROM_ALL cohere-v2-spec-probe.cpp)
    target_link_libraries(cohere-v2-spec-probe PRIVATE cohere_v2)
    set_target_properties(cohere-v2-spec-probe PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()
