# crispasr_wasm_matmul(target): links the browser target with src/wasm_matmul.cpp,
# which answers ggml's calls to llamafile_sgemm(). It needs GGML_LLAMAFILE=ON,
# since ggml makes these calls only then. The kernel itself is off unless
# CRISPASR_WASM_MATMUL is set at run time.
function(crispasr_wasm_matmul target)
    if(NOT EMSCRIPTEN OR NOT GGML_LLAMAFILE)
        return()
    endif()
    get_filename_component(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    set(source "${root}/src/wasm_matmul.cpp")
    # As an object of its own, so that the private headers of ggml stay out of
    # the target's include path.
    if(NOT TARGET wasm-matmul)
        add_library(wasm-matmul OBJECT "${source}")
        target_include_directories(wasm-matmul PRIVATE
            "${root}/src" "${root}/ggml/include" "${root}/ggml/src" "${root}/ggml/src/ggml-cpu")
    endif()
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:wasm-matmul>)
    target_link_options(${target} PRIVATE -Wl,--wrap=llamafile_sgemm)
endfunction()
