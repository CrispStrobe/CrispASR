function(crispasr_prepare_compact_ggml out)
    if (CMAKE_VERSION VERSION_LESS 3.19)
        message(FATAL_ERROR "CRISPASR_COMPACT_REDUX requires CMake 3.19 or newer")
    endif()
    find_package(Git REQUIRED)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/ggml")
    set(pin "7c0a9284329b168cf29642b5c6b4b47abf6094b2")
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${src}" rev-parse HEAD
        OUTPUT_VARIABLE head OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    if (NOT head STREQUAL pin)
        message(FATAL_ERROR "Compact Redux patches expect ggml ${pin}; found ${head}. Initialize the pinned submodule or rebase the patches before enabling them.")
    endif()

    set(patches "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/patches/ggml-tq1-g128-cpu.patch")
    if (GGML_VULKAN)
        list(APPEND patches
            "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/patches/ggml-tq1-g128-vulkan-shaders.patch"
            "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/patches/ggml-tq1-g128-vulkan-host.patch")
    endif()
    if (GGML_CUDA)
        list(APPEND patches "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/patches/ggml-tq1-g128-cuda.patch")
    endif()
    if (CRISPASR_COMPACT_REDUX_METAL)
        list(APPEND patches "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/patches/ggml-tq1-g128-metal.patch")
    endif()
    if (CRISPASR_COMPACT_REDUX_HEXAGON)
        list(APPEND patches
            "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/patches/ggml-tq1-g128-hexagon.patch"
            "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/patches/ggml-tq1-g128-hexagon-runtime.patch")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${patches})
    file(SHA256 "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/patches/ggml-tq1-g128-cpu.patch" digest)
    list(LENGTH patches patch_count)
    if (patch_count GREATER 1)
        set(patch_digests "")
        foreach(patch IN LISTS patches)
            file(SHA256 "${patch}" patch_digest)
            string(APPEND patch_digests "${patch_digest}\n")
        endforeach()
        string(SHA256 digest "${patch_digests}")
    endif()
    string(SUBSTRING "${digest}" 0 16 key)
    set(shadow "${CMAKE_CURRENT_BINARY_DIR}/ggml-redux-${key}")
    if (NOT EXISTS "${shadow}/.patched")
        # Export the pin, not the checkout, so local dependency edits and Git metadata never enter the build copy.
        file(MAKE_DIRECTORY "${shadow}")
        execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${src}" archive --format=tar "${pin}"
            OUTPUT_FILE "${shadow}/ggml.tar" COMMAND_ERROR_IS_FATAL ANY)
        file(ARCHIVE_EXTRACT INPUT "${shadow}/ggml.tar" DESTINATION "${shadow}")
        # Stop Git from interpreting patch paths relative to the enclosing CrispASR worktree.
        execute_process(COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
            "${GIT_EXECUTABLE}" apply --whitespace=nowarn ${patches}
            WORKING_DIRECTORY "${shadow}" COMMAND_ERROR_IS_FATAL ANY)
        file(REMOVE "${shadow}/ggml.tar")
        file(WRITE "${shadow}/.patched" "${pin}\n${digest}\n")
    endif()
    set(${out} "${shadow}" PARENT_SCOPE)
endfunction()
