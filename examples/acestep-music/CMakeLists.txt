#
# acestep-music — standalone end-to-end ACE-Step 1.5 Turbo text-to-music CLI.
#
# Enforces CrispASR's commercial-safe GenerativeAudio licence gate
# (`--accept-license mit` / `apache-2.0`, independent of ASR/TTS licences)
# and runs:
#   acestep_text (optional Qwen3-Embedding-0.6B) ->
#   acestep_dit  (24L Turbo DiT + condition projector, 8 Euler steps) ->
#   acestep_vae  (AutoencoderOobleck 1D stereo VAE, 48 kHz) -> stereo WAV.
#

set(TARGET acestep-music)
add_executable(${TARGET} main.cpp)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

include(DefaultTargetOptions)

target_link_libraries(${TARGET} PRIVATE
    acestep_text
    acestep_dit
    acestep_vae
    crispasr-core
    ggml
    ggml-base
    ${CMAKE_THREAD_LIBS_INIT}
)

install(TARGETS ${TARGET} RUNTIME BUNDLE DESTINATION bin)
