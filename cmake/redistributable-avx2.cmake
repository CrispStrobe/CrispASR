# Fixed x86 AVX2 distribution floor (#767). Use with cmake -C, before -D options.
# FORCE clears native/high-ISA values left in a reused build directory. This is
# opt-in: developer-native, generic legacy and explicit AVX-512 builds remain.
# Does not disable ggml's separately compiled runtime-dispatched VNNI kernels.
foreach(feature SSE42 AVX AVX2 BMI2 FMA F16C)
    set(GGML_${feature} ON CACHE BOOL "Redistributable AVX2 baseline" FORCE)
endforeach()
foreach(feature NATIVE AVX_VNNI AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16
                AMX_TILE AMX_INT8 AMX_BF16)
    set(GGML_${feature} OFF CACHE BOOL "Outside redistributable AVX2 baseline" FORCE)
endforeach()
set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "Single fixed-baseline CPU backend" FORCE)
