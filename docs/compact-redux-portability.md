# Compact Redux: platform and backend qualification

`CRISPASR_COMPACT_REDUX=ON` builds the packed CPU route without an OS-specific loader. The AVX2 and Arm NEON kernels reuse the respective `transcribe.cpp` implementations; the scalar path does not require either instruction set. `GGML_BACKEND_DL=ON` uses matching compact-enabled backend modules only and continues searching if a stale module is rejected. Ship the registry, base library, and backend modules from the same build; module registration cannot validate a mixed set of core DLLs. CPU support and accelerator support are distinct: the loader will not silently use a backend that cannot multiply this packed type.

## Verify portable CPU execution

Windows x64 was exercised with linked AVX2 and dynamically loaded CPU backends using the exact model through the session ABI. The standalone numeric test also passed in a non-AVX build. Android arm64-v8a was cross-compiled with NDK r28c; the kernel test is an AArch64 executable containing NEON instructions. There has been no Android device run. Linux, macOS, and iOS have not been qualified.

Use the same validated model and `samples/jfk.wav` described in [the Windows instructions](compact-redux-windows-cpu.md). Build `test-tq1-g128-cpu` and run it **on the target**; the independent two-block numeric oracle checks two scales per block, element order, and retained packed bytes. For native desktop builds, also run `tests/live-parakeet-redux.py` against the actual library and CLI. A cross-compile is evidence only of build compatibility, not of speech output or speed on the device.

For explicit module-compatibility verification, build stock ggml with `GGML_BACKEND_DL=ON`. Give `test-tq1-g128-cpu` the path to that real stock CPU module as its first argument; a missing module is not a passing result. To exercise discovery as well, put the stock module under a scored variant name (for example `ggml-cpu-stock-stale.dll`) and a matching module under the base name (`ggml-cpu.dll`) in one isolated fixture directory. Give the test the stock variant path and that directory. It must reject the stock ABI, discover the matching module, and produce the expected dot products including an all-zero activation column.

For an Android arm64-v8a CPU build, from a developer prompt with an existing NDK, configure with the following flags. Use the installed NDK's toolchain path and a host Ninja executable; `<NDK>` is a placeholder.

```text
cmake -S . -B build-redux-android -G Ninja -DCMAKE_TOOLCHAIN_FILE=<NDK>/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DCMAKE_BUILD_TYPE=Release -DCRISPASR_COMPACT_REDUX=ON -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CPU_KLEIDIAI=OFF -DCRISPASR_BUILD_TESTS=OFF -DCRISPASR_BUILD_EXAMPLES=OFF -DCRISPASR_BUILD_SERVER=OFF -DCRISPASR_NO_C2PA_NATIVE=ON -DCRISPASR_OPUS=OFF -DCRISPASR_AMR=OFF
cmake --build build-redux-android --target test-tq1-g128-cpu crispasr-lib --parallel 5
```

## GPU/NPU status and prerequisites

- **CUDA:** The reference provides native packed matrix-vector kernels and a cuBLAS path that expands weights transiently for larger matrix products. The pinned dispatcher uses a different path for small matrix products; wire capability and numerical tests before opting into CUDA. The available CUDA 12.3 compiler rejects MSVC 19.51 even with stock ggml.
- **Vulkan:** The reference provides packed matrix-vector and tiled matrix shaders, but its host dispatch and one cooperative-matrix shader conflict with the pinned sources. Qualify the generic packed path first, then separately test cooperative-matrix variants. Android NDK `glslc` alone does not provide the Vulkan C++ and SPIR-V headers/configuration required by the pinned backend.
- **Metal:** Neither the pin nor the reference implements this type. It needs packed dequantization and matrix-pipeline support, plus Apple hardware and a supported Xcode/SDK. Do not route by a generic `supports_op` result alone.
- **Hexagon:** The pinned ggml has a FastRPC/HTP backend, not a packed G128 matmul. Add a matching host/DSP tensor type and HVX kernel, and test with a compatible Qualcomm Hexagon SDK, Snapdragon CDSP firmware, and an authorized real device. HVX DSP execution is not HMX matrix-engine execution. A useful experiment must prove placement, parity, and a speedup over CPU on that same device.

The CPU path stays available while these backends are unqualified. An expanded Q4_K or F16 model is not evidence that this packed model runs on an accelerator.
