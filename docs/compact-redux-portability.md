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

## Experimental Vulkan

Configure a separate build with CMake ≥3.20, `CRISPASR_COMPACT_REDUX=ON` and `GGML_VULKAN=ON`, using the Vulkan C++ headers, loader and SPIR-V headers required by the pinned ggml. If you use the [Windows CPU recipe](compact-redux-windows-cpu.md), change the build directory and add `-DGGML_VULKAN=ON`. Use the original GGUF by path and explicitly select `--gpu-backend vulkan` in the CLI or call `crispasr_set_gpu_backend("vulkan")` before opening the C session. CPU remains the default for compact Redux. Vulkan devices must expose both the packed vector and generic matrix kernels for this profile; other devices fall back to CPU.

```text
build-redux-vulkan\bin\test-tq1-g128-cpu.exe --device Vulkan0
python tests/live-parakeet-redux.py --library build-redux-vulkan/bin/crispasr.dll --cli build-redux-vulkan/bin/crispasr.exe --model .bench-models/parakeet-redux-0.6b-TQ1_Q8_0.gguf --gpu-backend vulkan
```

The device test checks packed matrix-vector and matrix-matrix results and reads the weight bytes back from Vulkan. The live check independently requires placement of all 264 packed encoder projections on Vulkan, validates the unchanged model digest, and compares the JFK English transcript and segment bounds with the pinned reference. For a no-device fallback check, set `GGML_VK_VISIBLE_DEVICES` to a single space in the test process and add `--expect-cpu`; this requires CPU residency even though Vulkan was requested.

The generic tiled shader reads 56-byte blocks and decodes values into its working tiles. It does not allocate an expanded weight tensor. Cooperative-matrix pipelines for this packed type have not been ported; a device using those pipelines for ordinary ggml matmuls can be tested with `GGML_VK_DISABLE_COOPMAT=1` and `GGML_VK_DISABLE_COOPMAT2=1` to select ggml's generic path for that process.

On Windows x64, the RTX 3060 Laptop GPU passed the numeric tests and ran all 264 packed projections on Vulkan in both the CLI and C session. The original GGUF retained 132,120,576 bytes of packed encoder weights. Vulkan and CPU returned the same JFK transcript and `0.24–10.88 s` segment; the CLI and C session also passed with Vulkan hidden. The first observed Vulkan encoder compute was 5.49 s; a later fresh-process run took 0.41 s versus 2.91 s on CPU with the same build and clip. These are individual encoder timings; they do not measure startup or establish a sustained speedup, and no other Vulkan device or OS has been qualified.

For Android, the CPU-only recipe's API 24 loader lacks `vkGetPhysicalDeviceFeatures2`, which the pinned Vulkan backend links directly. For the Vulkan cross-build, use `-DANDROID_PLATFORM=android-28` or higher and the matching API's `libvulkan.so` for `Vulkan_LIBRARY`. NDK r28c built `libcrispasr.a` and linked the ELF64 AArch64 packed-kernel test against the API 28 loader. Android Vulkan is cross-build verified only; inference still needs a device with the Vulkan features required by ggml.

## Experimental CUDA

For a CUDA build, configure with `CRISPASR_COMPACT_REDUX=ON` and `GGML_CUDA=ON`. The `--gpu-backend cuda` CLI flag or `crispasr_set_gpu_backend("cuda")` explicitly opts into the direct FP32-activation path. The kernels decode the original TQ1_G128 blocks, use a warp reduction for one column or a shared-memory tile for multiple columns, and never allocate an unpacked global weight matrix. The packed path currently accepts contiguous two-dimensional inputs.

The RTX 3060 passed independent numeric and packed byte readback checks for the CUDA kernel sources, compiled with the installed NVRTC runtime compiler. This does not verify the enclosing ggml CUDA build or model routing. The local CUDA 12.3 compiler fails against MSVC 19.51, and the WSL Ubuntu disk is unavailable. A supported CUDA/host compiler pair is required to build CrispASR and run the end-to-end witness:

```text
test-tq1-g128-cpu --device CUDA0
python tests/live-parakeet-redux.py --library <library> --cli <cli> --model <original-compact-gguf> --gpu-backend cuda
```

For an isolated device-kernel check independent of the host compiler, run `python tests/live-tq1-g128-cuda.py <patched-ggml>/src/ggml-cuda/tq1-g128-kernels.cuh --nvrtc <nvrtc-library>`.

## Other GPU/NPU status and prerequisites

- **Metal:** Neither the pin nor the reference implements this type. It needs packed dequantization and matrix-pipeline support, plus Apple hardware and a supported Xcode/SDK. Do not route by a generic `supports_op` result alone.
- **Hexagon:** The pinned ggml has a FastRPC/HTP backend, not a packed G128 matmul. Add a matching host/DSP tensor type and HVX kernel, and test with a compatible Qualcomm Hexagon SDK, Snapdragon CDSP firmware, and an authorized real device. HVX DSP execution is not HMX matrix-engine execution. A useful experiment must prove placement, parity, and a speedup over CPU on that same device.

The CPU path stays available while these backends are unqualified. An expanded Q4_K or F16 model is not evidence that this packed model runs on an accelerator.
