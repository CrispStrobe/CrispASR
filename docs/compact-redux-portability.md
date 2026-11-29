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

### Compare full encoder outputs

Build `test-compact-redux-encoder` and add `--encoder-probe <path-to-test-compact-redux-encoder>` to the live command for any explicit backend. The probe computes a single mel spectrogram on CPU and passes the same tensor to both encoders. Their full outputs must have matching dimensions, only finite values, cosine similarity of at least 0.999, and relative L2 error of at most 0.05. The wrapper checks all 264 packed scheduler assignments for the candidate separately from the CPU reference. If running the executable on its own, enable `CRISPASR_PARAKEET_ENC_PROBE=1` and check candidate placement separately: a numerical match alone can also result from CPU fallback. Use `--self-test` on the executable for a fixture-free check of the comparator.

For the digest-pinned JFK fixture on Windows, the CPU-to-CPU result matched exactly. Vulkan matched the `138 × 1024` output shape with cosine `0.999750705` and relative L2 `0.022335538`. These are numerical results for this fixture; they do not establish general transcript accuracy.

The generic tiled shader reads 56-byte blocks and decodes values into its working tiles. It does not allocate an expanded weight tensor. Cooperative-matrix pipelines for this packed type have not been ported; a device using those pipelines for ordinary ggml matmuls can be tested with `GGML_VK_DISABLE_COOPMAT=1` and `GGML_VK_DISABLE_COOPMAT2=1` to select ggml's generic path for that process.

On Windows x64, the RTX 3060 Laptop GPU passed the numeric tests and ran all 264 packed projections on Vulkan in both the CLI and C session. The original GGUF retained 132,120,576 bytes of packed encoder weights. Vulkan and CPU returned the same JFK transcript and `0.24–10.88 s` segment; the CLI and C session also passed with Vulkan hidden. The first observed Vulkan encoder compute was 5.49 s; a later fresh-process run took 0.41 s versus 2.91 s on CPU with the same build and clip. These are individual encoder timings; they do not measure startup or establish a sustained speedup, and no other Vulkan device or OS has been qualified.

For Android, the CPU-only recipe's API 24 loader lacks `vkGetPhysicalDeviceFeatures2`, which the pinned Vulkan backend links directly. For the Vulkan cross-build, use `-DANDROID_PLATFORM=android-28` or higher and the matching API's `libvulkan.so` for `Vulkan_LIBRARY`. NDK r28c built `libcrispasr.a` and linked the ELF64 AArch64 packed-kernel test against the API 28 loader. Android Vulkan is cross-build verified only; inference still needs a device with the Vulkan features required by ggml.

## Experimental CUDA

For a CUDA build, configure with `CRISPASR_COMPACT_REDUX=ON` and `GGML_CUDA=ON`. The `--gpu-backend cuda` CLI flag or `crispasr_set_gpu_backend("cuda")` explicitly opts into the direct FP32-activation path. The kernels decode the original TQ1_G128 blocks, use a warp reduction for one column or a shared-memory tile for multiple columns, and never allocate an unpacked global weight matrix. The packed path currently accepts contiguous two-dimensional inputs.

The RTX 3060 passed independent numeric and packed byte readback checks for the CUDA kernels compiled with NVRTC. Compute Sanitizer memcheck reported zero errors for those cases. The full Windows x64 build also passed with CUDA 13.3 (`nvcc 13.3.33`), MSVC 19.51.36248, and `CMAKE_CUDA_ARCHITECTURES=86-real`, using the existing NVIDIA 610.60 driver. CUDA 12.3 was incompatible with this MSVC toolchain.

With the original digest-pinned GGUF, the Windows CLI, C session and encoder probe passed on `CUDA0`. All 264 packed projections were assigned to CUDA, retaining 132,120,576 packed bytes. The full `138 × 1024` encoder output from identical mel input matched CPU within the parity thresholds: cosine `0.999749677`, relative L2 `0.022380053`. CPU and CUDA returned the same JFK transcript and `0.24–10.88 s` segment. With `CUDA_VISIBLE_DEVICES=-1`, the CUDA build fell back to CPU and the encoder output matched the CPU reference exactly. These results cover one GPU, one speech fixture and one toolchain.

Build CrispASR with a supported CUDA/host compiler pair to reproduce:

```text
test-tq1-g128-cpu --device CUDA0
python tests/live-parakeet-redux.py --library <library> --cli <cli> --model <original-compact-gguf> --encoder-probe <test-compact-redux-encoder> --gpu-backend cuda
```

The Windows build used NVIDIA's [CUDA 13.3 redistributable packages](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.3.0.json) for nvcc, CRT, CUDA runtime, CCCL, NVVM and cuBLAS. A local toolkit can be selected with `CUDAToolkit_ROOT` and `CMAKE_CUDA_COMPILER`; ensure the matching CUDA runtime and cuBLAS DLLs are beside the test executables and `crispasr.dll` for the Windows live test.

For an isolated device-kernel check independent of the host compiler, run `python tests/live-tq1-g128-cuda.py <patched-ggml>/src/ggml-cuda/tq1-g128-kernels.cuh --nvrtc <nvrtc-library>`.

## Experimental Metal

On an Apple target with Xcode and Metal available, configure with `CRISPASR_COMPACT_REDUX=ON`, `GGML_METAL=ON`, `CRISPASR_COMPACT_REDUX_METAL=ON`, and `GGML_METAL_EMBED_LIBRARY=ON`. Embedding lets the CLI and the Python C ABI test use the same shader source without depending on the executable's resource directory. For a non-embedded build, build `ggml-metal-lib` explicitly and verify that both entry points can find the resulting shaders. Set `GGML_METAL_TQ1_G128=1` before the process starts and request `--gpu-backend metal` or call `crispasr_set_gpu_backend("metal")` before opening the C session. The device must expose the packed vector and four-column tile pipelines with 32-wide SIMD groups. Without this capability or opt-in, compact Redux selects CPU.

The host witness ran the decoder and tile arithmetic for 722 independently checked results, including partial tiles and padded activation strides. The Metal host dispatch passed a C++ syntax check. Apple's Windows tools compiled the packed shader and linked both entry points; no Metal device has run them. Qualify pipeline creation and inference on the intended Apple target:

```text
GGML_METAL_TQ1_G128=1 test-tq1-g128-cpu --device MTL0
GGML_METAL_TQ1_G128=1 python tests/live-parakeet-redux.py --library <library> --cli <cli> --model <original-compact-gguf> --gpu-backend metal
GGML_METAL_TQ1_G128=0 python tests/live-parakeet-redux.py --library <library> --cli <cli> --model <original-compact-gguf> --gpu-backend metal --expect-cpu
```

`tests/test_compact_redux_metal_host.py <patched-ggml> <scratch-dir> --cxx <compiler>` replays the host arithmetic check with a C++20 compiler. The device test and live run are separate from that check. The placement line reports scheduler assignment. The pinned Metal backend logs asynchronous command-buffer failures separately; CPU fallback at device selection or model load does not recover a command buffer that fails during inference.

### Offline compilation and compatibility layers

[metal2vulkan](https://github.com/steelbrain/metal2vulkan) takes Apple AIR or a `.metallib` and lowers it to Vulkan SPIR-V with [32-lane Metal SIMD-group semantics](https://github.com/steelbrain/metal2vulkan/blob/master/docs/HOWTO.md). The packed CrispASR kernels passed the translated Vulkan check below. [reims-vgpu](https://github.com/steelbrain/reims-vgpu) adds an experimental macOS guest and virtual GPU on top of this approach. [Darling/Indium](https://github.com/GigaDarling/darling-metalapi) has Linux demos using a separate MSL-to-SPIR-V compiler. The guest routes were not exercised. Apple's [Simulator](https://developer.apple.com/documentation/metal/developing-metal-apps-that-run-in-simulator) sends Metal calls to the host Mac's GPU and has a reduced feature set.

On Windows, [mslc at `6ee69b7`](https://github.com/cristim/mslc/tree/6ee69b7bd37c4250fd06826fb1f6f6120dde6362) compiled a simple MSL control to SPIR-V through its public API. It rejected both the stock and patched `kernels/mul_mv.metal` at the same anonymous union in `ggml-common.h`, before reaching the packed entry points. Separate probes also confirmed that it cannot lower `simd_shuffle_down` or the extracted packed decoder's local device pointers. There was no SPIR-V or AIR output for the packed shader. The independent host arithmetic replay still passed all 722 output comparisons on the same staged source.

The `mslc` test used ggml pin `7c0a9284329b168cf29642b5c6b4b47abf6094b2`, CMake CPU-plus-Metal patch-set digest `db2899af96ec164c739d622558ca6ba234841a42a23f8388df377ef5b3b178dc`, and patched `mul_mv.metal` SHA-256 `89b26f6a843dd7fbe0f41e78639fb8cca8d4b68d1ac81405d28e00d330e988e5`.

Apple's [Metal Developer Tools for Windows](https://developer.apple.com/metal/tools/) 6.2 compiled and linked the exact CMake-staged `mul_mv.metal`. The installer and compiler had valid Apple Inc. Authenticode signatures. The installer was 339,551,184 bytes (0.316 GiB), and the installed directory held 1,827,196,573 logical file bytes (1.702 GiB); these are separate observed sizes, not the installer's peak disk use. `metal.exe` and AIR-LLD reported `32023.850`. From the installed package's `bin` directory, or using absolute paths to its tools, run:

```text
metal.exe -O3 -mmacosx-version-min=14.0 -I <patched-ggml>/src -I <patched-ggml>/src/ggml-metal -c <patched-ggml>/src/ggml-metal/kernels/mul_mv.metal -o mul_mv.air
metal-nm.exe --defined-only mul_mv.air
metallib.exe mul_mv.air -o mul_mv.metallib
metal-objdump.exe --metallib --air-version=kernel_mul_mv_ext_tq1_g128_f32_r1_1 mul_mv.metallib
metal-objdump.exe --metallib --air-version=kernel_mul_mv_ext_tq1_g128_f32_r1_4 mul_mv.metallib
```

The compiler's default `air64-apple-darwin19.0.0` target rejected 64-bit GPU buffer fields in both stock and patched ggml. Targeting macOS 14.0 let both compile; this is the tested deployment target, not a determination of the minimum supported OS. The original packed patch still returned exit 0 without emitting the two packed entries: `static` on the decoder gave its function-pointer template argument internal linkage. Using external `inline` linkage, consistent with ggml's exported template specializations, left the arithmetic unchanged and added exactly the two packed compute entries to the linked function table. The host arithmetic replay on the corrected stage passed all 722 comparisons.

The corrected stage used the same ggml pin, CPU-plus-Metal patch-set digest `6499bcec04f0e9a60b77a5c2cceaef97b18c90728b2b498f1fb740334e6f7611`, and shader SHA-256 `d79c2046319c156a46ee3533bdbf67583fed90e10916593c57250d1f0c680a48`. Both names are defined in `air.kernel` metadata for `air64_v26-apple-macosx14.0.0`, and `metal-objdump` reports AIR 2.6 for each linked entry. The recorded 356,000-byte AIR had SHA-256 `309f45aa87c8933ba844066672501668cc92325444b3a4085321cc97594cdc8c`; the 1,314,661-byte Metal library had SHA-256 `63cfaf4a550e1c1e631df797027b8813bb404268c8a12486e58424a5b7b94c39`.

### Translated Vulkan execution on Windows

[metal2vulkan `89fb4207`](https://github.com/steelbrain/metal2vulkan/tree/89fb4207967f7a354d3ae96b9d5f09d3ba852ad4), built as version 0.2.0 with Rust 1.100.1, read the exact `mul_mv.metallib` above on Windows. The CLI used a `vulkaninfo --json=0` profile for the RTX 3060 Laptop GPU, driver 610.60. Translate each entry using the actual packed dispatch constants (`600=2` SIMD groups, `601=8` lanes per row; `602–604=1`, `605=false` for the unbatched case):

```text
metal2vulkan mul_mv.metallib <output.spv> --profile <device.json> --function <packed-entry> --constant 600:short:2 --constant 601:short:8 --constant 602:short:1 --constant 603:short:1 --constant 604:short:1 --constant 605:bool:false
spirv-val --target-env vulkan1.3 <output.spv>
```

Both packed modules, a stock Q4_K entry, and an independently compiled increment kernel passed `spirv-val` (SPIRV-Tools v2022.4). The single-column module was byte-identical whether translated from `.metallib` or direct AIR (13,908 bytes, SHA-256 `2b7e1289a712a225fb452788f68645b27487e14638c3d48be69c9aca0ce75c8f`); the four-column module was 18,144 bytes (SHA-256 `57accf9cc30b9f6e27cce176f6bbe15602534f6b9d7c3287f1ac1c114542f71f`).

A standalone probe used `metal2vulkan-runtime` at the same pin to open the RTX 3060 explicitly, load the original `.metallib`, specialize and create both pipelines, submit Vulkan compute, wait for completion, and read the outputs. It used the packed test cases from `tests/test_compact_redux_metal_host.py`: bind the 112-byte `ggml_metal_kargs_mul_mv_ext` at slot 0 and packed weights, padded FP32 activations and output at slots 1–3; dispatch `[ceil(M/8), ceil(N/tile), 1]` workgroups of `[32, 2, 1]` with tile 1 for the vector or 4 for the matrix entry. The 32-value increment control passed. All 722 packed outputs passed the independent FP64 dense dot-product oracle at `0.0002 + 0.0000003 * abs(reference)` tolerance, across `(K,M,N) = (1024,11,1), (512,9,2), (768,13,9), (512,9,64)`. Packed bytes and output guards were unchanged. This is desktop Vulkan execution of translated Metal kernels; native Metal pipeline creation, placement, encoder parity and speech were not tested by this probe.

With Rust, the Apple tools, and the Vulkan driver already available, this isolated checkout, release builds, Cargo cache, and run outputs occupied **914,620,895 logical bytes (872.25 MiB)** immediately before cleanup. The release CLI alone was 12,314,112 bytes (11.74 MiB). The checkout was 295.32 MiB, the build outputs 538.08 MiB, and the private Cargo cache 38.39 MiB. This is a measured pre-cleanup footprint, not a sampled peak. Removing the scratch directory increased observed free space on `C:` by 933,138,432 bytes (889.91 MiB); the original AIR and Metal library were preserved and rehashed.

## Qualcomm Hexagon status

The packed HVX row kernel reads TQ1_G128 weights directly with Q8_K activations. The standalone oracle passed 62,208 one-hot cases, 64 dense projection rows at widths 1024 and 4096, and 63,488 finite FP16 encodings on both x64 and emulated Hexagon v73. The runtime arithmetic oracle also passed signed Q8_K preparation and nearest-even rounding, scratch capacity and reuse in an eight-plus-one activation split, and the disjoint output ranges of three sequential worker calls.

For the experimental FastRPC route on Android arm64-v8a, enable `CRISPASR_COMPACT_REDUX`, `GGML_HEXAGON`, and `CRISPASR_COMPACT_REDUX_HEXAGON`, and pass `HEXAGON_SDK_ROOT`. Set `GGML_HEXAGON_TQ1_G128=1` before process startup and request `--gpu-backend hexagon` or `crispasr_set_gpu_backend("hexagon")`. Only a single v73 device with a skeleton that acknowledges the packed capability can qualify at model selection. A stock skeleton, disabled capability or other DSP version leaves compact Redux on CPU. The experimental path reserves at most eight activation rows of scratch and does not repack the weights.

### Replay the emulated Hexagon witness

Run from the repository root with the pinned `ggml` submodule initialized, CMake ≥3.19, Python, Clang with the Hexagon frontend, GNU-flavor LLD with the Hexagon target, `llvm-nm`, and `qemu-system-hexagon` that lists both `virt` and `v73` and supports filtered instruction traces. The runner uses the same CMake source export and patches as the production build. It does not require the Qualcomm SDK, QuRT, Android, or a model download.

```text
python tests/live-hexagon-v73-qemu.py --clang <clang> --lld <ld.lld-or-rust-lld> --llvm-nm <llvm-nm> --qemu <qemu-system-hexagon> --output-dir build-hexagon-qemu/replay-01
```

The output directory must be new. The runner builds freestanding `-mv73 -mhvx -mhvx-length=128b` ELFs, prints their SHA-256 digests, and boots each on `virt` with a single v73 CPU and TCG. It requires both a passing UART verdict and a QEMU `in_asm` trace of an HVX load and multiply within the packed dot helper in each ELF. The guest parks after its verdict and the runner stops QEMU. The serial and filtered traces remain in the output directory. To run the two C oracles on a host instead, compile them separately with Clang and `-I <staged-ggml>/src`.

The Windows run used [QEMU 11.1.0](https://qemu.weilnetz.de/w64/2026/) (`v11.1.0-12130-ge470268ff4`), extracted locally after verifying the publisher's SHA-512, Android NDK r28c Clang 19.0.1, and `rust-lld` 21.1.8. Both guests passed and both filtered traces showed HVX `vmem` loads and `vmpy` inside the packed dot helper. Seven separate controls using `--ggml` with modified source copies each returned exit 1: adding one to the dot, replacing HVX with numerically equivalent scalar code, overlapping worker writes, addressing the wrong weight row, leaving a stale zero-row scale, broadcasting the first activation lane, and removing the eight-row cap. A guest that emitted no verdict timed out, and an invalid image failed on early QEMU exit.

- Staged ggml pin: `7c0a9284329b168cf29642b5c6b4b47abf6094b2`; CMake patch-set digest: `dc20fd472f6810085949047d3be9bca13fe559fd1cf8286b79808700a052f5d9`.
- Windows `qemu-system-hexagon.exe` SHA-256: `b42efcb5a9b1987d51f9c7492dc6b740d10f3024bb8a770585089584fe8b360a`.
- `test-ggml-hexagon-tq1-g128.elf` SHA-256: `3b15ad591c6a82b16e0e7cee377c43022f84ed4f964b18b4f65c88cd24f74279`.
- `test-ggml-hexagon-tq1-g128-runtime.elf` SHA-256: `59b9c8c9fc9a59f70f16f4335b757c9250b94f0618f07b1191bb11bd2132f445`.

### Qualify native FastRPC separately

The emulation result covers guest arithmetic only. The tests use synthetic projection inputs and sequential calls to the DSP worker arithmetic. Native CDSP execution, HMX, Android-to-DSP transport, concurrent worker dispatch, backend placement, full-model speech parity, failure recovery, and performance still require hardware evidence. The planner witness in `tests/test-ggml-hexagon-tq1-g128-planner.cpp` exercises the real ggml solver and tensor metadata with controlled capability and scratch limits. The full host, QAIC stub, and DSP skeleton build still requires the Qualcomm SDK with QAIC, FastRPC, DSP tools and QuRT.

On an authorized Snapdragon v73 target, run `test-tq1-g128-cpu --device HTP0` with the runtime opt-in. For the initial qualification, use one active HTP session per device: the pinned backend shares mutable queues across handles. Run the digest-pinned live check with `--gpu-backend hexagon`, capturing DSP execution evidence as well as scheduler placement. Compare encoder output with CPU using identical mel input, and test fallback in fresh processes with `GGML_HEXAGON_TQ1_G128=0` and with a stock skeleton. The digest-pinned Python test requires the target library and CLI to be runnable in its environment. The pinned FastRPC backend can abort on DSP errors after graph submission; CPU selection when the capability is absent does not imply recovery from a mid-inference DSP failure.

The CPU path stays available while these backends are unqualified. An expanded Q4_K or F16 model is not evidence that this packed model runs on an accelerator.
