# Compact Redux Vulkan Implementation Plan

> **For agentic workers:** Use `executing-plans` and `test-driven-development` on `feat/compact-redux-tq1-g128`. Do not publish unfinished Vulkan work with the already-published Windows CPU baseline.

**Goal:** Execute matrix-vector and matrix-matrix projections of the original compact Redux model directly from its packed 56-byte Vulkan blocks, keeping CPU fallback if the requested device cannot run those operations.

**Architecture:** Reuse the reference's type layout and generic Vulkan matmul shaders first. Add the host pipeline registrations separately, with device and shape gates for single-column and ordinary encoder projections. Do not identify a selected Vulkan device as proof of GPU execution.

**Tech stack:** ggml Vulkan, GLSL, SPIR-V, CMake and Vulkan on the existing RTX 3060/Intel devices.

**Spec:** [Compact Redux portability design](../specs/2026-11-28-compact-redux-portability-design.md).

- [x] Compile the real pinned shader sources for packed vector and tiled matrix variants with `tests/test_compact_redux_vulkan_shaders.py`. Stock ggml failed for lack of the packed shader; all four candidate variants validated `std430` offsets 0, 48 and 52 with a 56-byte block stride.
- [x] Build the pinned Vulkan host backend and register only Vulkan operations supported by existing packed kernels. The RTX 3060 Laptop GPU rejected the packed operation before the patch; the final numeric test passed both `[256,1]` and `[256,64]` projections and verified unchanged packed bytes. The CPU fixture passed with the same build.
- [x] Gate the actual model route so the selected Vulkan device can run the required operations; retain packed buffers and observable CPU fallback. The original digest-pinned model passed the C ABI and CLI with 264/264 packed matrix operations on RTX 3060 Laptop GPU and a CPU-matching `0.24–10.88 s` JFK segment. Hiding all Vulkan devices preserved the same result and 132,120,576 packed bytes on CPU through both entry points.

**Non-goals:** No temporary expansion masquerading as direct packed matmul, no cooperative-matrix claim without shader/target tests, no CUDA/Metal/Hexagon change, and no additional pushes without authorization.

Ruling: Omit row-gather and stand-alone dequantization entry points for the first Vulkan port. Redux's type-96 tensors are projection weights; omitting a Vulkan weight-expansion kernel makes it impossible to silently expand these tensors in the generic matmul fallback. Graphs requiring a different operation or cooperative-matrix pipeline remain on CPU.

Ruling: Give each Vulkan patch digest a separate, short binary directory because the external shader compiler's CMake cache is bound to the source shadow. An incremental reconfigure from the CPU-only patch demonstrated the stale-cache failure; a short directory also avoids the Windows resource compiler path limit. Retain prior build outputs under `build-redux-vulkan/`.

Ruling: Opt in through the existing Vulkan preference instead of trying GPU automatically. This preserves the CPU route for existing calls and avoids making unqualified Vulkan driver and startup behavior the default. The exact-model test failed on the CPU baseline despite correct text, then passed on Vulkan with the scheduler placement trace.

Independent review identified three portability risks and a missing CPU-backend check. Device selection now stays in the Vulkan registry, catches initialization failures and requires a CPU backend before opening the model. The packed Vulkan predicate only advertises zero-offset inputs; the RTX 3060 test reproduced acceptance of an offset weight view before this guard. FP32 matrix tile sizing now counts the padded `vec2` rows exactly. The numeric fixture also covers the K=1024 large-workgroup vector shader and nonidentical row results.

Android arm64 cross-build: NDK r28c API 24 failed to link because its Vulkan loader does not export `vkGetPhysicalDeviceFeatures2`. The API 28 build linked both the CrispASR static library and the AArch64 test executable; ELF inspection confirmed the executable's `libvulkan.so` dependency. The remaining acceptance step is numeric and exact-model inference on an authorized Android device.
