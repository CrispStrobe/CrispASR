# Compact Redux CUDA, Metal and Hexagon Implementation Plan

> **For agentic workers:** Use `executing-plans` and the packed-kernel test before enabling a model route. Work in the assigned feature worktree.

**Goal:** Run Compact Redux projections directly from the existing 56-byte packed blocks on CUDA, Metal and Qualcomm Hexagon, qualifying each separately.

**Architecture:** Extend the pinned ggml backends in build-local patches. CUDA can share the reference decoder layout with a direct tiled FP32 kernel; Metal should reuse its generic direct tiled kernel; Hexagon must carry the type and layout through both FastRPC sides and dispatch a native DSP kernel. A backend is opt-in with the existing preference and considered eligible only when it reports both real packed projection shapes. Whole-matrix expansion and graph-wide emulation are not substitutes for offload.

**Tech Stack:** ggml CUDA, Metal compute, Qualcomm FastRPC/HTP, CMake, original digest-pinned GGUF.

**Spec:** [Compact Redux portability and acceleration](../specs/2026-11-28-compact-redux-portability-design.md).

## Global constraints

Preserve the original GGUF, each packed row and the public C ABI. Keep CPU fallback. Do not publish or merge follow-up changes outside this worktree. Build and device results are independent gates.

## Review focus

Check zero-offset views, activations with padded or transposed storage, partial matrix tiles, graph fusion that could bypass a packed kernel, backend selection failure, and stale host or DSP modules.

- [x] CUDA: implement direct packed FP32 matvec and tiled matmul. NVRTC compiled the kernel from the patch applied to the pin; the RTX 3060 checked partial tiles, two scales per block, varied digits and packed byte readback. Compute Sanitizer memcheck reported zero errors on those cases.
- [ ] CUDA integration: build the full backend and exercise the exact model through the C ABI and CLI on a supported compiler/driver combination. CUDA 12.3 and MSVC 19.51 fail even on a trivial `nvcc -ptx` witness (`STL1002` and front-end errors); `-allow-unsupported-compiler` does not resolve the incompatible Windows standard library.
- [x] Metal candidate: reuse the FP32 Metal tile and probe the actual vector and matrix pipeline objects. Host execution compared 722 outputs against the dense oracle at column counts 1, 2, 9 and 64.
- [ ] Metal integration: compile Objective-C and the shaders with Xcode, then run the numeric oracle, exact model, and fallback through the CLI and C ABI on authorized Apple hardware. Before promoting the experimental route, compare finite CPU and Metal encoder outputs on identical mel input and verify how a failed command buffer propagates to the caller. The existing `parakeet_run_encoder` probe can reuse reference mel data without changing the public CrispASR ABI.
- [x] Hexagon kernel: implement the packed HVX dot product and compare against an independent host oracle for 62,208 one-hot cases, 64 dense projections, and 63,488 finite FP16 scales. Verify a standalone v73 ELF and its emitted HVX instructions.
- [x] Hexagon runtime candidate: gate the pinned FastRPC path on an explicit opt-in and a matching v73 skeleton. The host solver admitted all real projection shapes, including zero-offset identity reshapes, and rejected offset views. The host arithmetic oracle passed chunk and worker partition checks; the Android host solver and standalone v73 DSP math compiled independently.
- [ ] Hexagon integration: build the full host, QAIC stub, and DSP skeleton with the Qualcomm SDK, then run the numeric oracle, exact model, and fallback on an authorized Snapdragon v73 target. Verify DSP execution separately from scheduler assignment and report HVX separately from HMX. Before promotion, qualify error propagation after graph submission and isolate or serialize concurrent handles sharing the same HTP queue.

**Decision:** Reuse the pinned dispatch and an exact-profile probe instead of creating separate inference backends. Prefer a direct first implementation that can be compared with CPU before optimizing tile sizes or adding special matrix-engine support.

**CUDA review:** The generic vector-fusion heuristic accepts quantized types it has no kernel for, so the packed type bypasses that fusion. CUDA advertises packed projection and metadata-only operations, and the launch uses the same projection guard as device discovery. The shared regression witness now includes a one-column projection with bias and checks rejection of a non-contiguous packed copy on CUDA. Those host-path CUDA checks still require a compatible compiler.

## Exact-model encoder parity witness

- [x] Add `test-compact-redux-encoder`: reuse the repository's WAV reader and Parakeet stage entry points, compute mel once on CPU, and feed the identical bytes into the CPU and requested backend encoders. Compare complete finite outputs with matching dimensions, cosine of at least 0.999 and relative L2 of at most 0.05. The fixture-free comparator check rejected shape, non-finite and magnitude mismatches.
- [x] Expose the witness via `tests/live-parakeet-redux.py --encoder-probe <exe>` so the same digest and packed-placement checks apply. On Windows, the `138 × 1024` JFK encoder output had cosine `0.999750705` and relative L2 `0.022335538` on Vulkan versus CPU. Hiding Vulkan produced exact CPU-to-CPU parity; the placement requirement rejected that result unless CPU fallback was explicitly expected.
