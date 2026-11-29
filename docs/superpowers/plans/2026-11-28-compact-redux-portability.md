# Compact Redux Portability Implementation Plan

> **For agentic workers:** Work in the assigned `feat/compact-redux-tq1-g128` worktree. Use `executing-plans` and `test-driven-development`; a clean compiler result does not establish recognition on the target.

**Goal:** Use the original 159,121,504-byte compact model on supported targets without resident weight expansion.

**Architecture:** Reuse the existing CrispASR Parakeet graph and portable ggml CPU block. Give compact-enabled backend plugins an isolated compatibility version and extend the working CPU matmul oracle across ISA/build modes; qualify accelerators only with a packed numeric witness followed by real speech.

**Tech Stack:** CMake, ggml C/C++, Windows MSVC/Ninja, Android NDK, existing backend toolchains.

**Spec:** [Portability and acceleration design](../specs/2026-11-28-compact-redux-portability-design.md).

## Checkpoints

- [x] Make the two-block packed matmul test use ggml's backend registry. The old compact CMake rejected `GGML_BACKEND_DL=ON`; the revised Windows build rejects a stock module at registration and uses its matching CPU module. The exact-model C ABI smoke passed with dynamically loaded ggml.
- [x] Port the reference Arm NEON dot product onto the exact ggml pin, retain scalar dispatch, and compile the Android arm64-v8a numeric test and static CrispASR library using NDK r28c (API 24). The executable is ELF AArch64 and contains NEON instructions. Android runtime is not included in this checkbox; it still needs an authorized target.
- [ ] Run the Android kernel and exact-model end-to-end smoke on an authorized ARM64 Android target.
- [ ] Exercise Linux, macOS and iOS using their actual toolchains and healthy authorized runners. Capture the exact fixture checks and keep OS and architecture status separate.
- [ ] For Vulkan, continue in the [packed Vulkan plan](2026-11-29-compact-redux-vulkan.md). For CUDA, Metal, Hexagon and other candidates, implement only paths with a credible integration and test plan, and compare native packed operations and real speech before claiming acceleration. Preserve CPU fallback when capability is not established.

## Review focus

Check module mixups, disabled-option builds, target code paths with no AVX2/NEON, Android host cross-compile versus Android runtime, unsupported GPU device selection, and preservation of host/device packed bytes. Track unresolved SDK and hardware availability explicitly; do not silently substitute another target.

## Rulings and environment

- Keep the exact file and packed CPU fallback. Do not ship accelerator routes without an executable packed-kernel and speech test; backend presence and compilation alone are not offload evidence.
- Independent review identified a rejected stock variant masking the valid module and a potential read of uninitialized Q8_K partial sums. The mixed-module fixture reproduced the discovery problem before the fix. The loader now tries lower-ranked and base candidates, and packed dot products skip zero-scale activation blocks.
- Windows CUDA configure failed before model code: stock ggml on CUDA 12.3 rejects MSVC 19.51. The Windows Vulkan build used worktree-local Khronos headers and the existing Android NDK shader tools. Linux WSL fails to mount its VHD (`ERROR_PATH_NOT_FOUND`); no Apple SDK/runner or Qualcomm Hexagon SDK/device is available in this session. Return to the affected lane when the appropriate runner/toolchain is authorized and reachable.
