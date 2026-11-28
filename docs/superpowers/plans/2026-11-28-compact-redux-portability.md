# Compact Redux Portability Implementation Plan

> **For agentic workers:** Work in the assigned `feat/compact-redux-tq1-g128` worktree. Use `executing-plans` and `test-driven-development`; a clean compiler result does not establish recognition on the target.

**Goal:** Use the original 159,121,504-byte compact model on supported targets without resident weight expansion.

**Architecture:** Reuse the existing CrispASR Parakeet graph and portable ggml CPU block. Give compact-enabled backend plugins an isolated compatibility version and extend the working CPU matmul oracle across ISA/build modes; qualify accelerators only with a packed numeric witness followed by real speech.

**Tech Stack:** CMake, ggml C/C++, Windows MSVC/Ninja, Android NDK, existing backend toolchains.

**Spec:** [Portability and acceleration design](../specs/2026-11-28-compact-redux-portability-design.md).

## Checkpoints

- [ ] Make the two-block packed matmul test use ggml's backend registry and build it against both linked and dynamically discovered CPU backends. Old compact CMake must reject `GGML_BACKEND_DL=ON`; the revised build must load matching modules and reject a known stock module without trying a packed computation in it.
- [ ] Port the reference Arm NEON dot product onto the exact ggml pin, retain scalar dispatch, and compile the Android arm64-v8a CPU kernel and sample CLI/library where the NDK permits. Label build-only evidence separately from device execution.
- [ ] Exercise Linux, macOS and iOS using their actual toolchains and healthy authorized runners. Capture the exact fixture checks and keep OS and architecture status separate.
- [ ] For CUDA, Vulkan, Metal, Hexagon and other backend candidates: inventory current packed-kernel support, implement only paths with a credible integration and test plan, and compare native packed operations and real speech before claiming acceleration. Preserve CPU fallback when capability is not established.

## Review focus

Check module mixups, disabled-option builds, target code paths with no AVX2/NEON, Android host cross-compile versus Android runtime, unsupported GPU device selection, and preservation of host/device packed bytes. Track unresolved SDK and hardware availability explicitly; do not silently substitute another target.
