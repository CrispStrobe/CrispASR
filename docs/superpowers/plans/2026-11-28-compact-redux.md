# Compact Parakeet Redux Implementation Plan

> **For agentic workers:** Use `executing-plans` to implement the approved Windows CPU draft in the assigned worktree. Checkboxes track the acceptance checkpoints.

**Goal:** Transcribe speech through the CrispASR session ABI and CLI using the exact compact Redux file with resident packed weights.

**Architecture:** Port the `TQ1_G128` CPU path onto the existing ggml pin without changing the gitlink or modifying the checkout at configure time. Recognize the narrow Redux dialect and adapt its weights and frontend to the existing Parakeet graph.

**Tech stack:** C/C++, MSVC, CMake, ggml, Python standard library.

**Spec:** [Compact Parakeet Redux design](../specs/2026-11-28-compact-redux-design.md).

## Global constraints

Windows CPU is the qualification target. Keep existing ggml IDs and standard model behavior; no whole-model or encoder expansion. Do not publish or qualify untargeted accelerators in this batch.

## Checkpoints

- [x] **RED — actual file.** Run `python tests/live-parakeet-redux.py --library build-redux-cpu/bin/crispasr.dll --model .bench-models/parakeet-redux-0.6b-TQ1_Q8_0.gguf` against the stock Windows DLL. Observed type 96 rejected and ABI detection returned `-2`. With only the patched ggml DLLs, detection instead reached CrispASR's existing external-schema rejection and returned zero.
- [x] **Packed kernel.** Add a direct ggml CPU regression that reads a hand-packed row, exercises `ggml_mul_mat`, compares distinct 128-weight group scales against independently computed values and rejects unassigned types. The stock DLL rejected type 96; the patched CPU path passed. No GPU routing or unrelated Q2 patches.
- [x] **Redux ABI.** Validate the Redux manifest before allocating weights, accept only its supported TDT schema, bind foreign names to existing Parakeet tensors without copying packed bytes, build its missing frontend constants and synthetic BN bias, and guard packed encoder weights against CPU repack/BLAS expansion. The exact model auto-detects and transcribes with and without the mmap loader; schema and route guard regressions pass.
- [x] **Qualification.** The actual CLI and C ABI report identical JFK text and 0.24–10.88 s segment bounds. The native-packed reference running the same fixture returned identical text and 0.24–10.80 s. The standard Redux Q4_K model produced the expected JFK text; Haas dispatch and targeted Python binding/no-secrets checks passed with UTF-8 mode. The full suite, different platforms and accelerators remain unqualified.

## Review focus

Test empty or incomplete Redux manifests, mismatched markers, holes in the ggml type ID space, optimizer settings that could cause expansion, and CPU selection when normal defaults permit GPU. Do not infer cross-platform support from this target. Check course after the baseline rejection, kernel witness, and ABI witness; reconsider uncertain support work after 30 minutes before committing to further build churn.

The independent review identified three concrete dispatch or metadata boundary gaps and a build configuration gap. The follow-up rejects type 96 in unsupported manifests, mixed native/external metadata, explicitly incompatible CLI routes, and dynamically loaded ggml backend modules. Keeping the approved CPU draft narrow avoids silently accepting foreign models or loading incompatible stock accelerator modules.
