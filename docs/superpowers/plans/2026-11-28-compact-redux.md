# Compact Parakeet Redux Implementation Plan

> **For agentic workers:** Use `executing-plans` to implement the approved Windows CPU draft in the assigned worktree. Checkboxes track the acceptance checkpoints.

**Goal:** Transcribe speech through the CrispASR session ABI and CLI using the exact compact Redux file with resident packed weights.

**Architecture:** Port the `TQ1_G128` CPU path onto the existing ggml pin without changing the gitlink or modifying the checkout at configure time. Recognize the narrow Redux dialect and adapt its weights and frontend to the existing Parakeet graph.

**Tech stack:** C/C++, MSVC, CMake, ggml, Python standard library.

**Spec:** [Compact Parakeet Redux design](../specs/2026-11-28-compact-redux-design.md).

## Global constraints

Windows CPU is the qualification target. Keep existing ggml IDs and standard model behavior; no whole-model or encoder expansion. Do not publish or qualify untargeted accelerators in this batch.

## Checkpoints

- [ ] **RED — actual file.** Run `python tests/live-parakeet-redux.py --library build-redux-cpu/bin/crispasr.dll --model .bench-models/parakeet-redux-0.6b-TQ1_Q8_0.gguf` against the stock Windows DLL. Expect the exact model to fail C ABI detection with unsupported type 96. The completed baseline is intentionally retained until this witness is captured.
- [ ] **Packed kernel.** Add a direct ggml CPU regression that reads a hand-packed row, exercises `ggml_mul_mat`, compares distinct 128-weight group scales against independently computed values and rejects an unassigned type. Port only the reference CPU operations into the opt-in build-local dependency and watch that regression pass. No GPU routing or unrelated Q2 patches.
- [ ] **Redux ABI.** Validate the Redux manifest before allocating weights, accept only its supported TDT schema, bind foreign names to existing Parakeet tensors without copying packed bytes, build its missing frontend constants and synthetic BN bias, and guard packed encoder weights against CPU repack/BLAS expansion. Preserve the unrelated external-layout rejection. Verify accepted ABI auto-detection, complete text and timestamps, and resident packed count/bytes.
- [ ] **Qualification.** Reuse the existing CLI with the same model and WAV. Compare the same audio against a known-good native-packed reference; exercise applicable native Parakeet and schema regressions. Record any unchecked hardware, input classes or fixtures without implying coverage. Commit checked source and authored evidence locally.

## Review focus

Test empty or incomplete Redux manifests, mismatched markers, holes in the ggml type ID space, optimizer settings that could cause expansion, and CPU selection when normal defaults permit GPU. Do not infer cross-platform support from this target. Check course after the baseline rejection, kernel witness, and ABI witness; reconsider uncertain support work after 30 minutes before committing to further build churn.
