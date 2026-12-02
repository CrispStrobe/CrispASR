# Targeted GPU acceptance: VibeVoice #610 and Nemotron #613

Status: **execution unrun; no GPU result**, 2026-12-02.
Source reviewed: `fc2547e8609ba66b533eb7bf4aaa2a4f90dd795f`.
This is a planned maintainer acceptance protocol, not an executed diagnostic
procedure or evidence that either GPU path passes.

## What was actually checked

- This Linux x86-64 host exposes no `/dev/nvidia*` device and has no
  `nvidia-smi` executable. No CUDA backend or model was executed locally.
- Fresh user.slice readings during this task were about 3.91–3.94 GiB under
  the 5 GiB hard limit. A provider client budget of 128 MiB would leave less
  than the required 1 GiB headroom. It was therefore not started. Earlier
  status work observed 4.27 GiB; no build was admitted at either reading.
- Later, when fresh headroom admitted a 128 MiB client budget, one read-only
  listing of the configured account succeeded. Authentication/read access is
  therefore verified. Active GPU-session count, quota and assigned device
  capability remain unverified. No provider job was created or replaced.
- The existing usage policy was read. A future admitted job must use the
  configured account, respect the two-session cap, use the existing harness
  and retain terminal source/log/output before replacing a version. No account
  switching, GPU fishing, build-only GPU job or broad sweep is proposed.

## Existing evidence that must remain separate

[#610's owner report](https://github.com/CrispStrobe/CrispASR/issues/610#issuecomment-7126017509)
accepts CPU truncation handling but explicitly leaves the GPU memory changes
unrun. Source contains session layer-offload propagation and automatic encoder
window retry; reading them is not execution proof.

[#613's owner report](https://github.com/CrispStrobe/CrispASR/issues/613#issuecomment-7316564929)
identifies the bad quantization recipe and reports CPU comparison of the
corrected file plus the original model pipeline. The checkpoint's remaining
Thai-token leak also occurs upstream. Corrected Q4_K SHA256:
`5988af742d78c7801ec6feb41f5b5d3a53be2ea7693316b3c2b56cd0c70a0a72`.
CPU acceptance does not certify the reporter's CUDA/session-stream route.

## Admission and evidence contract

1. Obtain fresh resource admission before any client/build: user.slice
   `memory.current` <= 3.8 GiB before a build and at least 1 GiB projected
   headroom under 5 GiB. Heavy local builds also require 12 GiB free fast disk
   and no competing owner build. Host MemAvailable is not a substitute.
2. Use one actual authorized GPU worker with enough host/device memory and
   record device name, compute capability, driver, runtime, exact built source
   and script hashes. Inspect already-existing jobs before spending a slot;
   do not duplicate another owner or replace an uncollected run.
3. For #613, a P100/sm60 result cannot qualify the integer-MMQ path or the
   reporter's RTX4070 SUPER/sm89 setup. Require a supported path and actual
   backend/operator evidence; do not loop allocations to seek a different GPU.
   A different suitable device is explicitly different-platform evidence.
4. Pin exact model, tokenizer/companion, audio and settings bytes. Use separate
   processes for independent arms so layer/offload/environment state cannot
   leak between sessions. Save full terminal logs and machine-readable results.
5. Fail on nonzero exits, empty output, missing expected device work, mismatched
   hashes, missing verdicts or unobserved controls. An unavailable device or
   missing reproduction input yields **blocked/unqualified**, not pass.

## #610: narrowly scoped runtime checks

Use the report's VibeVoice-ASR Q8_0 and public JFK audio for the session control.
Record exact model/audio hashes before execution. Preserve existing transcript
and truncation assertions. Check the real Python Session/C ABI path, not CLI
filename autodetection or a logged environment value alone.

- **Layer offload:** isolated session with `n_gpu_layers=8` must demonstrate
  `gpu=[0,8)` placement and a nonempty recognizable JFK transcript. Separate
  default/no-argument and environment-only controls establish that the normal
  and legacy routes still work. Allocation alone is not work proof.
- **Real encoder retry:** on a public long input, disable session autochunking
  only for the test so 30-second session slicing cannot hide the encoder case.
  First keep an explicit large encoder window as the control. It must fail
  specifically from genuine device allocation pressure, not a missing library,
  unsupported operation or absent GPU. Then remove the explicit window and
  require the actual retry message, smaller selected window, successful output
  and genuine transcript work. If the large-window control fits the device,
  mark the OOM recovery question **unexercised**; never force a passing verdict
  or pretend a synthetic failure is the real allocation path.
- **No false trigger:** short JFK input without a constrained window must
  transcribe without a retry. Preserve explicit-window behavior.

The exact device/model/input control needs to be selected after worker
admission. The old 300-second/Q4_K Metal plan is a different platform/quant;
it cannot silently substitute for the reporter's Q8_0 CUDA case.

## #613: corrected model on the actual CUDA route

1. Verify the corrected Q4_K SHA above. Do not silently use the old Q4_K file
   or republish a new quantization during this acceptance task.
2. Retain the reporter's exact per-language FLEURS first-20 file ordering,
   hashes and references before comparing results. If those exact bytes cannot
   be recovered, disclose the changed fixture and keep reporter reproduction
   open rather than labeling a different corpus equivalent.
3. Run only the corrected Q4_K CPU control and actual CUDA arm on the same
   files/settings, through the session streaming surface described in #613.
   Record device placement and actual inference. Save raw UTF-8 output and
   recompute Mandarin CER, English WER and Thai-block character counts with
   the same normalization as the retained report.
4. Separate residual upstream behavior from any new CPU/CUDA divergence.
   Existing CPU numbers are comparison evidence, not a new GPU threshold.
   If a significant divergence remains, retain the first mismatching original
   reference stage before proposing a kernel or quantization change.
5. No unrelated models, quant matrix, ISA disable, changed text normalization
   or relaxed parity/recognition gate belongs in this check.

## Completion and remaining blocker

Completion needs an actual terminal result with exact source/model/audio pins,
real device work, retained failed controls, output bytes and independent metric
checks. No runtime, CUDA, speed or reporter-fix claim is made by this document.

Current blocker: this host has no usable local CUDA device. Provider read
access now works, but suitable remote GPU availability/assignment, slot/quota
admission and runnable input identity remain unverified. The existing
TheWhisper CPU submission owns the active compute lane; do not create duplicate
work while it awaits a runner. [Immutable input planning](gpu-610-613-input-pins.md)
now supplies model/file and dataset-manifest pins without claiming exact reporter
audio or runtime proof. Keep #610/#613 open; request or consume reporter evidence
only within explicit communication authorization.
