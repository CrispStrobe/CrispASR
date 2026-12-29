# Granite Speech 5.0 2B Q4_K: exact VNNI failure reproduction and scoped fix

2026-12-29 · fixed-prompt decoder diagnostic, not full-model acceptance.

**Superseding full-loader result:** [native loader A/B](granite5-vnni-loader-20261229.md).
The current unforced VNNI loader does not pack Q4_K decoder matrices and
passes the original stage/token checks in the tested sample. The opt-in
fallback fails the strict gate in both actual VNNI layouts (teacher or
pipeline respectively); do not enable it. The fixed-prompt arithmetic
results below remain valid only for their recorded packed layout.

## Reproduction against the original failure

Recovered the original [failed run 52405255885](https://github.com/CrispStrobe/CrispASR/actions/runs/52405255885)
and [artifact 18104361178](https://github.com/CrispStrobe/CrispASR/actions/runs/52405255885/artifacts/18104361178).
The downloaded archive SHA-256 matches the job upload log:
`36ced87991e0abc932a64907af33f524d85ceb85a0ea87033563a64612c19447`.
The original-input prefill logits fail the strict norm gate independently
of encoder/projector outputs. The hosted build used GCC 11.4.0, baseline
AVX2 (`GGML_NATIVE=OFF`), llamafile enabled, ggml
`abbef7995b463e47c98e96005504a583612fda0e`. Local GCC 14.2.0
on Intel Xeon Platinum 8573C used ggml
`fa1daac09eb206e3d92a34c4c5711f28cd33951c` (intervening CPU spin timing
changes), four threads and the same pinned 129-row prompt. Crucially,
the [previous standalone comparison](granite5-streamed-decoder-20261229.md)
had **llamafile disabled**; enabling it reproduces the failure.

The 40-block [llamafile decoder](granite5-vnni-decoder-llamafile-20261229.json)
and [head receipt](granite5-vnni-head-llamafile-20261229.json) reproduce
**100,353/100,353 archived failing VNNI logits bit-for-bit**. Enabling
llamafile only for the final single-row [head](granite5-vnni-head-llamafile-only-20261229.json)
with unchanged decoder states does not change any original head metric.
The first block's Q8 relative ISA deltas are 0.00003372 attention,
0.00098653 FFN and 0.00029820 residual. They propagate through the stack.
The precision-sensitive path is plain Q8_0 llamafile AVX512-VNNI
SGEMM; the evidence does not establish that its accumulation order is
mathematically incorrect. Repack/tiled Q4_K remains untouched.

## Targeted fallback and actual graph hint

A Linux linker-only [interposer](../../tools/spec-granite-ggml/sgemm_q8_fallback.cpp)
returns false only for Q8_0 × Q8_0 → F32 in
`llamafile_sgemm_avx512vnni`. The real native vec-dot fallback runs instead.
The [40-block interposer](granite5-vnni-decoder-fallback-full-20261229.json)
and [head](granite5-vnni-head-fallback-20261229.json) receipts show all 40
fallback markers and 80 Q8 residual hashes matching the llamafile-off
control. All 63,406,080 Q8 stage values (6 stages × 40 × 264,192 values)
and all 100,353 default-Q8 head logits are identical across ISAs.

Implemented the narrow graph hint `GGML_HINT_CPU_AVX512_Q8_FALLBACK`
in [CrispStrobe/ggml](https://github.com/CrispStrobe/ggml/commit/e91e3ae7eceba8c5f85fe59c43d708e8fae56c92).
The locally tested commit `491312a896c1fb2b0c50d4c1bcd27a90d857a164`
and published commit have the identical Git tree
`39dd5ee4f0cd0d8d5496aebe35df4832310a5b1d`. The connector
published and verified the upstream gitlink target; direct local fetch
could not verify the proxy TLS certificate and was not bypassed.
The new helper marks only Q8 decoder matmuls when the user explicitly
sets `CRISPASR_GRANITE_LLM_Q8_SGEMM_FALLBACK=1` before opening a CPU
model. It covers normal, cached bucketed and argmax decoder graphs.
The encoder, GPU, shared TTS defaults, packed/tiled paths, F16 and AVX2
are unaffected. The hint is **default off** pending full qualification.

First-block [off](granite5-vnni-decoder-policy-first-off-20261229.json)
and [on](granite5-vnni-decoder-policy-first-on-20261229.json) controls
match the unmodified llamafile and interposed results respectively.
The full [actual opt-in decoder](granite5-vnni-decoder-policy-full-20261229.json)
and [head](granite5-vnni-head-policy-20261229.json) exactly match every
interposed layer metric, range identity, residual hash and teacher/head
comparison, including the unchanged divergent F16 negative control.
The actual probe has no linker interposer. Each block checks two Q8
hints per ISA and zero for F16.

| Scope, runtime V/down/head Q8 | AVX2 teacher norm | VNNI teacher norm |
|---|---:|---:|
| Product-like llamafile on, no hint | 1.005751686 | **1.012655539 (fail)** |
| Real Q8-only fallback hint on | 1.005751686 | 1.005751686 |

The fixed-input norm interval is still 0.99–1.01, cosine >= 0.99.
The corrected Q8 cosine is 0.996474334, and both predict teacher token
3112. The F16 controls remain within the teacher thresholds but are
not bitwise equal across the ISAs. No gate changed.

## Separate value and down matrix precision

With llamafile off, the [split 40-block replay](granite5-vnni-decoder-split-20261229.json)
and [split head](granite5-vnni-head-split-20261229.json) match across
ISAs for the two crossed arms. Norm ratios:

| Value / down | F16 head | Q8 head |
|---|---:|---:|
| F16 / F16 | 0.995231464 | 0.994504972 |
| Q8 / F16 | 0.993251062 | 0.993371528 |
| F16 / Q8 | 1.007548058 | 1.008645964 |
| Q8 / Q8 | 1.007484820 | 1.005751686 |

All pass the teacher gates here. Restoring F16 value weights costs an
additional 37.5 MiB runtime matrix storage; down costs 300 MiB and the
head about 183.75 MiB. The crossed arms do not support simple selective
F16 as a cheaper confirmed fix for the actual llamafile-on failure.

## Packing performance experiment

In the [first-block timing receipt](granite5-vnni-packed-20261229.json),
three alternating runs per case, five warm graph repeats per run, use
four threads, resident real weights, fixed prompt and post-timing
bitwise checks on all six stages. Runtime-Q8 V/down were independently
repacked; the odd-width output head is excluded. Both packed ISA paths
match each other, but match the **failed-path VNNI plain first block**
exactly, not the passing fallback. This is not a precision fix; do not
enable it in production from this one block. The shared-host timing
varies (initial exploratory medians differed), so this is not a speed
gate or full-model result.

| Case | Median warm first-block ms |
|---|---:|
| AVX2 plain | 33.7340 |
| VNNI plain | 16.2623 |
| VNNI opt-in fallback | 30.9156 |
| AVX2 packed | 18.9072 |
| VNNI packed | 21.1888 |

The fallback has a real prefill cost in this small isolated sample.
A faster packed path needs full-depth teacher-gate qualification or
an accumulation-order repair, not just cross-ISA equality.

## Validation scope

All four standalone CTests passed (decode, frontend, depthwise, new
policy selection). The ggml patch guard passed 117 checks. Actual
Granite source syntax compilation, Python syntax checks, clang-format
18.1.8 checks and whitespace checks passed. The measured source/driver
and binary hashes reflect each execution; subsequent benchmark-only
probe additions retain the default mode. No hosted job added.

Same pinned Apache-2.0 model and reference as the previous streamed
receipt. The model revision is `e1df7d2cabb0ddba9863d7fc90cb6e78e8f19a6d`,
declared file SHA-256 `63324167e3a85a67539a44712aef1a4624882561a939597cc20e1a31e864674d`.
Partial range retrieval verifies exact pinned identities and per-tensor
hashes, not the entire model file locally. Code MIT; only numerical
metrics and hashes committed, no model weights, intermediate arrays,
audio or original workflow archive. See [commands](../../tools/spec-granite-ggml/README.md).

Next: run the existing paired native **whole-model** fixed-input and
pipeline stage gate in the real loader/scheduler, EN/DE greedy token,
EOS, text and public API checks, then compare prefill/decode speed,
memory and independent inputs. Direct-native VNNI builds, other hosts,
GPU and shared TTS readback are not independently validated by this
experiment. No default, acceptance threshold or normal SPEC path changes.
