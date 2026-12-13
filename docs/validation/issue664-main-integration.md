# Cohere v2 memory integration check — 2026-12-13

[PR #665](https://github.com/CrispStrobe/CrispASR/pull/665) was integrated from
`6d88df091737414f50926148a37a835ad1127d9d` with main
`2497f9d613f76c561cb49fb02fad5ca101b303d5`, which contains the Japanese subtitle
and bounded repetition-retry fixes. The only merge conflict was `PLAN.md`;
both task sections were preserved. The failed direct-header gate was repaired
by adding `core/ggml_cpu_backend.h` to the memory fixture and benchmark.

## Bounded local checks

`python3 tools/check-cpu-backend-include.py` passes: all 147 namespace users
reach the CPU-backend header unconditionally. The two missing includes were
reproduced before editing. The existing `test-cohere-v2-memory` executable
passes with assertions enabled, covering failed self-KV, cross-KV and batch
allocations, subsequent successful calls, batch-to-serial cleanup, trimming,
step-cache/K-step cleanup and short-window chunk progress. Changed include
lines pass clang-format 18, and `git diff --check` passes.

The fixture and a small native inspection probe were compiled with GCC 14
against the existing static ggml/common archives. No full repository build or
model download was performed. The probe calls the public transcription entry
point, then inspects private context ownership in the same way as the existing
memory benchmark; no runtime test hooks were added.

## Failed beam expansion preserves the original decode

Review reproduced an interaction with the new repetition retry: after a later
decoder expansion failed, both beam paths could return an earlier completed
one-token hypothesis and report success. The retry then replaced the original
32-token sequence with that one token. Both Cohere beam callbacks now retain
a failure flag and return failure before appending a beam result, allowing the
retry to preserve the original text, tokens and token probabilities.

`python3 tests/test_cohere_v2_retry_failures.py -v` passes all eight controls,
also under UBSan. Both late-failure cases failed before the fix; prefill
failure, first-expansion failure and successful-retry controls pass on both
beam paths. The test extracts the production Cohere branches and retry policy,
uses the real shared beam search, and substitutes controlled decoder logits
and KV storage. It verifies failure handling and beam-setting restoration,
without claiming real-model allocation-failure coverage.

## Real-model overlap with the #668 retry

Before the callback-failure fix, two separate CPU processes transcribed the
exact 32.5 s first-loop chunk from
the reporter's recording, samples `[4200000, 4720000)` at 16 kHz (original
times 262.5–295.0 s). Parameters were Japanese, verbatim, beam 1, word
timestamps and four threads, with all Cohere environment overrides cleared
except `CRISPASR_COHERE_V2_TRIM=1` in the trim arm. Each process had a 5 GiB
address-space cap, and the processes ran sequentially.

Both logs confirm one successful beam-5 retry. Both return **116 tokens and
107 positive-duration timed units**, no alignment error, complete word text,
and the requested beam restored to 1. Text, token IDs, token log probabilities,
word strings and word times match exactly between the two arms and the earlier
#668 repaired result.

| Post-call measurement | Default | `TRIM=1` |
|---|---:|---:|
| Primary scheduler bytes | 134,802,016 | 0 |
| Decoder scheduler bytes | 0 | 0 |
| Self-KV bytes | 8,388,608 | 0 |
| Cross-KV and batch bytes | 0 | 0 |
| Live cached decoder graphs | 0 | 0 |
| Total tracked retained bytes | 143,190,624 | 0 |
| Process RSS after call | 2,480.6 MiB | 2,257.8 MiB |
| Process peak RSS, including model loading | 3.877 GiB | 4.333 GiB |

The native source SHA-256 for this overlap check was
`ab5bc21189d0868b45b3068b0bd99ce1f517292f66e9c1608a551640e9413d73`.
The `cohere-transcribe-2-q8_0.gguf` model from
[`cstr/cohere-transcribe-2.0-GGUF`](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF)
was pinned to revision
`22225efed010d41d55c7b6e188111088fab07be4`, with SHA-256
`4f9e7fa9b5af1f4f993d6984f2218ffa38502a8578dc821f99aecefbea561820`.
The raw little-endian float32 clip SHA-256 was
`1d6be2497028fef863027b97a0cf3e98d7b3033837a27ac38fe19a295f0fe72f`.
[The #668 receipt](issue668-japanese-subtitles.md) identifies the original
reporter inputs and the prior loop/recovery evidence.

After the callback-failure fix, the native memory fixture was rebuilt and
passed again. A single additional default-arm process on final native source
SHA-256 `620143a5e1bad5189369d82bf94cf4bcbe2556a3a3e3345eb8c70683dca48122`
confirmed one successful retry and exactly the same text, tokens, probabilities,
word times and post-call ownership state as the earlier default arm. It took
33.13 s for inference and peaked at 4.335 GiB RSS, including loading, within
the same 5 GiB process cap. The trim-arm model result above remains tied to
the earlier source. The rebuilt native fixture covers final-source trimming
and allocation cleanup; the focused regressions cover retry acceptance on
decoder failure.

## Limits

These are CPU ownership and output-preservation checks. Single-call inference
times were 30.5 s and 98.4 s; they are not a controlled throughput comparison.
The process peak includes loading/repacking and is not an inference-only peak.
The existing PR's longer CPU memory replay is separate evidence. Windows CUDA,
the reporter's RTX 2080 Ti profile and GPU backend memory pools remain
unmeasured here. Trimming frees the tracked scheduler/KV workspaces; loaded
weights and backend-specific pools can remain allocated, so it is not a hard
VRAM ceiling. The [reporter's repeated-input follow-up](https://github.com/CrispStrobe/CrispASR/issues/664#issuecomment-7636344163)
describes growth that stabilizes, not a demonstrated unbounded leak.
