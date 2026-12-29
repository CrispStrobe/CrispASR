# Native Granite draft: ragged Shaw windows and CPU ISA diagnostics

2026-12-29 · qualification-only, stacked on integration head
`80ed89512581c67202fe234f892185198afcf982`. ggml `fa1daac09eb206e3d92a34c4c5711f28cd33951c`.
No production speculative default changed.

## TurboCTC (470M Q8_0)

The local attention graph now projects only real frames and batches the full
128-frame groups separately from the shorter tail. Relative position differences
are unchanged; there are no masked keys, unused queries, or zero-padded
channels in the tail. The original padded graph remains selectable with
`CRISPASR_SPEC_GRANITE_PADDED_ATTENTION=1`. For exactly divisible widths both
arms use the same graph. Inspection allocates a fresh arena: the ggml allocator
can reuse a previous reservation despite different output flags. An earlier
mixed-length A/B exposed a wrong retained `mel.in` after a timed run. We fixed
that by keeping inspection separate from two bounded per-layout timed arenas;
changing shape clears both old timed reservations. The failed control was not
accepted. One AVX2 A/B process was also killed by the local resource limit;
after clearing old shape reservations and dropping the downloaded audio archive,
the repeat completed.

Same-resident-model A/B, four threads, four alternating pairs per clip, Intel
Xeon Platinum 8573C, baseline AVX2 build with real dispatch variants. Pinned
Q8_0 hash `fc34cbe71f979a6aeb8bea08bfac88d5c62c1736c0bc845827e37c90f28e336c`;
JFK and exact German FLEURS row ID 1738 (CC BY 4.0, from the pinned original
audio archive, converted to PCM16), same WAV digest as the previous benchmark.
Five deterministic JFK crops bracket local window boundaries. These crops are
not independent recordings. Timings are noisy on this shared host: the exact
window control also fluctuates. Compare paired ratios, not CPU/device totals.

| Samples / source | AVX2 padded → ragged ms | paired speedup | VNNI padded → ragged ms | paired speedup |
|---|---:|---:|---:|---:|
| 40640 | 497 → 370 | 1.338 | 172 → 129 | 1.319 |
| 40960 | 486 → 454 | 1.269 | 143 → 103 | 1.326 |
| 41280 | 356 → 200 | 1.710 | 157 → 122 | 1.459 |
| 81920 | 477 → 482 | 1.025 | 225 → 193 | 1.130 |
| 163840 (full windows) | 789 → 822 | 0.940 | 425 → 361 | 1.057 |
| JFK full | 954 → 823 | 1.122 | 501 → 428 | 1.173 |
| FLEURS DE | 854 → 811 | 1.126 | 453 → 417 | 1.086 |

Each completed A/B passes 147 stage comparisons (21 × 7), exact collapsed IDs
and text, including every timed repeat, and zero final-frame argmax changes.
Maximum whole-stage relative RMS difference 1.493% on both variants, under the
unchanged calibrated stage gates. The VNNI receipt precedes only the additional
release of prior-shape reservations; AVX2 is the final allocator version at this
checkpoint. These are native-to-native comparisons, not a new independent IBM
or Qwen/Cohere target qualification or a speedup over tuned greedy. Both original
target checks and independent reference checks remain required.

Raw reports: [AVX2](spec-granite-attention-avx2-20261229.json),
[VNNI](spec-granite-attention-vnni-20261229.json). The existing focused workflow
adds the resident A/B to its single job, not a new CI job.

## Different model: Granite Speech 5.0 (2B) autoregressive Q4_K

[Fixed matmul diagnostic](granite-isa-matmul-20261229.json) used F16, Q8_0 and Q4_K
fixed input matrices (2048 columns, 128 outputs, 1/4/13/137 rows; ordinary/repacked
when supported), reference double accumulation over dequantized weights, and
fresh processes for AVX2, AVX-VNNI and AVX512-VNNI. Actual CPUID/XGETBV level and
linked dispatch symbols were required. All twenty shape/type/buffer cases
matched bit for bit across both candidate levels (198,400 values compared).
This does **not** refute the earlier whole-model 1.0127 vs 1.0058 norm result.
The paired full-model regression option on an actual VNNI worker uses the same
published model and original reference per profile, the original strict gate
on both paths, and retains native-to-native stage differences as diagnostics
only. If the default Q4 VNNI teacher-logit gate actually fails, the same
job additionally isolates the loader's runtime F16-to-Q8 conversion with a
paired stage replay (`CRISPASR_GRANITE_LLM_Q8=0`). This cannot grant acceptance
or hide the failed original gate. A local decoder-only attempt with downloaded
pinned byte ranges was killed during weight loading (the loader allocates all
default tensors, not just the requested repack subset); no logits were produced.
No partial model or range artifact is published or accepted. The ordinary
nightly remains AVX2. No skipped or failed gate is
qualified as passing. Do not claim VNNI model acceptance yet.

## SPEC-07 foundation

The single-lane verifier and model-free batch controller now share the same
proposal preparation and commit/cursor implementation. Batch requests have
explicit lane IDs, independent prompts, KV offsets and limits; replies can be
reordered but malformed routing, a failure, or cancellation never exposes
partially verified output. 1,200 randomized batches (up to six lanes) compare
against the existing scalar checker; explicit late lane failure, early EOS,
cancellation and duplicate/unknown reply controls pass. Existing single-lane
10,000 randomized cases and exhaustive perfect-draft controls also pass.
Real backend multi-sequence KV masks, device batching and throughput remain
open; no production route enabled.

## Integration red repair and retained-output regression (later 2026-12-29)

The Go job at integration head `80ed8951` failed to compile `src/kokoro.cpp`
when the optional in-process eSpeak mode was OFF. The original source reproduced
all four undeclared-helper errors locally. Moved the identical punctuation
helper outside the optional guard. Both the OFF and dlopen compilation modes
now produce actual C++ objects locally. Added both syntax checks to the existing
Linux unit job (no extra job and no GPL-linked build). The working configurations
have no changed audio computation; no complete Go link, TTS model readback or
Apple test was run locally. The old Metal-cache job was cancelled and macOS was
still queued; those are not passes. Only a green fresh integration head qualifies.

The focused A/B now also inspects both layouts AFTER both have been warmed and
timed at the same shape. This specifically guards the retained-output lifetime
bug rather than only testing different dimensions. Actual pinned 40,640-sample
JFK crop on the final library: **84/84 identical retained stage files** (21 per
layout per ISA), exact text and zero final-frame argmax differences. The CPU
level detector and fixed-matrix probe succeeded again for levels 0 and 2. See
[post-timing receipt](spec-granite-retained-20261229.json). Two pairs per mode;
these timings are a short regression control, not a new speedup benchmark.
