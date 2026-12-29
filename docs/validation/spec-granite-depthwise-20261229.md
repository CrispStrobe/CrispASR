# SPEC-06 / SPEC-08 · channels-first direct depthwise candidate (2026-12-29)

**Keep the candidate off.** The existing MIT ggml channels-first direct
convolution is much faster in isolation, but the available real-model
measurements do not demonstrate a draft speedup. Packed model A/B was
interrupted by exit 137 in the shared local environment. No packed stage,
target, VNNI model, or production performance acceptance is claimed.

[Machine-readable receipt](spec-granite-depthwise-20261229.json) ·
[Reproducible candidate](../../tools/spec-granite-ggml/README.md).

The new qualification-only switch
`CRISPASR_SPEC_GRANITE_DIRECT_DW=1` replaces 16 transpose/im2col depthwise
convolutions with the repository's existing channels-first F32 operator.
It preserves the two stride-2 residual widths (floor of frames/stride),
including odd lengths, and falls back at one frame. It keeps graph
allocations separate for the attention/depthwise layout pair and shape;
inspection has its own allocator. The switch is **off by default**.
No shared kernel, TTS, production decoder or workflow files changed.

## Isolated convolution

120 shape/thread cases compared *both* implementations with independent
double-accumulated convolution (absolute error below 2e-6), spanning 1–129
frames, 8/24/64/2048 channels, stride 1/2, and 1/4 threads. All three native
CTest tests passed. The separate microbenchmark uses 2048 channels
(the actual encoder convolution width), K=7, 4 threads, and 11 paired
warmed measurements in alternating order; a graph plan and work buffer
are reused per arm. Synthetic input, AVX2 baseline build; no model weights.

| Frames | Stride | Legacy ms | Direct ms | Median paired ratio |
|---:|---:|---:|---:|---:|
| 32 | 1 | 0.885 | 0.107 | 8.09× |
| 32 | 2 | 0.503 | 0.051 | 9.77× |
| 64 | 1 | 1.566 | 0.181 | 8.48× |
| 64 | 2 | 0.834 | 0.122 | 6.70× |
| 128 | 1 | 5.399 | 0.439 | 11.08× |
| 128 | 2 | 2.810 | 0.240 | 11.66× |
| 256 | 1 | 17.870 | 1.055 | 9.66× |
| 256 | 2 | 13.162 | 0.458 | 28.76× |
| 512 | 1 | 49.487 | 6.720 | 7.08× |
| 512 | 2 | 21.577 | 0.906 | 25.13× |

These are single-kernel figures including the legacy graph's copies and
im2col, not inference acceleration. The larger figures are particularly
sensitive to shared-host scheduling.

## Actual 470M model, unpacked diagnostic

Pinned Apache-2.0 multilingual TurboCTC Q8_0 and pinned JFK/FLEURS German
audio, as in the earlier [native draft receipt](spec-granite-attention-20261229.md).
A new full-model attempt and two short packed inspections were killed
(exit 137), as was a packed timing-only retry. No completed packed
results were retained. With weight repacking explicitly disabled, three
short crops ran to completion under both dispatch ceilings. The ISA
probe confirms actual CPU capabilities and linked variants, but the
unpacked model need not execute VNNI repack kernels.

Each of the six comparisons passes all 21 unchanged calibrated stage
gates, exact collapsed CTC IDs/text and zero final-frame argmax changes.
All 69 stage files per arm remain identical to their own pre-timing
inspection (828 exact stage files across six comparisons). Max whole-stage
relative RMS on each ceiling is 6.224% (a later-stage German tensor);
the calibrated per-frame gates pass. These are native-to-native
comparisons, not independent IBM stage parity or target qualification.

| Clip (samples) | AVX2 legacy → direct ms | Paired ratio | VNNI ceiling legacy → direct ms | Paired ratio |
|---|---:|---:|---:|---:|
| JFK 40640 | 1069 → 1323 | 0.636× | 1920 → 2637 | 0.945× |
| DE 40640 | 1401 → 1931 | 0.654× | 1679 → 2374 | 0.812× |
| JFK 40960 | 902 → 1175 | 0.997× | 1939 → 4266 | 0.507× |

These are three paired warmed timings per crop with full draft cost.
Neither ceiling establishes a speed win. The shared host exhibited
large timing variation and memory pressure; the candidate needs a
fresh packed, resident comparison on a suitable worker, followed by
independent reference and target checks if it actually wins. Retain the
legacy graph as default. The separate **Granite Speech 5.0 2B Q4_K**
AVX512-VNNI discrepancy is unchanged; the direct convolution evidence
does not qualify or fix it. No model or audio redistribution.
