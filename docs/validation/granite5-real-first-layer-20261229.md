# Granite Speech 5.0 2B Q4_K: real first-layer ISA comparison

2026-12-29 · diagnostic only. **The reported full-model AVX512-VNNI
logits norm regression is not fixed or waived.** On an Intel Xeon Platinum
8573C, a baseline AVX2 Release build with runtime dispatch variants
produced **1,242,624 / 1,242,624 bitwise-identical F32 values** across
AVX2 and AVX512-VNNI ceilings, spanning the normalized 129-token
JFK prompt embeddings and 28 real first-layer projection cases.

[Per-matrix receipt](granite5-real-first-layer-20261229.json) ·
[Reproducible runner](../../tools/spec-granite-ggml/granite5_first_layer_ab.py).

The published Apache-2.0 Granite 2B Q4_K artifact (revision
`e1df7d2cabb0ddba9863d7fc90cb6e78e8f19a6d`) is 4,074,560,192 bytes.
Instead of allocating the full model, the probe fetched four exact
HTTP byte ranges (5,054,464 bytes total) after validating the pinned
GGUF header, total size, linked artifact identity and range hashes:
the layer-0 F32 attention norm, Q4_K query/key, and F16 value matrices.
The embedding array comes from the existing pinned regression fixture
in `tests/regression/granite5.json`; the model's real embedding multiplier
(12) and norm epsilon (1e-5) are applied with native ggml, in the same
order as `core/granite_llm.h`. No weight or input array is distributed.

Cases select the last 1, 4, 13, or 129 rows of the actual normalized
prompt for the Q and K projections (plain and packed), V in original
F16 (plain), and V converted to Q8_0 (plain and packed). The probe uses
the same CPU F16-to-F32 and SIMD Q8_0 per-row operations as the
runtime loader, but does not model whole-loader buffer selection.
All probe outputs are finite, and both requested levels must be
validated by the CPUID/XGETBV detector and linked variant symbols.
The original synthetic 20-matrix probe still matches 99,200 values
across the two levels.

## Findings

- Normalized prompt and all 28 real projection outputs are bit-identical
  across the two dispatch ceilings. The first-layer projections on this
  input do not reproduce the model discrepancy.
- Plain vs packed real Q4_K/Q8_0 projections are not bitwise identical
  within an ISA, but maximum relative L2 distance is only
  2.274e-7; the plain/packed distances are identical across the two levels.
- Runtime Q8_0 conversion of the actual F16 V weights produces relative
  L2 differences of 0.766%–1.473% from F16 in the real prompt projections.
  Norm ratios are 0.999654–1.000339, identical across levels. This is
  quantization approximation, not an observed VNNI-specific difference.

No full-model logits, rotary attention, KV updates, later blocks, FFN,
output vocabulary projection or audio encoder were exercised. An isolated
matrix result cannot clear the original 1.01 norm threshold for the
full model. Next isolate later-layer boundaries with same-worker full
regression, particularly runtime Q8 conversion of value/down/output
weights, the odd vocabulary dimension, and exact cache progression.
The strict 2B model gate remains unchanged.
