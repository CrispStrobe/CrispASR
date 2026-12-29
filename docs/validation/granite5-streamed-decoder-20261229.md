# Granite Speech 5.0 2B Q4_K: streamed full fixed-prompt decoder

2026-12-29 · diagnostic **not full-model qualification or a VNNI fix**.

On an Intel Xeon Platinum 8573C, baseline AVX2 Release build with linked
runtime VNNI variants (ggml `fa1daac09eb206e3d92a34c4c5711f28cd33951c`),
all 40 native decoder blocks and the full 100,353-token output head
were replayed using the real 129-row pinned teacher prompt, with
identical results under AVX2 (ceiling 0) and AVX512-VNNI (ceiling 2).
The probes require both the real dispatch detector and linked variants.

- [40-block receipt](granite5-streamed-decoder-20261229.json):
  **126,812,160/126,812,160 F32 values bitwise equal**, comparing six
  stages per block (normalized attention input, projected attention
  output, residual, FFN norm, FFN output, block output) in both precision
  modes; 480 stage arrays.
- [Full-vocabulary receipt](granite5-streamed-head-20261229.json):
  **401,412/401,412 logits bitwise equal** across four combinations
  of block and head matrix precision.
- [Final-source first-block retest](granite5-streamed-format-retest-20261229.json):
  the formatted C++ block probe rebuilt to the exact same executable
  SHA-256 `46597780f043392e1a1d23cfe8780361a08decd2cf190e2bcfa747210185a233`.
  Adding the optional local state-export flag to the runner did not
  change any first-block metric, range hash or final-state hash.
  The original full-run source/driver digests are retained in its
  receipt; the retest records the final checked-in source/driver hashes.
  All four locally retained final states match the full-run receipt.

## Precision diagnosis, fixed original logits

The Q4_K query/key/output/gate/up matrices remain packed Q4_K in every
arm. F16 versus runtime Q8 refers only to the F16 value/down matrices
in decoder blocks and, independently, the F16 output head. Q8 uses
the native row quantizer after F16-to-F32 expansion. The probe checks
that the real odd-width vocabulary head does not have a supported
repack kernel, consistent with the production loader's all-or-nothing
runtime-Q8 copy buffer selection.

Both ISA ceilings produce the following same values against the
unchanged original F32 teacher logits:

| Block V/down | LM head | Norm ratio | Cosine | Relative L2 | Teacher top rank |
|---|---|---:|---:|---:|---:|
| F16 | F16 | 0.99523146 | 0.99732572 | 0.073115 | 1 |
| F16 | Q8_0 | 0.99450497 | 0.99725354 | 0.074114 | 1 |
| Q8_0 | F16 | 1.00748482 | 0.99652744 | 0.083983 | 1 |
| Q8_0 | Q8_0 | 1.00575169 | 0.99647433 | 0.084410 | 1 |

All eight arms pass the original teacher-logit cosine >= 0.99 and
norm-ratio 0.99–1.01 thresholds on this worker; first token 3112 is
identical. The fully runtime-Q8 arm closely reproduces the previous
passing AVX2 norm ratio 1.0058, not the failed VNNI 1.0127. In this
sample, converting value/down weights shifts the norm upward by about
1.23 percentage points with a fixed F16 head, while converting the
head itself shifts the norm slightly downward. The maximum runtime-Q8
relative block-output delta is 1.34% at block index 3, and final block
delta is 1.00%. This isolates a useful precision sensitivity, **not**
a proven causal ISA defect. Protecting the head alone would move
the norm closer to the upper bound here and is not supported as a fix.

## Provenance and reproducibility

Same pinned Apache-2.0 Granite 2B release and original JFK fixture
as the [first-layer diagnostic](granite5-real-first-layer-20261229.md).
From the verified 8-MiB GGUF header, the runner requests each complete
layer's weight range and records all nine individual tensor hashes.
The 40 disjoint block ranges total 1,345,454,080 bytes. The separately
downloaded output head and final norm total 411,054,080 bytes; the
full head is assembled from bounded contiguous ranges, not evaluated
as separate vocabulary tiles. Each HTTP response must match the pinned
file revision, byte range, total size and both linked content identities.
This is partial artifact retrieval, not independent full-file SHA-256
verification. Only code, hashes and numerical metrics are distributed.
No tensor, audio, intermediate activation or logits array is committed.

The block graph uses the actual shared native causal attention/RoPE
and SwiGLU FFN helpers, same residual scales, 4 CPU threads, F16 KV,
and per-layer 4096-position cache capacity. It transports the complete
129-row residual stream between individual graphs without conversion.
The final norm, last-row selection, full-vocabulary matmul and 1/8
logit scaling mirror the native LLM graph. The original stage-probe
uses a shorter (prompt + 96) cache, a single scheduler/graph and
the model's own mapped loader. Those aspects are not reproduced here.
Explicit prompt embeddings bypass the encoder and projector, and
there is no greedy decode, timestamp, audio/text, end-to-end throughput,
full-model memory or different-worker comparison in this test.

The [runner commands](../../tools/spec-granite-ggml/README.md)
build manual targets only, without new hosted jobs. Local Granite
decode/frontend/depthwise CTest suites also pass, as do clang-format
18.1.8 on both new C++ probes and Python syntax checks.

## Next bounded step

Do not change any original gate or default based on this evidence.
Run the existing targeted Granite5 paired native full-model regression
on a matching hosted worker after the SPEC integration is green;
record exact baseline flags, original-input and pipeline logits,
repack/loader decisions, and runtime-Q8-off diagnostic for both ISA
ceilings. If reproduced, use the observed value/down sensitivity to
test them individually before considering a narrowly scoped precision
policy. The 470M TurboCTC SPEC-08 direct-depthwise experiment remains
independent and disabled.
