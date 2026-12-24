# Independent Cohere speculative draft head (v1)

Status: experimental **shadow only**, English verbatim, batch 1. This is an
original architecture and training pipeline, not a port or redistribution of
the third-party CTC checkpoint. No trained weights ship with this change.

## Contract

The local F32, little-endian GGUF v3 uses architecture `cohere-spec-draft`.
The metadata under `cohere-spec-draft.` consists of version=1 (u32), input_dim,
hidden_dim, layers, odd kernel_size, upsample=2, vocab_size, blank_id=vocab_size
(all u32), rms_eps=1e-5 (f32), teacher_sha256, tokenizer_sha256,
provenance_sha256 (lowercase hex), tap=final_norm, language=en, mode=verbatim.
general.license must be MIT, Apache-2.0, BSD-2-Clause or BSD-3-Clause.
A synthetic_only field identifies the untrained fixture. The loader checks
format, dimensions, finite weights, exact teacher and token identities and
resource bounds; these checks do not prove the actual rights to the data or
weights. A pretrained teacher's license also needs to permit the intended
distillation and redistribution.

Input is the final normalized teacher encoder representation, [T,D] in
frame-major order. A learned linear projection [2H,D] (Python output/input
order) and bias split into two adjacent H-dimensional time steps per frame.
Each of L residual layers applies RMS normalization with learned scale,
symmetric zero-padded depthwise temporal cross-correlation with bias, SiLU,
and a dense H-to-H projection with bias, then adds the original input.
The output projection produces [2T,V+1] logits; argmax, merge adjacent equal
IDs, then remove blank V. No separate tokenizer or text retokenization.

Tensor names: input.weight, input.bias; blk.i.norm.weight, blk.i.dw.weight,
blk.i.dw.bias, blk.i.pw.weight, blk.i.pw.bias; output.weight, output.bias.
GGML dimensions reverse the corresponding Python matrix axes. SHA-256
tokenizer fingerprint encodes LE32 token count followed in ID order by LE32
raw byte length and raw bytes for each token, including empty/embedded-NUL
pieces. Teacher SHA-256 is of the exact GGUF file, including its quantization.
The native implementation is initially CPU-only, with a bounded F32 graph;
accelerator-specific tuning remains future work.

## Local workflow

The Python tools require NumPy; only training requires PyTorch. Use a
separately provisioned Python environment with audited dependencies. No
automatic corpus, teacher or head downloads. Use a local native
Cohere-capable shared library (e.g. the `cohere-v2-spec-probe` CI target, or
a compatible native build exposing the Cohere stage API). Extraction uses
Linux/macOS native buffer ownership.

```sh
python tools/cohere_spec_extract.py identity --lib "$LIB" --teacher "$TEACHER" \
  --teacher-sha256 "$TEACHER_SHA" > teacher-identity.json
python tools/cohere_spec_draft.py fixture --output-dir fixture
# Native test executable, after building with CRISPASR_BUILD_TESTS=ON:
build/bin/test-cohere-spec-head fixture
```

For actual training, first assemble an explicit local input manifest
(schema_version=1, teacher_sha256, samples). Each sample has a unique ID,
train or val split, relative WAV path, audio_sha256, language=en, mode=verbatim,
license, source and rights fields, and where possible a speaker/recording
group. Use mono 16 kHz 16-bit PCM <=35 s. Pin actual audio hashes. Record
rights evidence, not merely a license label; group speakers/recordings to
avoid leakage. Public-domain, permissively licensed or separately cleared
commercial training material only. Do not use NC, research-only, or
unverified training sources. Respect consent and attribution; do not treat
the sample used in CI as a training corpus.

```sh
python tools/cohere_spec_extract.py extract --lib "$LIB" --teacher "$TEACHER" \
  --teacher-sha256 "$TEACHER_SHA" --manifest corpus-input.json --output extracted
python tools/cohere_spec_draft.py validate --manifest extracted/manifest.json
python tools/cohere_spec_draft.py train --manifest extracted/manifest.json \
  --output-dir trained --license Apache-2.0 --attest-derivative-rights \
  --device cpu --hidden-dim 768 --layers 4 --kernel-size 7 --epochs 10
```

The extractor runs the native frozen encoder/decoder stages, stores feature
and teacher AR-ID arrays as numeric NPZ and verifies EOS at the stopping
position. It rejects duplicate source or decoded PCM hashes, unsafe paths,
unsupported rights, capped, empty, forbidden-ID or CTC-infeasible targets.
Hard failures do not produce a usable complete dataset manifest.
The trainer validates provenance, splits, hashes, shapes, CTC feasibility
and finiteness. It uses CTC loss on frozen teacher IDs, reports held-out ID
error/exact/prefix metrics, and selects validation checkpoints. It writes
numeric-only NPZ weights, contract, an F32 GGUF, and a training receipt.
These metrics are proxies, neither WER nor verified speculative acceptance.
Choose model dimensions/epochs by validation, not by comparing the default
numbers to published third-party results.

## Native integration and qualification

Select a local head before native context creation with
`CRISPASR_COHERE_V2_SPEC_HEAD=/path/to/head.gguf`. Request widths per call
with `CRISPASR_COHERE_V2_SPEC_HEAD_K=8` (or a sweep). A mismatched or failed
head is ignored, not a reason to fail ordinary decoding. It cannot change
committed transcript, log probabilities or timestamps; the existing
autoregressive greedy result remains authoritative. No production speedup
or automatic use; one head is bound to exactly one teacher/tokenizer.
Alignment-CTC shadow is mutually exclusive with the independent head.

For shadow measurement, pass `--draft head --head trained/head.gguf`
to [the paired benchmark](cohere-spec-benchmark.md) with English verbatim.
The report pins the local head SHA and charges draft construction to replay.
For integration smoke only, generate an all-blank head using
`python tools/cohere_spec_draft.py synthetic-head --manifest teacher-identity.json --output synthetic.gguf`.
This validates schema, teacher identity, successful native execution and
greedy fallback (zero actual proposals), **not** quality or speed.

The next gates are source-audited corpora, independently trained Nano and
2B weights, native/reference logit parity and real held-out token acceptance,
then true opt-in verified decoding, end-to-end WER parity and measured
CPU/Metal/CUDA throughput, memory and latency. Only enable production once
those gates pass.

For a native stage-API smoke test without producing a training dataset:

```sh
python tools/cohere_spec_extract.py probe --lib "$LIB" --teacher "$TEACHER" \
  --teacher-sha256 "$TEACHER_SHA" --audio "$WAV" --audio-sha256 "$WAV_SHA"
```

This reports final feature frame and target-token counts after verified EOS
and CTC feasibility; it retains no feature or training artifact. Native v1
and the Python exporter reject nonfinite values or absolute feature/weight
magnitudes above 1024 to bound intermediate float32 arithmetic.

More detail: [corpus extraction](cohere-spec-corpus.md),
[offline training](cohere-spec-draft-training.md), and
[first corpus pilot and sources](validation/cohere-spec-data-pilot.md).
