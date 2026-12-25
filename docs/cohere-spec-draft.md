# Independent Cohere speculative draft head (v1)

**Greedy decoding remains the default.** Each experimental head serves one
Cohere Transcribe 2 or Nano GGUF, one ordered decoder vocabulary and one
verbatim language (`en` or `de`). Train and qualify each combination
separately, including a change of quantization. The original CTC architecture
uses frozen teacher features and IDs. No trained weights ship with the code.

[Training and verification pilot](validation/cohere-spec-pilot-20261224.md) ·
[Corpus preparation](cohere-spec-corpus.md) ·
[Training and parity](cohere-spec-draft-training.md) ·
[Paired benchmarks](cohere-spec-benchmark.md)

## Contract

The local F32, little-endian GGUF v3 uses architecture `cohere-spec-draft`.
The metadata under `cohere-spec-draft.` consists of version=1 (u32), input_dim,
hidden_dim, layers, odd kernel_size, upsample=2, vocab_size, blank_id=vocab_size
(all u32), rms_eps=1e-5 (f32), teacher_sha256, tokenizer_sha256,
provenance_sha256 (lowercase hex), tap=final_norm, language=en or de, mode=verbatim.
`general.license` must be MIT, Apache-2.0, BSD-2-Clause or BSD-3-Clause.
A `synthetic_only` field identifies the untrained fixtures. The loader checks
format, dimensions, finite weights, exact teacher and token identities and
resource bounds. Review the actual rights to the data, teacher and derivative
weights separately before training or distributing any checkpoint.

Input is the final normalized teacher encoder representation `[T,D]` in
frame-major order. A learned linear projection `[2H,D]` (Python output/input
order) and bias split into two adjacent H-dimensional time steps per frame.
Each of L residual layers applies RMS normalization with learned scale,
symmetric zero-padded depthwise temporal cross-correlation with bias, SiLU,
and a dense H-to-H projection with bias, then adds the original input.
The output projection produces `[2T,V+1]` logits. Take argmax, merge adjacent
equal IDs, then remove blank V. The remaining IDs already belong to the teacher.
One forbidden token invalidates the entire draft.

The input and output projections each have `.weight` and `.bias` tensors.
Each block has `blk.i.norm.weight`, `blk.i.dw.weight`, `blk.i.dw.bias`,
`blk.i.pw.weight` and `blk.i.pw.bias`. GGML dimensions reverse the corresponding
Python matrix axes. The tokenizer SHA-256 covers the LE32 token count followed
in ID order by LE32 raw byte length and raw bytes for every token, including
empty and embedded-NUL pieces. Teacher SHA-256 covers the exact GGUF bytes.
Trained heads record the feature manifest digest as `provenance_sha256`.

The CPU graph accepts finite features and weights of magnitude at most 1024.
[Compact training](cohere-spec-draft-training.md#compact-vocabulary) still
exports the full teacher vocabulary. At load time the CPU implementation can
combine duplicate constant rows with zero weights and bias −1024. It retains
the earliest such row for argmax ties and maps winners back to teacher IDs.
The parity probe requests reconstructed logits for **all** classes.

## Local smoke tests

Use a local native build exposing the Cohere stage API on Linux or macOS.
The [build commands](cohere-spec-benchmark.md#build-the-probes) produce the
shared library and head test executable. Set `LIB`, `TEACHER`, the verified
`TEACHER_SHA` and a private working directory `WORK`. The stage and fixture
tools require NumPy. Only training needs PyTorch.

```sh
DRAFT_LANGUAGE=en  # Set de for a separate German run.
python3 tools/cohere_spec_extract.py identity --lib "$LIB" --teacher "$TEACHER" \
  --teacher-sha256 "$TEACHER_SHA" --language "$DRAFT_LANGUAGE" > "$WORK/identity.json"
python3 tools/cohere_spec_draft.py fixture --output-dir "$WORK/fixture"
build/bin/test-cohere-spec-head "$WORK/fixture"
python3 tools/cohere_spec_draft.py synthetic-head \
  --manifest "$WORK/identity.json" --output "$WORK/blank.gguf"
```

The tiny fixture checks native execution against deterministic reference
logits and collapsed IDs. The teacher-bound all-blank head exercises load and
fallback with zero proposals. For a licensed local clip, test the actual encoder,
greedy target IDs, EOS and CTC feasibility without saving features or targets.

```sh
python3 tools/cohere_spec_extract.py probe --lib "$LIB" --teacher "$TEACHER" \
  --teacher-sha256 "$TEACHER_SHA" --language "$DRAFT_LANGUAGE" \
  --audio "$WAV" --audio-sha256 "$WAV_SHA"
```

## Native integration

Set `CRISPASR_COHERE_V2_SPEC_HEAD` to an explicit local GGUF **before context
creation**. The loader computes the teacher and tokenizer digests once.
A missing or incompatible head leaves ordinary decoding available. The
request must use the head's explicit language and verbatim mode.

| Per-call setting | Behavior |
| --- | --- |
| Neither width set | Ordinary decoding. Loading a head alone never enables speculation. |
| `CRISPASR_COHERE_V2_SPEC_HEAD_K=8` or `sweep` | Shadow replay. Greedy supplies the transcript, logprobs and any timestamps. The head runs on CPU and its proposals are measured separately. |
| `CRISPASR_COHERE_V2_SPEC_DECODE=8` | Opt-in CPU verification. The teacher chooses every committed token, correction and EOS, and supplies token logprobs in the same pass. |
| `CRISPASR_COHERE_V2_SPEC_ROWS=1..32` | Rows per verification graph, for measurements. By default the loaded weights are tested once: 16 rows if blocks keep one-row bits, else three, else one. |

Use one experiment at a time. Both head paths require batch 1, plain greedy,
no hotword bias or frequency penalty. Alignment CTC has a separate shadow
path. For real decoding use one chunk with beam size 1, no word timestamps,
no BLAS backend, decoder flash attention, step/graph caches, multistep KSTEP
or boundary repair. Leave `SPEC_HEAD_K`, `SPEC_CTC` and `SPEC_ORACLE` unset
under the same prefix. The real width is a single decimal integer 2 through
32, including the committed seed. Zero or unset disables it.

Unsupported settings skip real verification. Empty or invalid drafts and
verifier failures fall back to ordinary greedy, discarding partial verification
results. The [real benchmark](cohere-spec-benchmark.md#real-cpu-verification)
accepts only the valid empty-draft fallback and charges its full cost. Evaluate
on a reserved split before drawing conclusions about parity or wall time.
