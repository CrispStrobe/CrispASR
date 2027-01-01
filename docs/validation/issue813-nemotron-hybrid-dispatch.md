# Issue #813: explicit native Hybrid F32 CPU diagnostic dispatch

This entry exposes the already qualified joined **F32 CPU diagnostic**, not
the upstream CUDA/BF16 execution mode. It is an alignment-only operation,
not a new transcription backend or a registry/default model.

## CLI

Build using native SentencePiece and ICU as described in the
[Original integration notes](issue813-nemotron-original-dispatch.md).
Convert the pinned source checkpoint using both existing reference converters:

```sh
python models/convert-nemotron-fa-reference-to-gguf.py --model /path/to/verified/model \
  --output /path/to/nemotron-fa-reference.gguf --receipt original-converter.json
python models/convert-nemotron-fa-hybrid-reference-to-gguf.py --model /path/to/verified/model \
  --output /path/to/nemotron-fa-hybrid-reference.gguf --receipt hybrid-converter.json
build/bin/crispasr --align-only -am /path/to/nemotron-fa-reference.gguf \
  --nemotron-hybrid-f32 /path/to/nemotron-fa-hybrid-reference.gguf \
  -f speech.wav --ref-text "explicit reference units" --align-granularity word --align-format json
```

The two inputs must have `general.architecture` values
`nemotron-fa-reference` and `nemotron-fa-hybrid-reference` respectively.
The providers independently enforce the pinned reference revision and
required metadata/tensor shapes. Validated source acquisition and conversion
are still the caller's responsibility. The two paths are never derived from
a filename, and a missing, swapped, or malformed bundle does not fall back
to Original or Qwen. The option requires an explicit `-am`, is restricted
to `--align-only`, and conflicts with `--ultra-head`.

## C ABI

```c
crispasr_align_result *result = crispasr_align_words_nemotron_hybrid_f32_abi(
    original_gguf, hybrid_gguf, transcript, pcm, n_samples, offset_cs, n_threads);
if (result) {
    // Use the existing crispasr_align_result_* accessors.
    crispasr_align_result_free(result);
}
```

The existing ABI is unchanged. The new entry returns null on unsupported
builds, malformed bundles or invalid audio/text/intervals. It uses finite
mono 16 kHz PCM for 0.01–120 s, preserves explicit ASCII-whitespace units
(including presegmented Japanese), and returns bounded absolute centiseconds.
No generic redistribution or invented character timings are applied. The model
cache is serialized and keyed by mode, both input paths and thread count.
Existing single-bundle Original dispatch remains available, independently of
the explicit Hybrid option. Cache paths are assumed immutable while reused,
as in the existing aligner. The new symbol is callable from the C ABI;
language-wrapper convenience methods are not added here.

## Validation scope

Local strict-warning and UBSan checks use extracted production dispatch
logic with mock providers (not actual model inference); both enabled and
disabled configurations pass cache mode/companion/offset/thread and
invalid-input controls. The hosted probe source passed syntax checking,
and Python synthetic receipt and rejection checks passed.

Hosted qualification builds the actual opt-in library and CLI, then tests
the same two pinned English/Japanese fixtures through both Original and Hybrid
dispatch. The Hybrid expected intervals are retained from the independent
Python F32 diagnostic; the native CLI/ABI receives only PCM, text and the two
converted GGUFs. It checks exact word text, identical centisecond endpoints,
positive nonoverlapping physical intervals, the existing endpoint gate,
cache reloads/mode switches/offsets/thread changes, and wrong/malformed
bundle or conflicting-flag rejection. This gate and broad CI are **pending**.

The [joined Hybrid F32 numerical receipt](issue813-hybrid-hosted-f32.json)
supports the underlying CPU pipeline; it is not evidence of CUDA/BF16
equivalence, ground-truth alignment accuracy, quantized inference, target
device performance, or shipping support.
