# Issue #813: opt-in native Original CPU alignment

This milestone adds the verified Original reference pipeline to the existing shared
alignment API and CLI, not a new ASR/transcription backend.

## Build and use

Build the CPU native executable with the exact reference tokenizer enabled.
For example, on Ubuntu with SentencePiece and ICU development packages installed:

```sh
cmake -S . -B build -DCRISPASR_NEMOTRON_FA_TOKENIZER=ON \
  -DCRISPASR_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target crispasr-cli -j4
python models/convert-nemotron-fa-reference-to-gguf.py --model /path/to/verified/model \
  --output /path/to/nemotron-fa-reference.gguf --receipt converter.json
build/bin/crispasr --align-only -am /path/to/nemotron-fa-reference.gguf \
  -f speech.wav --ref-text "explicit reference units" --align-granularity word --align-format json
```

The converter requires the existing pinned checkpoint; see the reference workflow
for acquisition, exact revision and hash verification. The native runtime takes
PCM and text, not upstream encoder states or alignments.

- The `general.architecture` value `nemotron-fa-reference` takes precedence
  over filename heuristics. The `nemotron-fa-hybrid-reference` GGUF is a
  companion only and is rejected by this entry point.
- The default build remains unchanged: the CPU Original runtime requires
  `CRISPASR_NEMOTRON_FA_TOKENIZER=ON` and native SentencePiece/ICU.
- The shared C ABI uses finite mono 16 kHz PCM for 0.01–120 s. Original does
  not chunk long input; the caller must supply valid bounded utterances.
- Separate text units using ASCII spaces, tabs or line breaks. CJK is **not**
  automatically segmented: e.g. `日本語 です` returns the two explicit units.
  Display text is preserved; shared segment grouping uses legacy unit counts.
- The existing ABI uses absolute centiseconds, including the input offset.
  Positive nonoverlapping physical intervals are rounded to the closest grid
  point, bounded by the last complete centisecond. If a duration collapses,
  the entire alignment fails rather than inventing time. Character timings
  are not produced. No generic sentinel redistribution is applied.
- Hybrid F32 remains a diagnostic. CUDA/BF16 equivalence, quantized variants,
  packaging/registry, long-window chunking and device-performance results are
  not claimed. Optional static language-binding builds may need to add the
  native dependencies; no default binding dependency is changed.

## Validation

The model-free controls exercise explicit CJK/Latin units, length bounds,
malformed input, offset overflow and transactional interval conversion. The
shared aligner unit suite exercises authoritative wrong/empty GGUF metadata
handling, Qwen and existing CTC controls.

The dedicated reference workflow builds the real opt-in CLI and shared
library and checks both pinned English and Japanese speech captures. It
asserts exact word text, identical CLI/ABI centisecond endpoints, physical
intervals, cache reuse at an absolute offset, a different thread count,
per-unit segment grouping and rejection of the Hybrid companion. Source
endpoint tolerance is 2 ms from the verified Original pipeline plus 5 ms
for grid rounding (up to 10 ms only at an incomplete final centisecond).
Hosted [run 53029642451](https://github.com/CrispStrobe/CrispASR/actions/runs/53029642451)
built the actual opt-in CLI and C ABI and passed both real-model fixture gates:
22 English and 14 Japanese words; exact original text and CLI/ABI endpoints;
maximum source endpoint differences 4.915 and 4.954 ms respectively. All
physical/offset/cache/thread/grouping/rejection checks passed. The sole workflow
failure was formatting; the exact four-file patch was applied and verified by
Git blob ID. See the [log-derived receipt](issue813-original-dispatch-hosted.json).
Exact-head confirmation and broad CI remain pending; this is not a deployed-model
or CUDA equivalence claim.
