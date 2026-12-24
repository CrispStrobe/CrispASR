# SPEC-08 Granite TurboCTC: native reference qualification

This is a test-only companion to the external-draft lane. It tests a
resident C/C++ GGUF runtime against the official Transformers model,
before wiring that draft into a target decoder. It deliberately builds
its own executable, with a separate ggml checkout/ABI; it is not linked
into CrispASR or distributed in any product package. Production
speculation, the model registry and existing target defaults are unchanged.

## Rights and identity

- [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp/tree/fcdf11ce393741db1bf7a84c9d3b6d74c6684866)
  is MIT; bundled ggml and Silero VAD code are MIT, miniz is permissively
  licensed. Build the exact reviewed source.
  No upstream implementation code is copied into CrispASR.
- [IBM Granite multilingual TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/tree/1dd23f46f6d4e6eae2531982ba2e33220086dd97)
  is Apache-2.0. Use the October multilingual revision, not the earlier
  English-only release.
- [vladers multilingual conversion](https://huggingface.co/vladers/granite-speech-5.0-470m-turboctc-GGUF)
  declares Apache-2.0 and identifies the same IBM revision. Pin revision
  `88845afaa7beadca4b9ec545df0dd7332349ab88`, check its licence and provenance statement,
  verify the Hub LFS SHA-256, and retain the digest. Q8_0 is a community
  conversion, not an independently proven byte-for-byte reconstruction.
  No NC variant is acquired.
- [FLEURS](https://huggingface.co/datasets/google/fleurs) declares CC BY 4.0.
  Two clips are selected from the pinned test split with attribution,
  identifiers and hashes for both the original and the converted PCM16 WAV. Only reports/logs are retained by CI.
- Transformers/PyTorch are qualification-only; no remote model code,
  pickle weights or Python runtime dependency is introduced.

## Running

The focused workflow builds the isolated probe, compiles the ABI fixture
against the same reviewed public header, fetches the two speech clips,
and runs the comparison. The model stays resident for all repetitions.
There is one warm-up per clip and two measured repeats. It records
raw native and reference text and wall time, including frontend,
encoder and CTC decode, excluding load, WAV decoding and IPC. The gate
requires every repeat and both languages to match exactly except outer
whitespace; empty reference transcripts and incomplete runs fail.
Quantization differences are not automatically waived.

A passing result is only evidence for these two clips and this Q8_0
checkpoint. It does not establish a general WER or speedup, does not
qualify the four target/draft pairings, and does not implement a native
CrispASR graph. If parity is successful, capture intermediate frontend,
encoder and CTC fixtures for the independent CrispASR port, then compare
a native draft with the existing Qwen and Cohere verifiers. Keep the
external reference lane and its timings separate from production.

## Local verification

The pinned runtime builds and links as a CMake subproject with the explicit
public include directory. It reports `granite_speech5_ctc` and `CPU` on
the multilingual model. The probe reads `transcribe_raw_text` to avoid
collapsing internal whitespace. Seven controls cover the ABI, exact Unicode
comparison, single-licence metadata, FLEURS float32 and PCM16 input,
invalid samples and records, and model, backend or inference failures.
