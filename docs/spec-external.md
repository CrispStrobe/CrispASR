# SPEC-08 external ASR drafts

The target stays authoritative. Independently transcribe a short clip once
with a fast drafter, retokenize its text with the target tokenizer and
verify proposed IDs through the native causal KV graph. Reject control
tokens, overlength or non-roundtrippable text and fall back to scalar
verification. Compare every emitted target ID and EOS to ordinary greedy.
No external draft can directly commit a token.

The Cohere checkpoint uses its standalone SentencePiece space as decoder
start. When that space is a normal vocabulary piece and distinct from BOS
and EOS, the adapter can encode it with the tokenizer's byte for ASCII
space. It checks both token types and spellings. The resulting sequence
must still exclude the start ID and decode exactly to the trimmed input.
An unsupported mapping leaves the ordinary rejection path intact.

## Qualification matrix

| Drafter | Target | Qualification runtime |
| --- | --- | --- |
| Parakeet TDT 0.6B v3 (CC BY 4.0) | Qwen3-ASR 1.7B (Apache-2.0) | native/native |
| Granite Speech 5.0 470M TurboCTC (Apache-2.0) | Qwen3-ASR 1.7B | official Transformers reference/native |
| Parakeet TDT 0.6B v3 | Cohere Transcribe 2B (Apache-2.0) | native/native |
| Granite Speech 5.0 470M TurboCTC | Cohere Transcribe 2B | official Transformers reference/native |

Sources and attribution: [NVIDIA Parakeet v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
[IBM Granite TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc),
[Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), and
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0).
The Parakeet, Qwen and Cohere GGUF variants are conversions published by the CrispASR maintainer.
Retain upstream attribution/licences and quantization notices. The optional
test harness installs permissive Transformers/PyTorch and uses only the
official Granite safetensors/config/tokenizer. Remote code execution is
disabled. No weights, Python runtime dependency, or GPL/AGPL implementation
is added to the product. Granite TurboCTC is a distinct CTC architecture
from the existing Granite speech generation backend. The separate
[native CPU graph](../tools/spec-granite-ggml/README.md) now runs the
multilingual Q8_0 conversion against both targets on the same host.
See the [native measurements](validation/spec-granite-cpu-20261224.md).
The original matrix above retains its independent Transformers reference.

## Running the qualification

The workflow resolves any unpinned Hub aliases once, uses exact revisions
for acquisition, checks advertised LFS SHA256 for weights and retains all
Granite reference file hashes. German speech comes from the first suitable
short recording in the pinned German test split of
[Google FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0,
keep the dataset/row attribution in the receipt). FLEURS publishes 32-bit
float WAV; it is stored as PCM16, and the receipt has both digests. English speech is the
repository JFK fixture. This is a two-clip smoke, not a population WER test.

```sh
python tools/fetch_spec_external_inputs.py --target qwen --draft parakeet --output spec-inputs
cmake --build build --target spec-external-probe
python tools/benchmark_spec_external.py --lib build/lib/libspec-external-probe.so \
  --target qwen --target-model "$(jq -er .target.path spec-inputs/pins.json)" \
  --draft parakeet --draft-model "$(jq -er .draft.path spec-inputs/pins.json)" \
  --pins spec-inputs/pins.json --audio en samples/jfk.wav \
  --audio de spec-inputs/fleurs-de.wav --widths 8 16 --runs 3 --warmups 1 --output spec-results
```

Substitute the applicable target/drafter when preparing the inputs. The
runner has no downloads and checks the exact pinned files again after the
run. The test-only shared probe links the three native backends. Qwen's
normal prefill/greedy API retains its last-logit-row optimization; its
separate verifier returns all 1–32 rows and overwrites rejected KV positions.
On CPU it runs as many rows per graph as the kernels keep exact (three with the
pinned ggml on x86) and one attention query per row, so its
logits equal one-row greedy [bit for bit](validation/spec-qwen-exact-rows-20261224.md).
Cohere uses the existing shadow verifier and reuses prompt KV. Both use a
single clip and forced English or German; no beam, bias, timestamps,
translation or simultaneous sequences. The scalar output is the comparator,
not an assertion of human-reference accuracy.

Reports retain proposal counts, accepted counts, corrections, forward
counts, EOS and exact parity, draft and retokenization costs, and target
encoder/prefill/greedy/replay times. The estimated stage ratio charges the
full external drafter (including its encoder) against the replay; Qwen
re-prefill for the comparison is reported separately. These are native
stage diagnostics rather than end-to-end production acceleration. A
zero-proposal result may pass parity but is not evidence of utility.
A failed pair, including a warmup, invalidates the corresponding summary.

The [hosted four-way results](validation/spec-external-cpu-20261224.md)
and [local native CPU results](validation/spec-granite-cpu-20261224.md)
cover short EN/DE speech. Remaining work includes more languages, long
speech, measured production wall time, memory, throughput and GPU backends.
No production flag is enabled.
