# Issue #623: model support triage

Status: **metadata/source triage complete; none of these exact checkpoints is
qualified in CrispASR by this audit.** Assessed on 2026-12-02 against CrispASR
`fc2547e8609ba66b533eb7bf4aaa2a4f90dd795f`. The complete [issue #623](https://github.com/CrispStrobe/CrispASR/issues/623)
and its zero comments were read. No weights, dependencies or model code were
loaded or executed; no conversion, benchmark, provider or CI run was started.

## Decision and order

1. **TheStageAI standard checkpoint first:** use the existing Whisper route,
   then prove the exact conversion and decoded output. This is a conversion and
   qualification candidate rather than a new runtime architecture.
2. **Fourier second:** reuse Qwen3-ASR, but implement/verify the checkpoint's
   decoding recipe on every dispatch surface and retain its non-commercial
   restriction. Architecture compatibility alone is insufficient.
3. **Ishiki separately:** scope a multi-stream orchestration port with adequate
   reference hardware. Existing individual backends are building blocks, not
   support for its router, fusion and normalizer.

No registry alias or auto-download entry was added. Those would advertise
support before the exact artifact and inference recipe had been validated.

## Pinned first-party evidence

The immutable revisions below were resolved from the public Hugging Face model
API. Metadata, cards, configs and Ishiki's small custom source files were read;
no model tensor file or external GitHub repository was read.

| Checkpoint | Revision | Declared license / access | Available source weights |
|---|---|---|---|
| Ishiki-ASR-1.0 | `902d5c85ad46066c214895c0b8f2200c1800661a` | CC-BY-4.0; ungated | `model.safetensors`, 26,622,141,554 bytes; API reports 13,310,602,189 BF16 parameters |
| Oruk Fourier-2B | `78609f6900abefab0864699f9b8324f936ee6fac` | CC-BY-NC-4.0; ungated | `model.safetensors`, 4,076,193,080 bytes; 2,038,052,480 BF16 parameters |
| TheWhisper large-v3-turbo | `27cace36991425c1836e6c5bc7ed1010a313c74e` | CC-BY-4.0; ungated | `model.safetensors`, 3,235,581,408 bytes; 808,878,080 F32 parameters |

Sources: [Ishiki card and file inventory](https://huggingface.co/ishiki-labs/ishiki-asr-1.0/tree/902d5c85ad46066c214895c0b8f2200c1800661a),
[Fourier inventory](https://huggingface.co/oruk/oruk-fourier-2b/tree/78609f6900abefab0864699f9b8324f936ee6fac),
[TheWhisper inventory](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo/tree/27cace36991425c1836e6c5bc7ed1010a313c74e).
These are publication metadata facts, not measured memory or numerical results.

### TheStageAI: standard Whisper weights versus Elastic engines

The [pinned config](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo/blob/27cace36991425c1836e6c5bc7ed1010a313c74e/config.json)
is `WhisperForConditionalGeneration`: 32 encoder layers, four decoder layers,
width 1280, 20 attention heads, 128 mel bins, vocabulary 51,866 and text context
448. The checkpoint uses `WhisperTokenizer`. Its
[generation config](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo/blob/27cace36991425c1836e6c5bc7ed1010a313c74e/generation_config.json)
declares deterministic one-beam decoding and the language/task/timestamp token
maps. This fits the existing Whisper architecture and HF fine-tune converter
`models/convert-h5-to-ggml.py`; the converter emits legacy Whisper ggml `.bin`,
so use the corresponding Whisper quantization path rather than assuming a
Qwen-style GGUF.

The [model card](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo/blob/27cace36991425c1836e6c5bc7ed1010a313c74e/README.md)
also advertises Elastic XL/L/M/S packages and hardware-specific SDK engines.
Those compiled `.enc`/engine artifacts and SDK/access-token flows are separate
from the standard root checkpoint. The ordinary Whisper route does not establish
support for those engine variants or reproduce their latency claims.

Next bounded work: obtain the pinned root checkpoint and tokenizer; run the
upstream deterministic recipe; convert to F16; compare frontend/encoder/decoder
stages and transcripts on a small declared multilingual set through CLI and
session C ABI. Retain the CC-BY attribution. Quantize only after that succeeds;
record actual file hashes, transcript changes and peak memory by device.

### Fourier: reusable Qwen3-ASR architecture, distinct recipe

The [config](https://huggingface.co/oruk/oruk-fourier-2b/blob/78609f6900abefab0864699f9b8324f936ee6fac/config.json)
is `qwen3_asr` with a 24-layer, width-1024 audio encoder and a 28-layer,
width-2048 Qwen3 decoder, eight KV heads and head dimension 128. It uses
`Qwen2Tokenizer`. `models/convert-qwen3-asr-to-gguf.py` already accepts HF-layout
Qwen3-ASR fine-tunes, and the CLI/session have Qwen3 beam-search paths. No new
matrix-operation architecture is established as necessary by these configs.

However, the pinned
[generation config](https://huggingface.co/oruk/oruk-fourier-2b/blob/78609f6900abefab0864699f9b8324f936ee6fac/generation_config.json)
specifies three beams, 512 new tokens, no-repeat 8-grams, both EOS IDs
151643/151645, and 32,253 `bad_words_ids` entries. The current Qwen3 CLI beam
caller sets width/budget but selects one EOS and does not install a
`logprob_processor`; the converter does not ingest this generation config.
The shared beam helper supports a multi-EOS set and a processor callback, so
the smallest likely work is checkpoint-specific recipe plumbing and tests,
mirrored through the session C ABI. Do not equate `--beam-size 3` with the full
upstream recipe or promise the card's WER before an exact-reference comparison.

The official inventory includes a single-file `Fourier-2B-Q8_0.gguf`
(2,185,030,848 bytes) and separate llama.cpp decoder/projector files. Their
presence is useful for later format inspection, but no tensor-schema or runtime
compatibility check was performed here. Existing Qwen3 quantization keeps
`audio.*` at Q8_0 for sub-8-bit targets; preserve that quality floor until an
appropriate A/B proves a different recipe.

The [card](https://huggingface.co/oruk/oruk-fourier-2b/blob/78609f6900abefab0864699f9b8324f936ee6fac/README.md)
declares CC-BY-NC-4.0 and limited named-application exceptions. Those exceptions
do not establish general commercial permission for CrispASR. A future registry
entry must retain the NC notice/acceptance treatment; it must not use a null
license field or silently inherit the base Qwen model's permissive status.

### Ishiki: seven-stream execution and fusion

The [card](https://huggingface.co/ishiki-labs/ishiki-asr-1.0/blob/902d5c85ad46066c214895c0b8f2200c1800661a/README.md)
describes seven adapted streams: spontaneous audio/LLM, two Qwen3-ASR streams,
Granite Speech, Cohere ASR, Whisper and Parakeet TDT, plus an utterance-specific
acoustic gate. Its active-count claim is 13,310,305,997, slightly different
from the API container count above; the estimates below explicitly use the API
count. It reports 24.80 GiB resident BF16 model memory on H100 80GB. That is an
upstream report, not this audit's measured inference peak or a minimum GPU spec.

The [custom model source](https://huggingface.co/ishiki-labs/ishiki-asr-1.0/blob/902d5c85ad46066c214895c0b8f2200c1800661a/modeling_ishiki_asr.py)
constructs the streams, calls acoustic-pathway selection and confusion-network
decoding, and overrides `generate()` to transcribe waveforms and then tokenize
the merged text. Returning one stream's transcript would omit model behavior.
The [processor](https://huggingface.co/ishiki-labs/ishiki-asr-1.0/blob/902d5c85ad46066c214895c0b8f2200c1800661a/processing_ishiki_asr.py),
stream-specific tokenizers and bundled English normalizer also belong to the
reference contract. Existing CrispASR Qwen3, Granite, Cohere, Whisper and
Parakeet pieces do not prove compatibility with these adapted stream tensors.

Before a port: read the complete driving source, pin each stream/normalizer,
capture per-stream outputs plus gate/fusion decisions, then design reusable
backend calls and a combined checkpoint loader. Preserve attribution from
[THIRD_PARTY_NOTICES.md](https://huggingface.co/ishiki-labs/ishiki-asr-1.0/blob/902d5c85ad46066c214895c0b8f2200c1800661a/THIRD_PARTY_NOTICES.md).
No existing CrispASR converter accepts `ishiki_asr`, and no quantization recipe
for its complete system has been qualified. Reference execution belongs on a
machine that can hold the full checkpoint and activations, not this shared host.

## Memory: estimates are not VRAM requirements

All sizes below are **GiB**, not decimal GB. These calculations are ideal
all-resident weight-payload floors, using the API parameter counts. They assume
every parameter could take the selected block format, which is not the final
quantization recipe. Metadata, protected F16/F32 tensors, padding and retained
copies increase file/device allocation. No advertised card or file size is
treated as total VRAM, and no new quantized artifact was produced.

| Checkpoint | F16/BF16 ideal weights | Q8_0 ideal weights | Q6_K ideal weights | Q4_K ideal weights |
|---|---:|---:|---:|---:|
| Ishiki, hypothetical complete quantization | 24.793 | 13.171 | 10.169 | 6.973 |
| Fourier, before its audio precision floor/carve-outs | 3.796 | 2.017 | 1.557 | 1.068 |

For the standard TheWhisper checkpoint: published F32 payload is approximately
3.013 GiB; F16 ideal weights 1.507 GiB; Q8_0 0.800 GiB; Q5_0 0.518 GiB; Q4_0
0.424 GiB. These last rows describe hypothetical ordinary Whisper quantization,
not the vendor's Elastic S/M/L/XL engine variants. Actual quantizer eligibility,
accuracy and size need conversion evidence.

Formulae: F16 = `2P`; Q8_0 = `34P/32`; Q6_K = `210P/256`;
Q4_K = `144P/256`; Q5_0 = `22P/32`; Q4_0 = `18P/32`, each divided by `2^30`.
The published single-file Fourier Q8_0 is 2.035 GiB, already larger than its
ideal payload. None of the hypothetical Ishiki Q8/Q6/Q4 values is an available,
verified CrispASR quant or a claim that the corresponding GPU can run it.

Budget the runtime separately:

- **Decoder KV:** `2 * batch * layers * KV_heads * head_dim * cache_slots *
  bytes_per_element`, plus backend alignment and any per-beam copies. For the
  Fourier config, F16 KV is 112 KiB per slot. The current CLI reserves at least
  4096 slots, or **448 MiB** of raw KV, before allocator overhead; longer prompts
  increase it. Its current beam helper replays one cache serially rather than
  implying three full KV copies. Other reference implementations can differ.
- **Whisper cache example:** four width-1280 decoder layers at F16 give 8.75 MiB
  self-KV at 448 text slots plus 29.30 MiB cross-KV at 1500 audio slots, before
  alignment, beam/state and encoder buffers. This is a formula, not a measured
  allocation or complete budget.
- **Frontend and encoder workspace:** audio duration/chunk/window, mel frames,
  attention implementation and concurrent streams determine allocations. A
  multi-stream Ishiki port needs a lifetime/scheduling design and measurement.
- **Runtime reserve:** weights may be partially on CPU; device allocator,
  compute buffers, logits, CUDA context/library workspace and staging copies
  still need explicit accounting. Host RAM and VRAM must be reported separately.

The requested usable VRAM by quant remains **unmeasured**. Publish it only after
recording exact artifact SHA, device/driver, offload and KV types, batch/beam,
input length, cold load/steady inference peaks and transcript acceptance. A
weight-only estimate must not become a minimum GPU recommendation.

## Remaining acceptance work

- Standard TheWhisper: pinned conversion, frontend/tokenizer/prompt parity,
  F16 decoded-output check, then quantization and real CLI/session tests.
- Fourier: verify tensor schema, complete generation-config plumbing, NC
  treatment, native/reference parity and decoded output before registry work.
- Ishiki: reference capacity, whole-inference blueprint audit, combined loader,
  per-stream/router/fusion/normalizer oracles, then the normal port pipeline.
- All three: record measured memory on actual hardware before answering VRAM
  requirements as facts. Preserve existing precision floors and regression gates.

This document adds no support claim, provider dependency or external dispatch.
