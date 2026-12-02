# GPU acceptance inputs for #610 and #613

Metadata-only snapshot: 2026-12-02. The complete retained
[#610 report and owner follow-up](https://github.com/CrispStrobe/CrispASR/issues/610)
and [#613 report and owner follow-up](https://github.com/CrispStrobe/CrispASR/issues/613)
were read. Only official Hugging Face model/dataset API metadata, model cards
and two small text manifests were acquired. **No model tensors, waveform,
audio archive or Parquet shard were downloaded. No recognition, GPU, native
backend, provider or CI execution occurred.**

SHA-256 values for large files below are the publisher's LFS metadata, not
independent hashes of downloaded file bytes. A future acquisition must check
both byte size and SHA-256 before use. This document neither changes the frozen
TheWhisper producer source nor creates another producer or device allocation.

## #610: VibeVoice-ASR Q8_0

| Field | Verified metadata |
|---|---|
| Repository | `cstr/vibevoice-asr-GGUF` |
| Immutable revision | `f316299d4b39b2990d751c55b3dd6daab61677c7` |
| File | `vibevoice-asr-q8_0.gguf` |
| Bytes | `9445577088` |
| Published SHA-256 | `81072d054aba065e70f1dcefd9519e89bdfb08b4f29af489194b17d0cb0c08fe` |
| API task / library | `automatic-speech-recognition` / `ggml` |
| Model-card license / access | MIT / ungated |

[Immutable repository inventory](https://huggingface.co/cstr/vibevoice-asr-GGUF/tree/f316299d4b39b2990d751c55b3dd6daab61677c7),
[pinned Q8_0 file](https://huggingface.co/cstr/vibevoice-asr-GGUF/blob/f316299d4b39b2990d751c55b3dd6daab61677c7/vibevoice-asr-q8_0.gguf)
and [model card](https://huggingface.co/cstr/vibevoice-asr-GGUF/blob/f316299d4b39b2990d751c55b3dd6daab61677c7/README.md).

The card identifies `microsoft/VibeVoice-ASR` as the base and describes an ASR
speech-LLM producing structured transcript JSON. It says acoustic encoders,
SpeechConnectors, the Qwen2 language model and tokenizer vocabulary are embedded
in the GGUF. The inventory lists no separate tokenizer or projector dependency.
That is card/inventory evidence; the binary's embedded task/tensor metadata has
not been independently inspected in this metadata-only work.

An optional legacy JFK diff reference is listed at
`diff-harness-ref/vibevoice-ref-jfk.gguf`: 4,711,552 bytes, SHA-256
`5d399ac5805ee8e7b031204278a3d14db4af348db876b32b4caf8bf6b47572ed`.
It was not downloaded and is not the reporter's Japanese drama recording.

**Reporter identity gap:** #610 supplies the model repository and Q8_0 name,
but no model revision, byte size or SHA. The pin above is an exact current
candidate, not proof of the reporter's original bytes. Their Japanese audio is
private and was explicitly unavailable. A synthetic long-clip acceptance case
would be a new declared control, not a byte-identical replay of that recording.

The owner's follow-up reports the text/truncation fix checked on CPU, while
per-session layer offload and encoder OOM/window retry still need actual GPU
evidence. Merely loading this Q8_0 or obtaining a transcript cannot prove either
GPU path; retain actual placement and retry/failure evidence when later run.
No device, quota or slot was queried or allocated by this pinning task.

## #613: corrected Nemotron Q4_K in both repositories

Common file: `nemotron-3.5-asr-streaming-0.6b-q4_k.gguf`.

| Repository | Immutable revision | Bytes | Published SHA-256 |
|---|---|---:|---|
| `cstr/nemotron-3.5-asr-streaming-GGUF` | `a762d13ee7174d6945490cfc194866347496d2f6` | 440576928 | `5988af742d78c7801ec6feb41f5b5d3a53be2ea7693316b3c2b56cd0c70a0a72` |
| `cstr/nemotron-3.5-asr-streaming-0.6b-GGUF` | `7b663a85f616d612dc52e07fe804c1557fd7bcf5` | 440576928 | `5988af742d78c7801ec6feb41f5b5d3a53be2ea7693316b3c2b56cd0c70a0a72` |

[First immutable inventory](https://huggingface.co/cstr/nemotron-3.5-asr-streaming-GGUF/tree/a762d13ee7174d6945490cfc194866347496d2f6)
and [second immutable inventory](https://huggingface.co/cstr/nemotron-3.5-asr-streaming-0.6b-GGUF/tree/7b663a85f616d612dc52e07fe804c1557fd7bcf5)
agree with the corrected SHA in the owner's #613 comment. Both cards declare
OpenMDW-1.1 and ASR; both APIs are ungated. Preserve their license/origin notice.

The old reporter Q4_K was 408,557,984 bytes with SHA
`22480dd283a3bf1b39e9d2ab86c048b0c1654b2fc280e46627a4cbfded4b46fd`.
It must not be confused with the corrected, larger artifact. The owner attributes
the change to preserving `joint.*`, `decoder.embed.*` and `prompt_kernel.*` at
source precision; the current LFS hash agreement verifies publication identity,
not an independent tensor-precision or recognition check.

Control artifacts available in the second pinned inventory:

| File suffix | Bytes | Published SHA-256 | Scope |
|---|---:|---|---|
| `-q8_0.gguf` | 686164384 | `96e4e60b9ecea9ef97d9eb5677af7fd77b1d43b2784c6a6ea98e1858bda4f05e` | Matches the reporter's stated Q8_0 hash and size |
| `-f16.gguf` | 1286368480 | `14cbc98df495d8ab452c6a4ac367136d94ab5da55e73afaa96ba4f749dd95d09` | Published F16 control; reporter did not test F16 |

The complete filenames use prefix `nemotron-3.5-asr-streaming-0.6b`. The first
repository also lists the same F16 bytes/hash but does not list a Q8_0 sibling
at the recorded revision. No new quantization, reference threshold, CUDA result
or hardware certification follows from these metadata facts.

## FLEURS manifest and reference identity

Official dataset: `google/fleurs`, pinned revision
`70bb2e84b976b7e960aa89f1c648e09c59f894dd`; API card declares CC-BY-4.0,
ungated. Its public test TSVs identify filenames and reference text without
acquiring audio. Only the following text files were downloaded and hashed:

| Config | Manifest | Bytes | SHA-256 of acquired text |
|---|---|---:|---|
| `cmn_hans_cn` | `data/cmn_hans_cn/test.tsv` | 491487 | `5734461648f816181d7dab5fc79204b18c4b9bc2cd5138225b25c72d18385d21` |
| `en_us` | `data/en_us/test.tsv` | 367864 | `74c046239374deeb60fa63f258f907388093a32bcaa3140965f70ef05c79f7ca` |

[Chinese manifest](https://huggingface.co/datasets/google/fleurs/blob/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn/test.tsv)
and [English manifest](https://huggingface.co/datasets/google/fleurs/blob/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/en_us/test.tsv).
They contain 945 and 647 rows respectively, each with seven fields. In these
files zero-based column 1 is the WAV filename, column 2 contains the original
written reference, and column 5 contains the manifest sample count. Do not use
the separate spaced/character-separated reference columns interchangeably with
column 2 when reconstructing the reporter's normalization/scoring recipe.

Lexicographically sorting column-1 basenames gives a reproducible **candidate**
interpretation of “first 20 files by name.” All four Chinese filenames named in
#613 appear in that candidate set, including both quoted examples and both
reported Thai-character cases. The two quoted gold strings match column 2.
This supports the candidate selection, but does not certify the other 36
selected recordings or their decoded/resampled bytes as the reporter's exact
inputs: the reporter did not provide a dataset revision, full manifest, audio
hashes or decode provenance. Dataset iteration order is not filename order.
No per-WAV byte identity is certified here, including those four named files.

For a future authorized acquisition, the API identifies these containers:

| Container | Bytes | Published SHA-256 |
|---|---:|---|
| `data/cmn_hans_cn/audio/test.tar.gz` | 525346466 | `09d19ad18f5d7e91076880807e866cd16abd924c7052b55f71cdae91714fc166` |
| `data/en_us/audio/test.tar.gz` | 289851356 | `d9c2e37b41aacd41bc283554a0a82b5476b36887049774ecb2819dcaaa55a356` |

The dataset also lists audio-bearing Parquet test shards; those were not read.
Archive identity does not supply independent per-WAV hashes or establish the
16 kHz mono bytes delivered through the reporter's streaming API. Those hashes,
the actual selected names, decode/resample steps and reference-normalization
recipe must be retained alongside any future recognition result.

## Exact remaining scope

- **Resolved for acquisition planning:** immutable model revisions, LFS sizes
  and hashes; corrected Q4_K identity in both repositories; official dataset
  revision and text-reference manifests; audio-container metadata.
- **Still missing:** independently downloaded/verified model and audio bytes,
  reporter #610 model/audio identity, complete #613 reporter selection/audio
  provenance, and actual device/runtime/offload/retry evidence.
- **Not accepted:** a metadata match as GPU proof, a new CER/WER threshold,
  suppression of upstream model errors, or another provider run while the
  existing TheWhisper producer owns the compute lane.

These are input pins for later bounded acceptance. They do not close #610 or
#613 and do not weaken the existing recognition, memory or runtime gates.
