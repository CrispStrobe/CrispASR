---
license: apache-2.0
base_model: ibm-granite/granite-speech-3.2-8b
language:
  - en
tags:
  - automatic-speech-recognition
  - gguf
  - crispasr
pipeline_tag: automatic-speech-recognition
---

# granite-speech-3.2-8b-GGUF

GGUF quantisations of [ibm-granite/granite-speech-3.2-8b](https://huggingface.co/ibm-granite/granite-speech-3.2-8b) for [CrispASR](https://github.com/CrispStrobe/CrispASR).

| File | Size | Description |
|---|---:|---|
| `granite-speech-3.2-8b-q8_0.gguf` | 10.1 GB | 8-bit |
| `granite-speech-3.2-8b-q5_0.gguf` | 7.0 GB | 5-bit |
| `granite-speech-3.2-8b-q4_k.gguf` | 6.7 GB | 4-bit K-quant (recommended); 6 bits in `ffn_down` and `attn_v`, 8 in the embedding and the output |

Files from before 2026-12-29: the `q4_k` had 4 bits everywhere and put in words nobody said, in 3 of 7 recordings tried. The `q8_0` did not
load.

The `q5_0` is whole, but its size is recorded wrongly here: the Hugging Face library stops after 3.0 GB. Download it in the browser or with
`curl -LO`, and check the size.

## Usage

```bash
crispasr -m granite-speech-3.2-8b-q4_k.gguf -f audio.wav
```

## Provenance and EU AI Act Art. 53 note

- **Upstream model:** [ibm-granite/granite-speech-3.2-8b](https://huggingface.co/ibm-granite/granite-speech-3.2-8b) — published by `ibm-granite`.
- **Upstream licence:** `apache-2.0`. This repository redistributes under the same terms; it grants no rights the upstream licence does not.
- **What was done here:** format conversion and/or quantisation only (GGUF). No training, no fine-tuning, no merging, no distillation, no change to architecture, vocabulary or capability. Only the numeric representation of the upstream weights differs.
- **Training data:** documented — where it is documented at all — by the upstream provider; see the upstream model card. No training data was used, added or selected by this repository.
- **Provider status:** under Regulation (EU) 2024/1689 the upstream authors remain the provider of this model. Converting the serialisation format does not make this repository the provider of a new general-purpose AI model, and no such claim is made. Questions about training content, copyright policy or model capability belong upstream.
