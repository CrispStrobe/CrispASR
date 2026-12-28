---
license: apache-2.0
base_model: ibm-granite/granite-speech-3.3-8b
language:
  - en
  - fr
  - de
  - es
  - pt
tags:
  - automatic-speech-recognition
  - gguf
  - crispasr
pipeline_tag: automatic-speech-recognition
---

# granite-speech-3.3-8b-GGUF

GGUF quantisations of [ibm-granite/granite-speech-3.3-8b](https://huggingface.co/ibm-granite/granite-speech-3.3-8b) for [CrispASR](https://github.com/CrispStrobe/CrispASR).

| File | Size | Description |
|---|---:|---|
| `granite-speech-3.3-8b-q8_0.gguf` | 10.8 GB | 8-bit |
| `granite-speech-3.3-8b-q5_0.gguf` | 7.7 GB | 5-bit |
| `granite-speech-3.3-8b-q4_k.gguf` | 6.6 GB | 4-bit K-quant (recommended) |

The `q5_0` and `q8_0` are whole, but their sizes are recorded wrongly here: the Hugging Face library stops after 3.1 and 4.9 GB. Download them in
the browser or with `curl -LO`, and check the size.

## Usage

```bash
crispasr -m granite-speech-3.3-8b-q4_k.gguf -f audio.wav
```

## Provenance and EU AI Act Art. 53 note

- **Upstream model:** [ibm-granite/granite-speech-3.3-8b](https://huggingface.co/ibm-granite/granite-speech-3.3-8b) — published by `ibm-granite`.
- **Upstream licence:** `apache-2.0`. This repository redistributes under the same terms; it grants no rights the upstream licence does not.
- **What was done here:** format conversion and/or quantisation only (GGUF). No training, no fine-tuning, no merging, no distillation, no change to architecture, vocabulary or capability. Only the numeric representation of the upstream weights differs.
- **Training data:** documented — where it is documented at all — by the upstream provider; see the upstream model card. No training data was used, added or selected by this repository.
- **Provider status:** under Regulation (EU) 2024/1689 the upstream authors remain the provider of this model. Converting the serialisation format does not make this repository the provider of a new general-purpose AI model, and no such claim is made. Questions about training content, copyright policy or model capability belong upstream.
