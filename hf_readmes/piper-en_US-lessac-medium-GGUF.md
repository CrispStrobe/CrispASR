---
license: other
license_name: "Unresolved weight rights; Blizzard 2013 research data"
license_link: https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html
tags:
  - tts
  - text-to-speech
  - piper
  - vits
  - gguf
  - crispasr
base_model: rhasspy/piper-voices
pipeline_tag: text-to-speech
language:
  - en
---

# Piper TTS (en_US lessac medium) — GGUF

Native C++ GGUF conversion of the [Piper](https://github.com/rhasspy/piper) VITS voice `en_US-lessac-medium` for use with [CrispASR](https://github.com/CrispStrobe/CrispASR).

## Files

| File | Size | Description |
|------|------|-------------|
| `piper-en_US-lessac-medium-f16.gguf` | 30 MB | F16 weights (full model) |

Piper models are small enough that quantization provides no meaningful savings. F16 is the only format.

## Historical usage (not an offer of commercial clearance)

```bash
./build/bin/crispasr --backend piper \
    -m piper-en_US-lessac-medium-f16.gguf \
    --tts "Hello, how are you today?" \
    --tts-output hello.wav
```

Phonemization uses espeak-ng (must be installed: `apt install espeak-ng`).

## Architecture

- **VITS** (Conditional Variational Autoencoder with Adversarial Learning)
- **Text encoder**: 6-layer relative-position transformer (192-d, 2 heads)
- **Duration predictor**: Stochastic Duration Predictor with rational-quadratic spline flows
- **Flow**: 4 affine coupling blocks with WaveNet conditioning
- **Decoder**: HiFi-GAN (3 upsample stages, 9 MRF resblocks)
- **Output**: 22.05 kHz mono PCM
- **License status**: not cleared for permissive redistribution.

## Conversion

```bash
python models/convert-piper-to-gguf.py \
    --onnx en_US-lessac-medium.onnx \
    --output piper-en_US-lessac-medium-f16.gguf
```

## Provenance and EU AI Act Art. 53 note

- **Upstream model:** [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) — published by `rhasspy`.
- **Upstream licence:** the upstream collection is tagged MIT, but its [voice-specific model card](https://huggingface.co/rhasspy/piper-voices/blob/b710b0ba0740da88dc36e1ab8fa6b310d43a3a48/en/en_US/lessac/medium/MODEL_CARD) identifies Blizzard 2013 Lessac research data. The [dataset agreement](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html) restricts commercial use and redistribution of the materials. This is not a determination that those terms automatically license the trained weights; a separate grant resolving this conflict has not been established. Do not treat this conversion as an MIT or commercial-use-cleared voice. Removed from recommended managed downloads. Existing files are retained pending clarification.
- **What was done here:** format conversion and/or quantisation only (GGUF). No training, no fine-tuning, no merging, no distillation, no change to architecture, vocabulary or capability. Only the numeric representation of the upstream weights differs.
- **Training data:** documented — where it is documented at all — by the upstream provider; see the upstream model card. No training data was used, added or selected by this repository. The voice-specific upstream card names the training dataset; the exact original ONNX revision was not recorded at conversion.
- **Provider status:** under Regulation (EU) 2024/1689 the upstream authors remain the provider of this model. Converting the serialisation format does not make this repository the provider of a new general-purpose AI model, and no such claim is made. Questions about training content, copyright policy or model capability belong upstream.
