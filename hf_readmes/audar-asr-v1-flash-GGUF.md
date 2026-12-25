---
license: other
license_name: audarai-open-license-v1.0
license_link: LICENSE
base_model: audarai/Audar-ASR-V1-Flash
base_model_relation: quantized
language: [ar, en]
pipeline_tag: automatic-speech-recognition
tags: [gguf, asr, arabic, qwen3-asr, crispasr]
---
# Audar-ASR-V1-Flash GGUF

GGUF conversions of [audarai/Audar-ASR-V1-Flash](https://huggingface.co/audarai/Audar-ASR-V1-Flash)
(revision `54274d39245beba38f30048128e231d4176bd91d`) for
[CrispASR](https://github.com/CrispStrobe/CrispASR). The model is by **AudarAI**: a fine-tune of the
Qwen3-ASR-0.6B architecture for Arabic, its dialects and mixed Arabic and English speech, with 28 further
languages.

This is not an official AudarAI release, and AudarAI does not endorse it.

| File | Size | Word error rate | sha256 |
|---|---|---|---|
| `audar-asr-v1-flash-q8_0.gguf` (default) | 1.01 GB | 11.0 % | `cc978d0d3e604773d4143d7733d5872fec0ffc6ad192d0e2fcfeba034ecb352f` |
| `audar-asr-v1-flash-q4_k.gguf` | 669 MB | 12.5 % | `67f465369f88937cb548ac8ae067e9426765df82fa50fded781e2faf731227d5` |
| `audar-asr-v1-flash-f16.gguf` | 1.88 GB | 11.6 % | `e820b1a4718ce50bbc606cf2fe533a25cb223005faae5a9fed04cc84bf83ecb8` |
| `audar-asr-v1-flash-ml10ar.imatrix.gguf` | 0.9 MB | | `7e65d60555e53a98615c54061d9c9b8c55ebf9c6459bcdde0d51b76aab660d7f` |

These files hold the whole model, audio encoder included, and run with CrispASR. For llama.cpp use the GGUF
files in AudarAI's own repository.

## Usage

```bash
crispasr --backend audar-asr-v1-flash -m auto --auto-download -l ar -f audio.wav
crispasr --backend audar-asr-v1-flash -m auto --auto-download --model-quant q4_k -l ar -f audio.wav
crispasr --backend qwen3 -m audar-asr-v1-flash-q8_0.gguf -l ar -f audio.wav
```

`-l ar` names the language in the prompt, as AudarAI recommends. Without it the model detects the language.

## Checks

**Against the original** (`qwen-asr` 0.0.6, 32-bit floats, CPU): all 27 compared stages of the F16 pass on one
English and one Arabic clip (cosine 0.999998 or better), and the F16 writes exactly the same text on
40 of 40 Arabic clips.

**Word error rate**: 120 clips (2,240 words) from the FLEURS `ar_eg` test set, read speech, `-l ar`, CPU. Vowel
marks and punctuation are ignored, and the forms of alef, ya and ta marbuta are treated as equal.

| Model | F16 | Q8_0 | Q4_K |
|---|---|---|---|
| Audar-ASR-V1-Flash | 11.6 % | 11.0 % | 12.5 % |
| Qwen3-ASR-0.6B | 15.7 % | not measured | 20.0 % |

The Q4_K is made with an importance matrix; without it the rate was 13.0 %. With 120 clips, neither that
difference nor the one between this Q4_K and the F16 is certain (95 % intervals include zero). The dialects,
noisy recordings and the other languages were not measured here; AudarAI's own card has results for six
Arabic test sets.

## How the files were made

F16 with `models/convert-qwen3-asr-to-gguf.py`; the others with `crispasr-quantize`. In the Q4_K the audio
encoder stays at Q8_0 with its output projections at F16, and the `attn_v` and `ffn_down` matrices of the text
decoder are Q6_K. The importance matrix comes from 156 clips: the 120 of
[`cstr/crispasr-imatrix-calib`](https://huggingface.co/datasets/cstr/crispasr-imatrix-calib) `ml10/` (ten
languages, 12 of them Arabic) and 36 from the FLEURS `ar_eg` development set. None of them is in the test.

## Licence

AudarAI Open License, Version 1.0, see [`LICENSE`](LICENSE) (text of
<https://www.audarai.com/license/audarai-open-license-v1.0>, last updated 2026-07-01).
Copyright (c) 2026 AUDARAI PTE. LTD. It allows commercial use and redistribution; copies must keep the licence
text and notices. **Modification notice:** the weights were converted to GGUF and, except in the F16 file,
quantized by the CrispASR project. Nothing was retrained. AudarAI's own model card is kept in
[`UPSTREAM_MODEL_CARD.md`](UPSTREAM_MODEL_CARD.md).
