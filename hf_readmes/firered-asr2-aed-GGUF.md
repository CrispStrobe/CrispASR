---
license: apache-2.0
language:
- zh
- en
pipeline_tag: automatic-speech-recognition
tags:
- audio
- speech-recognition
- transcription
- gguf
- firered
- conformer
- ctc
- mandarin
- chinese
library_name: ggml
base_model: FireRedTeam/FireRedASR2-AED
---

# FireRedASR2-AED -- GGUF

GGUF conversions and quantisations of [`FireRedTeam/FireRedASR2-AED`](https://huggingface.co/FireRedTeam/FireRedASR2-AED) for use with **[CrispStrobe/CrispASR](https://github.com/CrispStrobe/CrispASR)**.

## Available variants

| File | Quant | Size | Notes |
|---|---|---|---|
| `firered-asr2-aed.gguf` | F16 | 2.3 GB | Full precision |
| `firered-asr2-aed-q8_0.gguf` | Q8_0 | 1.4 GB | High quality |
| `firered-asr2-aed-q4_k.gguf` | Q4_K | 919 MB | Best size/quality tradeoff |

All variants produce identical transcription on test audio.

## Model details

- **Architecture:** Conformer encoder (16L, d=1280, 20 heads, relative positional encoding with pos_bias_u/v, macaron FFN, depthwise separable conv k=33) + CTC head
- **Parameters:** 1.1B
- **Languages:** Mandarin Chinese, English, 20+ Chinese dialects
- **License:** Apache 2.0
- **CER:** 3.05% (Mandarin average, per paper)
- **Encoder:** Hybrid ggml/CPU — ggml for matmuls, CPU for relative position attention scoring

## Usage with CrispASR

```bash
git clone https://github.com/CrispStrobe/CrispASR && cd CrispASR
cmake -S . -B build && cmake --build build -j8

# Auto-detect backend from GGUF
./build/bin/crispasr -m firered-asr2-aed-q4_k.gguf -f audio.wav

# Explicit backend
./build/bin/crispasr --backend firered-asr -m firered-asr2-aed-q4_k.gguf -f audio.wav -osrt
```

The model was trained with uppercase English text. The AED decoder defaults to
beam search with a beam size of 3.

### Auxiliary CTC scores and GPU greedy decoding

`Session.transcribe_with_logits()` returns the AED transcript and the auxiliary
CTC score grid. Rows are encoder frames at a 40 ms stride and columns correspond
to the token IDs in `Session.ctc_vocab()`. The blank token is ID 0 in these
GGUFs. Scores are raw, before softmax. The auxiliary head can drift from speech.
AED token timestamps remain unset. To request CLI alignment, pass a separate
CTC aligner model with `-am MODEL`.

Set `CRISPASR_FIRERED_GPU_DECODER=1` with GPU enabled and `-bs 1` in the CLI or
`Session.set_beam_size(1)` in Python to use the greedy GPU decoder. Beam search
continues to use the CPU decoder. The greedy GPU path uses additional device
memory for decoder weights and attention caches.

## Conversion

```bash
python models/convert-firered-asr-to-gguf.py --input FireRedTeam/FireRedASR2-AED --output firered-asr2-aed.gguf
crispasr-quantize firered-asr2-aed.gguf firered-asr2-aed-q4_k.gguf q4_k
```
