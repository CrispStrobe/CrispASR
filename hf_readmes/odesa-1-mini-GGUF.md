---
license: apache-2.0
base_model: SperoAI/odesa-1-mini
base_model_relation: quantized
language: [en]
pipeline_tag: automatic-speech-recognition
tags: [gguf, asr, english, qwen3-asr, crispasr]
---
# Odesa-1 Mini GGUF

GGUF conversions of [SperoAI/odesa-1-mini](https://huggingface.co/SperoAI/odesa-1-mini) (Apache-2.0, revision `ccc89bf1a71db2c3f97f521a0a2b59862a6b71a7`) for
[CrispASR](https://github.com/CrispStrobe/CrispASR). Odesa-1 Mini is an English speech-to-text model by
**PatientDesk AI / Spero Voice Lab**, a fine-tune of Qwen3-ASR-1.7B (audio encoder 24 layers, LLM 28 layers);
all credit for the model goes to them. Licence: Apache-2.0, as the original. These files are unmodified
conversions: weights are cast or quantized, nothing is retrained.

| file | size | sha256 |
|---|---|---|
| `odesa-1-mini-f16.gguf` | 4.70 GB | `d60e05c8c6cdca1f5d1a379bc3501c42c67d9814b5430803306d0ea857d6e242` |
| `odesa-1-mini-q8_0.gguf` | 2.51 GB | `59cbfd22834a7c1d981c4cacaf4f1189def88995ad1b6640e8620300841a2021` |
| `odesa-1-mini-q4_k.gguf` | 1.61 GB | `38127881e89143a3c3fcaf50b2630c6c70efa3e211f886759dc97bfb11111165` |

Converted with `models/convert-qwen3-asr-to-gguf.py`; Q8_0 / Q4_K with `crispasr-quantize` (qwen3asr default recipe:
the audio encoder stays at Q8_0 in the Q4_K, with conv_out / proj1 / proj2 at F16 and LLM attn_v / ffn_down at Q6_K).

## Usage

```bash
crispasr --backend qwen3 -m odesa-1-mini-q4_k.gguf -f audio.wav -l en
crispasr --backend odesa-1-mini -m auto -f audio.wav -l en      # downloads the Q4_K
```

`-l en` forces the English prompt, as the upstream card's vLLM example does (`language=en`); without it the
model writes its own language header first, which also works. Memory: weights take the file size, plus a few
hundred MB for activations and KV cache.

## Validation

Checked against the original `qwen_asr` package (fp32; the Odesa weights in the base Qwen3-ASR-1.7B layout)
on two English clips (JFK, 11 s; a 31 s multi-speaker clip), with CrispASR `tools/ci-heavy/odesa_publish.py`
(GitHub Actions run [49468541902](https://github.com/CrispStrobe/CrispASR/actions/runs/49468541902); the files here are
byte-identical to that run's output):

- every F16 `crispasr-diff` stage passes (mel, all 24 encoder blocks, prompt embedding, first-step logits);
- with the language forced to English (`-l en`), every transcript (F16, Q8_0, Q4_K) equals the reference
  character for character on both clips; with auto-detect, JFK is identical on all three, and on the multi-speaker
  clip all three are word-identical to the reference but write "And so, my" where the reference writes "And so my"
  (four commas);
- the quants are not held to the F16 stage thresholds (cos_min 0.999); their lowest encoder-output cos_min is
  0.996 (Q8_0 and Q4_K), first-step logits cos 0.9998 (Q8_0) / 0.989 (Q4_K), and the first token matches the
  reference on every clip;
- JFK WER (auto-detect): F16 0.000, Q8_0 0.000, Q4_K 0.000; multi-speaker CER (words, punctuation ignored) vs the reference: F16 0.0000, Q8_0 0.0000, Q4_K 0.0000.

The upstream benchmark numbers (Open ASR Leaderboard etc.) are the original model's, measured by its authors
in BF16; they were not re-measured here.
