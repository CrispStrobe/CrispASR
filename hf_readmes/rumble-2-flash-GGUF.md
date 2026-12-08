---
license: apache-2.0
pipeline_tag: automatic-speech-recognition
tags:
- audio
- speech-recognition
- gguf
- ggml
- crispasr
- qwen3-asr
base_model: Reson8/Rumble-2-Flash
library_name: ggml
---

# Rumble-2-Flash — GGUF

GGUF conversions of [`Reson8/Rumble-2-Flash`](https://huggingface.co/Reson8/Rumble-2-Flash)
(Apache-2.0) for **[CrispASR](https://github.com/CrispStrobe/CrispASR)** (`--backend qwen3`, or `-m rumble-2-flash`).

Rumble-2-Flash is a 0.5B Qwen3-ASR fine-tune covering 45 languages. It pairs an 18-layer audio encoder with a
14-layer Qwen3 LLM and a re-indexed 99,630-token vocabulary. Reson8 control tokens
(`<digits><nofiller><verbatim>`, the chat template defaults) open the system turn. The GGUF records them as
`qwen3asr.system_prefix`, and the encoder runs with the model's 8 s attention windows.

## Files

| File | Size | Notes |
| --- | --- | --- |
| `rumble-2-flash-f16.gguf`  | 1.23 GB | F16 |
| `rumble-2-flash-q8_0.gguf` | 657 MB  | Q8_0 |
| `rumble-2-flash-q4_k.gguf` | 468 MB  | Q4_K (default for `-m rumble-2-flash`) |

### 2026-12-08 — Q4_K re-quantized (more precision on sensitive tensors)

`rumble-2-flash-q4_k.gguf` was replaced by a re-quantization of the same F16 with CrispASR's new Qwen3-ASR recipe: the LLM `attn_v` and `ffn_down` matrices at Q6_K instead of Q4_K, and the audio encoder's input and output projections (`audio.conv_out`, `proj1`, `proj2`) at F16. Everything else is unchanged. The file grows to 468 MB (sha256 `c5cd5bc10c63ab0f8e4d6f9b8b376e18eb1112652825be295ff619d6507d8b0a`).

Why: the 4-bit LLM weights cost noticeable accuracy against the F16 on the same clips, and in other Qwen3-ASR models they made the file return empty transcripts with the model's own language detection.

Measured on 42 clips (FLEURS test, first 4 files in each of 10 languages, `jfk.wav`, and a 3-minute English recording), CER for zh/yue/ja and WER otherwise, language auto-detected:

| | F16 | previous Q4_K | current Q4_K |
|---|---|---|---|
| mean error, 41 short clips | 0.116 | 0.146 | 0.128 |
| 3-minute recording | 0.059 | 0.069 | 0.069 |
| empty transcripts | 0 | 0 | 0 |

It passed CrispASR's re-quantization gate against the F16: no empty output, mean within 0.02, every language the model handles within 0.10, long-form within 0.05. Run: CrispASR heavy-cpu [48053599403](https://github.com/CrispStrobe/CrispASR/actions/runs/48053599403). The previous Q4_K is still available at revision `780b1265`.

## Usage

```bash
crispasr -m rumble-2-flash -f audio.wav            # language auto-detected
crispasr -m rumble-2-flash -f audio.wav -l nl      # forced language
CRISPASR_QWEN3_SYSTEM_PREFIX='<nodigits><filler><noverbatim>' crispasr -m rumble-2-flash -f audio.wav
```

`-l` forces the language the way the chat template's `language` option does: the assistant turn is prefilled
with `language <Name><asr_text>`. `CRISPASR_QWEN3_SYSTEM_PREFIX` sets the `digits` / `filler` / `verbatim`
options. The auxiliary CTC head in the original repository is not included.

## Validation

`tools/ci-heavy/rumble2_validate.py` compares these files against fp32 transformers on `jfk.wav` (English),
`ko-369.wav` (Korean) and `paraformer_zh.wav` (Chinese), each with auto-detected and forced language:

- F16 matches transformers at every `crispasr-diff` stage (mel, conv, all 18 encoder blocks, projector, prompt
  ids, first-step logits), with cosine 1.000000 on all three clips.
- All 18 transcripts (3 quants × 6 cases) are byte-identical to the transformers output. JFK WER is 0. (These Q4_K results are for the previous Q4_K file; see the 2026-12-08 note for the current one.)
