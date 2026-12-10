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
base_model: Musci-research/Musci-ASR-qwen-1019
library_name: ggml
---

# Musci-ASR-qwen-1019 — GGUF

GGUF conversions of [`Musci-research/Musci-ASR-qwen-1019`](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019)
(Apache-2.0) for **[CrispASR](https://github.com/CrispStrobe/CrispASR)** (`--backend qwen3`, or `-m musci-asr`).

Musci-ASR-qwen-1019 is an unofficial research fine-tune of
[Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), trained with GRPO on Open ASR Leaderboard training
prompts and curated hard cases. Its config, tokenizer, chat template and preprocessor are identical to the base
model, so it runs on CrispASR's standard qwen3 runtime. It is not an official Qwen release.

## Files

| File | Notes |
| --- | --- |
| `musci-asr-qwen-1019-f16.gguf` | F16, 4.70 GB |
| `musci-asr-qwen-1019-q8_0.gguf` | Q8_0, 2.51 GB |
| `musci-asr-qwen-1019-q4_k.gguf` | Q4_K, 1.61 GB |
| `musci-asr-qwen-1019-q4_k-imatrix.gguf` | Q4_K + importance matrix, 1.61 GB (default for `-m musci-asr`, see the 2026-12-10 note) |
| `musci-asr-qwen-1019-ml10.imatrix.gguf` | The importance matrix itself, 1.6 MB |

### 2026-12-08 — Q4_K re-quantized (more precision on sensitive tensors)

`musci-asr-qwen-1019-q4_k.gguf` was replaced by a re-quantization of the same F16 with CrispASR's new Qwen3-ASR recipe: the LLM `attn_v` and `ffn_down` matrices at Q6_K instead of Q4_K, and the audio encoder's input and output projections (`audio.conv_out`, `proj1`, `proj2`) at F16. Everything else is unchanged. The file grows to 1607 MB (sha256 `b300c729993527da9689f27e839b2bcbabae168875092a6691c235e0074c1de2`).

Why: with Qwen3-ASR's own language detection, the old 4-bit file sometimes wrote the language header and then stopped, returning an empty transcript.

Measured on 42 clips (FLEURS test, first 4 files in each of 10 languages, `jfk.wav`, and a 3-minute English recording), CER for zh/yue/ja and WER otherwise, language auto-detected:

| | F16 | previous Q4_K | current Q4_K |
|---|---|---|---|
| mean error, 41 short clips | 0.127 | 0.354 | 0.156 |
| 3-minute recording | 0.206 | 0.270 | 0.214 |
| empty transcripts | 0 | 9 | 1 |

It misses the F16 on Russian (0.25 against 0.0, one of four clips came back empty) and on the overall mean. It is published because it is far better than the previous Q4_K (9 empty transcripts on the same clips); use the F16 or Q8_0 for the best accuracy. Run: CrispASR heavy-cpu [48126250586](https://github.com/CrispStrobe/CrispASR/actions/runs/48126250586). The previous Q4_K is still available at revision `b6b266e1`.

### 2026-12-10 — Q4_K with a 10-language importance matrix

`musci-asr-qwen-1019-q4_k-imatrix.gguf` is the same recipe as `q4_k.gguf` (LLM `attn_v`/`ffn_down` Q6_K, audio front F16), quantized with an importance matrix collected on the F16 from [`cstr/crispasr-imatrix-calib`](https://huggingface.co/datasets/cstr/crispasr-imatrix-calib) `ml10/` (12 CC0 Common Voice 17 dev clips each in Mandarin, Cantonese, Japanese, Korean, French, Spanish, Russian, Arabic, English and German; none of them in the FLEURS test clips below). sha256 `9c38a5780e71334c75063c0122afc493ab5617a81d692a4f69e3f1814b8d37cb`; the matrix is `musci-asr-qwen-1019-ml10.imatrix.gguf`.

Same 42 clips and scoring as the 2026-12-08 note:

| | F16 | Q4_K | Q4_K + imatrix |
|---|---|---|---|
| mean error, 41 short clips | 0.1275 | 0.156 | **0.1275** |
| Russian (4 clips) | 0.0 | 0.25 | **0.0** |
| Arabic (4 clips) | 0.177 | 0.200 | **0.169** |
| 3-minute recording | 0.206 | 0.214 | 0.216 |
| empty transcripts | 0 | 1 | **0** |

It matches the F16 on the short-clip mean, fixes the Russian clip the plain Q4_K returned empty, and passes CrispASR's re-quantization gate against the F16. It is now the file `-m musci-asr` downloads. Run: CrispASR heavy-cpu [48611586715](https://github.com/CrispStrobe/CrispASR/actions/runs/48611586715).

## Usage

```bash
crispasr -m musci-asr --auto-download -f audio.wav            # language auto-detected
crispasr --backend qwen3 -m musci-asr-qwen-1019-q8_0.gguf -f audio.wav -l en
```

## Validation

`tools/ci-heavy/musci_validate.py` converts the safetensors at revision `c376e9c4` (sha256 checked). It compares
the F16, Q8_0 and Q4_K files against the fp32 `qwen_asr` reference on `jfk.wav` (English) and
`paraformer_zh.wav` (Chinese), checking every `crispasr-diff qwen3` stage and the CLI transcripts.

Results (heavy-cpu run 44600040132; the F16 and Q8_0 here are that run's byte-verified outputs, and the Q4_K results below are for the previous Q4_K file, see the 2026-12-08 note):

- **F16:** every stage passes on both clips with cosine 1.000000. That covers the mel, conv front end, all 24
  encoder blocks, `ln_post`, the projector, prompt ids and the first-step logits.
- **Transcripts:** all six (3 quants × 2 clips) match the fp32 reference. Q4_K on the Chinese clip changes only
  punctuation (CER 0 after normalisation). JFK WER is 0 for every quant.

## License and attribution

Apache-2.0, as for the upstream model.

- Model: [Musci-research/Musci-ASR-qwen-1019](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019)
- Base model: [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) by the Qwen team, Apache-2.0
- Changes in this repository: format conversion to GGUF and quantization. No retraining.
