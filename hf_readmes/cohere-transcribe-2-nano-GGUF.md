---
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0-nano
language:
- ar
- de
- el
- en
- es
- fr
- it
- ja
- ko
- nl
- pl
- pt
- vi
- zh
pipeline_tag: automatic-speech-recognition
tags:
- audio
- speech-recognition
- transcription
- word-timestamps
- gguf
- conformer
- crispasr
---

# Cohere Transcribe 2 Nano — GGUF

GGUF weights of **Cohere Transcribe 2 Nano** (0.45B), Cohere's compact speech recognition model, for
**[CrispASR](https://github.com/CrispStrobe/CrispASR)** — a C++/ggml runtime (CPU, Metal, CUDA, Vulkan)
with CLI, server and Python/Go/Rust/Dart/Java/C#/Ruby bindings.

14 languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh) plus automatic language detection,
verbatim or clean transcripts, and **word timestamps at 10 ms** from the model's own timestamp heads.

> **License**: Apache 2.0, as the source model (Cohere Transcribe 2 datasheet).

Source checkpoint and license details are available on the [upstream model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

## Files

| File | Size | Exact transcripts vs Cohere* | CER vs Cohere* | Word times identical** | Notes |
|---|---|---|---|---|---|
| `cohere-transcribe-2-nano-f16.gguf` | 919 MB | 56/58 | 0.019% | 934/953 (951 within 10 ms) | reference; BF16 checkpoint → F16 is lossless here |
| `cohere-transcribe-2-nano-q8_0.gguf` | 504 MB | 55/58 | 0.048% | 928/953 (948) | **recommended** |
| `cohere-transcribe-2-nano-q6_k.gguf` | 398 MB | 48/58 | 0.135% | 883/953 (911) | |
| `cohere-transcribe-2-nano-q5_k.gguf` | 339 MB | 51/58 | 0.222% | 837/953 (871) | |
| `cohere-transcribe-2-nano-q5_0.gguf` | 339 MB | 47/58 | 0.203% | 880/953 (923) | |
| `cohere-transcribe-2-nano-q4_k.gguf` | 284 MB | 31/58 | 0.715% | 767/953 (816) | smallest |

\* The checkpoint's own parity set: 28 FLEURS test clips (2 per language) × verbatim/clean, plus a
disfluent English clip × 2 modes, against the transcripts of Cohere's reference implementation (greedy,
fp32). F16 differs only where Cohere's two reference implementations (transformers and NeMo) disagree with
each other, plus "Uh"/"uh" on the disfluent clip, whose expected text comes from the 2B model.
Against the FLEURS ground truth (normalised WER, CER for zh/ja) all files score the same within noise:
mean WER 11.2–11.3% over the spaced languages.

\*\* Word boundary head times (10 ms) on the 953 words of the parity set, against Cohere's reference.
CTC-only times (`CRISPASR_COHERE_V2_TIMESTAMPS=ctc`, 80 ms): F16 950/953 identical.

The word timestamp heads (CTC + word boundary) are kept at full precision in every file, as upstream.

## Usage

```bash
# transcribe (language: one of the 14, or auto)
crispasr -m cohere-transcribe-2-nano-q8_0.gguf -f audio.wav -l en

# clean transcript (drops fillers, false starts, repetitions)
crispasr -m cohere-transcribe-2-nano-q8_0.gguf -f audio.wav -l en --transcript-mode clean

# word timestamps (SRT / JSON)
crispasr -m cohere-transcribe-2-nano-q8_0.gguf -f audio.wav -l de -osrt -ml 1
crispasr -m cohere-transcribe-2-nano-q8_0.gguf -f audio.wav -l de -ojf

# beam search
crispasr -m cohere-transcribe-2-nano-q8_0.gguf -f audio.wav -l fr -bs 4
```

```python
import crispasr
s = crispasr.Session("cohere-transcribe-2-nano-q8_0.gguf", backend="cohere_v2")
for seg in s.transcribe(audio_16k_mono, language="en"):
    print(seg.text, [(w.text, w.start, w.end) for w in seg.words])
```

Audio longer than 35 s is split as the reference does (at the quietest 100 ms of the last 5 s of each
35 s window); word times are continuous across chunks.

## Architecture

| | Transcribe 2 Nano |
|---|---|
| Front end | 128-bin log-mel, 25 ms / 10 ms, pre-emphasis 0.97, per-feature normalisation |
| Subsampling | 8× (three stride-2 convs, SiLU) → 80 ms encoder frames |
| Encoder | 24 FastConformer blocks, d=768, 8 heads: pre-RMSNorm macaron SwiGLU FFNs (2304), RoPE self-attention with per-head QK RMSNorm, conv module (GLU, depthwise k=9, BatchNorm, SiLU) |
| Decoder | 4 layers, d=1024, GQA self-attention (8 query / 4 KV heads, head dim 128) with RoPE and QK-norm, cross-attention with QK-norm, SwiGLU (3072), RMSNorm, tied output embedding, 16,384-token BPE |
| Prompt | `▁ <\|startofcontext\|> <\|startoftranscript\|> <\|pnc\|> <\|verbatim\|clean\|> <\|lang\|unklang\|>` |
| Word timestamps | CTC head on encoder block 8 (14,964 pieces + blank, derived from the tokenizer), force-aligned on 80 ms frames; word boundary head on block 18 + log-mel (4 dilated conv blocks) places word starts/ends on 10 ms frames |
| Max chunk | 35 s |

## Performance

CrispASR, CPU only (x86 AVX512, 4 threads), 25 s German clip, best of 3, measured 2026-11-28 on a shared
4-core VPS under load 4–5, so expect ±20%:

| File | Encoder | Decode | ms/token | Timestamps | Total | × real time | Peak RSS |
|---|---|---|---|---|---|---|---|
| F16 | 2.9 s | 0.61 s | 11.7 | 0.16 s | 3.7 s | 6.8× | 1.08 GB |
| Q8_0 | 4.4 s | 0.48 s | 9.3 | 0.19 s | 5.1 s | 4.9× | 0.68 GB |
| Q6_K | 3.1 s | 0.42 s | 8.1 | 0.16 s | 3.8 s | 6.7× | 0.58 GB |
| Q5_K | 3.4 s | 0.43 s | 8.3 | 0.18 s | 4.0 s | 6.2× | 0.52 GB |
| **Q4_K** | 2.2–2.5 s | 0.34–0.48 s | 6.6–9.1 | 0.17 s | 2.7–3.2 s | 7.9–9.3× | 0.58 GB |
| PyTorch fp32 eager (reference, no timestamps) | 2.1 s | 2.4 s | 45 | — | 4.5 s | 5.6× | 1.5 GB |

On x86 CPUs, Q4_K is the fastest file. Q8_0 now has repacked AVX2 kernels as well (encoder ~13–15% faster
than in the table above, which predates them), so it is the recommended quality/size trade-off on CPUs and
GPUs alike. The cached-KV decoder is ~4–6× faster than eager PyTorch.

**Metal**, Apple M1 (8-core CPU, 16 GB), macOS 26.2, same 25 s clip, best of 3. The Mac was shared with
other jobs (load average 40–60), so treat these as lower bounds:

| File | Encoder | Decode | ms/token | Total | × real time | Peak RSS |
|---|---|---|---|---|---|---|
| F16 | 0.80 s | 0.47 s | 9.1 | 1.38 s | 18.2× | 1.06 GB |
| Q8_0 | 0.91 s | 0.46 s | 8.9 | 1.47 s | 17.1× | 0.67 GB |
| Q6_K | 1.05 s | 0.43 s | 8.2 | 1.63 s | 15.5× | 0.57 GB |
| Q5_K | 0.95 s | 0.33 s | 6.3 | 1.36 s | 18.4× | 0.51 GB |
| Q5_0 | 0.92 s | 0.42 s | 8.1 | 1.44 s | 17.5× | 0.51 GB |
| Q4_K | 0.99 s | 0.29 s | 5.5 | 1.38 s | 18.3× | 0.46 GB |

On a quiet M1 (load average 4–6) with the Metal defaults (direct subsampling convs, GQA broadcast,
long audio decoded 8 chunks at a time): Q8_0 transcribes the 25 s clip at **56× real time** (0.45 s) and a
153 s English clip at **56×** (2.7 s), against 43× / 29× before. On Metal every format runs at about the
same speed, so pick by memory. Accuracy on Metal matches the
CPU table above (F16 identical: 56/58 exact, 934 word times identical). The runtime was also validated on CUDA using a Tesla T4.

## How it was validated

- `tools/cohere_v2_parity.py`: the parity set above, transcripts and word times.
- `crispasr-diff cohere_v2`: every stage (mel, subsampling, each encoder layer, bridge, CTC logits, every
  decoder step's logits) against an independent PyTorch reference; F16 cos 1.000000 on all stages,
  identical tokens. Quantised files keep identical tokens on the reference clips (decoder logits cos
  ≥ 0.995 for Q4_K); quantisation error concentrates on a few high-norm "attention sink" frames in the
  late encoder layers, which leaves the transcripts unaffected.
- The upstream transformers integration-test fixtures (single, batched en+zh, 45 s two-chunk long audio):
  identical transcripts and CTC word times.
