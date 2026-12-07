---
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0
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

# Cohere Transcribe 2 — GGUF

GGUF weights of **Cohere Transcribe 2** (2.15B), Cohere's speech recognition model, for
**[CrispASR](https://github.com/CrispStrobe/CrispASR)** — a C++/ggml runtime (CPU, Metal, CUDA, Vulkan)
with CLI, server and Python/Go/Rust/Dart/Java/C#/Ruby bindings. See also the 0.45B
[Transcribe 2 Nano GGUFs](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF).

14 languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh) plus automatic language detection,
verbatim or clean transcripts, and **word timestamps at 10 ms** from the model's own timestamp heads.

> **License**: Apache 2.0, as the source model (Cohere Transcribe 2 datasheet).

Source checkpoint and license details are available on the [upstream model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0).

## Files

| File | Size | Exact transcripts vs Cohere* | CER vs Cohere* | Word times identical** | Notes |
|---|---|---|---|---|---|
| `cohere-transcribe-2-f16.gguf` | 4.3 GB | 56/58 (58/58 vs transformers or NeMo) | 0.116% | 922/942 (936) | reference; BF16 checkpoint → F16 is lossless here; measured on Metal |
| `cohere-transcribe-2-q8_0.gguf` | 2.3 GB | 55/58 | 0.145% | 915/942 (931 within 10 ms) | **recommended**; Metal: 56/58, 0.116%, 917 |
| `cohere-transcribe-2-q6_k.gguf` | 1.8 GB | 51/58 | 0.203% | 900/942 (925) | measured on Metal |
| `cohere-transcribe-2-q5_k.gguf` | 1.5 GB | 51/58 | 0.203% | 877/942 (912) | measured on Metal |
| `cohere-transcribe-2-q5_0.gguf` | 1.5 GB | 51/58 | 0.242% | 852/942 (895 within 10 ms) | measured on Metal |
| `cohere-transcribe-2-q4_k-down-q5_k.gguf` | 1.31 GB | 41/58 | 0.455% | 804/942 (866 within 10 ms) | Q4_K with FFN down at Q5_K; measured on Metal |
| `cohere-transcribe-2-q4_k.gguf` | 1.25 GB | 37/58 | 0.475% | 844/942 (906) | smallest; Metal: 39/58, 0.533%, 809 |

\* The checkpoint's own parity set: 28 FLEURS test clips (2 per language) × verbatim/clean, plus a
disfluent English clip × 2 modes (reproduced exactly by Q8_0 and Q4_K), against the transcripts of
Cohere's reference implementation (greedy, fp32). Against the FLEURS ground truth (normalised WER, CER for
zh/ja) Q8_0 and Q4_K score the same: mean WER 9.33% over the spaced languages (Nano: 11.2–11.3%).

\*\* Word boundary head times (10 ms) on the 942 words of the parity set, against Cohere's reference.
The word timestamp heads (CTC + word boundary) are kept at full precision in every file, as upstream.

The F16, Q6_K, Q5_K, Q5_0 and Q4_K-down-Q5_K rows were measured on Metal (Apple M1).
The main Q8_0 and Q4_K figures are from CUDA on a Tesla T4.

## Usage

```bash
# transcribe (language: one of the 14, or auto)
crispasr -m cohere-transcribe-2-q8_0.gguf -f audio.wav -l en

# clean transcript (drops fillers, false starts, repetitions)
crispasr -m cohere-transcribe-2-q8_0.gguf -f audio.wav -l en --transcript-mode clean

# word timestamps (SRT / JSON)
crispasr -m cohere-transcribe-2-q8_0.gguf -f audio.wav -l de -osrt -ml 1
crispasr -m cohere-transcribe-2-q8_0.gguf -f audio.wav -l de -ojf

# beam search
crispasr -m cohere-transcribe-2-q8_0.gguf -f audio.wav -l fr -bs 4
```

```python
import crispasr
s = crispasr.Session("cohere-transcribe-2-q8_0.gguf", backend="cohere_v2")
for seg in s.transcribe(audio_16k_mono, language="en"):
    print(seg.text, [(w.text, w.start, w.end) for w in seg.words])
```

Audio longer than 35 s is split as the reference does (at the quietest 100 ms of the last 5 s of each
35 s window); word times are continuous across chunks.

## Architecture

| | Transcribe 2 |
|---|---|
| Front end | 128-bin log-mel, 25 ms / 10 ms, pre-emphasis 0.97, per-feature normalisation |
| Subsampling | 8× (three stride-2 convs, SiLU) → 80 ms encoder frames |
| Encoder | 48 FastConformer blocks, d=1280, 8 heads: pre-RMSNorm macaron SwiGLU FFNs (3840), RoPE self-attention with per-head QK RMSNorm, conv module (GLU, depthwise k=9, BatchNorm, SiLU) |
| Decoder | 8 layers, d=1024, GQA self-attention (8 query / 4 KV heads, head dim 128) with RoPE and QK-norm, cross-attention with QK-norm, SwiGLU (3072), RMSNorm, tied output embedding, 16,384-token BPE |
| Prompt | `▁ <\|startofcontext\|> <\|startoftranscript\|> <\|pnc\|> <\|verbatim\|clean\|> <\|lang\|unklang\|>` |
| Word timestamps | CTC head on encoder block 8 (14,964 pieces + blank, derived from the tokenizer), force-aligned on 80 ms frames; word boundary head on block 24 + log-mel (4 dilated conv blocks) places word starts/ends on 10 ms frames |
| Max chunk | 35 s |

## Performance

CrispASR, CPU only, 4 threads, 25 s German clip (best of 2; shared 4-core VPS under load 4–5, so ±30%):

| File | Encoder | Decode | ms/token | Timestamps | Total | × real time | Peak RSS |
|---|---|---|---|---|---|---|---|
| Q8_0 | 21.9 s | 1.6 s | 29.0 | 0.52 s | 24.1 s | 1.0× | 2.7 GB |
| Q6_K | 17.3 s | 0.98 s | 17.8 | 0.55 s | 18.9 s | 1.3× | 2.2 GB |
| Q5_K | 17.2 s | 1.0 s | 18.5 | 0.61 s | 18.8 s | 1.3× | 1.9 GB |
| Q4_K | 16.4 s | 1.1 s | 21.0 | 1.1 s | 18.7 s | 1.3× | 1.7 GB |

The 48-layer encoder dominates on CPU; use a GPU build (Metal / CUDA) for faster than real time on the
2B model.

**Metal**, Apple M1 (8-core CPU, 16 GB), macOS 26.2, same 25 s clip, best of 3. The Mac was shared with
other jobs (load average 40–90), so treat these as lower bounds:

| File | Encoder | Decode | ms/token | Total | × real time | Peak RSS |
|---|---|---|---|---|---|---|
| Q8_0 | 3.9 s | 1.4 s | 24.7 | 5.5 s | 4.6× | 2.3 GB |
| Q6_K | 1.8 s | 1.1 s | 19.9 | 3.3 s | 7.7× | 1.8 GB |
| Q5_K | 4.2 s | 0.77 s | 14.0 | 5.0 s | 5.0× | 1.6 GB |
| Q4_K | 3.7 s | 0.94 s | 17.5 | 4.8 s | 5.2× | 1.3 GB |

On the same Mac's CPU: Q4_K 1.9×, Q8_0 0.6× real time.

On a quiet M1 (load average 5–15) with the Metal defaults (direct subsampling convs, GQA broadcast, long
audio decoded 8 chunks at a time), Q8_0 runs the 25 s clip at **18.8× real time** and a 153 s English clip at
**19.7×** (Q4_K: 17.3× / 16.4×), with the same transcripts as before. The runtime was also validated on CUDA using a Tesla T4.

## How it was validated

- `tools/cohere_v2_parity.py`: the checkpoint's parity set, transcripts and word times (table above).
- The same C++ runtime matches every stage of an independent PyTorch reference on Transcribe 2 Nano
  (`crispasr-diff cohere_v2`, cos 1.000000), and the upstream transformers integration-test fixtures.
