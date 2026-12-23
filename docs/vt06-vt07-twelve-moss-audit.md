# VT06 & VT07 Pinned Source / Licence / Architecture Audit

## 1. VT06 — Twelve Demo Checkpoint & Voice Presets

| Artifact | Pinned Revision | Declared Licence | Key Files |
|---|---|---|---|
| `heynomads/twelve-demo-voice` | `bb8abe6eaccefa246800b352b060926a4f1de5a6` | **Apache-2.0** | `SHA256SUMS.txt`, `config.json`, `configuration_moss_tts.py`, `gpt2_decoder.py`, 5× sharded safetensors (`model-00001-of-00005.safetensors`..`00005`) |
| `heynomads/twelve-voices` | `607ff5bc654766d8477d8d95dffb4794b68f39f4` | **CC-BY-4.0** | `voices.json`, `voices/{birch,cedar,cove,...}/reference.wav`, `likeness_pool/ecapa_public.npz` |

**Compatibility & gating findings:**
- `heynomads/twelve-demo-voice` uses `configuration_moss_tts.py` (MOSS-TTS architecture) across 5 sharded safetensors files; conversion requires sharded-safetensors support in the MOSS Local converter and verification against `SHA256SUMS.txt`.
- `heynomads/twelve-voices` is licensed **CC-BY-4.0** (attribution required) and must be imported strictly as explicit, attributed, rights-cleared references — never hardcoded speaker identities or silent defaults.
- No automatic download or default switch before F16 parity and fixed-text smoke verification pass.
- **Conversion & publication receipt (2026-12-21, VPS)**: all 16/16 `SHA256SUMS.txt` entries passed (`model-00001..00005.safetensors: OK`); converted via `models/convert-moss-tts-local-to-gguf.py` with **425/425** exact tensor accounting (`backbone: 398`, `local: 14`, `audio_embed: 12`, `local_text_head: 1`) → `twelve-demo-voice-f16.gguf` (`9.11 GB / 8.5 GiB`), plus quantized `twelve-demo-voice-q8_0.gguf` (`5.4 GiB`) and VT04 mixed `twelve-demo-voice-q4_k.gguf` (`4.0 GiB`: `llm.blk.{0,34,35}.*` at `Q8_0`, `.attn.v`/`.ffn.down` at `Q6_K`), published at [`cstr/twelve-demo-voice-GGUF`](https://huggingface.co/cstr/twelve-demo-voice-GGUF).
- **Native CPU synthesis & EOS termination benchmark (2026-12-22, VPS 4-core x86_64, `moss_tts_local_smoke`, greedy seed=1, max_frames=120, `CRISPASR_MOSS_TTS_LOCAL_NO_GPU=1`)**:

| Variant | Prompt | Natural EOS | Frames (`T`, 12.5 Hz) | Frame 0 CB0–1 / Frame 1 CB0–1 | Wall Time | Peak RSS |
|---|---|---|---|---|---|---|
| `twelve-demo-voice-q4_k` (VT04 mixed) | EN (`"The quick brown fox..."`) | **YES** | **`37`** (2.96 s, 0 OOR) | `470, 627` / `1012, 421` | `82.87 s` (cold) | `2.58 GiB` |
| `twelve-demo-voice-q4_k` (VT04 mixed) | DE (`"Der schnelle braune Fuchs..."`) | **YES** | **`40`** (3.20 s, 0 OOR) | `322, 473` / `794, 447` | `37.93 s` (warm) | `2.59 GiB` |
| `twelve-demo-voice-q8_0` | EN (`"The quick brown fox..."`) | **YES** | **`37`** (2.96 s, 0 OOR) | `470, 627` / `1012, 421` | `491.08 s` (swap) | `3.91 GiB` |

VT04 mixed `Q4_K` matches `Q8_0` on exact frame count (`T=37 == 37`), natural EOS termination, and initial semantic codebook tokens (`470, 627` / `1012, 421`) while using `1.32 GiB` less peak RSS and avoiding swap on 8 GB hosts. CUDA/Metal remain explicitly unqualified until run.

## 2. VT07 — MOSS VoiceGenerator (`OpenMOSS-Team/MOSS-VoiceGenerator`)

| Artifact | Pinned Revision | Declared Licence | Key Files |
|---|---|---|---|
| `OpenMOSS-Team/MOSS-VoiceGenerator` | `702ec467e43d4eb8c1ab48acc1de2f4c6455305c` | **Apache-2.0** | `config.json`, `configuration_moss_tts.py`, `modeling_moss_tts.py`, `processing_moss_tts.py`, single `model.safetensors`, `tokenizer.json` |

**Compatibility & gating findings:**
- Ships as a single unsharded `model.safetensors` with the same `configuration_moss_tts.py` / `modeling_moss_tts.py` delay-transformer family already implemented in CrispASR's MOSS-TTS runtime.
- Separate model lane from voice-cloning TTS: takes natural-language voice descriptions to generate synthetic reference audio (must keep EU AI Act Art. 50(4) synthetic-voice provenance/watermarking intact and expose zero emotion-recognition heads).
- **Conversion & publication receipt (2026-12-21, VPS)**: converted via `models/convert-moss-tts-to-gguf.py` with **343/343** exact tensor accounting (`backbone: 310`, `audio_embed: 16`, `audio_head: 16`, `text_head: 1`) → `moss-voicegenerator-f16.gguf` (`3.94 GB`), published at [`cstr/MOSS-VoiceGenerator-GGUF`](https://huggingface.co/cstr/MOSS-VoiceGenerator-GGUF).
