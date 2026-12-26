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

VT04 mixed `Q4_K` matches `Q8_0` on exact frame count (`T=37 == 37`), natural EOS termination, and initial semantic codebook tokens (`470, 627` / `1012, 421`) while using `1.32 GiB` less peak RSS and avoiding swap on 8 GB hosts. CUDA/Metal remain explicitly unqualified until run. These codes and frame counts predate the position-encoding fix below, so they no longer reproduce.

- **F16 parity (2026-12-24, Linux x86_64, 4 vCPUs, CPU only)**: published F16 against the original at the pinned revision (hash-checked, computed in float32), three English texts:
  - **A bug found and fixed, which also affected MOSS-TTS-Local v1.5**: the small transformer that writes the 12 codes of each frame rotated the wrong pairs of values for its position encoding (first half with second half; the original pairs neighbours). The first code of a frame was right and later ones drifted off. The GGUF files are not affected.
  - With the fix, greedy generation gives the original's codes in all 188 frames (33, 79 and 76; 2,256 codes) and stops at the same frame. Before, no text got past its first frame.
  - Prompt ids are the same (69, 83, 84). First-frame hidden state: largest difference 0.00003. Same continue/stop decision in 188/188 frames.
- **Sampling, checked with MOSS-TTS-Local v1.5** (F16, 32 takes of one German and one English sentence, recommended settings, each take scored by the original code with the same weights):

| | Codes the original's settings rule out | Takes that never stopped (cap 200 frames) |
|---|---|---|
| Before | 6,725 of 34,020 (20%) | 2 of 32 |
| After | 0 of 34,440 | 2 of 32 |

  After the fix the codes are also as likely under the original as its own would be on average (2.719 against 2.719 nats per code in German, 2.757 against 2.752 in English). In both takes that never stopped, the original too gives a stop chance near zero in every frame, so this is the model's behaviour. `--tts-max-speech-tokens` bounds such a take. Whisper understood nearly every take before and after, so the fix brings the voice closer to the original rather than making unclear speech clear.
- **Fixed texts (F16, CPU, recommended sampling, seed 1)**, transcribed with Whisper tiny: 2.8, 5.2 and 4.4 s of speech. Transcript errors: `brown` as `round`; `Wait, you are` as `way you were`; `in` as `and`. The storm text is exact.
- **Q8_0 and Q4_K after the fix (2026-12-25)**: measured with MOSS-TTS-Local v1.5, see HISTORY.
- **Not checked**: Metal, CUDA, Twelve's own Q8_0 and Q4_K files after the fix, and the voice presets.

## 2. VT07 — MOSS VoiceGenerator (`OpenMOSS-Team/MOSS-VoiceGenerator`)

| Artifact | Pinned Revision | Declared Licence | Key Files |
|---|---|---|---|
| `OpenMOSS-Team/MOSS-VoiceGenerator` | `702ec467e43d4eb8c1ab48acc1de2f4c6455305c` | **Apache-2.0** | `config.json`, `configuration_moss_tts.py`, `modeling_moss_tts.py`, `processing_moss_tts.py`, single `model.safetensors`, `tokenizer.json` |

**Compatibility & gating findings:**
- Ships as a single unsharded `model.safetensors` with the same `configuration_moss_tts.py` / `modeling_moss_tts.py` delay-transformer family already implemented in CrispASR's MOSS-TTS runtime.
- Separate model lane from voice-cloning TTS: takes natural-language voice descriptions to generate synthetic reference audio (must keep EU AI Act Art. 50(4) synthetic-voice provenance/watermarking intact and expose zero emotion-recognition heads).
- **Conversion & publication receipt (2026-12-21, VPS)**: converted via `models/convert-moss-tts-to-gguf.py` with **343/343** exact tensor accounting (`backbone: 310`, `audio_embed: 16`, `audio_head: 16`, `text_head: 1`) → `moss-voicegenerator-f16.gguf` (`3.94 GB`), published at [`cstr/MOSS-VoiceGenerator-GGUF`](https://huggingface.co/cstr/MOSS-VoiceGenerator-GGUF).
- **F16 parity (2026-12-24, Linux x86_64, 4 vCPUs, CPU only)**, published F16 against the original in PyTorch float32, two English prompts and one Chinese:
  - Prompt ids are the same, plus the audio-start token that the runtime appends and the original generates first. The Chinese prompt first came out two ids longer: the tokenizer took every non-ASCII byte for a letter, so `。` before a line break was split differently. Fixed for this model, MOSS-TTS v1.5 and MOSS-TTS-Local; the new splitter agrees with the published tokenizer's regex on 60,000 random texts of characters assigned up to Unicode 3.2.
  - Fed the original's own codes for 60 steps per prompt: last hidden state cosine at least 0.9999998, largest logit difference 0.015, the same top choice in 180/180 text and 2,879/2,880 audio decisions.
  - Free greedy generation with the model's repetition penalty of 1.1, 183 frames each: the English prompts give identical codes. The Chinese one is identical for 29 frames and then splits on a near-tie (17.7929 against 17.7923).
  - Sampling: on the original's logits, 200,000 draws per case match its probabilities to 0.2 percentage points in six cases.
- **Sampling defaults**: this model gets its authors' settings (1.5 / 0.6 / 50 / 1.1). Before, it ran with those of MOSS-TTS v1.5. The repetition penalty now counts codebooks 2 to 16 together, as in the original.
- **Voice descriptions (F16, CPU, seed 7)**, transcribed with Whisper tiny:

| Description | Median pitch | Length (speech) | Transcript |
|---|---|---|---|
| Tavern owner, loud and deep older man | 250 Hz | 12.9 s (4.2 s) | `stranger` heard as `strainer`, `tale` as `tail` |
| Bright, high-pitched young girl | 381 Hz | 12.8 s (4.0 s) | `tale` heard as `tail` |
| Clear, neutral | 179 Hz | 2.7 s (2.3 s) | exact |
| Tired, hoarse old voice (Chinese) | 226 Hz | 5.9 s (3.9 s) | one wrong character (`妖` for `腰`) |

  One take each, so this shows that the description changes the voice and the words come out, not how well a description is met. Takes can hold long pauses. Lengths vary a lot between seeds for the same text: 88 frames on average over 32 seeds here (standard deviation 26), 74 over 11 seeds of the original (25).
- **Q8_0 and Q4_K (2026-12-25)**: 0, 1 and 2 errors in 104 Chinese characters with F16, Q8_0 and Q4_K, none in 220 English words; see HISTORY.
- **Not checked**: Metal and CUDA, and cloning a generated voice with another backend.
