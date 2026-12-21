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

## 2. VT07 — MOSS VoiceGenerator (`OpenMOSS-Team/MOSS-VoiceGenerator`)

| Artifact | Pinned Revision | Declared Licence | Key Files |
|---|---|---|---|
| `OpenMOSS-Team/MOSS-VoiceGenerator` | `702ec467e43d4eb8c1ab48acc1de2f4c6455305c` | **Apache-2.0** | `config.json`, `configuration_moss_tts.py`, `modeling_moss_tts.py`, `processing_moss_tts.py`, single `model.safetensors`, `tokenizer.json` |

**Compatibility & gating findings:**
- Ships as a single unsharded `model.safetensors` with the same `configuration_moss_tts.py` / `modeling_moss_tts.py` delay-transformer family already implemented in CrispASR's MOSS-TTS runtime.
- Separate model lane from voice-cloning TTS: takes natural-language voice descriptions to generate synthetic reference audio (must keep EU AI Act Art. 50(4) synthetic-voice provenance/watermarking intact and expose zero emotion-recognition heads).
