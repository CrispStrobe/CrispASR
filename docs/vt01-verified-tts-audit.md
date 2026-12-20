# VT01 — Verified TTS Source/License Audit & Fixed EN/DE Baseline Corpus

## 1. License & Rights Audit

| Component | Role in Verified TTS | License / Dependency Class | Production Runtime Status |
|---|---|---|---|
| CrispASR native core (`ggml` + C++17) | TTS synthesis, ASR round-trip verification, resampling, DSP | MIT / Apache-2.0 | Required (no Python/PyTorch, no GPL/AGPL/NC) |
| `moss-tts-local` (OpenMOSS) | Primary local voice-cloning TTS target | Apache-2.0 weights/code | Native GGUF backend (already shipped) |
| `kokoro` / `phonon-31m-en` | Secondary fixed-voice native TTS controls | Apache-2.0 weights/code | Native GGUF backends (already shipped) |
| `whisper-tiny` / `parakeet` / `moonshine` | Native ASR round-trip verifier | MIT / Apache-2.0 / CC-BY-4.0 | Native GGUF backends (already shipped) |
| Twelve / external reference pipelines | Cleanroom inspiration only | Not linked or bundled | **Excluded** from runtime |

> **Rights Notice**: A permissive model-weight license (MIT / Apache-2.0) grants permission to run the model weights only; it **never** grants voice, likeness, or personality rights. Any voice-cloning synthesis continues to require explicit rights/consent attestation (`--i-have-rights`) and provenance marking (watermark + C2PA).

## 2. Reused Native Surfaces

- **Text segmentation**: existing sentence/clause splitter in `examples/cli/` and `src/core/`.
- **Quality & verification**: `src/core/crispasr_tts_verifier.h` (`VT02` scorer + `VT03` bounded retry policy, opt-in so unverified defaults remain unchanged).
- **Audio & WAV formats**: `src/core/crispasr_wav_format.h` (`CRVS05`) and `src/core/crispasr_cue_ref_quality.h` (`CRVS04`).
- **C ABI / HTTP**: `include/crispasr_session.h` and `examples/server/` OpenAI-compatible `/v1/audio/speech`.

## 3. Fixed EN/DE Verification Corpus (Rights-Cleared Synthetic Text)

| ID | Lang | Category | Text |
|---|---|---|---|
| `en-num-01` | `en` | Numbers & units | `Order 407 ships on March 19 at 08:30 for 12.50 dollars.` |
| `en-neg-01` | `en` | Negation | `Do not open the valve before the pressure drops to zero.` |
| `en-rep-01` | `en` | Repeated words | `Check that that backup disk is mounted and ready.` |
| `en-multi-01` | `en` | Multi-sentence | `First, verify the checksum. Second, copy the archive to cold storage; never overwrite the previous snapshot.` |
| `de-num-01` | `de` | Numbers & umlauts | `Bestellung 407 wird am 19. März um 08:30 Uhr für 12,50 Euro geliefert.` |
| `de-neg-01` | `de` | Negation | `Öffnen Sie das Ventil nicht, bevor der Druck auf null fällt.` |
| `de-multi-01` | `de` | Multi-sentence | `Prüfen Sie zuerst die Prüfsumme. Kopieren Sie das Archiv anschließend ohne Zeitverlust; überschreiben Sie keine älteren Sicherungen.` |

## 4. Reproducible Baseline Receipt Commands

```bash
# Fixed-voice EN control (CPU / Metal):
./build/bin/crispasr -m <phonon-31m-en-f16.gguf> --tts "Do not open the valve before the pressure drops to zero." --tts-output /tmp/vt01_en.wav
./build/bin/crispasr -m <ggml-tiny.en.bin> -f /tmp/vt01_en.wav

# MOSS Local control (authorized reference only):
./build/bin/crispasr -m <moss-tts-local.gguf> --voice <authorized_ref.wav> --i-have-rights --tts "..." --tts-output /tmp/vt01_moss.wav
```
