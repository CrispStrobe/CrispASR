#!/usr/bin/env python3
"""
CrispASR — unified reference activation dumper.

Loads a HuggingFace ASR model in PyTorch, runs it on an audio file, captures
intermediate activations at every architectural boundary via forward hooks,
and writes the collection to a single **GGUF tensor archive**. The C++ diff
harness (`crispasr-diff`) then loads that GGUF via `core_gguf::load_weights`
and compares each captured tensor against what the ggml forward pass
produces — element-wise, with cosine similarity, max-abs diff, and top-1
argmax match for logits.

Replaces the per-model one-off `models/*-reference-dump.py` scripts by
providing:

  1. A consistent CLI across all backends:
     `python tools/dump_reference.py --backend voxtral --model-dir /hf/dir
        --audio samples/jfk.wav --output /tmp/voxtral-ref.gguf`

  2. A shared WAV loader (16 kHz mono, stdlib only).

  3. A shared GGUF writer that handles the float serialization + tensor
     metadata (using the `gguf` Python package that ships with llama.cpp).

  4. A plug-in registry so each backend's PyTorch hooks live in its own
     small module (`tools/reference_backends/<name>.py`), and adding a
     new backend is a ~60-line file instead of a ~250-line script.

Stages exposed by every backend (adjust per backend as needed):

  raw_audio           (N,)            F32 PCM samples
  mel_spectrogram     (B, n_mels, T)  F32 log-mel features
  encoder_output      (B, T_enc, D)   F32 encoder hidden state
  encoder_layer_K     (B, T_enc, D)   F32 after encoder block K
  projector_output    (B, N, D_llm)   F32 audio tokens for the LLM
  llm_block_K         (B, T, D)       F32 after LLM block K
  llm_logits          (B, T, V)       F32 language-model logits
  llm_argmax          (B, T)          I32 greedy-decoded token IDs
  generated_text      (string)        text decoded from argmax

Backends are free to emit additional stage names (see each module's
`DEFAULT_STAGES`). Unused stages are skipped without erroring.

Usage:

  python tools/dump_reference.py --list-backends
  python tools/dump_reference.py --backend qwen3   \\
      --model-dir /hf/qwen3-asr-0.6b               \\
      --audio samples/jfk.wav                      \\
      --output /tmp/qwen3-ref.gguf
  python tools/dump_reference.py --backend voxtral \\
      --model-dir /hf/voxtral-mini-3b-2507          \\
      --audio samples/jfk.wav                      \\
      --stages mel_spectrogram,encoder_output,llm_logits \\
      --output /tmp/voxtral-ref.gguf

The GGUF archive stores each activation as a named F32 tensor. Load it
from C++ with `core_gguf::load_weights(path, backend, "ref", wl)` and
then `wl.tensors["mel_spectrogram"]` etc.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import wave
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Backend registry
# ---------------------------------------------------------------------------

# Each entry maps a user-facing --backend name to a Python module under
# tools/reference_backends/ that exposes a dump() function:
#
#   def dump(model_dir: Path, audio: np.ndarray, stages: set[str]) -> dict[str, np.ndarray]:
#       """Run the HF model on `audio`, capture activations for the stages
#       listed in `stages`, and return {name: ndarray}. Raise KeyError or
#       NotImplementedError for stages this backend doesn't support."""
#
# For per-layer encoder/LLM captures, use `reference_backends/_hooks.py`
# (capture_modules / drop_hooks / finalize) — it handles forward-hook
# bookkeeping and normalises (B, T, D) → (T, D) row-major to match
# crispasr's flat layout. See parakeet.py for a worked example.
#
# Adding a new backend is:
#   1. tools/reference_backends/<name>.py  with dump() + DEFAULT_STAGES
#   2. one line here.
REGISTERED_BACKENDS: Dict[str, str] = {
    "reuse": "reference_backends.reuse",
    "openvoice2": "reference_backends.openvoice2",
    "dia": "reference_backends.dia_tts_reference",
    "index-echo": "reference_backends.index_echo",
    # Dolphin (DataoceanAI) E-Branchformer + Transformer decoder + CTC (#436).
    # model_dir holds <name>.pt + train.yaml + units.txt + global_cmvn;
    # DOLPHIN_MODEL_NAME picks the registry name (default small.cn.streaming).
    "dolphin":    "reference_backends.dolphin",
    # dots.tts (rednote-hilab/dots.tts-soar) TTS: Qwen2.5-1.5B LLM +
    # 18L DiT flow-matching head + 24L VAESemanticEncoder (PatchEncoder)
    # + BigVGAN vocoder. The C++ diff branch ("dots-tts") validates the
    # PatchEncoder decode_patch in isolation (penc_in_patch0 -> penc_out_patch0).
    # Text comes from $DOTS_TEXT; the --audio arg is ignored (TTS).
    "dots-tts":   "reference_backends.dots_tts_reference",
    # MOSS-TTS-v1.5 (MossTTSDelay) TTS: Qwen3-8B backbone + 32 RVQ codebooks
    # under a delay pattern + 1.6B transformer codec. The greedy code grid
    # ("codes") is the Phase-3 byte-parity target; "waveform" (needs the codec)
    # is the Phase-4 decoded reference. Text from $MOSS_TTS_TEXT; --audio ignored.
    # MADLAD-400 (google/madlad400-3b-mt) T5 1.1 encoder-decoder translation
    # (#333). Text model — the shared --audio arg is ignored; source text comes
    # from $MADLAD_TEXT and the target tag from $MADLAD_TL. Loads the 11.76 GB
    # fp32 checkpoint ONE TENSOR AT A TIME, so it fits a ~13 GB box.
    "madlad":     "reference_backends.madlad",
    "miotts":     "reference_backends.miotts",
    "breeze-tts-2": "reference_backends.breeze_tts_2",
    "bt2-tts":    "reference_backends.breeze_tts_2",
    "moss-tts":   "reference_backends.moss_tts",
    "qwen3":      "reference_backends.qwen3",
    "raon-speech": "reference_backends.raon_speech",  # #455 Raon-Speech-9B STT
    "dots-scribe": "reference_backends.dots_scribe",  # dots.scribe-mini (HF qwen3_asr + upstream decode)
    "rumble2":    "reference_backends.rumble2",  # #602 Reson8/Rumble-2-Flash (HF qwen3_asr)
    "nemotron3-diar": "reference_backends.nemotron3_diar",  # #466 Nemotron-3-Diarization
    # X-ASR (#436): icefall streaming Zipformer2 transducer, driven chunk by chunk
    # like sherpa-onnx. Needs XASR_ICEFALL_DIR (icefall zipformer/ sources).
    "xasr":       "reference_backends.xasr",
    "tinyasr":    "reference_backends.tinyasr",  # packed TinyASR Rust full-context segment
    "higgs-stt":  "reference_backends.higgs_stt",
    "voxtral":    "reference_backends.voxtral",
    "voxtral4b":  "reference_backends.voxtral4b",
    "granite":    "reference_backends.granite",
    "granite-4.1": "reference_backends.granite",
    # granite-speech 4.1-2b NAR: non-autoregressive variant. Custom
    # modeling code in the HF snapshot — needs trust_remote_code=True.
    "granite-nle": "reference_backends.granite_nle",
    # Encoder-decoder (NeMo + Cohere) reference backends. These capture
    # encoder activations via forward hooks and run generate() for a
    # greedy transcript check — no per-token logits, because the decoder
    # autoregresses with a KV cache that doesn't have a clean "per-step
    # logits" entry point the way the speech-LLMs do.
    "cohere":     "reference_backends.cohere",
    "cohere_v2":  "reference_backends.cohere_v2",  # Cohere Transcribe 2 / Nano (independent torch reference)
    # Tiron (#295): Whisper large-v3 + inline <|speakerN|> markers. Dumps mel +
    # encoder_output (structural parity) and the CONSTRAINED-GRAMMAR decoded
    # transcript (the acceptance target — see reference_backends/tiron.py). The
    # audio arg is a real multi-speaker clip.
    "tiron":      "reference_backends.tiron",
    "parakeet":   "reference_backends.parakeet",
    # transformers-format ParakeetForTDT (#454: moondream parakeet-ultra / -redux);
    # same stage names as the NeMo "parakeet" dumper.
    "parakeet-hf": "reference_backends.parakeet_hf",
    "phonon2":    "reference_backends.parakeet_hf",  # #481, independent upstream container reader
    # Supertonic-3 (#434): ONNX-only distribution — the reference IS the
    # onnxruntime pipeline (standalone script; run it directly, not via this
    # dispatcher). Kept here for discoverability.
    "supertonic-tts": "reference_backends.supertonic_tts",
    # WeSpeaker ResNet34-LM speaker embedder (#324). model_dir is a snapshot of
    # Wespeaker/wespeaker-voxceleb-resnet34-LM (containing `avg_model`), or the
    # checkpoint path itself. Needs the upstream package importable — either
    # pip-installed or via WESPEAKER_REPO=<checkout>.
    "wespeaker":  "reference_backends.wespeaker",
    # GigaAM-v3 (ai-sage/GigaAM-v3): rotary Conformer + CTC or RNN-T head.
    # model_dir is a LOCAL snapshot of one revision (ctc / rnnt / e2e_ctc /
    # e2e_rnnt), or the repo id plus GIGAAM_REVISION=<rev>. Loaded with
    # trust_remote_code — modeling_gigaam.py is the driving inference code.
    "gigaam":     "reference_backends.gigaam",
    # Parakeet-TDT MAES beam decoding. Same model as "parakeet" but captures
    # transducer component intermediates (prediction net, joint net) plus
    # full MAES decode output. Config via MAES_BEAM_SIZE / MAES_NUM_STEPS /
    # MAES_GAMMA / MAES_BETA env vars (defaults: 4 / 2 / 2.3 / 2).
    "parakeet-maes": "reference_backends.parakeet_maes",
    # NeMo Canary (FastConformer + Transformer decoder). model_dir may be
    # the HF id "nvidia/canary-1b-v2" or a local .nemo path. The C++ diff
    # branch ("canary") compares mel_spectrogram + encoder_output; the
    # per-layer captures listed in DEFAULT_STAGES are diagnostic-only.
    "canary":     "reference_backends.canary",
    "canary-qwen": "reference_backends.canary_qwen",
    "gemma4":     "reference_backends.gemma4",
    # Qwen3-TTS-12Hz Base. The audio arg is the voice-clone reference WAV
    # (16 kHz mono); synth text + ref text come from env vars. See
    # reference_backends/qwen3_tts.py for the full prompt contract.
    "qwen3-tts":  "reference_backends.qwen3_tts",
    # Qwen3-TTS-Tokenizer-12Hz codec decoder only (codes → PCM).
    # model_dir = the Tokenizer-12Hz HF snapshot; audio arg is unused.
    "qwen3-tts-codec": "reference_backends.qwen3_tts_codec",
    # Qwen3-TTS ECAPA speaker encoder only.
    # model_dir = the talker HF snapshot (contains speaker_encoder.*).
    "qwen3-tts-spk":   "reference_backends.qwen3_tts_spk",
    # Qwen3-TTS-Tokenizer-12Hz codec ENCODER (audio → codes).
    # model_dir = the Tokenizer-12Hz HF snapshot. audio is unused.
    "qwen3-tts-cenc":  "reference_backends.qwen3_tts_cenc",
    # OmniVoice: k2-fsa/OmniVoice — Qwen3 + masked iterative TTS.
    # model_dir = k2-fsa/OmniVoice (HF id) or local snapshot.
    # audio arg is unused (TTS). Text from OMNIVOICE_SYN_TEXT env.
    "omnivoice":  "reference_backends.omnivoice",
    # VibeVoice-ASR 7B: two σ-VAE encoders + connectors + Qwen2 decoder.
    # NOTE: audio must be 16 kHz on entry (shared loader); the backend
    # resamples to 24 kHz internally.
    "vibevoice":  "reference_backends.vibevoice",
    # KugelAudio-0-Open TTS (Qwen2.5-7B + diffusion + acoustic VAE).
    # model_dir = kugelaudio/kugelaudio-0-open (HF id) or local snapshot.
    # audio arg is unused (TTS). Text from KUGELAUDIO_TEXT env.
    "kugelaudio": "reference_backends.kugelaudio",
    # MiMo-Audio-Tokenizer encoder (PCM → 8-channel RVQ codes).
    # model_dir = the MiMo-Audio-Tokenizer HF snapshot. 16 kHz mono PCM is
    # resampled to 24 kHz internally.
    "mimo-tokenizer": "reference_backends.mimo_tokenizer",
    # MiMo-V2.5-ASR LM-half: input_local_transformer + 36L Qwen2 LLM.
    # model_dir = the MiMo-V2.5-ASR HF snapshot. The audio-tokenizer path
    # is read from MIMO_TOKENIZER_DIR (or auto-derived from a sibling dir).
    "mimo-asr":   "reference_backends.mimo_asr",
    # ARK-ASR-3B: Whisper-RoPE encoder + MLP adapter + Qwen2.5-3B decoder.
    "arkasr":     "reference_backends.arkasr",
    "ark-asr":    "reference_backends.arkasr",
    # Kokoro / StyleTTS2 (iSTFTNet). Text-driven; the audio arg is a
    # placeholder. Phonemes + voice come from KOKORO_PHONEMES / KOKORO_VOICE
    # env vars (see reference_backends/kokoro.py for the full list).
    "kokoro":     "reference_backends.kokoro",
    # Orpheus-3B SNAC 24 kHz codec decoder only (codes → PCM).
    # model_dir = hubertsiuzdak/snac_24khz HF snapshot; audio arg is unused.
    # Driven by ORPHEUS_SNAC_T_SUPER (default 4) + ORPHEUS_SNAC_CODE
    # (default 0); see reference_backends/orpheus_snac.py.
    "orpheus":    "reference_backends.orpheus_snac",
    # Orpheus talker (Llama-3.2-3B-FT): greedy codec-token stream for the
    # AR-decode diff (§176b bucket). model_dir = the talker LM HF snapshot
    # (e.g. unsloth/orpheus-3b-0.1-ft); audio arg unused. Driven by
    # ORPHEUS_TEXT / ORPHEUS_SPEAKER; see reference_backends/orpheus_talker.py.
    "orpheus-talker": "reference_backends.orpheus_talker",
    # Chatterbox TTS: T3 (Llama AR) → S3Gen (CFM) → HiFTGenerator.
    # model_dir = ResembleAI/chatterbox snapshot (or local with
    # t3_cfg.safetensors + s3gen.safetensors + ve.safetensors + conds.pt).
    # audio arg is a reference voice WAV for cloning (16 kHz); when conds.pt
    # exists the built-in voice is used and audio is ignored.
    "chatterbox": "reference_backends.chatterbox",
    # IndexTTS-1.5: GPT-2 AR → BigVGAN vocoder. Text from INDEXTTS_TEXT env.
    "indextts":   "reference_backends.indextts",
    # Chatterbox Turbo (GPT-2 T3 + meanflow S3Gen). Per-layer encoder
    # dumps for element-wise conformer attention validation.
    "chatterbox_turbo": "reference_backends.chatterbox_turbo",
    # CLD3 text-LID. Text input rides in LID_TEXT (or CLD3_TEXT) env;
    # audio arg unused. model_dir = the cld3-f32.gguf the converter
    # writes (or a directory containing it). Cross-checks against the
    # pycld3 oracle and refuses to dump on argmax mismatch.
    "lid-cld3":   "reference_backends.lid_cld3",
    # GlotLID V3 (cis-lmu/glotlid, Apache-2.0): fastText supervised LID
    # over 2102 ISO 639-3 + script labels. Text-only; audio arg ignored.
    # Input text comes from GLOTLID_TEXT env var. Same backend module
    # serves Facebook LID-176 via --backend lid-fasttext176 (model_dir
    # points at the lid.176.bin directory).
    "lid-glotlid":     "reference_backends.lid_glotlid",
    "lid-fasttext176": "reference_backends.lid_glotlid",
    # TitaNet-Large speaker verification. model_dir = HF id or local .nemo.
    # Audio arg is a single speaker utterance (16 kHz mono).
    "titanet":         "reference_backends.titanet",
    # Moonshine (UsefulSensors tiny/base). model_dir = usefulsensors/moonshine-tiny
    # or usefulsensors/moonshine-base (or a local snapshot). Audio arg is a 16 kHz
    # mono WAV. Captures encoder_output (T_enc, hidden_dim) matching moonshine_encode().
    # transformers *ForCTC checkpoints (Wav2Vec2 / Hubert / Data2VecAudio, and the
    # omniASR-CTC Wav2Vec2ForCTC conversions). Captures ctc_logits (T, V), the
    # grid wav2vec2_compute_logits() / omniasr_transcribe_with_logits() return.
    "wav2vec2":        "reference_backends.wav2vec2",
    "hubert":          "reference_backends.wav2vec2",
    "data2vec":        "reference_backends.wav2vec2",
    "omniasr":         "reference_backends.hf_ctc",
    # NeMo FastConformer CTC (stt_en_fastconformer_ctc_large): mel, pre-encode,
    # per-layer, encoder_output and the CTC log-prob grid (canary_ctc runtime).
    "fastconformer-ctc": "reference_backends.fastconformer_ctc",
    "moonshine":       "reference_backends.moonshine",
    # Hikari (sbintuitions/hikari-medium) simultaneous S2TT: replays the
    # upstream server's per-80ms policy; HIKARI_SRC = hikari repo src/.
    "hikari":          "reference_backends.hikari",
    "moonshine-base":  "reference_backends.moonshine",
    # Moonshine-Streaming (ONNX variant from usefulsensors/moonshine).
    # model_dir = root of the cloned repo (onnx/tiny/{preprocess,encode}.onnx).
    # Captures encoder_output (T, 288) matching moonshine_encode() streaming path.
    "moonshine-streaming": "reference_backends.moonshine_streaming",
    "moonshine-onnx": "reference_backends.moonshine_onnx",
    # GLM-ASR (GGUF-direct, no PyTorch). model_dir = path to an F32 GLM-ASR GGUF
    # (e.g. cstr/glm-asr-nano-GGUF / glm-asr-nano.gguf) or a directory containing
    # it. Captures mel_spectrogram (128, T_mel) and encoder_output (T_proj, 2048).
    "glm-asr": "reference_backends.glm_asr",
    # FireRedASR-AED. model_dir = "FireRedTeam/FireRedASR2-AED" (HF id) or a local
    # directory containing model.pth.tar + cmvn.ark. Requires `fireredasr` and
    # `kaldi_native_fbank`. Captures mel_spectrogram (T, 80) Kaldi fbank+CMVN
    # and encoder_output (T_enc, 1280) Conformer encoder.
    "firered-asr": "reference_backends.firered_asr",
    # FunAudioLLM/Fun-ASR-Nano-2512 (and MLT variant): SenseVoiceEncoderSmall
    # (70 SANM blocks @ 512-dim) + Transformer adaptor as ctc_decoder (5 blocks)
    # + CTC head (8749-vocab multilingual). CTC path only — the Qwen3-0.6B
    # LLM-decoder half is left to a follow-on backend. model_dir = HF id
    # "FunAudioLLM/Fun-ASR-Nano-2512" / "FunAudioLLM/Fun-ASR-MLT-Nano-2512"
    # or a local snapshot. Requires `funasr` 1.3.1+.
    "funasr":     "reference_backends.funasr",
    # SenseVoiceSmall: multi-task encoder-only ASR (transcript + LID +
    # emotion + audio-event via CTC head). Same SANM encoder as Fun-ASR
    # but no LLM half. model_dir = FunAudioLLM/SenseVoiceSmall HF snapshot.
    "sensevoice": "reference_backends.sensevoice",
    # FunASR Paraformer-zh: NAR encoder-decoder (50 SANM blocks + CIF
    # predictor + 16 decoder blocks). model_dir = funasr/paraformer-zh
    # HF snapshot or local dir with model.pt + config.yaml + tokens.json.
    "paraformer": "reference_backends.paraformer",
    # VoxCPM2 TTS: diffusion AR TTS with 4 transformer sub-networks.
    # model_dir = openbmb/VoxCPM2 HF snapshot. Audio arg = reference WAV
    # for voice cloning (optional). Synth text from VOXCPM2_SYN_TEXT env.
    "voxcpm2-tts": "reference_backends.voxcpm2_tts",
    # AudioVAE-only 16 kHz -> 48 kHz S2S upscaler. Mirrors the official
    # VoxCPM2 encode padding/layout and audio_vae decode round trip.
    "voxcpm2-vae": "reference_backends.voxcpm2_vae",
    # CosyVoice3 TTS — Phase 3b: single-DiT-block stages only (flow
    # model is the only thing wired through extract_stage so far).
    # model_dir = FunAudioLLM/Fun-CosyVoice3-0.5B-2512 HF snapshot.
    # Audio arg is unused (the per-block test vector is seeded random).
    "cosyvoice3-tts": "reference_backends.cosyvoice3_tts",
    # FireRedTTS3 (#377): Qwen3-1.7B LLM + PatchEncoder + DiT flow head
    # over continuous RedAE latents. Runs the full upstream pipeline on
    # CPU (Kaggle-only: ~13 GB of fp32 weights).
    "fireredtts3": "reference_backends.fireredtts3_tts",
    # F5-TTS v1 Base: DiT-based flow-matching TTS with Vocos vocoder.
    # model_dir = /mnt/storage/f5-tts (containing F5TTS_v1_Base/ + vocos/).
    # Audio arg is a reference voice WAV for cloning (16 kHz); synth text
    # from F5_TTS_SYN_TEXT env var (default "Hello world.").
    "f5-tts":     "reference_backends.f5_tts",
    # Parler TTS: T5 encoder + MusicGen decoder + DAC 44 kHz.
    # model_dir = parler-tts/parler-tts-mini-v1.1 HF snapshot.
    # Audio arg unused (text-driven). Text from PARLER_TEXT / PARLER_DESC
    # env vars. See reference_backends/parler_tts.py for the full list.
    "parler-tts": "reference_backends.parler_tts",
    # MOSS-Audio-4B-Instruct: Whisper encoder + DeepStack 3-tap adapter +
    # Qwen3-4B LM. First audio-understanding (not just ASR) backend.
    # model_dir = OpenMOSS-Team/MOSS-Audio-4B-Instruct HF snapshot or local
    # dir. GitHub source (modeling code) expected at ref/moss_audio/github/
    # or via MOSS_AUDIO_GITHUB env. Prompt from MOSS_AUDIO_PROMPT env.
    "moss-audio":  "reference_backends.moss_audio",
    # MOSS-Transcribe-preview-2B: Qwen3-Omni audio encoder + GatedMLP adapter +
    # Qwen3-1.7B LM. Ships modeling+processing code (no GitHub clone needed).
    # model_dir = OpenMOSS-Team/MOSS-Transcribe-preview-2B HF id or local dir.
    "moss-transcribe": "reference_backends.moss_transcribe",
    # Jais-ASR (#614): Qwen3-Omni audio tower + projector + K2-Horizon LM, via
    # the checkpoint's own trust_remote_code processor / generate().
    "jais-asr": "reference_backends.jais_asr",
    # Hojo-ASR-Multi-V1: Qwen3-Omni audio tower + 2-block WeNet Conformer
    # adapter + Qwen3-4B LM. Drives the upstream `hojo-asr` PyPI package
    # (pip install hojo-asr) rather than re-implementing the forward pass.
    # model_dir = HojoAI/Hojo-ASR-Multi-V1 HF id or local snapshot.
    "hojo-asr": "reference_backends.hojo_asr",
    # TADA-3B-ML TTS: Llama-3.2-3B + per-token flow matching + TADA codec.
    # model_dir = HumeAI/tada-3b-ml HF id or local snapshot.
    # Audio arg is unused (text-driven). Text from TADA_SYN_TEXT env var.
    "tada-tts":   "reference_backends.tada_tts",
    # TADA encoder: Aligner + WavEncoder + LocalAttentionEncoder → voice reference.
    # model_dir = HumeAI/tada-codec or local path. Audio arg is the reference audio.
    # Text from TADA_ENCODER_TEXT, language from TADA_ENCODER_LANG env vars.
    "tada-encoder": "reference_backends.tada_encoder",
    # Zyphra/Zonos-v0.1-transformer: GPT-style AR TTS with 9-codebook DAC.
    # model_dir = Zyphra/Zonos-v0.1-transformer HF id or local snapshot.
    # Audio arg is unused (text-driven). Text + seed from env vars:
    #   ZONOS_TTS_TEXT (default "Hello world.")
    #   ZONOS_TTS_SEED (default 42)
    #   ZONOS_TTS_MAX_TOKENS (default 200)
    #   ZONOS_TTS_LANGUAGE (default "en-us")
    # Stages: conditioning_prefix, phoneme_ids, prefill_logits, output_codes.
    "zonos-tts":  "reference_backends.zonos_tts_reference",
    # LiquidAI LFM2.5-Audio-1.5B-JP: FastConformer encoder + LFM2 hybrid
    # conv+attention backbone + depthformer. ASR+TTS in one model.
    # model_dir = LiquidAI/LFM2.5-Audio-1.5B-JP HF id or local snapshot.
    # Prompt from LFM2_PROMPT env var (default "Perform ASR in japanese.").
    "lfm2-audio": "reference_backends.lfm2_audio",
    # LiquidAI LFM3-Audio-2B (#743): Conv2d downsampler + 17L LFM2 encoder +
    # projector + 24L LFM3 backbone, via the checkpoint's own trust_remote_code
    # model/processor and the model card's ASR generate() recipe (float32, eager).
    # model_dir = LiquidAI/LFM3-Audio-2B (revision pinned in the module, override
    # with LFM3_AUDIO_REVISION) or a local snapshot. --system-prompt sets the
    # system turn (default "Perform ASR in English."). Needs transformers>=5.20.2.
    "lfm3-audio": "reference_backends.lfm3_audio",
    "lfm3-omni": "reference_backends.lfm3_omni",
    # LFM3-Audio / LFM3-Omni speech output (#743 TTS): the card's TTS recipe with greedy speech codes,
    # MaskGIT reveal orders recorded, LiquidCodec decode stages. Text-only input (LFM3_TTS_TEXT /
    # _LANGUAGE / _VOICE env vars; LFM3_TTS_CODES = codec only). See reference_backends/lfm3_tts.py.
    "lfm3-tts": "reference_backends.lfm3_tts",
    # Pokka TTS (bgub/pokka, Mini / flagship): the Pokka pocket-tts fork's FlowLMModel (Prefix-LM
    # backbone + 1-step LSD flow head, strict-loaded from the checkpoint yaml) driven like the Rust
    # runtime's stream loop, per-frame noise recorded, pokka Vocos offline decode. Text-only input
    # (POKKA_TEXT / _VOICE / _SEED / _TEMP env vars). See reference_backends/pokka.py.
    "pokka": "reference_backends.pokka",
    # Nemotron-3.5-ASR-Streaming: Cache-Aware FastConformer + RNN-T.
    # model_dir = nvidia/nemotron-3.5-asr-streaming-0.6b HF id or local .nemo.
    # Captures mel, pre-encode, and full encoder output for diff regression.
    "nemotron":   "reference_backends.nemotron",
    # gpt-omni/mini-omni2: Whisper-small encoder + SwiGLU adapter +
    # Qwen2-0.5B LLM. Custom litgpt framework (not HF). model_dir = cloned
    # repo with lit_model.pth + small.pt + model_config.yaml. Needs the
    # litgpt package on sys.path (set MINI_OMNI2_REPO or put it in model_dir).
    "mini-omni2": "reference_backends.mini_omni2",
    # Irodori-TTS (Aratako/Irodori-TTS-500M-v3): RF-DiT flow matching TTS.
    # model_dir = HF id or local .safetensors. Audio arg is unused (TTS).
    # Text from IRODORI_TEST_TEXT env (default "こんにちは、世界。").
    # Captures text_state, cond_embed, dit_block_0, v_pred_step0.
    "irodori-tts": "reference_backends.irodori_tts",
    # kyutai/stt-1b-en_fr and kyutai/stt-2.6b-en.
    # Captures: pcm_24k, seanet_output, enc_tfm_output, downsampled,
    # rvq_codes, lm_frame0_logits, generated_text.
    # Requires: safetensors sentencepiece scipy moshi
    "kyutai-stt":  "reference_backends.kyutai_stt",
    # mistralai/Voxtral-4B-TTS-2603. Three-component TTS:
    # Ministral-3B AR + 3L FM transformer + codec decoder → 24 kHz PCM.
    # Text from VOXTRAL_TTS_TEXT env, voice from VOXTRAL_TTS_VOICE env.
    "voxtral-tts": "reference_backends.voxtral_tts",
    # MOSS-Transcribe-Diarize: Whisper-Medium encoder + VQAdaptor + Qwen3-0.6B.
    # Joint ASR + diarization + timestamps. model_dir = OpenMOSS-Team/MOSS-Transcribe-Diarize.
    "moss-diarize": "reference_backends.moss_diarize",
    # HTDemucs (Meta Demucs v4): hybrid transformer source separation.
    # 4-stem (drums, bass, other, vocals). model_dir = pretrained name
    # ("htdemucs", "htdemucs_ft") or local checkpoint. Audio arg = mixed
    # music WAV (any sample rate; resampled to 44100 Hz stereo internally).
    "htdemucs":    "reference_backends.htdemucs",
    # Mel-Band RoFormer (§248): frequency-band source separation, vocal/
    # instrumental. model_dir = a directory (or .ckpt path) holding the
    # checkpoint AND its YAML config — the band layout (num_bands / n_fft /
    # hop) is not recoverable from the weights alone. Audio arg = mixed music
    # WAV (any rate; resampled to the config's rate, stereo, internally).
    "mel-band-roformer": "reference_backends.mel_band_roformer",
    # HiDolen V2.5 shared-decoder four-stem model; use its pinned original blueprint.
    "mini-bs-roformer": "reference_backends.mini_bs_roformer",
    "voice-isolator": "reference_backends.voice_isolator",
    # MT-Sidon (#675): multi-speaker separation. model_dir = release directory;
    # MT_SIDON_SRC = src of github.com/sarulab-speech/Sidon, MT_SIDON_DIARIZER =
    # Nemotron-3-Diarization.nemo. Audio arg = a conversation.
    "mtsidon": "reference_backends.mt_sidon",
    # MioCodec v2 (§249): neural audio codec. model_dir = HF repo ID
    # ("Aratako/MioCodec-25Hz-44.1kHz-v2") or local snapshot dir.
    # Audio arg = mono WAV at 44100 Hz. Captures decode path intermediates
    # (FSQ→prenet→decoder→upsampler→ISTFT) for per-stage parity testing.
    "miocodec": "reference_backends.miocodec",
    # CREPE (Kim et al. 2018, MIT) monophonic F0 / pitch. NOT ASR and NOT TTS —
    # it emits a 360-bin pitch activation per 10 ms frame. `model_dir` is the
    # CAPACITY, not a directory: pass "tiny" or "full" (weights ship inside the
    # torchcrepe package). Audio arg = any 16 kHz mono WAV.
    # ⚠️ Only the raw activation is dumped: torchcrepe.convert.bins_to_cents
    # dithers, so any decoded Hz would be non-deterministic.
    "crepe": "reference_backends.crepe",
    # TabCNN (Wiggins & Kim 2019) guitar tablature: six per-string softmaxes
    # over 21 fret classes per frame. `model_dir` is the CHECKPOINT FILE from
    # the EGSet12 Zenodo record (CC BY 4.0); the reference implementation is
    # amt-tools (MIT), `pip install amt-tools`.
    # ⚠️ The model's own `frontend` is an EMPTY Sequential — the CQT lives
    # outside it — so this dumper emits `audio` and `cqt_db` too. Diff from the
    # waveform, not from replayed features, or the front end is never tested
    # (the BTC/piano blind spot).
    "tabcnn": "reference_backends.tabcnn",
    # Basic Pitch (Spotify, ICASSP 2022, Apache-2.0, §250): polyphonic,
    # instrument-agnostic audio → note events. `model_dir` is the ONNX FILE
    # (nmp.onnx), which ships inside the basic-pitch package/repo at
    # basic_pitch/saved_models/icassp_2022/. Runs on onnxruntime — do NOT
    # install tensorflow for this. Audio arg = any file librosa can read; it is
    # loaded at 22050 Hz mono.
    # ⚠️ The CQT lives INSIDE the ONNX, so this dumper exposes the graph's own
    # intermediate tensors (cqt_magnitude, normalized_log, harmonic_stack) as
    # extra outputs and emits `audio_window0` too. Diff from the waveform, not
    # from replayed features — the front end is most of this model.
    "basic_pitch": "reference_backends.basic_pitch",
}

DEFAULT_STAGES_BY_BACKEND: Dict[str, List[str]] = {}  # populated at import


# ---------------------------------------------------------------------------
# Shared WAV loader (stdlib only, no torchaudio / librosa)
# ---------------------------------------------------------------------------

def load_audio_16k_mono(path: Path) -> np.ndarray:
    """Load 16 kHz mono PCM audio into a float32 numpy array in [-1, 1].

    Accepts any 16-bit PCM WAV at 16 kHz. Multi-channel input is averaged
    to mono. Raises SystemExit with a clear message for unsupported inputs.
    """
    with wave.open(str(path), "rb") as w:
        sr     = w.getframerate()
        nchan  = w.getnchannels()
        sampw  = w.getsampwidth()
        nframe = w.getnframes()
        raw    = w.readframes(nframe)
    if sampw != 2:
        raise SystemExit(f"{path}: only 16-bit PCM supported, got {sampw*8}-bit. "
                         f"Pre-convert with: ffmpeg -i in.X -ar 16000 -ac 1 -c:a pcm_s16le out.wav")
    if sr != 16000:
        raise SystemExit(f"{path}: expected 16 kHz, got {sr} Hz. "
                         f"Pre-convert with: ffmpeg -i in.X -ar 16000 -ac 1 -c:a pcm_s16le out.wav")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if nchan > 1:
        pcm = pcm.reshape(-1, nchan).mean(axis=1)
    return np.ascontiguousarray(pcm)


# ---------------------------------------------------------------------------
# GGUF writer — ONE tensor archive per dump
# ---------------------------------------------------------------------------

# Backends that take no input audio (--audio optional).
TEXT_ONLY_BACKENDS = {"dia", "lfm3-tts", "pokka"}


def _to_contig_f32(arr: np.ndarray) -> np.ndarray:
    """Squeeze sentinel axes that GGUF's max-4D tensor limit can't accept,
    convert to float32, and make it C-contiguous."""
    if not np.issubdtype(arr.dtype, np.floating) and not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"unsupported ndarray dtype: {arr.dtype}")
    a = arr
    # GGUF tensors are up to 4D. If the caller captured a 5D or 6D tensor
    # (rare — happens for some multi-head layouts), squeeze unit axes first.
    while a.ndim > 4:
        # Squeeze the LEFTMOST unit axis we can find.
        squeezable = [i for i in range(a.ndim) if a.shape[i] == 1]
        if not squeezable:
            raise ValueError(f"tensor has {a.ndim} dims and no unit axes to squeeze: {a.shape}")
        a = np.squeeze(a, axis=squeezable[0])
    if a.dtype != np.float32 and a.dtype != np.int32:
        a = a.astype(np.float32)
    if not a.flags["C_CONTIGUOUS"]:
        a = np.ascontiguousarray(a)
    return a


def write_gguf_archive(captures: Dict[str, np.ndarray],
                       meta: Dict[str, Any],
                       output_path: Path) -> None:
    """Serialize a dict of captured activations to a GGUF tensor archive.

    The resulting file is loadable via core_gguf::load_weights on the C++
    side, which returns a `WeightLoad` whose `tensors` map is keyed by the
    names used here. Scalar metadata (backend name, model path, audio
    path, generated text) is stored as GGUF key/value pairs in the header.
    """
    try:
        import gguf
    except ImportError as e:
        raise SystemExit(
            "gguf Python package not found. Install with:  pip install gguf\n"
            "(it ships with llama.cpp and ggml; installs quickly).") from e

    output_path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(output_path), arch="crispasr.reference")
    w.add_description("CrispASR reference activation dump")

    # Metadata
    for k, v in meta.items():
        if isinstance(v, bool):
            w.add_bool(f"crispasr.ref.{k}", v)
        elif isinstance(v, int):
            w.add_int32(f"crispasr.ref.{k}", v)
        elif isinstance(v, float):
            w.add_float32(f"crispasr.ref.{k}", v)
        elif isinstance(v, str):
            w.add_string(f"crispasr.ref.{k}", v)
        # silently skip other types

    # Tensors. GGUF orders them as the caller adds them.
    for name, arr in sorted(captures.items()):
        a = _to_contig_f32(arr)
        w.add_tensor(name, a)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def _resolve_backend(name: str):
    if name not in REGISTERED_BACKENDS:
        raise SystemExit(
            f"unknown backend '{name}'. Available: {sorted(REGISTERED_BACKENDS)}")
    module_name = REGISTERED_BACKENDS[name]
    # tools/ is on sys.path because we run dump_reference.py from that dir,
    # OR the caller has added it. Fall back to importing via relative package.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        mod = importlib.import_module(module_name)
    except ImportError as e:
        raise SystemExit(
            f"failed to import backend module '{module_name}': {e}\n"
            f"Make sure tools/{module_name.replace('.', '/')}.py exists.")
    return mod


def main() -> None:
    p = argparse.ArgumentParser(
        description="CrispASR unified reference activation dumper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--backend", help="backend name (see --list-backends)")
    p.add_argument("--model-dir", type=Path, help="HF model directory")
    p.add_argument("--audio", type=Path, help="input WAV (16 kHz mono)")
    p.add_argument("--output", type=Path, help="output GGUF archive path")
    p.add_argument("--stages", default="",
                   help="comma-separated stage names to capture; empty = backend default")
    p.add_argument("--max-new-tokens", type=int, default=20,
                   help="number of tokens to greedy-decode for logits capture")
    p.add_argument("--system-prompt", default=None,
                   help="system prompt for chat-style ASR backends whose dump() accepts "
                        "system_prompt (e.g. lfm3-audio: 'Perform ASR in German.')")
    p.add_argument("--list-backends", action="store_true",
                   help="print available backends and exit")
    args = p.parse_args()

    if args.list_backends:
        print("Available backends:")
        for name, mod_path in sorted(REGISTERED_BACKENDS.items()):
            print(f"  {name:10s}  -> tools/{mod_path.replace('.', '/')}.py")
        return

    text_only = args.backend in TEXT_ONLY_BACKENDS
    if not (args.backend and args.model_dir and args.output) or (not text_only and not args.audio):
        p.error("--backend, --model-dir and --output are required; "
                "--audio is also required except for text-only "
                f"{sorted(TEXT_ONLY_BACKENDS)} (unless --list-backends is set)")

    mod = _resolve_backend(args.backend)

    # Resolve stage list
    default_stages = getattr(mod, "DEFAULT_STAGES", [])
    if args.stages:
        stages = set(s.strip() for s in args.stages.split(",") if s.strip())
    else:
        stages = set(default_stages)
    if not stages:
        raise SystemExit(f"no stages to capture (backend '{args.backend}' "
                         f"has empty DEFAULT_STAGES and --stages is empty)")

    # Load audio
    if text_only:
        audio = np.empty(0, dtype=np.float32)
        print(f"Text-only {args.backend} input; audio is unused.")
    else:
        print(f"Loading audio: {args.audio}")
        audio = load_audio_16k_mono(args.audio)
        print(f"  samples: {len(audio)}  ({len(audio)/16000:.2f} s)")

    # Run backend dump
    print(f"Running {args.backend} reference forward pass ...")
    extra_kwargs = {}
    if args.system_prompt is not None:
        import inspect
        if "system_prompt" not in inspect.signature(mod.dump).parameters:
            raise SystemExit(f"backend '{args.backend}' does not take --system-prompt")
        extra_kwargs["system_prompt"] = args.system_prompt
    captures = mod.dump(
        model_dir=args.model_dir,
        audio=audio,
        stages=stages,
        max_new_tokens=args.max_new_tokens,
        **extra_kwargs,
    )

    # Captures are owned copies (reference_backends/_safe_capture.py); list any
    # whose source tensor changed after capture — each would have been a
    # corrupted reference under the old view-returning .numpy() — and record
    # the verdict in the archive's metadata.
    from reference_backends import _safe_capture
    alias_hits = _safe_capture.report()
    alias_note = "none" if not alias_hits else "; ".join(f"{w} x{n}" for w, (n, _) in alias_hits)

    # Always include raw audio so C++ tests can feed it in without
    # re-reading the WAV.
    if "raw_audio" in stages:
        captures.setdefault("raw_audio", audio.astype(np.float32))

    print(f"Captured {len(captures)} tensors:")
    for name in sorted(captures):
        a = captures[name]
        if isinstance(a, str):
            # String-typed captures (e.g. granite/cohere generated_text)
            # move into metadata below — skip them in the tensor listing.
            preview = a if len(a) <= 60 else a[:57] + "..."
            print(f"  {name:28s}  str        {preview!r}")
            continue
        print(f"  {name:28s}  {tuple(a.shape)}  {a.dtype}")

    # Serialize
    meta = {
        "aliasing_after_capture": alias_note,
        "backend":  args.backend,
        "model_dir": str(args.model_dir.resolve()),
        "audio":    str(args.audio.resolve()) if args.audio else "",
        "n_samples": int(len(audio)),
        "sample_rate": 0 if text_only else 16000,
        "generated_text": str(captures.pop("generated_text", "")) if "generated_text" in captures else "",
    }
    if args.backend == "tinyasr":
        # Published traces identify the exact pack by digest and keep paths portable.
        meta["model_dir"] = args.model_dir.name
        meta["audio"] = args.audio.name
    # Any other str-typed captures get routed into metadata too so the
    # C++ diff harness can read them via the GGUF kv table without
    # tripping `_to_contig_f32`'s "must be numeric ndarray" check.
    for name in list(captures.keys()):
        if isinstance(captures[name], str):
            meta[name] = captures.pop(name)
    # Pass through env-configurable prompt/text/voice metadata so diff
    # harnesses on the C++ side can replay the exact synthesis context.
    for env_key in ("QWEN3_TTS_SYN_TEXT", "QWEN3_TTS_REF_TEXT", "QWEN3_TTS_LANG", "QWEN3_TTS_VOICE",
                    "KOKORO_PHONEMES", "KOKORO_VOICE", "KOKORO_SEED", "CHATTERBOX_SYN_TEXT",
                    "CHATTERBOX_LANG",
                    "CHATTERBOX_SEED",
                    "FIREREDTTS3_SYN_TEXT", "FIREREDTTS3_PROMPT_TEXT", "FIREREDTTS3_LANG",
                    "FIREREDTTS3_SEED",
                    "CHATTERBOX_DEVICE",
                    "VOXCPM2_SYN_TEXT", "VOXCPM2_USE_REF",
                    "F5_TTS_SYN_TEXT", "F5_TTS_REF_TEXT", "F5_TTS_SEED",
                    "F5_TTS_STEPS", "F5_TTS_CFG", "F5_TTS_SWAY",
                    "LID_TEXT", "CLD3_TEXT", "LFM2_PROMPT"):
        val = os.environ.get(env_key)
        if val is not None:
            meta[env_key.lower()] = val
    write_gguf_archive(captures, meta, args.output)
    print(f"Wrote GGUF archive: {args.output}  "
          f"({args.output.stat().st_size/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
