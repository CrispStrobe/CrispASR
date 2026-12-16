"""Reference stages of the ORIGINAL MT-Sidon Python blueprint (#675).

Upstream code: github.com/sarulab-speech/Sidon (MIT), module sidon.mtsidon,
imported unchanged from ``MT_SIDON_SRC`` (the repo's ``src`` directory) when it
is not installed. ``model_dir`` is the release directory (model.safetensors +
config.json); the diarizer comes from ``MT_SIDON_DIARIZER`` (a .nemo file) or the
release directory, else the hub.

One pass over at most 120 s, the steps of infer.separate_window. Stages, for K
detected speakers over T 20 ms frames:
  input_24k      (N,)       prepared mixture: mono, peak 0.9, 24 kHz
  input_16k      (N16,)     the waveform both front ends see
  features       (T, 160)   w2v-BERT input features
  diar_probs     (t10, 8)   Nemotron-3-Diarization, one pass, 10 ms
  target         (K, T)     activity of each restored speaker
  background     (K, T)     maximum over the other channels
  latents<k>     (T, 32)    standardized latents, k from 1
  wave<k>        (N,)       24 kHz track
  silence        (32,)      infer.silence_latent
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_STAGES = ["input_24k", "input_16k", "features", "diar_probs", "target", "background", "latents", "waves",
                  "silence"]


def load(model_dir):
    src = os.environ.get("MT_SIDON_SRC")
    if src:
        sys.path.insert(0, src)
    from sidon.mtsidon.release import load_model

    return load_model(Path(model_dir), "cpu", os.environ.get("MT_SIDON_DIARIZER") or None)


def dump_24k(model, wave, stages=None) -> dict:
    """Every stage of one run over a prepared 24 kHz mono tensor [N]."""
    import torch
    import torchaudio
    from sidon.model.mtsidon.speaker_kernel import detected_activity
    from sidon.mtsidon import infer

    out: dict = {}
    stages = set(stages or DEFAULT_STAGES)

    def keep(name, value, stage=None):
        if (stage or name) in stages:
            out[name] = value.detach().float().cpu().contiguous().numpy().copy()

    with torch.inference_mode():
        row, lengths, inputs, output_lengths = infer._features(model, wave)
        frames = int(inputs["attention_mask"].sum())
        keep("input_24k", wave)
        keep("input_16k", torchaudio.transforms.Resample(infer.SR, 16000)(row)[0])
        keep("features", inputs["input_features"][0, :frames])
        probs = model.diarizer.speaker_probabilities(row, infer.SR)[0].float()
        keep("diar_probs", probs)
        target, background, score = detected_activity(probs, frames, limit=model.max_speakers)
        kept = score > 0.5
        target, background = target[kept], background[kept]
        if target.size(0) == 0:
            raise ValueError("the diarizer found nobody; use a recording with speech")
        keep("target", target)
        keep("background", background)
        for k in range(target.size(0)):
            latent, _ = model.predict_latents(inputs, target[None, k:k + 1], background[None, k:k + 1])
            keep(f"latents{k + 1}", latent[0, 0, :frames], "latents")
            track = model.vae.decode(latent, torch.tensor([frames]), output_lengths)
            keep(f"wave{k + 1}", track[0, 0, :wave.size(-1)], "waves")
        if "silence" in stages:
            keep("silence", infer.silence_latent(model))
    return out


def dump(*, model_dir, audio, stages, max_new_tokens=None, **kwargs):
    import torch
    from importlib import import_module

    model = load(model_dir)
    prepare = import_module("sidon.dialoguesidon2.infer").prepare
    wave = prepare(torch.from_numpy(audio).float(), int(kwargs.get("sample_rate", 16000)))[0]
    return dump_24k(model, wave, stages)
