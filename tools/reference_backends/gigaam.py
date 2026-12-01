"""GigaAM-v3 / GigaAM-v4 / GigaAM-Multilingual-v2 (ai-sage/GigaAM-v3,
ai-sage/GigaAM-v4, ai-sage/GigaAM-Multilingual-v2) reference dump backend.

Loads the HF checkpoint with `trust_remote_code=True` — the driving
inference code IS `modeling_gigaam.py` in the snapshot, so every stage is
captured from the module the model actually runs, not a re-implementation.

`model_dir` is a local snapshot of ONE revision (ctc / rnnt / e2e_ctc /
e2e_rnnt) or the repo id `ai-sage/GigaAM-v3` plus `GIGAAM_REVISION=<rev>`.

GigaAM-v4 snapshots (revisions `rnnt` / `ctc`) carry two heads; the dump
covers the one named by `GIGAAM_HEAD=e2e|raw` (default e2e), matching the
one-head-per-GGUF converter. Its encoder is three Zapformer stacks, so
`pre_encode_output` is the Conv2d frontend's output and `encoder_layer_K`
is the output of stack K (K < 3), reshaped back to (T_enc, d_model) — the
middle stack runs on frame pairs. `generated_text` comes from the
checkpoint's own decoding object (`model.decodings[head].decode`), which is
what `transcribe()` calls after loading the file through ffmpeg.

GigaAM-Multilingual-v2 (revision `rnnt`) is dumped the same way, conditioned
on `GIGAAM_LANGUAGE` (unset = the model's default, "auto"; "ru", "ru-en",
...): the stacks include FiLM, and `encoder_output` is taken after the late
language fusion, i.e. what the heads consume. A local snapshot needs the same
`vad.safetensors` / `vad_config.json` as v4.

Stages:

  raw_audio          (N,)                input PCM (16 kHz mono)
  mel_spectrogram    (n_mels, T_mel)     log-mel, MelsTime layout — matches
                                         gigaam_compute_mel()'s row-major
                                         (n_mels, T) output
  pre_encode_output  (T_enc, d_model)    conv1d striding subsampling
  encoder_layer_K    (T_enc, d_model)    after conformer block K (K < 16)
  encoder_output     (T_enc, d_model)    final encoder hidden state

  CTC heads:
  ctc_log_probs      (T_enc, n_classes)  head output (already log_softmax'd)

  RNN-T heads:
  joint_enc_proj     (T_enc, joint_hidden)  joint.enc(encoder_out)
  pred_initial       (pred_hidden,)         predictor output for the
                                            all-zeros initial embedding
  joint_logits_t0    (n_classes,)           joint.joint_net at frame 0 with
                                            the initial predictor state
                                            (pre-log_softmax is what the C++
                                            emits, so this is the raw
                                            joint_net output — see below)

  generated_text     str                 the blueprint's own transcribe()
                                         output. This is the acceptance
                                         target of HARD RULE #3, so it is
                                         produced by calling
                                         `model.transcribe(wav_file)` on the
                                         SAME decoding object, not by a
                                         re-implemented greedy loop.

Usage:

  python tools/dump_reference.py --backend gigaam \\
      --model-dir /models/GigaAM-v3/e2e_rnnt \\
      --audio example.wav --output gigaam-e2e-rnnt-ref.gguf
"""

from __future__ import annotations

import os
import wave
from pathlib import Path
from typing import Dict, Set

import numpy as np

N_LAYERS = 16  # v3 conformer layers; v4 dumps its 3 stacks under the first names

DEFAULT_STAGES = [
    "raw_audio",
    "mel_spectrogram",
    "pre_encode_output",
] + [f"encoder_layer_{i}" for i in range(N_LAYERS)] + [
    "encoder_output",
    "ctc_log_probs",
    "joint_enc_proj",
    "pred_initial",
    "joint_logits_t0",
    "generated_text",
]


def _write_temp_wav(audio: np.ndarray, sample_rate: int = 16000) -> str:
    """`transcribe()` takes a path and re-decodes it through ffmpeg, so the
    acceptance transcript has to come from a file. Round-tripping the exact
    int16 the shared loader produced keeps it bit-identical to `audio`."""
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    pcm = np.clip(audio * 32768.0, -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return path


def dump(*, model_dir: Path, audio: np.ndarray, stages: Set[str],
         max_new_tokens: int) -> Dict[str, np.ndarray]:
    import torch
    from transformers import AutoModel

    revision = os.environ.get("GIGAAM_REVISION")
    kwargs = {"trust_remote_code": True}
    if revision:
        kwargs["revision"] = revision
    print(f"  loading GigaAM from {model_dir}"
          + (f" (revision {revision})" if revision else ""))
    wrapper = AutoModel.from_pretrained(str(model_dir), **kwargs)
    wrapper.eval()
    model = wrapper.model  # GigaAMASR (v3) | GigaAMDualASR (v4)
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    dual = hasattr(model, "heads")  # GigaAM-v4 / Multilingual-v2
    language = os.environ.get("GIGAAM_LANGUAGE") or None
    conditioned = dual and getattr(model, "language_embedding", None) is not None
    if conditioned:
        print(f"  language hint: {language or 'default (' + str(model.default_language or 'auto') + ')'}")
    if dual:
        head_name = os.environ.get("GIGAAM_HEAD", "e2e")
        head = model.heads[head_name]
        decoding = model.decodings[head_name]
        head_type = "rnnt" if hasattr(head, "joint") else "ctc"
        family = "GigaAM-Multilingual-v2" if conditioned else "GigaAM-v4"
        print(f"  {family} head={head_name} ({head_type}) dtype={dtype}")
    else:
        head = model.head
        head_type = model.cfg["model_class"]  # "ctc" | "rnnt"
        print(f"  head={head_type} dtype={dtype}")

    out: Dict[str, np.ndarray] = {}
    if "raw_audio" in stages:
        out["raw_audio"] = audio.astype(np.float32)

    wav = torch.from_numpy(audio.astype(np.float32)).to(dev).to(dtype).unsqueeze(0)
    length = torch.full([1], wav.shape[-1], device=dev)

    from . import _hooks
    captured: Dict[str, torch.Tensor] = {}
    enc = model.encoder
    stage_modules = []
    if "pre_encode_output" in stages:
        stage_modules.append(("pre_encode_output", enc.encoder_embed if dual else enc.pre_encode))
    blocks = enc.encoder.encoders if dual else enc.layers
    for i, layer in enumerate(blocks):
        name = f"encoder_layer_{i}"
        if name in stages:
            stage_modules.append((name, layer))
    handles = _hooks.capture_modules(captured, stage_modules)

    with torch.inference_mode():
        feats, feat_len = model.preprocessor(wav, length)
        # feats: (B=1, n_mels, T_mel). The C++ mel is row-major (n_mels, T)
        # because the conv1d subsampling consumes 64 channels over time, so
        # no transpose here (unlike the NeMo backends).
        if "mel_spectrogram" in stages:
            T_mel = int(feat_len.item())
            out["mel_spectrogram"] = feats[0, :, :T_mel].detach().cpu().float().numpy()

        if conditioned:
            # GigaAM.forward: the embedding conditions the stacks (FiLM) and,
            # after the encoder, the late fusion.
            embedding = model.encode_language(language, 1)
            encoded, enc_len = model.encoder(feats, feat_len, lang_embedding=embedding)
            if model.language_fusion is not None:
                encoded = model.language_fusion(encoded, embedding)
        else:
            encoded, enc_len = model.encoder(feats, feat_len)
        T_enc = int(enc_len.item())
        if dual:
            # A stack's output is (B, T_pad / ds, ds * d_model): back to frames.
            d_model = encoded.shape[1]
            for i in range(len(blocks)):
                name = f"encoder_layer_{i}"
                if name in captured:
                    captured[name] = captured[name].reshape(1, -1, d_model)
        # encoder() returns (B, d_model, T_enc); crispasr keeps (T_enc, d_model).
        enc_td = encoded[0, :, :T_enc].transpose(0, 1).contiguous()
        if "encoder_output" in stages:
            out["encoder_output"] = enc_td.detach().cpu().float().numpy()

        if head_type == "ctc" and "ctc_log_probs" in stages:
            # CTCHead already applies log_softmax and returns (B, T, C).
            lp = head(encoder_output=encoded)
            out["ctc_log_probs"] = lp[0, :T_enc].detach().cpu().float().numpy()

        if head_type == "rnnt":
            joint = head.joint
            if "joint_enc_proj" in stages:
                pe = joint.enc(enc_td)
                out["joint_enc_proj"] = pe.detach().cpu().float().numpy()
            # predict(None, None) feeds the zeros embedding through the LSTM
            # with zero state — the decoder's t=0 entry point.
            g, _ = head.decoder.predict(None, None)
            if "pred_initial" in stages:
                out["pred_initial"] = g[0, 0].detach().cpu().float().numpy()
            if "joint_logits_t0" in stages:
                # joint.joint() log_softmaxes its output; the C++ joint_step
                # returns raw logits (argmax is invariant, but the diff is
                # not), so reproduce joint_net without the log_softmax.
                f0 = enc_td[0:1].unsqueeze(0)                     # (1, 1, d_model)
                lg = joint.joint_net(joint.enc(f0) + joint.pred(g))
                out["joint_logits_t0"] = lg[0, 0].detach().cpu().float().numpy()

    _hooks.drop_hooks(handles)
    out.update(_hooks.finalize(captured, T_max=T_enc))

    if "generated_text" in stages and dual:
        with torch.inference_mode():
            out["generated_text"] = decoding.decode(head, encoded, enc_len)[0][0]
        print(f"  reference transcript: {out['generated_text']!r}")
    elif "generated_text" in stages:
        wav_path = _write_temp_wav(audio)
        try:
            out["generated_text"] = model.transcribe(wav_path)
            print(f"  reference transcript: {out['generated_text']!r}")
        finally:
            os.unlink(wav_path)

    return out
