"""Cohere Transcribe 2 / Nano (`cohere_asr_v2`) reference backend.

Runs the independent PyTorch reference in `cohere_v2_torch.py` (built from
the checkpoint alone, validated against the checkpoint's parity transcripts)
instead of the upstream Transformers code, so dumping needs only torch and
safetensors. Everything is fp32 with dither off, matching what the C++ port
computes.

Prompt selection (env, same spirit as CRISPASR_COHERE_REF_LANG):
    CRISPASR_COHERE_V2_REF_LANG   language code or "auto"   (default "en")
    CRISPASR_COHERE_V2_REF_MODE   "verbatim" or "clean"     (default "verbatim")

Stages (shapes without batch dim, time-major like the v1 backend):
    mel_spectrogram        (T_mel, n_mels)
    enc_pre_subsample_out  (T_enc, d_enc)
    L0_ff1 / L0_attn / L0_conv / L0_ff2   layer-0 sub-stages after each residual
    encoder_layer_K        (T_enc, d_enc)   after encoder block K (before final norm)
    encoder_output         (T_enc, d_enc)   after the encoder's final RMSNorm
    enc_bridge_output      (T_enc, d_dec)   after the encoder->decoder bridge
    ctc_logits             (T_enc, 14965)   auxiliary CTC head on encoder_output
    decoder_prompt_ids     (P,)  I32
    llm_logits             (N, vocab)       logits at each greedy step (row 0 = after the prompt)
    llm_argmax             (P+N,) I32       prompt followed by the generated ids (no EOS)
    generated_text         decoded transcript
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Set

import numpy as np

DEFAULT_STAGES = [
    "raw_audio",
    "mel_spectrogram",
    "enc_pre_subsample_out",
    "L0_ff1",
    "L0_attn",
    "L0_conv",
    "L0_ff2",
    # all layers of the 2B model; the Nano model only has 0..23 and the rest are skipped
] + [f"encoder_layer_{i}" for i in range(48)] + [
    "encoder_output",
    "enc_bridge_output",
    "ctc_logits",
    "decoder_prompt_ids",
    "llm_logits",
    "llm_argmax",
    "generated_text",
]


def build_prompt(proc, tokens_to_id, language, mode):
    slots = proc["prompt_slots"]
    if language == "auto":
        language = slots["language"]["auto"]
    elif language not in slots["language"]["values"]:
        raise SystemExit(f"cohere_v2: unsupported language {language!r}")
    if mode not in slots["transcript_mode"]["values"]:
        raise SystemExit(f"cohere_v2: unsupported transcript mode {mode!r}")
    ids = []
    for piece in proc["prompt_template"]:
        piece = piece.replace("{language}", language).replace("{transcript_mode}", mode)
        ids.append(tokens_to_id[piece])
    return ids


def dump(*, model_dir: Path, audio: np.ndarray, stages: Set[str], max_new_tokens: int) -> Dict[str, np.ndarray]:
    import torch
    import torch.nn.functional as F

    from . import cohere_v2_torch as R

    torch.set_grad_enabled(False)
    md = str(model_dir)
    cfg = json.load(open(os.path.join(md, "config.json")))
    proc = json.load(open(os.path.join(md, "processor_config.json")))
    tok = json.load(open(os.path.join(md, "tokenizer.json")))
    id_to_tok = {i: p for p, i in tok["model"]["vocab"].items()}
    for a in tok["added_tokens"]:
        id_to_tok[a["id"]] = a["content"]
    tok_to_id = {p: i for i, p in id_to_tok.items()}
    ec, dc = cfg["encoder_config"], cfg["decoder_config"]

    W = R.Weights(os.path.join(md, "model.safetensors"))
    act = {"silu": F.silu, "relu": F.relu}[ec["subsampling_act"]]

    out: Dict[str, np.ndarray] = {}

    def keep(name, t):
        if name in stages:
            out[name] = t.detach().float().cpu().numpy().copy()

    mel = R.log_mel(audio, W, proc["feature_extractor"])  # [n_mels, T]
    keep("mel_spectrogram", mel.t())
    x = R.pre_encode(mel, W, act)
    keep("enc_pre_subsample_out", x)
    hooks = {}
    enc = R.encoder(x, W, ec, hooks=hooks, cap=keep)
    for i, h in hooks.items():
        keep(f"encoder_layer_{i}", h)
    keep("encoder_output", enc)

    if "ctc_logits" in stages:
        ctc_key = [k for k in W.f.keys() if k.startswith("aux_ctc.heads.") and k.endswith(".weight")][0]
        w = W(ctc_key)[..., 0]
        b = W(ctc_key[: -len("weight")] + "bias")
        keep("ctc_logits", enc @ w.t() + b)

    lang = os.environ.get("CRISPASR_COHERE_V2_REF_LANG", "en")
    mode = os.environ.get("CRISPASR_COHERE_V2_REF_MODE", "verbatim")
    prompt = build_prompt(proc, tok_to_id, lang, mode)
    print(f"  prompt ({lang}, {mode}): {prompt}")
    out["decoder_prompt_ids"] = np.asarray(prompt, dtype=np.int32)

    dec = R.Decoder(W, dc, enc)
    keep("enc_bridge_output", dec.bridged)
    if stages & {"llm_logits", "llm_argmax", "generated_text"}:
        logits = []
        # max_new_tokens bounds the generated part; the model's own cap is generation max_length.
        ids = R.greedy(dec, prompt, dc["eos_token_id"], len(prompt) + max_new_tokens, logits_out=logits)
        if "llm_logits" in stages and logits:
            out["llm_logits"] = torch.stack(logits).float().numpy()
        out["llm_argmax"] = np.asarray(prompt + ids, dtype=np.int32)
        text = R.detok(ids, id_to_tok)
        out["generated_text"] = text
        print(f"  transcript: {text}")
    return out
