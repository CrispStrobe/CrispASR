#!/usr/bin/env python3
"""
Convert LiquidAI/LFM3-Audio-2B (issue #743) to a CrispASR GGUF.

Implements the GGUF contract in docs/lfm3-audio/PLAN.md exactly
(`general.architecture = "lfm3audio"`). Components packed in one file:

  mel.*        log-mel front end (filter bank + periodic Hann window), F32
  enc.ds.*     2-D conv downsampler (x8 in time) + lin_out 4096 -> 768
  enc.blk.*    17-layer LFM2 encoder (gated short conv k=3 / GQA attention)
  proj.*       LayerNorm -> Linear -> GELU -> Linear (768 -> 2048)
  llm.*        24-layer LFM3 backbone (sandwich norms, gated attention,
               short conv k=7), tied lm_head = llm.tok_embd
  tts.*        depth decoder + codebook embeddings (speech output; carried
               for later, not used by ASR)

Weights are read lazily, one tensor at a time, with
`safe_open(..., framework="pt")` and `.float()` before `.numpy()` (the
checkpoint is bf16; numpy has no bf16). Peak RAM is one tensor
(llm.tok_embd, 128000 x 2048 F32 = 1 GB) plus its F16 copy.

Every checkpoint key must map to exactly one GGUF name or match the explicit
SKIP list; anything else aborts the conversion. The mapped name set must also
equal the set derived independently from config.json (layer types, codebook
count) and every shape must match the shape derived from config.json.

LiquidAI/LFM3-Omni-2B (model_type "lfm3_omni") is accepted too. Its speech
encoder, audio projector, backbone and depth decoder are the LFM3-Audio
modules under the HF (post-rename) names; the extra vision tower and
multi_modal_projector are not written. They are skipped only as the exact key
set (and shapes) derived from config.json["vision_config"]; any other key
still aborts. The GGUF records `lfm3audio.source_model_type = "lfm3_omni"`
plus the Omni prompt token ids (media span, empty think block, image/video
placeholders), because Omni's ASR prompt is not the LFM3-Audio one (see
docs/lfm3-audio/PLAN.md, "LFM3-Omni-2B").

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 TMPDIR=/mnt/storage/... \\
    python3 models/convert-lfm3-audio-to-gguf.py \\
        --input /path/to/LFM3-Audio-2B --output lfm3-audio-2b-f16.gguf

    # weight-free self-check (needs config.json, tokenizer.json and either
    # model.safetensors or st_header.json = the safetensors JSON header):
    python3 models/convert-lfm3-audio-to-gguf.py --input DIR --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARCH = "lfm3audio"
KP = ARCH + "."

# u32 codes of the lfm3audio.{enc,llm}_layer_types arrays (contract).
LAYER_TYPE_CODE = {"conv": 0, "full_attention": 1, "sliding_attention": 2}

# Checkpoint keys deliberately not written. depth_embeddings.*.to_logits is
# the training export's copy of the tied output head: HF ignores it on load
# (`_keys_to_ignore_on_load_unexpected`) and computes logits with
# depth_embeddings.{j}.embedding.weight.
# lfm.lm_head.weight (HF `lm_head.weight`, written by save_pretrained only when
# untied) is skipped likewise, and convert() refuses it unless it equals
# llm.tok_embd bit for bit.
SKIP_PATTERNS = [re.compile(r"^depth_embeddings\.\d+\.to_logits\.weight$"), re.compile(r"^lfm\.lm_head\.weight$")]

# Special tokens looked up by content in tokenizer.json added_tokens.
SPECIAL_TOKENS = {
    "bos_id": "<|startoftext|>",
    "pad_id": "<|pad|>",
    "im_start_id": "<|im_start|>",
    "im_end_id": "<|im_end|>",
    "text_end_id": "<|text_end|>",
    "audio_id": "<|audio|>",
    "audio_out_id": "<|audio_out|>",
    "audio_start_id": "<|audio_start|>",
    "mixed_start_id": "<|mixed_start|>",
}
EOS_TOKENS = ["<|im_end|>", "<|text_end|>"]
# LFM3-Omni only: tokens of its ASR prompt / suppression set that LFM3-Audio
# does not use (processing_lfm3_omni.py `_wrap`, chat_template.jinja
# generation prompt, Lfm3OmniForConditionalGeneration._placeholder_token_ids).
OMNI_TOKENS = {
    "media_start_id": "<|vision_start|>",
    "media_end_id": "<|vision_end|>",
    "think_open_id": "<think>",
    "think_close_id": "</think>",
    "image_id": "<|image|>",
    "video_id": "<|video|>",
}
OMNI_MODEL_TYPE = "lfm3_omni"
# HF prefixes of the Omni modules that are not part of speech -> text.
OMNI_VISION_ROOTS = ("model.vision_tower.", "model.multi_modal_projector.")

TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4


class ContractError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# HF (post-rename) names -> training-export names
# ---------------------------------------------------------------------------
# Inverse of register_checkpoint_conversion_mapping("lfm3_audio", ...) at the
# end of upstream modeling_lfm3_audio.py, as (training prefix, HF prefix). A
# model written by `save_pretrained` carries the HF names; the released
# checkpoint carries the training names. verify_rename_table() re-derives this
# table from the upstream file and refuses to convert if it changed.
RENAMES = [
    ("lfm.model.", "model.language_model."),
    ("lfm.lm_head.", "lm_head."),
    ("encoder.downsample.", "model.audio_encoder.downsample."),
    ("encoder.lfm.lfm.", "model.audio_encoder.lfm."),
    ("mlp.model.0.", "model.audio_projector.layer_norm."),
    ("mlp.model.1.", "model.audio_projector.linear_1."),
    ("mlp.model.3.", "model.audio_projector.linear_2."),
    ("codebook_embedding.", "model.codebook_embedding."),
    ("depth_linear.", "model.depth_decoder.depth_linear."),
    ("mask_embedding", "model.depth_decoder.mask_embedding"),
    ("depthformer.model.", "model.depth_decoder.model."),
    ("depth_embeddings.", "model.depth_decoder.depth_embeddings."),
]
_RE_RENAME = re.compile(r'WeightRenaming\(\s*source_patterns=r"([^"]+)",\s*target_patterns="([^"]+)"\s*,?\s*\)')


def parse_rename_table(modeling_src: str) -> list:
    """(training literal, HF literal) pairs from the upstream conversion mapping."""
    block = modeling_src[modeling_src.index('register_checkpoint_conversion_mapping(\n    "lfm3_audio"'):]
    pairs = []
    for src, dst in _RE_RENAME.findall(block):
        if not (src.startswith("^") and re.fullmatch(r"\^[A-Za-z0-9_\\.]+\$?", src)):
            raise ContractError(f"conversion pattern is not a plain prefix: {src}")
        pairs.append((src[1:].rstrip("$").replace("\\.", "."), dst))
    return pairs


def verify_rename_table(modeling_path: Path) -> None:
    check_rename_table(modeling_path.read_text(encoding="utf-8"))


def check_rename_table(modeling_src: str) -> None:
    got = parse_rename_table(modeling_src)
    if sorted(got) != sorted(RENAMES):
        raise ContractError(f"upstream conversion mapping changed: {sorted(set(got) ^ set(RENAMES))}")


def hf_to_training(key: str) -> str:
    best = None
    for train, hf in RENAMES:
        if key.startswith(hf) and (best is None or len(hf) > len(best[1])):
            best = (train, hf)
    if best is None:
        raise ContractError(f"HF-named key has no upstream rename: {key}")
    return best[0] + key[len(best[1]):]


def normalize_keys(keys) -> dict:
    """{training-name key: original key}. Accepts training names, HF names, or a mix; refuses collisions."""
    hf_roots = ("model.", "lm_head.")
    out: dict = {}
    for k in keys:
        n = hf_to_training(k) if k.startswith(hf_roots) else k
        if n in out:
            raise ContractError(f"{k} and {out[n]} both name checkpoint tensor {n}")
        out[n] = k
    return out


# ---------------------------------------------------------------------------
# config layouts
# ---------------------------------------------------------------------------
# Feature-extractor defaults (feature_extraction_lfm3_audio.py __init__), used
# only when neither config["preprocessor"] nor preprocessor_config.json exists.
FE_DEFAULTS = {"feature_size": 128, "sampling_rate": 16000, "n_fft": 400, "hop_length": 160, "win_length": 400,
               "log_floor": -12.0, "normalization_offset": 4.0, "normalization_divisor": 4.0, "encoder_stride": 8}


def preprocessor_from_fe(fe: dict) -> dict:
    """The legacy `preprocessor` block equivalent of a Lfm3AudioFeatureExtractor config.

    The feature extractor hard-codes Slaney scale/norm, periodic Hann, center=False,
    power 2, log10 and f_max = sampling_rate / 2."""
    fe = {**FE_DEFAULTS, **fe}
    return {
        "sample_rate": fe["sampling_rate"], "n_mels": fe["feature_size"], "n_fft": fe["n_fft"],
        "win_length": fe["win_length"], "hop_length": fe["hop_length"], "window": "hann", "window_periodic": True,
        "center": False, "power": 2.0, "f_min": 0.0, "f_max": fe["sampling_rate"] / 2, "mel_scale": "slaney",
        "mel_norm": "slaney", "log_base": 10, "logmel_floor": fe["log_floor"],
        "normalization": {"type": "affine", "offset": fe["normalization_offset"],
                          "divisor": fe["normalization_divisor"]},
        "encoder_stride": fe["encoder_stride"],
    }


_PP_COMPARE = ("sample_rate", "n_mels", "n_fft", "win_length", "hop_length", "window", "window_periodic", "center",
               "power", "f_min", "f_max", "mel_scale", "mel_norm", "log_base", "logmel_floor")


def normalize_config(cfg: dict, fe: dict | None) -> dict:
    """Return the training-export layout (lfm / encoder / depthformer / preprocessor) for either layout.

    The HF layout (text_config / audio_encoder_config / depth_config) is mapped back with the
    inverse of Lfm3AudioConfig._convert_legacy_config / Lfm3AudioEncoderConfig.__post_init__."""
    if "lfm" in cfg:
        out = dict(cfg)
    elif "text_config" in cfg:
        aec = cfg["audio_encoder_config"]
        sched = cfg.get("maskgit_schedule") or []
        out = {
            "codebooks": cfg["num_codebooks"], "audio_vocab_size": cfg["codebook_size"],
            "maskgit_steps": len(sched) if sched else 3,
            "maskgit_schedule": list(sched) if sched else None,
            "audio_eos_code": cfg.get("audio_eos_code", cfg["codebook_size"] - 1),
            "interleaved_n_text": cfg["interleaved_n_text"], "interleaved_n_audio": cfg["interleaved_n_audio"],
            "lfm": cfg["text_config"], "depthformer": cfg["depth_config"],
            "encoder": {"dim_in": aec["num_mel_bins"], "dim_conv": aec["conv_channels"], "dim_out": aec["hidden_size"],
                        "sliding_window": aec["sliding_window"], "lfm": aec["text_config"]},
            "hf_token_ids": {k: cfg[k] for k in ("audio_token_id", "audio_out_token_id", "audio_start_token_id",
                                                 "text_end_token_id", "mixed_start_token_id") if k in cfg},
        }
        if cfg.get("model_type") == OMNI_MODEL_TYPE:
            out["source_model_type"] = OMNI_MODEL_TYPE
            out["vision_config"] = cfg["vision_config"]
            out["omni_cfg"] = {k: cfg[k] for k in ("downsample_factor", "projector_hidden_size", "projector_bias")}
            out["omni_token_ids"] = {"image_id": cfg["image_token_id"], "video_id": cfg["video_token_id"]}
    else:
        raise ContractError("config.json has neither the training (lfm/encoder) nor the HF (text_config) layout")
    if "preprocessor" in out:
        out["preprocessor"] = dict(out["preprocessor"])
        if fe is not None:  # both present: they must describe the same front end
            alt = preprocessor_from_fe(fe)
            diff = {k: (out["preprocessor"].get(k), alt[k]) for k in _PP_COMPARE
                    if out["preprocessor"].get(k) != alt[k]}
            norm, anorm = out["preprocessor"]["normalization"], alt["normalization"]
            if (norm["offset"], norm["divisor"]) != (anorm["offset"], anorm["divisor"]):
                diff["normalization"] = (norm, anorm)
            if diff:
                raise ContractError(f"config.json preprocessor disagrees with preprocessor_config.json: {diff}")
            out["preprocessor"]["encoder_stride"] = alt["encoder_stride"]
    else:
        if fe is None:
            print("WARNING: no preprocessor block and no preprocessor_config.json; "
                  "using Lfm3AudioFeatureExtractor defaults", file=sys.stderr)
        out["preprocessor"] = preprocessor_from_fe(fe or {})
    return out


# ---------------------------------------------------------------------------
# config-derived hyper-parameters
# ---------------------------------------------------------------------------


def lfm2_ffn_dim(cfg: dict) -> int:
    """transformers Lfm2MLP: SwiGLU auto-adjust of intermediate_size."""
    ff = cfg["intermediate_size"]
    if cfg.get("block_auto_adjust_ff_dim", False):
        ff = int(2 * ff / 3)
        ff = int(cfg.get("block_ffn_dim_multiplier", 1.0) * ff)
        m = cfg.get("block_multiple_of", 256)
        ff = m * ((ff + m - 1) // m)
    return ff


@dataclass
class HP:
    # encoder
    enc_in: int
    enc_conv_ch: int
    enc_hidden: int
    enc_ffn: int
    enc_layers: list
    enc_heads: int
    enc_kv: int
    enc_hd: int
    enc_kernel: int
    # backbone
    llm_hidden: int
    llm_ffn: int
    llm_layers: list
    llm_heads: int
    llm_kv: int
    llm_hd: int
    llm_kernel: int
    llm_vocab: int
    llm_sandwich: bool
    # depth decoder
    codebooks: int
    cb_size: int
    d_hidden: int
    d_ffn: int
    d_layers: list
    d_heads: int
    d_kv: int
    d_hd: int
    d_sandwich: bool


def hparams(cfg: dict) -> HP:
    e, el, lc, d = cfg["encoder"], cfg["encoder"]["lfm"], cfg["lfm"], cfg["depthformer"]
    return HP(
        enc_in=e["dim_in"], enc_conv_ch=e["dim_conv"], enc_hidden=el["hidden_size"],
        enc_ffn=lfm2_ffn_dim(el), enc_layers=list(el["layer_types"]),
        enc_heads=el["num_attention_heads"], enc_kv=el["num_key_value_heads"],
        enc_hd=el["hidden_size"] // el["num_attention_heads"], enc_kernel=el["conv_L_cache"],
        llm_hidden=lc["hidden_size"], llm_ffn=lc["intermediate_size"], llm_layers=list(lc["layer_types"]),
        llm_heads=lc["num_attention_heads"], llm_kv=lc["num_key_value_heads"], llm_hd=lc["head_dim"],
        llm_kernel=lc["conv_L_cache"], llm_vocab=lc["vocab_size"], llm_sandwich=bool(lc["use_sandwich_norm"]),
        codebooks=cfg["codebooks"], cb_size=cfg["audio_vocab_size"],
        d_hidden=d["hidden_size"], d_ffn=d["intermediate_size"], d_layers=list(d["layer_types"]),
        d_heads=d["num_attention_heads"], d_kv=d["num_key_value_heads"], d_hd=d["head_dim"],
        d_sandwich=bool(d["use_sandwich_norm"]),
    )


# ---------------------------------------------------------------------------
# expected GGUF tensors (derived from config.json alone)
# ---------------------------------------------------------------------------
# value = (torch-order shape AFTER the converter's transform, storage)


def _lfm3_block(out: dict, p: str, H: int, F: int, heads: int, kv: int, hd: int, K: int,
                layer_type: str, sandwich: bool) -> None:
    out[p + "op_norm.weight"] = ((H,), "f32")
    out[p + "ffn_norm.weight"] = ((H,), "f32")
    if sandwich:
        out[p + "post_op_norm.weight"] = ((H,), "f32")
        out[p + "post_ffn_norm.weight"] = ((H,), "f32")
    if layer_type == "conv":
        out[p + "conv.in_proj.weight"] = ((3 * H, H), "f16")
        out[p + "conv.out_proj.weight"] = ((H, H), "f16")
        out[p + "conv.kernel"] = ((H, K), "f32")
    else:
        out[p + "attn.q.weight"] = ((heads * hd, H), "f16")
        out[p + "attn.k.weight"] = ((kv * hd, H), "f16")
        out[p + "attn.v.weight"] = ((kv * hd, H), "f16")
        out[p + "attn.o.weight"] = ((H, heads * hd), "f16")
        out[p + "attn.gate.weight"] = ((heads, H), "f16")
        out[p + "attn.q_norm.weight"] = ((hd,), "f32")
        out[p + "attn.k_norm.weight"] = ((hd,), "f32")
    out[p + "ffn.w1.weight"] = ((F, H), "f16")
    out[p + "ffn.w2.weight"] = ((H, F), "f16")
    out[p + "ffn.w3.weight"] = ((F, H), "f16")


def expected_tensors(hp: HP) -> dict:
    out: dict = {}
    C, H = hp.enc_conv_ch, hp.enc_hidden
    # downsampler
    out["enc.ds.conv_in.weight"] = ((C, 1, 3, 3), "f32")
    out["enc.ds.conv_mid.weight"] = ((C, 1, 3, 3), "f32")
    out["enc.ds.conv_end.weight"] = ((C, 1, 3, 3), "f32")
    out["enc.ds.lin_mid.weight"] = ((C, C, 1, 1), "f32")
    out["enc.ds.lin_end.weight"] = ((C, C, 1, 1), "f32")
    for n in ("conv_in", "conv_mid", "conv_end", "lin_mid", "lin_end"):
        out[f"enc.ds.{n}.bias"] = ((C,), "f32")
    flat = C * (hp.enc_in // 8)  # channels x mel/8
    out["enc.ds.lin_out.weight"] = ((H, flat), "f16")
    out["enc.ds.lin_out.bias"] = ((H,), "f32")
    # LFM2 encoder: no post norms, no attention gate, out_proj named o
    for i, t in enumerate(hp.enc_layers):
        p = f"enc.blk.{i}."
        out[p + "op_norm.weight"] = ((H,), "f32")
        out[p + "ffn_norm.weight"] = ((H,), "f32")
        if t == "conv":
            out[p + "conv.in_proj.weight"] = ((3 * H, H), "f16")
            out[p + "conv.out_proj.weight"] = ((H, H), "f16")
            out[p + "conv.kernel"] = ((H, hp.enc_kernel), "f32")
        else:
            out[p + "attn.q.weight"] = ((hp.enc_heads * hp.enc_hd, H), "f16")
            out[p + "attn.k.weight"] = ((hp.enc_kv * hp.enc_hd, H), "f16")
            out[p + "attn.v.weight"] = ((hp.enc_kv * hp.enc_hd, H), "f16")
            out[p + "attn.o.weight"] = ((H, hp.enc_heads * hp.enc_hd), "f16")
            out[p + "attn.q_norm.weight"] = ((hp.enc_hd,), "f32")
            out[p + "attn.k_norm.weight"] = ((hp.enc_hd,), "f32")
        out[p + "ffn.w1.weight"] = ((hp.enc_ffn, H), "f16")
        out[p + "ffn.w2.weight"] = ((H, hp.enc_ffn), "f16")
        out[p + "ffn.w3.weight"] = ((hp.enc_ffn, H), "f16")
    out["enc.out_norm.weight"] = ((H,), "f32")
    # projector
    L = hp.llm_hidden
    out["proj.ln.weight"] = ((H,), "f32")
    out["proj.ln.bias"] = ((H,), "f32")
    out["proj.fc1.weight"] = ((L, H), "f16")
    out["proj.fc1.bias"] = ((L,), "f32")
    out["proj.fc2.weight"] = ((L, L), "f16")
    out["proj.fc2.bias"] = ((L,), "f32")
    # backbone
    out["llm.tok_embd.weight"] = ((hp.llm_vocab, L), "f16")
    for i, t in enumerate(hp.llm_layers):
        _lfm3_block(out, f"llm.blk.{i}.", L, hp.llm_ffn, hp.llm_heads, hp.llm_kv, hp.llm_hd,
                    hp.llm_kernel, t, hp.llm_sandwich)
    out["llm.out_norm.weight"] = ((L,), "f32")
    # TTS
    D = hp.d_hidden
    out["tts.codebook_embd.weight"] = ((hp.codebooks * hp.cb_size, L), "f16")
    out["tts.depth.linear.weight"] = ((hp.codebooks * D, L), "f16")
    out["tts.depth.linear.bias"] = ((hp.codebooks * D,), "f32")
    out["tts.depth.mask_embd"] = ((D,), "f32")
    for i, t in enumerate(hp.d_layers):
        _lfm3_block(out, f"tts.depth.blk.{i}.", D, hp.d_ffn, hp.d_heads, hp.d_kv, hp.d_hd,
                    0, t, hp.d_sandwich)
    out["tts.depth.out_norm.weight"] = ((D,), "f32")
    for j in range(hp.codebooks):
        out[f"tts.depth.cb.{j}.embd.weight"] = ((hp.cb_size, D), "f16")
        out[f"tts.depth.cb.{j}.norm.weight"] = ((D,), "f32")
    return out


# ---------------------------------------------------------------------------
# checkpoint key -> GGUF name
# ---------------------------------------------------------------------------
# returns (gguf_name, transform) ; transform in {None, "squeeze1", "squeeze_last"}
# returns None for SKIP ; raises ContractError for an unmapped key.

_LFM_OP = {
    "conv.in_proj.weight": ("conv.in_proj.weight", None),
    "conv.out_proj.weight": ("conv.out_proj.weight", None),
    "conv.conv.weight": ("conv.kernel", "squeeze1"),  # [H, 1, K] -> [H, K]
    "feed_forward.w1.weight": ("ffn.w1.weight", None),
    "feed_forward.w2.weight": ("ffn.w2.weight", None),
    "feed_forward.w3.weight": ("ffn.w3.weight", None),
    "operator_norm.weight": ("op_norm.weight", None),
    "ffn_norm.weight": ("ffn_norm.weight", None),
}
# LFM2 (encoder) attention names
_LFM2_ATTN = {
    "self_attn.q_proj.weight": ("attn.q.weight", None),
    "self_attn.k_proj.weight": ("attn.k.weight", None),
    "self_attn.v_proj.weight": ("attn.v.weight", None),
    "self_attn.out_proj.weight": ("attn.o.weight", None),
    "self_attn.q_layernorm.weight": ("attn.q_norm.weight", None),
    "self_attn.k_layernorm.weight": ("attn.k_norm.weight", None),
}
# LFM3 (backbone / depthformer) attention + sandwich-norm names
_LFM3_EXTRA = {
    "self_attn.q_proj.weight": ("attn.q.weight", None),
    "self_attn.k_proj.weight": ("attn.k.weight", None),
    "self_attn.v_proj.weight": ("attn.v.weight", None),
    "self_attn.o_proj.weight": ("attn.o.weight", None),
    "self_attn.gate_proj.weight": ("attn.gate.weight", None),
    "self_attn.q_norm.weight": ("attn.q_norm.weight", None),
    "self_attn.k_norm.weight": ("attn.k_norm.weight", None),
    "post_operator_norm.weight": ("post_op_norm.weight", None),
    "post_ffn_norm.weight": ("post_ffn_norm.weight", None),
}

_RE_LAYER = re.compile(r"^(encoder\.lfm\.lfm|lfm\.model|depthformer\.model)\.layers\.(\d+)\.(.+)$")
_RE_DS = re.compile(r"^encoder\.downsample\.(conv_in|conv_mid|conv_end|lin_mid|lin_end|lin_out)\.(weight|bias)$")
_RE_MLP = re.compile(r"^mlp\.model\.([013])\.(weight|bias)$")
_RE_CB = re.compile(r"^depth_embeddings\.(\d+)\.(embedding|embedding_norm)\.weight$")

_FIXED = {
    "encoder.lfm.lfm.embedding_norm.weight": "enc.out_norm.weight",
    "lfm.model.embed_tokens.weight": "llm.tok_embd.weight",
    "lfm.model.embedding_norm.weight": "llm.out_norm.weight",
    "codebook_embedding.weight": "tts.codebook_embd.weight",
    "depth_linear.weight": "tts.depth.linear.weight",
    "depth_linear.bias": "tts.depth.linear.bias",
    "mask_embedding": "tts.depth.mask_embd",
    "depthformer.model.embedding_norm.weight": "tts.depth.out_norm.weight",
}
_BLOCK_PREFIX = {"encoder.lfm.lfm": "enc.blk.", "lfm.model": "llm.blk.", "depthformer.model": "tts.depth.blk."}


def map_key(key: str):
    for pat in SKIP_PATTERNS:
        if pat.match(key):
            return None
    if key in _FIXED:
        return _FIXED[key], None
    m = _RE_DS.match(key)
    if m:
        part, kind = m.groups()
        transform = "squeeze_last" if (part == "lin_out" and kind == "weight") else None  # [768,4096,1]
        return f"enc.ds.{part}.{kind}", transform
    m = _RE_MLP.match(key)
    if m:
        idx, kind = m.groups()
        return {"0": "proj.ln.", "1": "proj.fc1.", "3": "proj.fc2."}[idx] + kind, None
    m = _RE_CB.match(key)
    if m:
        j, kind = m.groups()
        return f"tts.depth.cb.{j}." + ("embd.weight" if kind == "embedding" else "norm.weight"), None
    m = _RE_LAYER.match(key)
    if m:
        root, idx, rest = m.groups()
        table = dict(_LFM_OP)
        table.update(_LFM2_ATTN if root == "encoder.lfm.lfm" else _LFM3_EXTRA)
        if rest in table:
            sub, transform = table[rest]
            return _BLOCK_PREFIX[root] + idx + "." + sub, transform
    raise ContractError(f"unmapped checkpoint key: {key}")


def apply_shape_transform(shape: tuple, transform) -> tuple:
    if transform is None:
        return tuple(shape)
    if transform == "squeeze1":
        if len(shape) != 3 or shape[1] != 1:
            raise ContractError(f"squeeze1 expects [C,1,K], got {shape}")
        return (shape[0], shape[2])
    if transform == "squeeze_last":
        if len(shape) != 3 or shape[2] != 1:
            raise ContractError(f"squeeze_last expects [O,I,1], got {shape}")
        return (shape[0], shape[1])
    raise ValueError(transform)


@dataclass
class Entry:
    name: str
    src: str
    transform: object
    shape: tuple  # torch-order, after transform
    storage: str  # "f16" | "f32"


def check_unique(pairs) -> None:
    """pairs: iterable of (src_key, gguf_name). Raise if a GGUF name repeats."""
    seen: dict = {}
    for src, name in pairs:
        if name in seen:
            raise ContractError(f"duplicate GGUF name {name}: from {seen[name]} and {src}")
        seen[name] = src


def build_plan(header: dict, hp: HP) -> tuple:
    """header: {key: shape}. Returns (entries, skipped_keys)."""
    mapped, skipped = [], []
    for key in sorted(header):
        r = map_key(key)
        if r is None:
            skipped.append(key)
            continue
        name, transform = r
        mapped.append((key, name, transform, apply_shape_transform(tuple(header[key]), transform)))
    check_unique((k, n) for k, n, _, _ in mapped)

    expected = expected_tensors(hp)
    got = {n for _, n, _, _ in mapped}
    missing = sorted(set(expected) - got)
    extra = sorted(got - set(expected))
    if missing or extra:
        raise ContractError(f"GGUF name set != config-derived set: missing={missing[:8]} "
                            f"({len(missing)}) extra={extra[:8]} ({len(extra)})")
    entries = []
    for key, name, transform, shape in mapped:
        exp_shape, storage = expected[name]
        if tuple(exp_shape) != tuple(shape):
            raise ContractError(f"{name} (from {key}): shape {shape} != config-derived {exp_shape}")
        entries.append(Entry(name, key, transform, tuple(shape), storage))
    # every skip must have its tied counterpart present
    for key in skipped:
        if tied_partner(key) not in header:
            raise ContractError(f"skipped {key} but its tied partner {tied_partner(key)} is missing")
    return entries, skipped


def omni_vision_keys(cfg: dict) -> dict:
    """{HF key: shape} of every LFM3-Omni vision tensor, derived from config.json alone
    (Lfm3VlVisionModel + Lfm3OmniMultiModalProjector constructors). These are the only keys an
    Omni checkpoint may carry beyond the LFM3-Audio set; split_omni_vision() skips exactly them."""
    vc, oc = cfg["vision_config"], cfg["omni_cfg"]
    H, F, heads, kv = vc["hidden_size"], vc["intermediate_size"], vc["num_attention_heads"], vc["num_key_value_heads"]
    hd, k = H // heads, vc["conv_kernel_size"]
    if len(vc["layer_types"]) != vc["num_hidden_layers"]:
        raise ContractError("vision_config layer_types / num_hidden_layers disagree")
    out = {}
    p = "model.vision_tower."
    out[p + "patchifier.weight"] = (H, vc["in_channels"] * vc["temporal_patch_size"] * vc["patch_size"] ** 2)
    out[p + "embedding_norm.weight"] = (H,)
    for i, t in enumerate(vc["layer_types"]):
        lp = f"{p}layers.{i}."
        out[lp + "operator_norm.weight"] = (H,)
        out[lp + "ffn_norm.weight"] = (H,)
        out[lp + "feed_forward.w1.weight"] = (F, H)
        out[lp + "feed_forward.w3.weight"] = (F, H)
        out[lp + "feed_forward.w2.weight"] = (H, F)
        if t == "conv":
            out[lp + "conv.in_proj.weight"] = (3 * H, H)
            out[lp + "conv.out_proj.weight"] = (H, H)
            out[lp + "conv.spatial_conv.weight"] = (H, 1, k, k)
        elif t == "full_attention":
            out[lp + "self_attn.q_proj.weight"] = (heads * hd, H)
            out[lp + "self_attn.k_proj.weight"] = (kv * hd, H)
            out[lp + "self_attn.v_proj.weight"] = (kv * hd, H)
            out[lp + "self_attn.out_proj.weight"] = (H, heads * hd)
            out[lp + "self_attn.q_layernorm.weight"] = (hd,)
            out[lp + "self_attn.k_layernorm.weight"] = (hd,)
        else:
            raise ContractError(f"unknown vision layer type {t}")
    p = "model.multi_modal_projector."
    P, df = oc["projector_hidden_size"], oc["downsample_factor"]
    out[p + "layer_norm.weight"] = (H,)
    out[p + "layer_norm.bias"] = (H,)  # nn.LayerNorm (affine) always has a bias
    out[p + "linear_1.weight"] = (P, H * df * df)
    out[p + "linear_2.weight"] = (cfg["lfm"]["hidden_size"], P)
    if oc["projector_bias"]:
        out[p + "linear_1.bias"] = (P,)
        out[p + "linear_2.bias"] = (cfg["lfm"]["hidden_size"],)
    return out


def split_omni_vision(raw: dict, cfg: dict) -> tuple:
    """(raw header without the vision keys, sorted vision keys). Refuses unless the vision keys
    of the checkpoint are exactly the config-derived set with the config-derived shapes."""
    got = {k: tuple(v) for k, v in raw.items() if k.startswith(OMNI_VISION_ROOTS)}
    exp = omni_vision_keys(cfg)
    missing, extra = sorted(set(exp) - set(got)), sorted(set(got) - set(exp))
    if missing or extra:
        raise ContractError(f"Omni vision key set != config-derived set: missing={missing[:6]} ({len(missing)}) "
                            f"extra={extra[:6]} ({len(extra)})")
    bad = [(k, got[k], exp[k]) for k in exp if tuple(exp[k]) != got[k]]
    if bad:
        raise ContractError(f"Omni vision shapes != config-derived: {bad[:4]}")
    return {k: v for k, v in raw.items() if k not in got}, sorted(got)


def tied_partner(key: str) -> str:
    if key == "lfm.lm_head.weight":
        return "lfm.model.embed_tokens.weight"
    m = re.match(r"^depth_embeddings\.(\d+)\.to_logits\.weight$", key)
    if m:
        return f"depth_embeddings.{m.group(1)}.embedding.weight"
    raise ContractError(f"no tied partner rule for {key}")


# ---------------------------------------------------------------------------
# front end tensors
# ---------------------------------------------------------------------------


def front_end_tensors(cfg: dict) -> tuple:
    """mel.filters and mel.window exactly as feature_extraction_lfm3_audio.py builds them."""
    import torch
    from transformers.audio_utils import mel_filter_bank

    pp = cfg["preprocessor"]
    if not (pp["mel_scale"] == "slaney" and pp["mel_norm"] == "slaney" and pp["window"] == "hann"
            and pp["window_periodic"] and not pp["center"] and pp["power"] == 2.0 and pp["log_base"] == 10):
        raise ContractError(f"preprocessor differs from the contract front end: {pp}")
    n_freq = pp["n_fft"] // 2 + 1
    # numpy shape (n_freq=201, n_mels=128) == torch (freq, mel) orientation of
    # the contract. ggml dims are the reverse: ne0 = n_mels (128), ne1 = n_freq
    # (201); i.e. element (f, m) is at data[f * 128 + m].
    fb = mel_filter_bank(num_frequency_bins=n_freq, num_mel_filters=pp["n_mels"],
                         min_frequency=float(pp["f_min"]), max_frequency=float(pp["f_max"]),
                         sampling_rate=pp["sample_rate"], norm="slaney", mel_scale="slaney")
    fb = np.ascontiguousarray(fb, dtype=np.float32)
    # torch.hann_window(400) default periodic=True: 0.5 - 0.5 cos(2 pi n / 400)
    win = torch.hann_window(pp["win_length"]).numpy().astype(np.float32)
    return fb, win


# ---------------------------------------------------------------------------
# tokenizer
# ---------------------------------------------------------------------------


def build_tokenizer(tok: dict) -> dict:
    model = tok["model"]
    if model["type"] != "BPE":
        raise ContractError(f"tokenizer model type {model['type']} != BPE")
    vocab = model["vocab"]
    added = tok.get("added_tokens", [])
    n = max(max(vocab.values()), max(a["id"] for a in added)) + 1
    tokens = [None] * n
    types = [TOKEN_TYPE_NORMAL] * n
    for t, i in vocab.items():
        if tokens[i] is not None:
            raise ContractError(f"vocab id {i} assigned twice")
        tokens[i] = t
    for a in added:
        i = a["id"]
        if tokens[i] is not None and tokens[i] != a["content"]:
            raise ContractError(f"added token id {i} {a['content']!r} collides with vocab {tokens[i]!r}")
        tokens[i] = a["content"]
        types[i] = TOKEN_TYPE_CONTROL if a.get("special", False) else TOKEN_TYPE_USER_DEFINED
    holes = [i for i, t in enumerate(tokens) if t is None]
    if holes:
        raise ContractError(f"token ids without a token: {holes[:10]} ({len(holes)})")
    if len(set(tokens)) != len(tokens):
        raise ContractError("duplicate token strings")
    merges = []
    for m in model["merges"]:
        if isinstance(m, str):
            a, b = m.split(" ")
        else:
            a, b = m
        if " " in a or " " in b:
            raise ContractError(f"merge part contains a space: {m!r}")
        merges.append(a + " " + b)  # core_bpe::bpe_one looks up "left right"
    by_content = {a["content"]: a["id"] for a in added}
    ids = {}
    for k, content in SPECIAL_TOKENS.items():
        if content not in by_content:
            raise ContractError(f"special token {content} not in added_tokens")
        ids[k] = by_content[content]
    eos = [by_content[c] for c in EOS_TOKENS]
    return {"tokens": tokens, "types": types, "merges": merges, "ids": ids, "eos": eos,
            "n_added": len(added), "n_base": len(vocab), "by_content": by_content}


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------


def speech_schedule(cfg: dict, codebooks: int, cb_size: int) -> tuple:
    """(maskgit_schedule, audio_eos_code) as Lfm3AudioConfig.__post_init__ / _convert_legacy_config derive them:
    an explicit schedule wins; else `[n // steps] * steps` with the remainder on the last pass; the training
    export's EOS code is `audio_vocab_size - 1`."""
    sched = cfg.get("maskgit_schedule")
    if sched is None:
        steps = cfg.get("maskgit_steps", 3)
        if not 1 <= steps <= codebooks:
            raise ContractError(f"maskgit_steps {steps} not in [1, {codebooks}]")
        sched = [codebooks // steps] * steps
        sched[-1] += codebooks - sum(sched)
    sched = [int(x) for x in sched]
    if min(sched, default=0) < 1 or sum(sched) != codebooks:
        raise ContractError(f"maskgit_schedule {sched} must be positive counts summing to {codebooks}")
    eos = int(cfg.get("audio_eos_code", cb_size - 1))
    if not 0 <= eos < cb_size:
        raise ContractError(f"audio_eos_code {eos} not in [0, {cb_size})")
    return sched, eos


def build_metadata(cfg: dict, hp: HP, tk: dict, gen_cfg: dict | None) -> dict:
    """Returns {key: (kind, value)} with kind in u32 | f32 | arr."""
    pp, enc, el, lc, d = cfg["preprocessor"], cfg["encoder"], cfg["encoder"]["lfm"], cfg["lfm"], cfg["depthformer"]
    # cross-check token ids against the numeric ids in config / generation_config
    ids = tk["ids"]
    checks = [("bos_id", lc.get("bos_token_id")), ("pad_id", lc.get("pad_token_id")),
              ("im_end_id", lc.get("eos_token_id"))]
    hf_ids = cfg.get("hf_token_ids", {})
    checks += [(k.replace("_token_id", "_id"), v) for k, v in hf_ids.items()]
    bad = [(k, ids[k], v) for k, v in checks if v is not None and not isinstance(v, list) and ids[k] != v]
    if bad:
        raise ContractError(f"tokenizer ids disagree with config.json (name, tokenizer, config): {bad}")
    if gen_cfg is not None:
        g = gen_cfg.get("eos_token_id")
        g = g if isinstance(g, list) else [g]
        if not g or not set(g) <= set(tk["eos"]):
            raise ContractError(f"generation_config eos {g} not within the contract eos {tk['eos']}")
        if sorted(g) != sorted(tk["eos"]):
            print(f"WARNING: generation_config eos {g} lists fewer stop ids than the contract; "
                  f"writing eos_ids {tk['eos']}", file=sys.stderr)
    if hp.enc_hd * hp.enc_heads != hp.enc_hidden:
        raise ContractError("encoder head_dim * heads != hidden")
    rp = lc["rope_parameters"]
    full = rp["full_attention"]
    sliding = rp.get("sliding_attention")
    if sliding is None:
        if "sliding_attention" in hp.llm_layers:
            raise ContractError("sliding_attention layers without sliding_attention rope parameters")
        sliding = {"rope_theta": full["rope_theta"]}  # unused: no sliding layer in this model
    drp = d["rope_parameters"]["full_attention"]
    stride = 8  # three stride-2 convs in the downsampler
    if pp.get("encoder_stride", stride) != stride:
        raise ContractError(f"encoder_stride {pp['encoder_stride']} != 8 (three stride-2 convs)")
    if hp.enc_in // stride * hp.enc_conv_ch != expected_tensors(hp)["enc.ds.lin_out.weight"][0][1]:
        raise ContractError("encoder stride inconsistent with lin_out width")
    norm = pp["normalization"]
    if norm["type"] != "affine":
        raise ContractError(f"unsupported normalization {norm}")

    sched, audio_eos = speech_schedule(cfg, hp.codebooks, hp.cb_size)
    if len(sched) != cfg["maskgit_steps"]:
        raise ContractError(f"maskgit_schedule {sched} has {len(sched)} passes != maskgit_steps {cfg['maskgit_steps']}")

    u = lambda v: ("u32", int(v))  # noqa: E731
    f = lambda v: ("f32", float(v))  # noqa: E731
    a = lambda v: ("arr", [int(x) for x in v])  # noqa: E731
    md = {
        "sample_rate": u(pp["sample_rate"]), "n_mels": u(pp["n_mels"]), "n_fft": u(pp["n_fft"]),
        "hop_length": u(pp["hop_length"]), "win_length": u(pp["win_length"]),
        "log_floor": f(pp["logmel_floor"]), "norm_offset": f(norm["offset"]), "norm_divisor": f(norm["divisor"]),
        "encoder_stride": u(stride),
        "enc_conv_channels": u(hp.enc_conv_ch), "enc_hidden": u(hp.enc_hidden), "enc_ffn": u(hp.enc_ffn),
        "enc_n_layers": u(len(hp.enc_layers)), "enc_n_heads": u(hp.enc_heads), "enc_n_kv_heads": u(hp.enc_kv),
        "enc_head_dim": u(hp.enc_hd), "enc_conv_kernel": u(hp.enc_kernel),
        "enc_sliding_window": u(enc["sliding_window"]),
        "enc_rope_theta": f(el["rope_parameters"]["rope_theta"]), "enc_norm_eps": f(el["norm_eps"]),
        "enc_layer_types": a(LAYER_TYPE_CODE[t] for t in hp.enc_layers),
        "llm_hidden": u(hp.llm_hidden), "llm_ffn": u(hp.llm_ffn), "llm_n_layers": u(len(hp.llm_layers)),
        "llm_n_heads": u(hp.llm_heads), "llm_n_kv_heads": u(hp.llm_kv), "llm_head_dim": u(hp.llm_hd),
        "llm_conv_kernel": u(hp.llm_kernel), "llm_sliding_window": u(lc.get("sliding_window") or 0),
        "llm_vocab_rows": u(hp.llm_vocab), "llm_norm_eps": f(lc["norm_eps"]),
        "llm_layer_types": a(LAYER_TYPE_CODE[t] for t in hp.llm_layers),
        "llm_full_rope_theta": f(full["rope_theta"]),
        "llm_full_rope_partial": f(full.get("partial_rotary_factor", 1.0)),
        "llm_sliding_rope_theta": f(sliding["rope_theta"]),
        # modeling_lfm3.py defaults partial_rotary_factor to 1.0 when absent
        "llm_sliding_rope_partial": f(sliding.get("partial_rotary_factor", 1.0)),
        "llm_sandwich_norm": u(1 if hp.llm_sandwich else 0),
        # nn.LayerNorm(in_features) in Lfm3AudioProjector: torch default eps
        "proj_ln_eps": f(1e-5),
        "eos_ids": a(tk["eos"]),
        "codebooks": u(hp.codebooks), "codebook_size": u(hp.cb_size), "maskgit_steps": u(cfg["maskgit_steps"]),
        # speech output (TTS contract). Files converted before 2026-12-23 lack these two keys; the runtime
        # defaults them to [4, 4, 4] / codebook_size - 1, which is what this derivation yields for both models.
        "maskgit_schedule": a(sched), "audio_eos_code": u(audio_eos),
        "interleaved_n_text": u(cfg["interleaved_n_text"]), "interleaved_n_audio": u(cfg["interleaved_n_audio"]),
        "depth_hidden": u(hp.d_hidden), "depth_ffn": u(hp.d_ffn), "depth_n_layers": u(len(hp.d_layers)),
        "depth_n_heads": u(hp.d_heads), "depth_n_kv_heads": u(hp.d_kv), "depth_head_dim": u(hp.d_hd),
        "depth_rope_theta": f(drp["rope_theta"]), "depth_norm_eps": f(d["norm_eps"]),
    }
    for k, v in ids.items():
        md[k] = u(v)
    if cfg.get("source_model_type") == OMNI_MODEL_TYPE:
        md["source_model_type"] = ("str", OMNI_MODEL_TYPE)
        omni = {}
        for k, content in OMNI_TOKENS.items():
            if content not in tk["by_content"]:
                raise ContractError(f"Omni token {content} not in added_tokens")
            omni[k] = tk["by_content"][content]
        bad = [(k, omni[k], v) for k, v in cfg["omni_token_ids"].items() if omni[k] != v]
        if bad:
            raise ContractError(f"Omni tokenizer ids disagree with config.json: {bad}")
        for k, v in omni.items():
            md[k] = u(v)
    return {KP + k: v for k, v in md.items()}


# ---------------------------------------------------------------------------
# input helpers
# ---------------------------------------------------------------------------


def resolve_dir(spec: str) -> Path:
    p = Path(spec)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    print(f"Downloading {spec} ...", file=sys.stderr)
    return Path(snapshot_download(spec, allow_patterns=["model.safetensors", "*.json", "*.jinja"]))


def read_header(model_dir: Path) -> dict:
    """{key: shape} from model.safetensors' JSON header (no weights read), else st_header.json."""
    st = model_dir / "model.safetensors"
    if st.exists():
        with open(st, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            h = json.loads(fh.read(n))
    else:
        h = json.loads((model_dir / "st_header.json").read_text(encoding="utf-8"))
    return {k: tuple(v["shape"]) for k, v in h.items() if k != "__metadata__"}


def load_feature_extractor_config(model_dir: Path):
    """preprocessor_config.json, else the `feature_extractor` block of processor_config.json (LFM3-Omni ships
    only the latter). The feature extractor class must be one whose front end the contract implements."""
    fe = load_json(model_dir / "preprocessor_config.json")
    if fe is None:
        fe = (load_json(model_dir / "processor_config.json") or {}).get("feature_extractor")
    if fe is not None and fe.get("feature_extractor_type") not in (None, "Lfm3AudioFeatureExtractor",
                                                                   "Lfm3OmniFeatureExtractor"):
        raise ContractError(f"unsupported feature extractor {fe.get('feature_extractor_type')}")
    return fe


def load_inputs(model_dir: Path) -> tuple:
    """(normalized config, {training key: shape}, {training key: original key}).

    For LFM3-Omni the vision keys (exactly the config-derived set) are dropped here; cfg["omni_vision_skipped"]
    lists them."""
    fe = load_feature_extractor_config(model_dir)
    cfg = normalize_config(load_json(model_dir / "config.json"), fe)
    raw = read_header(model_dir)
    if cfg.get("source_model_type") == OMNI_MODEL_TYPE:
        raw, cfg["omni_vision_skipped"] = split_omni_vision(raw, cfg)
    elif any(k.startswith(OMNI_VISION_ROOTS) for k in raw):
        raise ContractError("vision tensors in a checkpoint whose config is not lfm3_omni")
    names = normalize_keys(raw)
    if any(k != v for k, v in names.items()):
        mp = model_dir / "modeling_lfm3_audio.py"
        if mp.exists():
            verify_rename_table(mp)
        elif cfg.get("source_model_type") == OMNI_MODEL_TYPE:
            print("note: LFM3-Omni checkpoint (HF names); mapped through the LFM3-Audio rename table, whose "
                  "HF side is the Omni module layout", file=sys.stderr)
        else:
            print("note: HF-named checkpoint; modeling_lfm3_audio.py not alongside, using the built-in "
                  "rename table (verified by --self-test)", file=sys.stderr)
    return cfg, {n: raw[o] for n, o in names.items()}, names


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------


def convert(model_dir: Path, out_path: Path, dtype: str = "f16") -> None:
    import gguf
    from safetensors import safe_open

    cfg, header, orig = load_inputs(model_dir)
    hp = hparams(cfg)
    entries, skipped = build_plan(header, hp)
    if dtype == "f32":  # reference-precision artifact: every F16 slot written as F32
        for e in entries:
            e.storage = "f32"
    tk = build_tokenizer(load_json(model_dir / "tokenizer.json"))
    md = build_metadata(cfg, hp, tk, load_json(model_dir / "generation_config.json"))
    fb, win = front_end_tensors(cfg)
    if cfg.get("omni_vision_skipped"):
        print(f"LFM3-Omni: {len(cfg['omni_vision_skipped'])} vision tensors not written "
              f"(vision tower + multi_modal_projector; speech -> text only)")
    print(f"plan: {len(entries)} tensors mapped, {len(skipped)} skipped (tied heads), "
          f"+2 front-end tensors, dtype {dtype}; vocab {len(tk['tokens'])} ({tk['n_base']} base + {tk['n_added']} added), "
          f"{len(tk['merges'])} merges")

    w = gguf.GGUFWriter(str(out_path), ARCH)
    w.add_name("LFM3-Omni-2B" if cfg.get("source_model_type") == OMNI_MODEL_TYPE else "LFM3-Audio-2B")
    for k, (kind, v) in md.items():
        if kind == "u32":
            w.add_uint32(k, v)
        elif kind == "f32":
            w.add_float32(k, v)
        elif kind == "str":
            w.add_string(k, v)
        else:
            w.add_array(k, v)  # Python ints -> GGUF INT32 array
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("lfm3")
    w.add_token_list(tk["tokens"])
    w.add_token_types(tk["types"])  # INT32: 1 normal, 3 control (special), 4 user-defined
    w.add_token_merges(tk["merges"])

    front = [("mel.filters", fb), ("mel.window", win)]
    np_dtype = {"f16": np.float16, "f32": np.float32}
    for name, arr in front:
        w.add_tensor_info(name, arr.shape, np.dtype(np.float32), arr.nbytes)
    for e in entries:
        dt = np.dtype(np_dtype[e.storage])
        w.add_tensor_info(e.name, e.shape, dt, int(np.prod(e.shape)) * dt.itemsize)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, arr in front:
        w.write_tensor_data(arr)

    counts = {"f16": 0, "f32": 0}
    tied_report = []
    with safe_open(str(model_dir / "model.safetensors"), framework="pt") as sf:
        for n_done, e in enumerate(entries, 1):
            t = sf.get_tensor(orig[e.src]).float()
            if e.transform == "squeeze1":
                t = t.squeeze(1)
            elif e.transform == "squeeze_last":
                t = t.squeeze(-1)
            arr = t.numpy().astype(np_dtype[e.storage])
            if tuple(arr.shape) != e.shape:
                raise ContractError(f"{e.name}: runtime shape {arr.shape} != plan {e.shape}")
            if not np.isfinite(arr).all():
                raise ContractError(f"{e.name}: non-finite values after cast to {e.storage}")
            w.write_tensor_data(np.ascontiguousarray(arr))
            counts[e.storage] += 1
            del t, arr
            if n_done % 50 == 0:
                print(f"  {n_done}/{len(entries)}", flush=True)
        for key in skipped:  # is the skipped head really the embedding?
            a = sf.get_tensor(orig[key])
            b = sf.get_tensor(orig[tied_partner(key)])
            if key == "lfm.lm_head.weight" and not (a.shape == b.shape and bool((a == b).all())):
                raise ContractError(f"{orig[key]} is not tied to the embedding; the contract has no untied head")
            tied_report.append(float((a.float() - b.float()).abs().max()))
    w.close()
    print(f"wrote {out_path}: {len(entries) + 2} tensors ({counts['f16']} F16, {counts['f32'] + 2} F32), "
          f"{os.path.getsize(out_path) / 1e9:.3f} GB")
    print(f"skipped tied heads {skipped}: max|head - embedding| = {tied_report}")


# ---------------------------------------------------------------------------
# weight-free self-test
# ---------------------------------------------------------------------------


def _expect_fail(label: str, fn) -> None:
    try:
        fn()
    except ContractError as ex:
        print(f"  ok  negative control '{label}' rejected: {str(ex)[:110]}")
        return
    raise AssertionError(f"negative control '{label}' was NOT rejected")


def slaney_reference(n_freq: int, n_mels: int, fmin: float, fmax: float, sr: int, norm: bool) -> np.ndarray:
    """Independent numpy Slaney mel filter bank (librosa formulation), (n_freq, n_mels)."""
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, math.log(6.4) / 27.0

    def hz2mel(f):
        f = np.asarray(f, dtype=np.float64)
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, f / f_sp)

    def mel2hz(m):
        m = np.asarray(m, dtype=np.float64)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    fft_f = np.linspace(0, sr / 2, n_freq)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fb = np.zeros((n_freq, n_mels))
    for m in range(n_mels):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        up = (fft_f - lo) / (c - lo)
        down = (hi - fft_f) / (hi - c)
        fb[:, m] = np.maximum(0, np.minimum(up, down))
        if norm:
            fb[:, m] *= 2.0 / (hi - lo)
    return fb, pts


def self_test(model_dir: Path) -> None:
    cfg, header, _ = load_inputs(model_dir)
    hp = hparams(cfg)
    print(f"[1] tensor mapping: {len(header)} checkpoint keys")
    entries, skipped = build_plan(header, hp)
    assert len(entries) + len(skipped) == len(header)
    check_unique((e.src, e.name) for e in entries)
    assert all(len(e.name) < 64 for e in entries), "GGUF name >= 64 chars"
    assert all(any(p.match(k) for p in SKIP_PATTERNS) for k in skipped)
    n16 = sum(e.storage == "f16" for e in entries)
    print(f"  ok  {len(entries)} mapped 1:1 ({n16} F16, {len(entries) - n16} F32), "
          f"{len(skipped)} skipped (tied to_logits), name set == config-derived set, all shapes match")
    # negative controls: each must be rejected
    _expect_fail("unknown key", lambda: build_plan({**header, "lfm.model.layers.0.mystery.weight": (4,)}, hp))
    drop = sorted(header)[len(header) // 2]
    _expect_fail(f"dropped {drop}", lambda: build_plan({k: v for k, v in header.items() if k != drop}, hp))
    _expect_fail("duplicate name", lambda: check_unique(
        [(e.src, e.name) for e in entries] + [("alias." + entries[0].src, entries[0].name)]))
    bad = dict(header)
    bad["lfm.model.layers.0.feed_forward.w1.weight"] = (7681, 2048)
    _expect_fail("wrong shape", lambda: build_plan(bad, hp))
    hp_wrong = hparams(cfg)
    hp_wrong.llm_layers = list(reversed(hp.llm_layers))
    _expect_fail("wrong layer types", lambda: build_plan(header, hp_wrong))
    self_test_speech(cfg, hp, header, entries, skipped)

    if cfg.get("source_model_type") == OMNI_MODEL_TYPE:
        self_test_omni(model_dir, cfg, hp, entries)
    else:
        self_test_hf_layout(model_dir, cfg, hp, header, entries, skipped)
    self_test_front_end(model_dir, cfg, hp)


def self_test_speech(cfg: dict, hp: HP, header: dict, entries: list, skipped: list) -> None:
    """Speech output: the depth decoder is written in full, its tied heads are the only skips, and the
    MaskGIT schedule / EOS code metadata follow Lfm3AudioConfig."""
    print("[1c] speech output (depth decoder + codebook embeddings)")
    src_tts = sorted(k for k in header if k.startswith(("codebook_embedding", "depth_linear", "mask_embedding",
                                                       "depthformer.", "depth_embeddings.")))
    written = {e.src for e in entries}
    tied = [k for k in src_tts if k.endswith(".to_logits.weight")]
    loose = [k for k in src_tts if k not in written and k not in tied]
    # the training export carries a to_logits copy per codebook; save_pretrained (LFM3-Omni) drops them
    if loose or sorted(set(skipped) - {"lfm.lm_head.weight"}) != tied or len(tied) not in (0, hp.codebooks):
        raise AssertionError(f"depth decoder coverage: unwritten {loose[:4]}, tied {len(tied)} != {hp.codebooks}")
    names = {e.name for e in entries if e.name.startswith("tts.")}
    want = {n for n in expected_tensors(hp) if n.startswith("tts.")}
    if names != want:
        raise AssertionError(f"tts.* names != config-derived: {sorted(names ^ want)[:6]}")
    print(f"  ok  {len(src_tts)} depth-decoder checkpoint keys: {len(src_tts) - len(tied)} -> {len(names)} tts.* "
          f"tensors ({len(hp.d_layers)} trunk layers, {hp.codebooks} codebook embeddings + norms), "
          f"{len(tied)} tied to_logits skipped")
    sched, eos = speech_schedule(cfg, hp.codebooks, hp.cb_size)
    if (sched, eos) != ([4, 4, 4], 2016) and (hp.codebooks, hp.cb_size) == (12, 2017):
        raise AssertionError(f"maskgit_schedule/audio_eos_code {sched}/{eos} != [4, 4, 4]/2016")
    print(f"  ok  maskgit_schedule {sched} (from {'maskgit_schedule' if cfg.get('maskgit_schedule') else 'maskgit_steps'}),"
          f" audio_eos_code {eos}")
    _expect_fail("schedule not covering the codebooks",
                 lambda: speech_schedule({**cfg, "maskgit_schedule": [4, 4, 3]}, hp.codebooks, hp.cb_size))
    _expect_fail("eos outside the codebook", lambda: speech_schedule({**cfg, "audio_eos_code": hp.cb_size},
                                                                    hp.codebooks, hp.cb_size))
    s5, _ = speech_schedule({"maskgit_steps": 5}, 12, hp.cb_size)
    assert s5 == [2, 2, 2, 2, 4], s5  # upstream: remainder on the last pass
    print(f"  ok  maskgit_steps=5 -> {s5} (upstream remainder rule)")


def self_test_omni(model_dir: Path, cfg: dict, hp: HP, entries: list) -> None:
    print("[1b] LFM3-Omni: vision tensors skipped as an exact config-derived set")
    raw = read_header(model_dir)
    vis = cfg["omni_vision_skipped"]
    print(f"  ok  {len(vis)} vision keys == config-derived set (shapes match); "
          f"{len(raw) - len(vis)} speech/text keys mapped as LFM3-Audio")
    _expect_fail("extra vision key", lambda: split_omni_vision(
        {**raw, "model.vision_tower.layers.0.mystery.weight": (4,)}, cfg))
    _expect_fail("missing vision key", lambda: split_omni_vision(
        {k: v for k, v in raw.items() if k != vis[0]}, cfg))
    bad = dict(raw)
    bad["model.multi_modal_projector.linear_1.weight"] = (4096, 1024)
    _expect_fail("wrong vision shape", lambda: split_omni_vision(bad, cfg))
    _expect_fail("unknown non-vision key", lambda: normalize_keys(
        [*split_omni_vision(raw, cfg)[0], "model.unknown_module.weight"]))
    print("[1c] LFM3-Omni metadata")
    tk = build_tokenizer(load_json(model_dir / "tokenizer.json"))
    md = build_metadata(cfg, hp, tk, load_json(model_dir / "generation_config.json"))
    assert md[KP + "source_model_type"] == ("str", OMNI_MODEL_TYPE)
    print("  ok  " + ", ".join(f"{k}={md[KP + k][1]}" for k in OMNI_TOKENS))
    _expect_fail("Omni config token id mismatch", lambda: build_metadata(
        {**cfg, "omni_token_ids": {**cfg["omni_token_ids"], "image_id": 125029}}, hp, tk, None))


def self_test_hf_layout(model_dir: Path, cfg: dict, hp: HP, header: dict, entries: list, skipped: list) -> None:
    print("[1b] HF (save_pretrained) names and config layout")
    modeling = model_dir / "modeling_lfm3_audio.py"
    verify_rename_table(modeling)
    print(f"  ok  built-in rename table == upstream register_checkpoint_conversion_mapping ({len(RENAMES)} rules)")
    src = modeling.read_text(encoding="utf-8")
    tampered = src.replace('target_patterns="model.audio_projector.linear_2."', 'target_patterns="model.proj2."')
    assert tampered != src
    _expect_fail("changed upstream mapping", lambda: check_rename_table(tampered))

    def to_hf(key):
        hits = [(t, h) for t, h in RENAMES if key.startswith(t)]
        t, h = max(hits, key=lambda x: len(x[0]))
        return h + key[len(t):]

    hf_header = {to_hf(k): v for k, v in header.items()}
    hf_header["lm_head.weight"] = header["lfm.model.embed_tokens.weight"]
    names = normalize_keys(hf_header)
    hf_entries, hf_skipped = build_plan({n: hf_header[o] for n, o in names.items()}, hp)
    assert [(e.name, e.shape, e.storage) for e in hf_entries] == [(e.name, e.shape, e.storage) for e in entries]
    assert sorted(hf_skipped) == sorted(skipped + ["lfm.lm_head.weight"])
    print(f"  ok  {len(hf_header)} HF-named keys -> identical plan; tied lm_head.weight skipped "
          f"(convert() also requires it to equal the embedding)")
    _expect_fail("unknown HF prefix", lambda: normalize_keys([*hf_header, "model.unknown.weight"]))
    _expect_fail("same tensor under both names", lambda: normalize_keys(
        [*header, "model.language_model.embedding_norm.weight"]))
    legacy = load_json(model_dir / "config.json")
    hf_cfg = {  # inverse of Lfm3AudioConfig._convert_legacy_config + Lfm3AudioEncoderConfig legacy names
        "model_type": "lfm3_audio", "text_config": legacy["lfm"], "depth_config": legacy["depthformer"],
        "audio_encoder_config": {"text_config": legacy["encoder"]["lfm"], "num_mel_bins": legacy["encoder"]["dim_in"],
                                 "conv_channels": legacy["encoder"]["dim_conv"],
                                 "hidden_size": legacy["encoder"]["dim_out"],
                                 "sliding_window": legacy["encoder"]["sliding_window"]},
        "num_codebooks": legacy["codebooks"], "codebook_size": legacy["audio_vocab_size"],
        "maskgit_schedule": [4, 4, 4], "interleaved_n_text": legacy["interleaved_n_text"],
        "interleaved_n_audio": legacy["interleaved_n_audio"], "audio_token_id": 125031,
        "audio_out_token_id": 125032, "audio_start_token_id": 125012, "text_end_token_id": 125014,
        "mixed_start_token_id": 125015,
    }
    fe = load_json(model_dir / "preprocessor_config.json")
    tk0 = build_tokenizer(load_json(model_dir / "tokenizer.json"))
    gen = load_json(model_dir / "generation_config.json")
    hf_norm = normalize_config(hf_cfg, fe)
    md_legacy = build_metadata(cfg, hp, tk0, gen)
    md_hf = build_metadata(hf_norm, hparams(hf_norm), tk0, gen)
    assert md_hf == md_legacy, {k: (md_legacy.get(k), md_hf.get(k)) for k in set(md_hf) | set(md_legacy)
                                if md_hf.get(k) != md_legacy.get(k)}
    assert np.array_equal(front_end_tensors(hf_norm)[0], front_end_tensors(cfg)[0])
    print(f"  ok  HF config layout (+ preprocessor_config.json: {fe is not None}) -> identical metadata "
          f"({len(md_hf)} keys) and mel filters")
    bad_ids = dict(hf_cfg, audio_token_id=125030)
    _expect_fail("HF config token id mismatch",
                 lambda: build_metadata(normalize_config(bad_ids, fe), hp, tk0, gen))
    if fe is not None:
        _expect_fail("preprocessor_config.json disagrees", lambda: normalize_config(legacy, {**fe, "hop_length": 200}))



def self_test_front_end(model_dir: Path, cfg: dict, hp: HP) -> None:
    import torch
    from transformers.audio_utils import mel_filter_bank

    print("[2] tokenizer")
    tk = build_tokenizer(load_json(model_dir / "tokenizer.json"))
    md = build_metadata(cfg, hp, tk, load_json(model_dir / "generation_config.json"))
    n = len(tk["tokens"])
    n_ctrl = tk["types"].count(TOKEN_TYPE_CONTROL)
    n_user = tk["types"].count(TOKEN_TYPE_USER_DEFINED)
    assert n == tk["n_base"] + tk["n_added"] and n <= hp.llm_vocab
    print(f"  ok  {n} tokens (ids 0..{n - 1}, no holes; {tk['n_base']} base + {tk['n_added']} added: "
          f"{n_ctrl} CONTROL, {n_user} USER_DEFINED), {len(tk['merges'])} merges")
    print(f"  ok  ids {tk['ids']} eos {tk['eos']} (cross-checked vs config + generation_config)")

    print("[3] mel filter bank / window")
    pp = cfg["preprocessor"]
    fb, win = front_end_tensors(cfg)
    n_freq, n_mels, fmin, fmax, sr = pp["n_fft"] // 2 + 1, pp["n_mels"], pp["f_min"], pp["f_max"], pp["sample_rate"]
    assert fb.shape == (n_freq, n_mels) and fb.dtype == np.float32
    direct = mel_filter_bank(num_frequency_bins=201, num_mel_filters=128, min_frequency=0.0, max_frequency=8000,
                             sampling_rate=16000, norm="slaney", mel_scale="slaney")
    assert np.array_equal(fb, direct.astype(np.float32)), "stored filters != mel_filter_bank()"
    unnorm = mel_filter_bank(num_frequency_bins=201, num_mel_filters=128, min_frequency=0.0, max_frequency=8000,
                             sampling_rate=16000, norm=None, mel_scale="slaney")
    _, pts = slaney_reference(n_freq, n_mels, fmin, fmax, sr, True)
    enorm = 2.0 / (pts[2:] - pts[:-2])  # Slaney area normalisation per filter

    def check_norm(bank):
        nz = unnorm > 1e-6
        ratio = np.where(nz, bank / np.where(nz, unnorm, 1.0), np.nan)
        col = np.nanmedian(ratio, axis=0)
        spread = np.nanmax(np.abs(ratio - col[None, :]), axis=0) / col
        rel = np.abs(col / enorm - 1.0)
        if not (np.all(spread < 1e-4) and np.all(rel < 1e-4)):
            raise ContractError(f"Slaney norm invariant broken: max rel {rel.max():.3e}, max spread {spread.max():.3e}")
        return rel.max()

    rel = check_norm(fb.astype(np.float64))
    print(f"  ok  filters == mel_filter_bank(...) bit-exact; per-filter scale == 2/(f[m+2]-f[m]) (max rel {rel:.1e})")
    ref, _ = slaney_reference(n_freq, n_mels, fmin, fmax, sr, True)
    err = np.abs(fb - ref).max() / np.abs(ref).max()
    assert err < 1e-5, f"independent numpy Slaney differs: {err}"
    area = (fb.astype(np.float64).sum(axis=0) * (sr / 2) / (n_freq - 1))
    print(f"  ok  independent numpy Slaney reimplementation matches (max rel {err:.1e}); "
          f"filter areas (sum*df) median {np.median(area):.4f} min {area.min():.4f} max {area.max():.4f}")
    _expect_fail("norm=None filters", lambda: check_norm(unnorm))
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")  # the HTK bank has empty filters; expected for this control
        _expect_fail("htk-scale filters", lambda: check_norm(mel_filter_bank(
            num_frequency_bins=201, num_mel_filters=128, min_frequency=0.0, max_frequency=8000,
            sampling_rate=16000, norm="slaney", mel_scale="htk")))

    def check_window(wv):
        N = len(wv)
        k = np.arange(N)
        exp = 0.5 - 0.5 * np.cos(2 * np.pi * k / N)
        if not (wv[0] == 0.0 and abs(wv[N // 2] - 1.0) < 1e-7 and np.abs(wv - exp).max() < 1e-6):
            raise ContractError("window is not the periodic Hann window")

    check_window(win)
    assert np.array_equal(win, torch.hann_window(400, periodic=True).numpy())
    print(f"  ok  window: {win.shape[0]} taps, periodic Hann (w[0]=0, w[N/2]=1)")
    _expect_fail("symmetric Hann", lambda: check_window(torch.hann_window(400, periodic=False).numpy()))

    print("[4] metadata")
    for k, (kind, v) in md.items():
        print(f"  {k} = {v}")
    print("SELF-TEST PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert LFM3-Audio to GGUF (arch lfm3audio)")
    ap.add_argument("--input", required=True, help="local model dir or HF repo id")
    ap.add_argument("--output", help="output GGUF path")
    ap.add_argument("--dtype", choices=("f16", "f32"), default="f16",
                    help="storage of the matmul weights (norms/biases/kernels/front end are always F32)")
    ap.add_argument("--self-test", action="store_true", help="weight-free mapping/tokenizer/mel checks")
    args = ap.parse_args()
    model_dir = resolve_dir(args.input)
    if args.self_test:
        self_test(model_dir)
        return 0
    if not args.output:
        ap.error("--output is required unless --self-test")
    out = Path(args.output)
    if out.exists():
        ap.error(f"refusing to overwrite {out}")
    convert(model_dir, out, args.dtype)
    return 0


if __name__ == "__main__":
    sys.exit(main())
