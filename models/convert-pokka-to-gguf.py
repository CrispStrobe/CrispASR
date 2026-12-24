#!/usr/bin/env python3
"""
Convert Pokka TTS (bgub/pokka, Apache-2.0) to a single CrispASR GGUF
(`general.architecture = "pokka"`). Implements the "GGUF contract" section of
docs/pokka/PLAN.md.

ONE file per model variant (Mini / flagship) carrying everything synthesis needs:

  flow_lm.*   Prefix-LM backbone + LSD flow head + EOS head   (pokka-*-pytorch/model.safetensors)
  vocos.*     Pokka Vocos ConvNeXt + iSTFT vocoder            (pokka-vocos/pokka-vocos.safetensors)
  mimi.*      Mimi ENCODER only (voice cloning; the Mimi decoder is unused: Vocos replaces it)
  voice.<id>  the built-in voice presets [T, 32] (raw Mimi latents, pre-speaker_proj)
  frontend.*  text frontend assets as byte blobs: POS tagger, en-US / en-GB lexicons, fr_ipa, ru_stress,
              zh_phrases, readings.{zh,yue} (the latter from the pinned upstream Rust crate data)
  pokka.*     hyper-parameters, generation defaults, tokenizer-v5 vocab + merges, voice registry

Why one file (and not model + vocoder companion): every upstream bundle (pokka-q8,
pokka-mini-q8, pokka-mini-web) embeds its Vocos, the vocoder consumes latents
de-normalised with the backbone's own emb_mean/emb_std, and Mini and flagship are
the only consumers. A companion would add a registry/auto-download edge for ~30 MB
(Q8) of shared weights and a way to pair the wrong files; one GGUF cannot.

Tensor names are the upstream checkpoint names, with exactly these transforms:
  flow_lm.bos_before_voice            [1,1,D]   -> [D]
  flow_lm.speaker_proj_weight         [D,32]    -> flow_lm.speaker_proj.weight
  flow_lm.transformer.layers.{i}.self_attn.v_res_logit [1,1,KV,1] -> [KV]
  mimi.downsample.conv.conv.weight              -> mimi.downsample.conv.weight  (pocket_tts naming)
  dropped: mimi.decoder.*, mimi.decoder_transformer.*, mimi.upsample.*, mimi.quantizer.*
added (computed here in float32 with torch, exactly as the Python reference does):
  flow_lm.flow_net.t_const   [flow_dim]  (time_embed[0](s=0) + time_embed[1](t=1)) / 2  (1-step LSD)
  vocos.window_norm          [n_fft]     torch.hann_window(n_fft, periodic=True) / 1.5
Every other checkpoint key must map; an unmapped key aborts the conversion.

dtype policy (--dtype f16): 2-D mat-mul weights of the backbone / flow MLPs / Vocos
pwconv/up_proj/head and the Mimi encoder convs + transformer -> F16. Norms, biases,
QK-norm, v_res, time-embedding MLP, flow input_proj / final linear, EOS head,
input_linear, speaker_proj, latent stats, Vocos dwconv/pre_conv, voices -> F32.
conditioner.embed -> F16 (upstream ships it F16). --dtype f32 keeps everything F32.
Frontend blobs are I8.

Usage:
    OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 python models/convert-pokka-to-gguf.py \\
        --model-dir bgub/pokka --variant mini --output pokka-mini-f16.gguf --dtype f16
    # --model-dir: an HF repo id (snapshot of the needed subfolders, --revision pinned)
    #              or a local directory laid out like the HF repo.

    # weight-free self-test (safetensors JSON headers via HTTP range reads, or local files):
    python models/convert-pokka-to-gguf.py --model-dir bgub/pokka --variant mini --self-test
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import struct
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HF_REPO = "bgub/pokka"
HF_REVISION = "b446ce463298e0b45565b8885c6ab5d74b5e141e"  # 2026-12-22, pokka 1.0.5 release
UPSTREAM_GIT = "https://github.com/bgub/pokka @ cc510aed41cac4375d09ba1226493b75f26af56d"

VARIANTS = {
    # variant: (pytorch subfolder, yaml name, voices bundle subfolder)
    "mini": ("pokka-mini-pytorch", "model_mini.yaml", "pokka-mini-q8"),
    "flagship": ("pokka-pytorch", "model.yaml", "pokka-q8"),
}
VOCOS_DIR = "pokka-vocos"
FRONTEND_DIR = "frontend"
FRONTEND_ASSETS = ("en_us.json.gz", "en_gb.json.gz", "en_pos.bin.gz", "fr_ipa.json.gz", "ru_stress.json.gz",
                   "zh_phrases.json.gz", "READINGS-LICENSES.txt")
# The zh / yue character readings are compiled into the upstream Rust crate (rust/pokka-core/src/readings.rs
# include_bytes!), not shipped in the HF frontend bundle: take them from the pinned upstream commit.
READINGS_GIT_COMMIT = "cc510aed41cac4375d09ba1226493b75f26af56d"
READINGS_SHA256 = {
    "zh": "660f95091bd6c7cf66b20753eeac6e8d224181159d2dd2b2a7d8ba5ee35d976f",  # pypinyin 0.55.0, MIT
    "yue": "7d506a3ab3bdcb3b0ae2cfe6d377d2e5d949ea928b928d0c291c012b64231f62",  # ToJyutping 3.2.0, BSD-2
}
READINGS_LICENSES_SHA256 = "8b7ba498bd23943bc21c371ff73086cb40c43b8261a3012d3488975e7a368b53"


class ContractError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# hyper-parameters
# ---------------------------------------------------------------------------


@dataclass
class PokkaHP:
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ff_dim: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    n_vocab: int
    latent_dim: int
    z_dim: int  # 0 = none (Mini: transformer output feeds flow/EOS directly)
    flow_dim: int
    flow_depth: int
    freq_embed: int
    four_norm: bool
    prefix_lm: bool
    qk_norm: bool
    gated_attn: bool
    value_residual: bool
    norm_type: str
    ffn_type: str
    flow_type: str
    insert_bos_before_voice: bool
    vocos: dict = field(default_factory=dict)
    mimi: dict = field(default_factory=dict)


def load_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def pokka_hparams(cfg: dict, vocos_cfg: dict) -> PokkaHP:
    fl = cfg["flow_lm"]
    tr = fl["transformer"]
    for key, want in (("norm_type", "rmsnorm"), ("ffn_type", "swiglu")):
        if tr.get(key) != want:
            raise ContractError(f"transformer.{key}={tr.get(key)!r}: this converter implements {want!r} only")
    if fl["flow"].get("type", "lsd") != "lsd":
        raise ContractError(f"flow.type={fl['flow'].get('type')!r}: only 'lsd' is implemented")
    d = int(tr["d_model"])
    nh = int(tr["num_heads"])
    if tr.get("attn_dim") not in (None, d):
        raise ContractError("attn_dim != d_model is not implemented")
    hd = d // nh
    frac = float(tr.get("rotary_dim_fraction", 1.0))
    rot = hd if frac == 1.0 else int(round(hd * frac))
    ff = int(tr.get("dim_feedforward") or d * int(tr["hidden_scale"]))
    lut = fl["lookup_table"]
    if int(lut["dim"]) != d or lut.get("rank") is not None:
        raise ContractError("low-rank / projected lookup table is not implemented")
    mimi = cfg["mimi"]
    se = mimi["seanet"]
    mt = mimi["transformer"]
    return PokkaHP(
        d_model=d,
        n_layers=int(tr["num_layers"]),
        n_heads=nh,
        n_kv_heads=int(tr.get("num_kv_heads") or nh),
        ff_dim=ff,
        head_dim=hd,
        rotary_dim=rot,
        rope_theta=float(tr["max_period"]),
        n_vocab=int(lut["n_bins"]),
        latent_dim=int(mimi["quantizer"]["dimension"]),
        z_dim=int(fl.get("z_dim") or 0),
        flow_dim=int(fl["flow"]["dim"]),
        flow_depth=int(fl["flow"]["depth"]),
        freq_embed=256,  # TimestepEmbedder(frequency_embedding_size=256) default
        four_norm=bool(tr.get("four_norm", False)),
        prefix_lm=bool(tr.get("prefix_lm", False)),
        qk_norm=bool(tr.get("qk_norm", False)),
        gated_attn=bool(tr.get("gated_attn", False)),
        value_residual=bool(tr.get("value_residual", False)),
        norm_type=tr["norm_type"],
        ffn_type=tr["ffn_type"],
        flow_type="lsd",
        insert_bos_before_voice=bool(fl.get("insert_bos_before_voice", False)),
        vocos=dict(vocos_cfg),
        mimi=dict(
            sample_rate=int(mimi["sample_rate"]),
            inner_dim=int(mimi.get("inner_dim") or 32),
            outer_dim=int(mimi.get("outer_dim") or se["dimension"]),
            frame_rate=float(mimi["frame_rate"]),
            seanet_dimension=int(se["dimension"]),
            seanet_n_filters=int(se["n_filters"]),
            seanet_n_residual_layers=int(se["n_residual_layers"]),
            seanet_ratios=[int(r) for r in se["ratios"]],
            seanet_kernel_size=int(se["kernel_size"]),
            seanet_residual_kernel_size=int(se["residual_kernel_size"]),
            seanet_last_kernel_size=int(se["last_kernel_size"]),
            seanet_dilation_base=int(se["dilation_base"]),
            seanet_compress=int(se["compress"]),
            seanet_pad_mode=str(se["pad_mode"]),
            xfmr_d_model=int(mt["d_model"]),
            xfmr_num_heads=int(mt["num_heads"]),
            xfmr_num_layers=int(mt["num_layers"]),
            xfmr_dim_feedforward=int(mt["dim_feedforward"]),
            xfmr_context=int(mt["context"]),
            xfmr_layer_scale_init=float(mt["layer_scale"]),
            xfmr_max_period=float(mt.get("max_period", 10000.0)),
        ),
    )


# ---------------------------------------------------------------------------
# tensor plan
# ---------------------------------------------------------------------------

F32, F16 = "f32", "f16"


def expected_backbone(hp: PokkaHP) -> dict:
    """GGUF name -> torch-order shape, derived from the yaml alone (flow_lm.* only)."""
    d, L, kv = hp.d_model, hp.n_layers, hp.n_kv_heads * hp.head_dim
    gate = d if hp.gated_attn else 0
    out = {
        "flow_lm.bos_before_voice": (d,),
        "flow_lm.bos_emb": (hp.latent_dim,),
        "flow_lm.conditioner.embed.weight": (hp.n_vocab + 1, d),
        "flow_lm.emb_mean": (hp.latent_dim,),
        "flow_lm.emb_std": (hp.latent_dim,),
        "flow_lm.input_linear.weight": (d, hp.latent_dim),
        "flow_lm.out_norm.weight": (d,),
        "flow_lm.out_eos.weight": (1, hp.z_dim or d),
        "flow_lm.out_eos.bias": (1,),
        "flow_lm.speaker_proj.weight": (d, hp.latent_dim),
    }
    if hp.z_dim:
        out["flow_lm.z_proj.weight"] = (hp.z_dim, d)
    for i in range(L):
        p = f"flow_lm.transformer.layers.{i}"
        out[f"{p}.norm1.weight"] = (d,)
        out[f"{p}.norm2.weight"] = (d,)
        if hp.four_norm:
            out[f"{p}.norm1_post.weight"] = (d,)
            out[f"{p}.norm2_post.weight"] = (d,)
        out[f"{p}.self_attn.in_proj.weight"] = (d + gate + 2 * kv, d)
        out[f"{p}.self_attn.out_proj.weight"] = (d, d)
        if hp.qk_norm:
            out[f"{p}.self_attn.q_norm.weight"] = (hp.head_dim,)
            out[f"{p}.self_attn.k_norm.weight"] = (hp.head_dim,)
        if hp.value_residual and i > 0:
            out[f"{p}.self_attn.v_res_logit"] = (hp.n_kv_heads,)
        out[f"{p}.linear1.weight"] = (2 * hp.ff_dim, d)
        out[f"{p}.linear2.weight"] = (d, hp.ff_dim)
    c, cond = hp.flow_dim, hp.z_dim or d
    f = "flow_lm.flow_net"
    out.update({
        f"{f}.cond_embed.weight": (c, cond), f"{f}.cond_embed.bias": (c,),
        f"{f}.input_proj.weight": (c, hp.latent_dim), f"{f}.input_proj.bias": (c,),
        f"{f}.final_layer.adaLN_modulation.1.weight": (2 * c, c),
        f"{f}.final_layer.adaLN_modulation.1.bias": (2 * c,),
        f"{f}.final_layer.linear.weight": (hp.latent_dim, c),
        f"{f}.final_layer.linear.bias": (hp.latent_dim,),
        f"{f}.t_const": (c,),
    })
    for j in range(2):  # LSD: two time conditions
        t = f"{f}.time_embed.{j}"
        out.update({
            f"{t}.freqs": (hp.freq_embed // 2,),
            f"{t}.mlp.0.weight": (c, hp.freq_embed), f"{t}.mlp.0.bias": (c,),
            f"{t}.mlp.2.weight": (c, c), f"{t}.mlp.2.bias": (c,),
            f"{t}.mlp.3.alpha": (c,),
        })
    for i in range(hp.flow_depth):
        r = f"{f}.res_blocks.{i}"
        out.update({
            f"{r}.adaLN_modulation.1.weight": (3 * c, c), f"{r}.adaLN_modulation.1.bias": (3 * c,),
            f"{r}.in_ln.weight": (c,), f"{r}.in_ln.bias": (c,),
            f"{r}.mlp.0.weight": (c, c), f"{r}.mlp.0.bias": (c,),
            f"{r}.mlp.2.weight": (c, c), f"{r}.mlp.2.bias": (c,),
        })
    return out


def expected_vocos(v: dict) -> dict:
    d, L = int(v["dim"]), int(v["num_layers"])
    idim = d * int(v["mult"])
    out = {
        "vocos.pre_conv.conv.weight": (d, int(v["in_dim"]), int(v["pre_kernel_size"])),
        "vocos.pre_conv.conv.bias": (d,),
        "vocos.pre_norm.weight": (d,), "vocos.pre_norm.bias": (d,),
        "vocos.up_proj.weight": (d * int(v["upsample_factor"]), d),
        "vocos.up_proj.bias": (d * int(v["upsample_factor"]),),
        "vocos.up_norm.weight": (d,), "vocos.up_norm.bias": (d,),
        "vocos.final_norm.weight": (d,), "vocos.final_norm.bias": (d,),
        "vocos.head.weight": (int(v["n_fft"]) + 2, d), "vocos.head.bias": (int(v["n_fft"]) + 2,),
        "vocos.window_norm": (int(v["n_fft"]),),
    }
    for i in range(L):
        b = f"vocos.blocks.{i}"
        out.update({
            f"{b}.dwconv.conv.weight": (d, 1, int(v["kernel_size"])), f"{b}.dwconv.conv.bias": (d,),
            f"{b}.norm.weight": (d,), f"{b}.norm.bias": (d,),
            f"{b}.pwconv1.weight": (idim, d), f"{b}.pwconv1.bias": (idim,),
            f"{b}.pwconv2.weight": (d, idim), f"{b}.pwconv2.bias": (d,),
            f"{b}.gamma": (d,),
        })
    return out


MIMI_DROP_PREFIXES = ("mimi.decoder.", "mimi.decoder_transformer.", "mimi.upsample.", "mimi.quantizer.")


def map_model_key(key: str):
    """Checkpoint key of pokka-*-pytorch/model.safetensors -> (gguf name | None to drop, reshape-fn | None)."""
    if key.startswith("mimi."):
        if key.startswith(MIMI_DROP_PREFIXES):
            return None, None
        if key.startswith(("mimi.encoder.", "mimi.encoder_transformer.")):
            return key, None
        if key == "mimi.downsample.conv.conv.weight":
            return "mimi.downsample.conv.weight", None
        raise ContractError(f"unmapped Mimi checkpoint key: {key}")
    if not key.startswith("flow_lm."):
        raise ContractError(f"unmapped checkpoint key (not flow_lm.* / mimi.*): {key}")
    if key == "flow_lm.bos_before_voice":
        return key, lambda a: a.reshape(-1)
    if key == "flow_lm.speaker_proj_weight":
        return "flow_lm.speaker_proj.weight", None
    if key.endswith(".self_attn.v_res_logit"):
        return key, lambda a: a.reshape(-1)
    return key, None


def flow_lm_dtype(name: str, shape: tuple, dtype: str) -> str:
    if dtype == F32 or len(shape) < 2:
        return F32
    keep_f32 = (
        ".time_embed.", ".final_layer.linear.", ".input_proj.", "out_eos.", "input_linear.",
        "speaker_proj.", "bos_", "emb_",
    )
    if any(k in name for k in keep_f32):
        return F32
    return F16


def vocos_dtype(name: str, shape: tuple, dtype: str) -> str:
    if dtype == F32 or len(shape) != 2:
        return F32  # norms, biases, gamma, window, dwconv / pre_conv (3-D) stay F32
    return F16  # up_proj, pwconv1/2, head


def mimi_dtype(name: str, shape: tuple, dtype: str) -> str:
    if dtype == F32 or len(shape) < 2 or int(np.prod(shape)) < 512:
        return F32
    if "norm" in name or "scale" in name:
        return F32
    return F16


@dataclass
class PlanEntry:
    gguf: str
    src_file: str  # "model" | "vocos" | "derived"
    src_key: str | None
    shape: tuple
    out_dtype: str
    reshape: object = None


def build_plan(model_hdr: dict, vocos_hdr: dict, hp: PokkaHP, dtype: str) -> list:
    """model_hdr / vocos_hdr: {key: shape}. Returns the ordered conversion plan; raises on any mismatch."""
    plan: list[PlanEntry] = []
    exp_bb = expected_backbone(hp)
    seen_bb = set()
    mimi_names = []
    for key in sorted(model_hdr):
        name, reshape = map_model_key(key)
        if name is None:
            continue
        shape = tuple(model_hdr[key])
        if reshape is not None:
            shape = tuple(reshape(np.empty(shape, dtype=np.float32)).shape)
        if name.startswith("flow_lm."):
            if name not in exp_bb:
                raise ContractError(f"unexpected flow_lm tensor {key} (-> {name}); not in the yaml-derived contract")
            if exp_bb[name] != shape:
                raise ContractError(f"{key}: shape {shape} != contract {exp_bb[name]}")
            seen_bb.add(name)
            plan.append(PlanEntry(name, "model", key, shape, flow_lm_dtype(name, shape, dtype), reshape))
        else:
            mimi_names.append(name)
            plan.append(PlanEntry(name, "model", key, shape, mimi_dtype(name, shape, dtype), reshape))
    derived = {"flow_lm.flow_net.t_const"}
    missing = sorted(set(exp_bb) - seen_bb - derived)
    if missing:
        raise ContractError(f"checkpoint lacks contracted flow_lm tensors: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    plan.append(PlanEntry("flow_lm.flow_net.t_const", "derived", None, exp_bb["flow_lm.flow_net.t_const"], F32))
    if "mimi.downsample.conv.weight" not in mimi_names or not any(n.startswith("mimi.encoder.") for n in mimi_names):
        raise ContractError("checkpoint lacks the Mimi encoder (voice cloning)")

    exp_v = expected_vocos(hp.vocos)
    seen_v = set()
    for key in sorted(vocos_hdr):
        if key not in exp_v:
            raise ContractError(f"unmapped Vocos checkpoint key: {key}")
        shape = tuple(vocos_hdr[key])
        if exp_v[key] != shape:
            raise ContractError(f"{key}: shape {shape} != contract {exp_v[key]}")
        seen_v.add(key)
        plan.append(PlanEntry(key, "vocos", key, shape, vocos_dtype(key, shape, dtype)))
    missing = sorted(set(exp_v) - seen_v - {"vocos.window_norm"})
    if missing:
        raise ContractError(f"Vocos checkpoint lacks contracted tensors: {missing[:8]}")
    plan.append(PlanEntry("vocos.window_norm", "derived", None, exp_v["vocos.window_norm"], F32))
    names = [e.gguf for e in plan]
    if len(names) != len(set(names)):
        raise ContractError("duplicate GGUF tensor names in plan")
    return plan


# ---------------------------------------------------------------------------
# frontend + tokenizer + voices
# ---------------------------------------------------------------------------

LEX_SEP_KV = b"\x1f"
LEX_SEP_REC = b"\x1e"
READING_SEP = "\x1d"
FRONTEND_LANGUAGES = ("en", "cs", "es", "ar", "ru", "fr", "pt", "de", "it", "zh", "ko", "hi", "tr", "id", "pl", "nl",
                      "vi", "fa", "uk", "yue", "sv", "ur", "th", "bn")  # between the per-character readings of a readings.{zh,yue} row


def encode_lexicon(lex: dict) -> bytes:
    """Misaki-derived en lexicon (word -> IPA str | {POS: IPA | None}) -> sorted byte blob.

    Records `key 0x1F value 0x1E`, sorted by the key's UTF-8 bytes (the runtime binary-searches it,
    exactly like the Rust CompactStrMap). A heteronym value is its JSON object (starts with '{'; an
    IPA string never does). Keys / values never contain 0x1E / 0x1F (checked)."""
    recs = []
    for k, v in lex.items():
        kb = k.encode("utf-8")
        if isinstance(v, str):
            vb = v.encode("utf-8")
            if vb.startswith(b"{"):
                raise ContractError(f"lexicon IPA value starts with '{{': {k!r}")
        elif isinstance(v, dict):
            vb = json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
        else:
            continue  # the Rust loader ignores other JSON types (RawEnLexEntry::Other)
        if any(c in kb + vb for c in (0x1E, 0x1F)):
            raise ContractError(f"lexicon entry contains a separator byte: {k!r}")
        recs.append((kb, vb))
    recs.sort(key=lambda r: r[0])
    for a, b in zip(recs, recs[1:]):
        if a[0] == b[0]:
            raise ContractError(f"duplicate lexicon key {a[0]!r}")
    return b"".join(k + LEX_SEP_KV + v + LEX_SEP_REC for k, v in recs)


def decode_lexicon(blob: bytes) -> dict:
    out = {}
    for rec in blob.split(LEX_SEP_REC):
        if not rec:
            continue
        k, v = rec.split(LEX_SEP_KV, 1)
        vs = v.decode("utf-8")
        out[k.decode("utf-8")] = json.loads(vs) if vs.startswith("{") else vs
    return out


def encode_str_map(pairs: list, what: str) -> bytes:
    """[(key, str value)] -> the same sorted `key 0x1F value 0x1E` blob (runtime pokka_fe::BlobMap)."""
    seen = set()
    recs = []
    for k, v in pairs:
        if not isinstance(k, str) or not isinstance(v, str):
            raise ContractError(f"{what}: non-string entry {k!r}")
        if k in seen:
            raise ContractError(f"{what}: duplicate key {k!r}")
        seen.add(k)
        kb, vb = k.encode("utf-8"), v.encode("utf-8")
        if any(c in kb + vb for c in (0x1E, 0x1F)):
            raise ContractError(f"{what}: entry contains a separator byte: {k!r}")
        recs.append((kb, vb))
    recs.sort(key=lambda r: r[0])
    return b"".join(k + LEX_SEP_KV + v + LEX_SEP_REC for k, v in recs)


def decode_str_map(blob: bytes) -> dict:
    out = {}
    for rec in blob.split(LEX_SEP_REC):
        if rec:
            k, v = rec.split(LEX_SEP_KV, 1)
            out[k.decode("utf-8")] = v.decode("utf-8")
    return out


def _json_pairs(raw_gz: bytes, what: str) -> list:
    """Decompress + parse keeping every (key, value) pair, so a duplicate key cannot silently collapse."""
    return json.loads(gzip.decompress(raw_gz), object_pairs_hook=lambda kv: kv) if raw_gz else []


def multilingual_blobs(fe_dir: Path, pin: dict | None, readings_gz: dict) -> tuple:
    """fr_ipa / ru_stress / zh_phrases (HF frontend/assets, sha256-pinned by frontend-pin.json) and the zh / yue
    character readings (upstream Rust crate data, sha256-pinned here) -> (metadata, {tensor: blob bytes})."""
    meta, blobs = {}, {}
    pins = (pin or {}).get("asset_sha256", {})
    for key in ("fr_ipa", "ru_stress", "zh_phrases"):
        path = fe_dir / "assets" / f"{key}.json.gz"
        if not path.is_file():
            raise ContractError(f"missing frontend asset {path}")
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if not pins.get(key):
            raise ContractError(f"frontend-pin.json has no asset_sha256.{key}")
        if pins[key] != sha:
            raise ContractError(f"{path.name} sha256 {sha} != frontend-pin {pins[key]}")
        pairs = _json_pairs(raw, key)
        if key == "ru_stress":
            # CompactU16Map: word -> stressed-vowel char index (u16)
            for k, v in pairs:
                if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 0xFFFF:
                    raise ContractError(f"ru_stress[{k!r}] = {v!r} is not a u16")
            pairs = [(k, str(v)) for k, v in pairs]
        blob = encode_str_map(pairs, key)
        if decode_str_map(blob) != dict(pairs):
            raise ContractError(f"{key}: blob does not round-trip")
        blobs[f"frontend.{key}"] = blob
        meta[f"pokka.frontend.{key}.sha256_gz"] = sha
    for lang in ("zh", "yue"):
        raw = readings_gz[lang]
        sha = hashlib.sha256(raw).hexdigest()
        if sha != READINGS_SHA256[lang]:
            raise ContractError(f"{lang}.json.gz sha256 {sha} != pinned {READINGS_SHA256[lang]}")
        rows = []
        for k, v in _json_pairs(raw, lang):
            if not isinstance(v, list) or len(v) != len(k) or not all(isinstance(r, str) for r in v):
                raise ContractError(f"readings.{lang}[{k!r}]: expected one reading string per character")
            if any(READING_SEP in r for r in v):
                raise ContractError(f"readings.{lang}[{k!r}] contains the 0x1D separator")
            rows.append((k, READING_SEP.join(v)))
        blob = encode_str_map(rows, f"readings.{lang}")
        blobs[f"frontend.readings.{lang}"] = blob
        meta[f"pokka.frontend.readings.{lang}.sha256_gz"] = sha
    lic = fe_dir / "assets" / "READINGS-LICENSES.txt"
    if not lic.is_file():
        raise ContractError(f"missing {lic} (pypinyin MIT / ToJyutping BSD-2 notice for the readings tables)")
    lic_bytes = lic.read_bytes()
    if hashlib.sha256(lic_bytes).hexdigest() != READINGS_LICENSES_SHA256:
        raise ContractError("READINGS-LICENSES.txt sha256 != pinned")
    meta["pokka.frontend.readings_licenses_txt"] = lic_bytes.decode("utf-8")
    meta["pokka.frontend.readings_source"] = (f"github.com/bgub/pokka@{READINGS_GIT_COMMIT} "
                                              "rust/pokka-core/data/{zh,yue}.json.gz")
    return meta, blobs


def load_readings(readings_src: str | None) -> dict:
    """{lang: zh/yue .json.gz bytes} from a local upstream checkout (or its rust/pokka-core/data dir), else
    downloaded from the pinned commit. The sha256 pin is checked by multilingual_blobs either way."""
    out = {}
    for lang in ("zh", "yue"):
        if readings_src:
            base = Path(readings_src)
            cands = [base / f"{lang}.json.gz", base / "rust" / "pokka-core" / "data" / f"{lang}.json.gz"]
            hit = next((c for c in cands if c.is_file()), None)
            if hit is None:
                raise ContractError(f"--readings-src {base}: no {lang}.json.gz (tried {', '.join(map(str, cands))})")
            out[lang] = hit.read_bytes()
        else:
            url = (f"https://raw.githubusercontent.com/bgub/pokka/{READINGS_GIT_COMMIT}/rust/pokka-core/data/"
                   f"{lang}.json.gz")
            with urllib.request.urlopen(url, timeout=120) as r:
                out[lang] = r.read()
    return out


def tokenizer_arrays(tok: dict) -> tuple:
    if tok["model"]["type"] != "BPE":
        raise ContractError("tokenizer-v5 must be BPE")
    if tok.get("normalizer", {}).get("type") != "NFC" or tok["pre_tokenizer"]["type"] != "ByteLevel":
        raise ContractError("tokenizer-v5 normalizer/pre_tokenizer changed (expected NFC + ByteLevel)")
    vocab = dict(tok["model"]["vocab"])
    for at in tok.get("added_tokens", []):
        vocab[at["content"]] = at["id"]
    n = max(vocab.values()) + 1
    tokens = [None] * n
    for t, i in vocab.items():
        if tokens[i] is not None and tokens[i] != t:
            raise ContractError(f"token id {i} has two strings")
        tokens[i] = t
    if any(t is None for t in tokens):
        raise ContractError("tokenizer ids are not dense")
    merges = []
    for m in tok["model"]["merges"]:
        a, b = (m.split(" ", 1) if isinstance(m, str) else m)
        if " " in a or " " in b:
            raise ContractError(f"merge part contains a space: {m!r}")
        merges.append(f"{a} {b}")
    special = sorted(at["id"] for at in tok.get("added_tokens", []))
    return tokens, merges, special


def read_voice(path: Path) -> np.ndarray:
    from safetensors.numpy import load_file

    t = load_file(str(path))
    data = t["voice_latents"] if "voice_latents" in t else (next(iter(t.values())) if len(t) == 1 else None)
    if data is None:
        raise ContractError(f"{path}: no voice_latents tensor ({list(t)})")
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2 or data.shape[1] != 32:
        raise ContractError(f"{path}: voice shape {data.shape}, expected (T, 32)")
    return np.ascontiguousarray(data.astype(np.float32))


# registry field -> GGUF string-array key (parallel to pokka.voices.ids)
VOICE_FIELDS = {"name": "names", "lang": "langs", "variety": "varieties", "gender": "genders",
                "license": "licenses", "source": "sources"}


def voice_metadata(reg: dict) -> dict:
    voices = reg["voices"]
    ids = [str(v["id"]) for v in voices]
    if len(ids) != len(set(ids)):
        raise ContractError("duplicate voice ids")
    meta = {"pokka.voices.ids": ids, "pokka.voices.version": str(reg.get("version", ""))}
    for f, key in VOICE_FIELDS.items():
        meta[f"pokka.voices.{key}"] = [str(v.get(f) or "") for v in voices]
    meta["pokka.voices.default_by_lang"] = [f"{k}={v}" for k, v in sorted(reg.get("default_by_lang", {}).items())]
    meta["pokka.voices.default_by_variety"] = [f"{k}={v}" for k, v in sorted(reg.get("default_by_variety", {}).items())]
    for k, v in list(reg.get("default_by_lang", {}).items()) + list(reg.get("default_by_variety", {}).items()):
        if v not in ids:
            raise ContractError(f"voice default {k} -> {v} is not a registered voice")
    return meta


def build_metadata(hp: PokkaHP, variant: str, version: str) -> dict:
    v = hp.vocos
    m = hp.mimi
    meta = {
        "general.name": f"pokka-{variant}",
        "general.license": "apache-2.0",
        "general.source.url": "https://huggingface.co/bgub/pokka",
        "pokka.variant": variant,
        "pokka.version": version,
        "pokka.upstream": f"hf {HF_REPO}@{HF_REVISION}; git {UPSTREAM_GIT}",
        # backbone
        "pokka.d_model": hp.d_model, "pokka.n_layers": hp.n_layers, "pokka.n_heads": hp.n_heads,
        "pokka.n_kv_heads": hp.n_kv_heads, "pokka.head_dim": hp.head_dim, "pokka.ff_dim": hp.ff_dim,
        "pokka.rotary_dim": hp.rotary_dim, "pokka.rope_theta": hp.rope_theta, "pokka.rms_eps": 1e-6,
        "pokka.n_vocab": hp.n_vocab, "pokka.latent_dim": hp.latent_dim, "pokka.z_dim": hp.z_dim,
        "pokka.four_norm": hp.four_norm, "pokka.prefix_lm": hp.prefix_lm, "pokka.qk_norm": hp.qk_norm,
        "pokka.gated_attn": hp.gated_attn, "pokka.value_residual": hp.value_residual,
        "pokka.insert_bos_before_voice": hp.insert_bos_before_voice,
        # flow head
        "pokka.flow.type": hp.flow_type, "pokka.flow.dim": hp.flow_dim, "pokka.flow.depth": hp.flow_depth,
        "pokka.flow.num_time_conds": 2, "pokka.flow.freq_embed_size": hp.freq_embed,
        "pokka.flow.time_rms_eps": 1e-5, "pokka.flow.ln_eps": 1e-6, "pokka.flow.lsd_decode_steps": 1,
        # generation defaults (PokkaTTS.generate / pokka._native engine; see PLAN.md "Generation loop")
        "pokka.gen.temperature": 0.25, "pokka.gen.eos_threshold": -4.0, "pokka.gen.steps_after_eos": 2,
        "pokka.gen.min_steps_before_eos": 6, "pokka.gen.max_steps": 300, "pokka.gen.seed": 470,
        "pokka.gen.max_tokens_per_chunk": 280, "pokka.gen.min_tokens_per_chunk": 25,
        "pokka.gen.pause_samples": 5280, "pokka.gen.paragraph_pause_samples": 10800,
        "pokka.gen.edge_fade_samples": 120,
        # vocoder
        "pokka.vocos.in_dim": int(v["in_dim"]), "pokka.vocos.dim": int(v["dim"]),
        "pokka.vocos.n_layers": int(v["num_layers"]), "pokka.vocos.mult": int(v["mult"]),
        "pokka.vocos.pre_kernel_size": int(v["pre_kernel_size"]), "pokka.vocos.pre_right_pad": int(v["pre_right_pad"]),
        "pokka.vocos.kernel_size": int(v["kernel_size"]),
        "pokka.vocos.block_right_pads": [int(x) for x in v["block_right_pads"]],
        "pokka.vocos.upsample_factor": int(v["upsample_factor"]), "pokka.vocos.n_fft": int(v["n_fft"]),
        "pokka.vocos.hop_length": int(v["hop_length"]),
        "pokka.vocos.istft_lookahead_hops": int(v["istft_lookahead_hops"]),
        "pokka.vocos.lookahead_frames": int(v["lookahead_frames"]),
        "pokka.vocos.log_mag_min": float(v["log_mag_min"]), "pokka.vocos.log_mag_max": float(v["log_mag_max"]),
        "pokka.vocos.ln_eps": 1e-6, "pokka.sample_rate": int(v["sample_rate"]),
        # mimi encoder (voice cloning)
        "pokka.has_voice_cloning": True,
        "pokka.voice_clone_max_seconds": 5.0,
    }
    for k, val in m.items():
        meta[f"pokka.mimi.{k}"] = val
    if len(v["block_right_pads"]) != int(v["num_layers"]):
        raise ContractError("vocos block_right_pads length != num_layers")
    la = int(v["pre_right_pad"]) + (int(v["upsample_factor"]) - 1 + sum(int(x) for x in v["block_right_pads"])
                                    + int(v["istft_lookahead_hops"])) // int(v["upsample_factor"])
    if la != int(v["lookahead_frames"]):
        raise ContractError(f"vocos lookahead_frames {v['lookahead_frames']} != derived {la}")
    if int(v["n_fft"]) != 4 * int(v["hop_length"]) or int(v["upsample_factor"]) * int(v["hop_length"]) != 1920:
        raise ContractError("vocos must be the 4-quarter COLA iSTFT at 1920 samples / latent frame")
    return meta


def frontend_payload(fe_dir: Path, pin: dict | None, readings_gz: dict) -> tuple:
    """-> (metadata dict, {tensor name: np.int8 blob})"""
    tok_bytes = (fe_dir / "tokenizer-v5.json").read_bytes()
    tok_sha = hashlib.sha256(tok_bytes).hexdigest()
    if pin and pin.get("tokenizer_sha256") and pin["tokenizer_sha256"] != tok_sha:
        raise ContractError(f"tokenizer-v5.json sha256 {tok_sha} != frontend-pin {pin['tokenizer_sha256']}")
    tokens, merges, special = tokenizer_arrays(json.loads(tok_bytes))
    if pin and int(pin.get("vocab_size", len(tokens))) != len(tokens):
        raise ContractError("tokenizer size != frontend-pin vocab_size")
    meta = {
        "pokka.tokenizer.model": "bpe-bytelevel-nfc",
        "pokka.tokenizer.tokens": tokens,
        "pokka.tokenizer.merges": merges,
        "pokka.tokenizer.special_ids": special,
        "pokka.tokenizer.sha256": tok_sha,
        "pokka.frontend.normalizer_version": str((pin or {}).get("normalizer_version", "5.0.2")),
        # every <|lang|> language except ja (Open JTalk readings are not ported)
        "pokka.frontend.languages": [l for l in FRONTEND_LANGUAGES],
    }
    blobs = {}
    for fname, tname in (("en_us.json.gz", "frontend.lex.en_us"), ("en_gb.json.gz", "frontend.lex.en_gb")):
        raw = (fe_dir / "assets" / fname).read_bytes()
        key = fname.split(".")[0]
        if pin and pin.get("asset_sha256", {}).get(key) and pin["asset_sha256"][key] != hashlib.sha256(raw).hexdigest():
            raise ContractError(f"{fname} sha256 != frontend-pin")
        lex = json.loads(gzip.decompress(raw))
        blob = encode_lexicon(lex)
        if decode_lexicon(blob) != {k: v for k, v in lex.items() if isinstance(v, (str, dict))}:
            raise ContractError(f"{fname}: lexicon blob does not round-trip")
        blobs[tname] = np.frombuffer(blob, dtype=np.int8).copy()
        meta[f"pokka.frontend.{key}.sha256_gz"] = hashlib.sha256(raw).hexdigest()
    pos = gzip.decompress((fe_dir / "assets" / "en_pos.bin.gz").read_bytes())
    if pos[:4] != b"PPOS" or pos[4] != 1 or pos[5] != 0:
        raise ContractError("en_pos.bin: expected PPOS v1 flags 0")
    blobs["frontend.en_pos"] = np.frombuffer(pos, dtype=np.int8).copy()
    meta["pokka.frontend.en_pos.sha256"] = hashlib.sha256(pos).hexdigest()
    ml_meta, ml_blobs = multilingual_blobs(fe_dir, pin, readings_gz)
    meta.update(ml_meta)
    for name, blob in ml_blobs.items():
        blobs[name] = np.frombuffer(blob, dtype=np.int8).copy()
    return meta, blobs


# ---------------------------------------------------------------------------
# sources (HF snapshot or local dir) and safetensors headers
# ---------------------------------------------------------------------------


def resolve_root(spec: str, variant: str, revision: str, weights: bool) -> Path:
    p = Path(spec)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    sub, yml, vbundle = VARIANTS[variant]
    pats = [f"{sub}/{yml}", f"{VOCOS_DIR}/config.json", f"{vbundle}/voices/*", f"{vbundle}/voices/presets/*",
            f"{vbundle}/config.json", f"{FRONTEND_DIR}/tokenizer-v5.json", f"{FRONTEND_DIR}/frontend-pin.json",
            *[f"{FRONTEND_DIR}/assets/{a}" for a in FRONTEND_ASSETS], f"{FRONTEND_DIR}/assets/LICENSES.md",
            "voices/ATTRIBUTION.md", "LICENSE"]
    if weights:
        pats += [f"{sub}/model.safetensors", f"{VOCOS_DIR}/pokka-vocos.safetensors"]
    return Path(snapshot_download(spec, revision=revision, allow_patterns=pats))


def _hf_url(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{path}"


def read_st_header(local: Path | None, url: str | None) -> dict:
    """safetensors JSON header -> {key: shape}; local file, else HTTP range reads (weight-free)."""
    if local is not None and local.is_file():
        with open(local, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
    else:
        def rng(a, b):
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        n = struct.unpack("<Q", rng(0, 7))[0]
        hdr = json.loads(rng(8, 8 + n - 1))
    hdr.pop("__metadata__", None)
    for k, v in hdr.items():
        if v["dtype"] not in ("F32", "F16", "BF16"):
            raise ContractError(f"{k}: unexpected checkpoint dtype {v['dtype']}")
    return {k: tuple(v["shape"]) for k, v in hdr.items()}


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------


def compute_t_const(get, hp: PokkaHP):
    """(time_embed[0](0.) + time_embed[1](1.)) / 2 in float32, as SimpleMLPAdaLN.forward computes it."""
    import torch
    import torch.nn.functional as F

    outs = []
    for j, tval in ((0, 0.0), (1, 1.0)):
        p = f"flow_lm.flow_net.time_embed.{j}"
        freqs = get(f"{p}.freqs")
        t = torch.tensor([[tval]], dtype=torch.float32)
        args = t * freqs
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        h = F.linear(emb, get(f"{p}.mlp.0.weight"), get(f"{p}.mlp.0.bias"))
        h = F.silu(h)
        h = F.linear(h, get(f"{p}.mlp.2.weight"), get(f"{p}.mlp.2.bias"))
        var = 1e-5 + h.var(dim=-1, keepdim=True)  # pocket_tts.modules.mlp._rms_norm (unbiased var)
        outs.append(h * (get(f"{p}.mlp.3.alpha") * torch.rsqrt(var)))
    y = sum(outs) / 2  # SimpleMLPAdaLN: sum(emb(t) ...) / num_time_conds
    return y.reshape(-1)


def convert_frontend_only(spec: str, variant: str, out_path: Path, revision: str, readings_src: str | None) -> None:
    """Weight-free GGUF with only the tokenizer + frontend assets (tests / token-id parity)."""
    import gguf

    root = resolve_root(spec, variant, revision, weights=False)
    pin_path = root / FRONTEND_DIR / "frontend-pin.json"
    pin = json.loads(pin_path.read_text()) if pin_path.is_file() else None
    meta, blobs = frontend_payload(root / FRONTEND_DIR, pin, load_readings(readings_src))
    meta["pokka.frontend_only"] = True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out_path), arch="pokka")
    for k, v in meta.items():
        if isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
        else:
            w.add_array(k, v)
    for name, blob in blobs.items():
        w.add_tensor(name, blob, raw_dtype=gguf.GGMLQuantizationType.I8)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"wrote {out_path} ({out_path.stat().st_size / 2**20:.1f} MiB): tokenizer + {len(blobs)} frontend blobs")


def convert(spec: str, variant: str, out_path: Path, revision: str, dtype: str, no_mimi: bool,
            readings_src: str | None) -> None:
    import gguf
    import torch
    from safetensors import safe_open

    root = resolve_root(spec, variant, revision, weights=True)
    sub, yml, vbundle = VARIANTS[variant]
    cfg = load_yaml(root / sub / yml)
    vcfg = json.loads((root / VOCOS_DIR / "config.json").read_text())
    if vcfg.get("arch") not in ("causal_vocos", "vocos"):
        raise ContractError(f"pokka-vocos arch {vcfg.get('arch')!r}")
    hp = pokka_hparams(cfg, vcfg["config"])
    model_st = root / sub / "model.safetensors"
    vocos_st = root / VOCOS_DIR / "pokka-vocos.safetensors"
    plan = build_plan(read_st_header(model_st, None), read_st_header(vocos_st, None), hp, dtype)
    if no_mimi:
        plan = [e for e in plan if not e.gguf.startswith("mimi.")]
    bundle_cfg = json.loads((root / vbundle / "config.json").read_text()) if (root / vbundle / "config.json").is_file() else {}
    meta = build_metadata(hp, variant, str(bundle_cfg.get("version", f"pokka-{variant}-1.0")))
    if no_mimi:
        meta["pokka.has_voice_cloning"] = False
    pin_path = root / FRONTEND_DIR / "frontend-pin.json"
    pin = json.loads(pin_path.read_text()) if pin_path.is_file() else None
    fe_meta, blobs = frontend_payload(root / FRONTEND_DIR, pin, load_readings(readings_src))
    meta.update(fe_meta)
    reg = json.loads((root / vbundle / "voices" / "voices.json").read_text())
    meta.update(voice_metadata(reg))
    att = root / "voices" / "ATTRIBUTION.md"
    if att.is_file():
        meta["pokka.voices.attribution_md"] = att.read_text(encoding="utf-8")
    lic = root / FRONTEND_DIR / "assets" / "LICENSES.md"
    if lic.is_file():
        meta["pokka.frontend.licenses_md"] = lic.read_text(encoding="utf-8")
    meta["pokka.dtype"] = dtype

    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out_path), arch="pokka", use_temp_file=True)
    for k, v in meta.items():
        if k == "general.name":
            w.add_name(v)
            continue
        if isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, int):
            w.add_uint32(k, v) if v >= 0 else w.add_int32(k, v)
        elif isinstance(v, float):
            w.add_float32(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
        elif isinstance(v, list):
            w.add_array(k, v)
        else:
            raise ContractError(f"metadata {k}: unsupported type {type(v)}")

    files = {"model": safe_open(str(model_st), framework="pt"), "vocos": safe_open(str(vocos_st), framework="pt")}
    get_model = lambda k: files["model"].get_tensor(k).float()  # noqa: E731
    n_written = 0
    for e in plan:
        if e.src_file == "derived":
            if e.gguf == "flow_lm.flow_net.t_const":
                arr = compute_t_const(get_model, hp).numpy()
            else:  # vocos.window_norm
                arr = (torch.hann_window(int(hp.vocos["n_fft"]), periodic=True, dtype=torch.float32) / 1.5).numpy()
        else:
            arr = files[e.src_file].get_tensor(e.src_key).float().numpy()
            if e.reshape is not None:
                arr = e.reshape(arr)
        if tuple(arr.shape) != tuple(e.shape):
            raise ContractError(f"{e.gguf}: loaded shape {arr.shape} != plan {e.shape}")
        if not np.isfinite(arr).all():
            raise ContractError(f"{e.gguf}: non-finite values")
        arr = np.ascontiguousarray(arr.astype(np.float16 if e.out_dtype == F16 else np.float32))
        w.add_tensor(e.gguf, arr)
        n_written += 1
    for name, blob in blobs.items():
        w.add_tensor(name, blob, raw_dtype=gguf.GGMLQuantizationType.I8)
    presets = root / vbundle / "voices" / "presets"
    for vid in meta["pokka.voices.ids"]:
        entry = next(v for v in reg["voices"] if str(v["id"]) == vid)
        vpath = root / vbundle / "voices" / (entry.get("preset_file") or f"presets/{vid}.safetensors")
        if not vpath.is_file():
            vpath = presets / f"{vid}.safetensors"
        w.add_tensor(f"voice.{vid}", read_voice(vpath))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"wrote {out_path} ({out_path.stat().st_size / 2**20:.1f} MiB): {n_written} model tensors, "
          f"{len(blobs)} frontend blobs, {len(meta['pokka.voices.ids'])} voices, dtype {dtype}")


# ---------------------------------------------------------------------------
# weight-free self-test
# ---------------------------------------------------------------------------


def _expect_fail(what: str, fn) -> None:
    try:
        fn()
    except ContractError as e:
        print(f"  ok   fault injection '{what}' rejected: {e}")
        return
    raise SystemExit(f"self-test FAILED: fault injection '{what}' was accepted")


def self_test(spec: str, variant: str, revision: str, readings_src: str | None) -> None:
    import gguf

    root = resolve_root(spec, variant, revision, weights=False)
    sub, yml, vbundle = VARIANTS[variant]
    cfg = load_yaml(root / sub / yml)
    vcfg = json.loads((root / VOCOS_DIR / "config.json").read_text())
    hp = pokka_hparams(cfg, vcfg["config"])
    repo = spec if not Path(spec).is_dir() else HF_REPO
    mh = read_st_header(root / sub / "model.safetensors", _hf_url(repo, revision, f"{sub}/model.safetensors"))
    vh = read_st_header(root / VOCOS_DIR / "pokka-vocos.safetensors",
                        _hf_url(repo, revision, f"{VOCOS_DIR}/pokka-vocos.safetensors"))
    print(f"self-test: variant {variant}, {len(mh)} model + {len(vh)} vocos checkpoint tensors (headers only)")
    for dt in (F16, F32):
        plan = build_plan(mh, vh, hp, dt)
        n16 = sum(e.out_dtype == F16 for e in plan)
        print(f"  ok   plan --dtype {dt}: {len(plan)} tensors ({n16} F16)")
    plan = build_plan(mh, vh, hp, F16)
    dropped = [k for k in mh if map_model_key(k)[0] is None]
    if not dropped or any(not k.startswith(MIMI_DROP_PREFIXES) for k in dropped):
        raise SystemExit("self-test FAILED: only Mimi decoder-side keys may be dropped")
    print(f"  ok   dropped {len(dropped)} Mimi decoder-side keys; every other key mapped")
    for e in plan:
        if e.out_dtype == F16 and (len(e.shape) < 2 or e.gguf.endswith(".bias") or "norm" in e.gguf
                                   or e.gguf.startswith("vocos.blocks.") and "dwconv" in e.gguf):
            raise SystemExit(f"self-test FAILED: {e.gguf} must stay F32")
    print("  ok   dtype policy (norms / biases / small tensors / dwconv stay F32)")
    _expect_fail("unmapped flow_lm key", lambda: build_plan({**mh, "flow_lm.extra.weight": (4, 4)}, vh, hp, F16))
    _expect_fail("unmapped top-level key", lambda: build_plan({**mh, "foo.bar": (4,)}, vh, hp, F16))
    _expect_fail("unmapped vocos key", lambda: build_plan(mh, {**vh, "vocos.extra": (4,)}, hp, F16))
    bad = dict(mh)
    bad["flow_lm.transformer.layers.0.linear1.weight"] = (3 * hp.ff_dim, hp.d_model)
    _expect_fail("wrong shape", lambda: build_plan(bad, vh, hp, F16))
    miss = {k: v for k, v in mh.items() if not k.endswith("layers.3.norm2_post.weight")}
    _expect_fail("missing tensor", lambda: build_plan(miss, vh, hp, F16))
    _expect_fail("missing v_res", lambda: build_plan({k: v for k, v in mh.items() if "layers.5.self_attn.v_res" not in k},
                                                     vh, hp, F16))

    # metadata + frontend + voices written to a real GGUF (no weights) and read back
    pin = json.loads((root / FRONTEND_DIR / "frontend-pin.json").read_text())
    meta = build_metadata(hp, variant, "self-test")
    fe_meta, blobs = frontend_payload(root / FRONTEND_DIR, pin, load_readings(readings_src))
    meta.update(fe_meta)
    reg = json.loads((root / vbundle / "voices" / "voices.json").read_text())
    meta.update(voice_metadata(reg))
    print(f"  ok   tokenizer {len(meta['pokka.tokenizer.tokens'])} tokens / {len(meta['pokka.tokenizer.merges'])} merges;"
          f" lexicon blobs {[f'{k}:{v.size >> 10}KiB' for k, v in blobs.items()]}; {len(meta['pokka.voices.ids'])} voices")
    _expect_fail("lexicon separator byte", lambda: encode_lexicon({"a\x1fb": "x"}))
    rd = load_readings(readings_src)
    _expect_fail("readings sha256 pin", lambda: multilingual_blobs(root / FRONTEND_DIR, pin, {**rd, "yue": rd["zh"]}))
    _expect_fail("frontend asset sha256 pin",
                 lambda: multilingual_blobs(root / FRONTEND_DIR, {**pin, "asset_sha256": {
                     **pin["asset_sha256"], "ru_stress": "0" * 64}}, rd))
    _expect_fail("duplicate key", lambda: encode_str_map([("a", "x"), ("a", "y")], "t"))
    for name in ("frontend.fr_ipa", "frontend.ru_stress", "frontend.zh_phrases", "frontend.readings.zh",
                 "frontend.readings.yue"):
        if name not in blobs:
            raise SystemExit(f"self-test FAILED: {name} missing")
    rz = decode_str_map(blobs["frontend.readings.yue"].tobytes())
    print(f"  ok   multilingual blobs: readings.zh {len(decode_str_map(blobs['frontend.readings.zh'].tobytes()))}, "
          f"readings.yue {len(rz)} rows; licence text {len(meta['pokka.frontend.readings_licenses_txt'])} chars")
    _expect_fail("bad voice default", lambda: voice_metadata({**reg, "default_by_lang": {"en": "nope"}}))
    bad_v = dict(vcfg["config"], lookahead_frames=3)
    _expect_fail("vocos lookahead mismatch", lambda: build_metadata(pokka_hparams(cfg, bad_v), variant, "x"))
    tmpdir = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    with tempfile.TemporaryDirectory(dir=tmpdir, ignore_cleanup_errors=True) as td:
        out = Path(td) / "selftest.gguf"
        w = gguf.GGUFWriter(str(out), arch="pokka")
        for k, v in meta.items():
            if isinstance(v, bool):
                w.add_bool(k, v)
            elif isinstance(v, int):
                w.add_uint32(k, v) if v >= 0 else w.add_int32(k, v)
            elif isinstance(v, float):
                w.add_float32(k, v)
            elif isinstance(v, str):
                w.add_string(k, v)
            else:
                w.add_array(k, v)
        for name, blob in blobs.items():
            w.add_tensor(name, blob, raw_dtype=gguf.GGMLQuantizationType.I8)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        r = gguf.GGUFReader(str(out))
        toks = r.fields["pokka.tokenizer.tokens"]
        got = [bytes(toks.parts[i]).decode("utf-8") for i in toks.data]
        if got != meta["pokka.tokenizer.tokens"]:
            raise SystemExit("self-test FAILED: tokenizer tokens do not round-trip through GGUF")
        for t in r.tensors:
            if bytes(t.data.tobytes()) != blobs[t.name].tobytes():
                raise SystemExit(f"self-test FAILED: blob {t.name} does not round-trip")
        lex = decode_lexicon(bytes(next(t for t in r.tensors if t.name == "frontend.lex.en_us").data.tobytes()))
        print(f"  ok   GGUF round-trip: {len(got)} tokens, {len(r.tensors)} blobs, en_us {len(lex)} entries "
              f"(e.g. 'hello' -> {lex.get('hello')!r})")
        del r, toks  # release the memmap before the (CIFS) temp dir is removed
        import gc

        gc.collect()
        out.unlink(missing_ok=True)
    print("self-test PASSED")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=HF_REPO, help="HF repo id or local dir laid out like bgub/pokka")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="mini")
    ap.add_argument("--revision", default=HF_REVISION)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--dtype", choices=(F16, F32), default=F16)
    ap.add_argument("--no-mimi-encoder", action="store_true", help="drop the Mimi encoder (no voice cloning)")
    ap.add_argument("--self-test", action="store_true", help="weight-free mapping / metadata / frontend checks")
    ap.add_argument("--frontend-only", action="store_true",
                    help="write only the tokenizer + frontend assets (no weights; tests / parity)")
    ap.add_argument("--readings-src", default=None,
                    help="local bgub/pokka checkout (or its rust/pokka-core/data dir) holding zh.json.gz / "
                         "yue.json.gz; default: download them from the pinned upstream commit (sha256-checked)")
    args = ap.parse_args()
    try:
        if args.self_test:
            self_test(args.model_dir, args.variant, args.revision, args.readings_src)
            return 0
        if not args.output:
            ap.error("--output is required unless --self-test")
        if args.frontend_only:
            convert_frontend_only(args.model_dir, args.variant, args.output, args.revision, args.readings_src)
            return 0
        convert(args.model_dir, args.variant, args.output, args.revision, args.dtype, args.no_mimi_encoder,
                args.readings_src)
    except ContractError as e:
        print(f"convert-pokka-to-gguf: CONTRACT ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
