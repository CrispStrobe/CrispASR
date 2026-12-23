#!/usr/bin/env python3
"""
Convert the LiquidCodec audio tokenizer of LiquidAI/LFM3-Audio-2B / LFM3-Omni-2B
(`audio_tokenizer/`, issue #743 speech output) to the CrispASR companion GGUF
`lfm3-liquid-codec-f16.gguf`.

Implements the "Speech output (TTS) — contract" section of
docs/lfm3-audio/PLAN.md (`general.architecture = "liquidcodec"`). Both model
repos ship the same codec: at the pinned revisions the safetensors LFS sha256
(45984a87...) and the JSON header are identical, and the two config.json files
differ only in HF default serialization fields (id2label, return_dict, ...).

Tensors (ggml dims are the reverse of the torch shape):

  decode path (what the runtime uses)
    codec.q_out.{weight,bias}          quantizer.project_out          F16 / F32
    codec.from_q.{weight,bias}         from_quantizer                 F16 / F32
    codec.dec.blk.{i}.*                decoder.lfm.layers.{i}.*       (sub-names of llm.blk.{i}.*)
    codec.dec.out_norm.weight          decoder.lfm.embedding_norm     F32
    codec.dec.lin.{weight,bias}        decoder.lin                    F16 / F32
    codec.istft.window                 decoder.istft.window           F32 (persistent buffer, Hann 1280)
  encode path (carried for future voice cloning)
    codec.frontend.in_proj.{weight,bias}  frontend.in_proj (Conv1d k1, squeezed to [256, 1923])  F16 / F32
    codec.frontend.conv.{weight,bias}     frontend.conv (Conv1d k3 p2, causal crop)             F32
    codec.frontend.out.{weight,bias}      frontend.out (Conv1d k6 s6)                           F32
    codec.enc.blk.{i}.*, codec.enc.out_norm.weight   encoder.lfm.*
    codec.to_q.{weight,bias}           to_quantizer                   F16 / F32
    codec.q_in.{weight,bias}           quantizer.project_in           F16 / F32

LFM3 block sub-names are those of the main converter (convert-lfm3-audio-to-gguf.py):
op_norm / post_op_norm / ffn_norm / post_ffn_norm (F32), conv.{in_proj,out_proj}
(F16), conv.kernel ([H, K] squeezed from [H, 1, K], F32), attn.{q,k,v,o,gate}
(F16), attn.{q_norm,k_norm} (F32), ffn.{w1,w2,w3} (F16).

The LFM3 hyper-parameters of the codec are NOT in config.json: they are the
literals of `LiquidCodecConfig.lfm_config()` in configuration_liquid_codec.py.
This converter carries them as LFM_LITERALS and, whenever that file is present
(the HF snapshot has it), re-reads them from its AST and refuses to convert if
they changed. Likewise the checkpoint rename table at the end of
modeling_liquid_codec.py (`_frontend.` -> `frontend.`, `quantizer.fsq.` ->
`quantizer.`) is re-parsed and must equal RENAMES. The encoder LFM uses
full_attention at layers (2, 4, 6) (`lfm_config()` without a window), the
decoder sliding_attention with `decoder_window`: hence two layer-type arrays.

Every checkpoint key must map to exactly one GGUF name; an unmapped key aborts.
The mapped name set and every shape must equal those derived from config.json
+ LFM_LITERALS alone.

Usage:
    OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 python3 models/convert-liquid-codec-to-gguf.py \\
        --input /path/to/LFM3-Audio-2B --output lfm3-liquid-codec-f16.gguf
    # --input may be the model snapshot (with audio_tokenizer/), the audio_tokenizer dir itself, or an HF id.

    # weight-free self-check (needs audio_tokenizer/config.json and either the
    # safetensors file or st_header.json = its JSON header):
    python3 models/convert-liquid-codec-to-gguf.py --input DIR --self-test
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARCH = "liquidcodec"
KP = ARCH + "."

_HERE = Path(__file__).resolve().parent


def _load_main_converter():
    spec = importlib.util.spec_from_file_location("convert_lfm3_audio_to_gguf", _HERE / "convert-lfm3-audio-to-gguf.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


_M = _load_main_converter()
ContractError = _M.ContractError
LAYER_TYPE_CODE = _M.LAYER_TYPE_CODE
apply_shape_transform = _M.apply_shape_transform
check_unique = _M.check_unique
_expect_fail = _M._expect_fail

# LiquidCodecConfig.lfm_config() literals (configuration_liquid_codec.py, 2026-12-22 revision).
LFM_LITERALS = {
    "intermediate_size": 2304,
    "num_hidden_layers": 8,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "norm_eps": 1e-5,
    "conv_L_cache": 7,
    "conv_bias": False,
    "use_sandwich_norm": True,
    "attention_layers": (2, 4, 6),  # `attention_type if i in (2, 4, 6) else "conv" for i in range(8)`
    "rope_theta": 1_000_000.0,
    "partial_rotary_factor": 1.0,
}

# register_checkpoint_conversion_mapping("liquid_codec", ...) at the end of modeling_liquid_codec.py
RENAMES = [(r"^_frontend\.", "frontend."), (r"^quantizer\.fsq\.", "quantizer.")]
_RE_RENAME = re.compile(r'WeightRenaming\(\s*source_patterns=r"([^"]+)",\s*target_patterns="([^"]+)"\s*,?\s*\)')

# EOS code of the LFM3 depth decoder: one past the codec's last code (Lfm3AudioConfig: audio_eos_code =
# codebook_size - 1 with codebook_size = 2017 = prod(fsq_levels) + 1). Carried here so the runtime can
# cross-check the two GGUFs; the codec itself never sees it.


# ---------------------------------------------------------------------------
# upstream source verification
# ---------------------------------------------------------------------------


def parse_rename_table(src: str) -> list:
    i = src.find('register_checkpoint_conversion_mapping(\n    "liquid_codec"')
    if i < 0:
        i = src.find("register_checkpoint_conversion_mapping(")
    if i < 0:
        raise ContractError("modeling_liquid_codec.py has no register_checkpoint_conversion_mapping")
    return _RE_RENAME.findall(src[i:])


def check_rename_table(src: str) -> None:
    got = parse_rename_table(src)
    if got != RENAMES:
        raise ContractError(f"modeling_liquid_codec.py rename table {got} != converter RENAMES {RENAMES}")


def parse_lfm_literals(src: str) -> dict:
    """Read the literals of LiquidCodecConfig.lfm_config() from configuration_liquid_codec.py by AST."""
    tree = ast.parse(src)
    fn = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "lfm_config"), None)
    if fn is None:
        raise ContractError("configuration_liquid_codec.py has no lfm_config()")
    call = next((n for n in ast.walk(fn) if isinstance(n, ast.Call) and any(k.arg == "intermediate_size"
                                                                           for k in n.keywords)), None)
    if call is None:
        raise ContractError("lfm_config() builds no config with intermediate_size")
    kw = {k.arg: k.value for k in call.keywords if k.arg}
    out = {}
    for name in ("intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
                 "norm_eps", "conv_L_cache", "conv_bias", "use_sandwich_norm"):
        if name not in kw:
            raise ContractError(f"lfm_config() lacks {name}")
        out[name] = ast.literal_eval(kw[name])
    # layer_types=[attention_type if i in (2, 4, 6) else "conv" for i in range(N)]
    lt = kw.get("layer_types")
    if not isinstance(lt, ast.ListComp) or not isinstance(lt.elt, ast.IfExp):
        raise ContractError("lfm_config() layer_types is not the expected list comprehension")
    test = lt.elt.test
    if not (isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.In)):
        raise ContractError("lfm_config() layer_types test is not `i in (...)`")
    if not (isinstance(lt.elt.orelse, ast.Constant) and lt.elt.orelse.value == "conv"):
        raise ContractError("lfm_config() layer_types default is not 'conv'")
    out["attention_layers"] = tuple(ast.literal_eval(test.comparators[0]))
    rng = lt.generators[0].iter
    if not (isinstance(rng, ast.Call) and getattr(rng.func, "id", "") == "range"):
        raise ContractError("lfm_config() layer_types does not iterate range(N)")
    if ast.literal_eval(rng.args[0]) != out["num_hidden_layers"]:
        raise ContractError("lfm_config() layer_types length != num_hidden_layers")
    # rope_parameters={attention_type: {"rope_type": "default", "rope_theta": X, "partial_rotary_factor": Y}}
    rp = kw.get("rope_parameters")
    if not isinstance(rp, ast.Dict) or len(rp.values) != 1:
        raise ContractError("lfm_config() rope_parameters is not a one-entry dict")
    inner = ast.literal_eval(rp.values[0])
    if inner.get("rope_type") != "default":
        raise ContractError(f"lfm_config() rope_type {inner.get('rope_type')} != default")
    out["rope_theta"] = float(inner["rope_theta"])
    out["partial_rotary_factor"] = float(inner.get("partial_rotary_factor", 1.0))
    return out


def check_lfm_literals(src: str) -> None:
    got = parse_lfm_literals(src)
    diff = {k: (got.get(k), v) for k, v in LFM_LITERALS.items() if got.get(k) != v}
    if diff:
        raise ContractError(f"configuration_liquid_codec.py lfm_config() changed (upstream, converter): {diff}")


# ---------------------------------------------------------------------------
# config-derived hyper-parameters
# ---------------------------------------------------------------------------


@dataclass
class CodecHP:
    sample_rate: int
    n_q: int
    fsq_levels: list
    quantizer_dim: int
    encoder_dim: int
    encoder_conv_dim: int
    n_fft: int
    hop: int
    win: int
    frame_stack: int
    decoder_window: int
    # LFM3 trunk (encoder and decoder share the literals)
    n_layers: int
    ffn: int
    heads: int
    kv: int
    hd: int
    conv_k: int
    eps: float
    rope_theta: float
    sandwich: bool
    enc_types: list
    dec_types: list

    @property
    def codebook_size(self) -> int:
        return math.prod(self.fsq_levels)

    @property
    def codebook_dim(self) -> int:
        return len(self.fsq_levels)

    @property
    def stft_features(self) -> int:
        return 3 * (self.n_fft // 2 + 1)


def normalize_codec_config(cfg: dict) -> dict:
    """LiquidCodecConfig.__post_init__: released configs may nest the fields under `model`."""
    out = dict(cfg)
    for k, v in (cfg.get("model") or {}).items():
        if k not in ("encoder_lfm_config", "decoder_lfm_config", "n_output_samples"):
            out[k] = v
    return out


def codec_hparams(cfg: dict, lit: dict = LFM_LITERALS) -> CodecHP:
    cfg = normalize_codec_config(cfg)
    if cfg.get("model_type", "liquid_codec") != "liquid_codec":
        raise ContractError(f"audio_tokenizer model_type {cfg.get('model_type')} != liquid_codec")
    g = lambda k, d: cfg.get(k, d)  # noqa: E731  (LiquidCodecConfig defaults)
    sr = g("sampling_rate", g("sample_rate", 24000))
    if "sample_rate" in cfg and "sampling_rate" in cfg and cfg["sample_rate"] != cfg["sampling_rate"]:
        raise ContractError(f"sample_rate {cfg['sample_rate']} != sampling_rate {cfg['sampling_rate']}")
    levels = list(g("fsq_levels", None) or [8, 7, 6, 6])
    n = lit["num_hidden_layers"]
    att = set(lit["attention_layers"])
    hp = CodecHP(
        sample_rate=int(sr), n_q=int(g("n_q", 12)), fsq_levels=[int(x) for x in levels],
        quantizer_dim=int(g("quantizer_dim", 256)), encoder_dim=int(g("encoder_dim", 512)),
        encoder_conv_dim=int(g("encoder_conv_dim", 256)), n_fft=int(g("stft_n_fft", 1280)),
        hop=int(g("stft_hop_length", 320)), win=int(g("stft_win_length", 1280)),
        frame_stack=int(g("stft_frame_stack", 6)), decoder_window=int(g("decoder_window", 30)),
        n_layers=n, ffn=lit["intermediate_size"], heads=lit["num_attention_heads"], kv=lit["num_key_value_heads"],
        hd=lit["head_dim"], conv_k=lit["conv_L_cache"], eps=float(lit["norm_eps"]),
        rope_theta=float(lit["rope_theta"]), sandwich=bool(lit["use_sandwich_norm"]),
        enc_types=["full_attention" if i in att else "conv" for i in range(n)],
        dec_types=["sliding_attention" if i in att else "conv" for i in range(n)],
    )
    if "frame_samples" in cfg and cfg["frame_samples"] != hp.hop * hp.frame_stack:
        raise ContractError(f"frame_samples {cfg['frame_samples']} != hop * frame_stack {hp.hop * hp.frame_stack}")
    if lit["partial_rotary_factor"] != 1.0:
        raise ContractError("codec RoPE is partial; the contract has full rotation only")
    if lit["conv_bias"]:
        raise ContractError("codec short conv has a bias; the contract has none")
    if hp.heads * hp.hd != hp.encoder_dim:
        raise ContractError(f"heads*head_dim {hp.heads * hp.hd} != encoder_dim {hp.encoder_dim}")
    return hp


# ---------------------------------------------------------------------------
# expected tensors / key mapping
# ---------------------------------------------------------------------------


def expected_tensors(hp: CodecHP) -> dict:
    """{gguf name: (torch-order shape after transform, storage)} derived from config + literals alone."""
    out: dict = {}
    H, Q, E = hp.encoder_dim, hp.quantizer_dim, hp.n_q * hp.codebook_dim
    C = hp.encoder_conv_dim
    for i, t in enumerate(hp.dec_types):
        _M._lfm3_block(out, f"codec.dec.blk.{i}.", H, hp.ffn, hp.heads, hp.kv, hp.hd, hp.conv_k, t, hp.sandwich)
    for i, t in enumerate(hp.enc_types):
        _M._lfm3_block(out, f"codec.enc.blk.{i}.", H, hp.ffn, hp.heads, hp.kv, hp.hd, hp.conv_k, t, hp.sandwich)
    out["codec.dec.out_norm.weight"] = ((H,), "f32")
    out["codec.enc.out_norm.weight"] = ((H,), "f32")
    out["codec.dec.lin.weight"] = ((2 * (hp.n_fft // 2 + 1), H), "f16")
    out["codec.dec.lin.bias"] = ((2 * (hp.n_fft // 2 + 1),), "f32")
    out["codec.istft.window"] = ((hp.win,), "f32")
    if Q != E:  # LiquidCodecQuantizer uses nn.Identity when quantizer_dim == n_q * len(levels)
        out["codec.q_out.weight"] = ((Q, E), "f16")
        out["codec.q_out.bias"] = ((Q,), "f32")
        out["codec.q_in.weight"] = ((E, Q), "f16")
        out["codec.q_in.bias"] = ((E,), "f32")
    out["codec.from_q.weight"] = ((H, Q), "f16")
    out["codec.from_q.bias"] = ((H,), "f32")
    out["codec.to_q.weight"] = ((Q, H), "f16")
    out["codec.to_q.bias"] = ((Q,), "f32")
    out["codec.frontend.in_proj.weight"] = ((C, hp.stft_features), "f16")
    out["codec.frontend.in_proj.bias"] = ((C,), "f32")
    out["codec.frontend.conv.weight"] = ((C, C, 3), "f32")
    out["codec.frontend.conv.bias"] = ((C,), "f32")
    out["codec.frontend.out.weight"] = ((H, C, hp.frame_stack), "f32")
    out["codec.frontend.out.bias"] = ((H,), "f32")
    return out


def rename_key(key: str) -> str:
    for src, dst in RENAMES:
        key = re.sub(src, dst, key)
    return key


_RE_LAYER = re.compile(r"^(encoder|decoder)\.lfm\.layers\.(\d+)\.(.+)$")
_LFM3_TABLE = dict(_M._LFM_OP)
_LFM3_TABLE.update(_M._LFM3_EXTRA)
_FIXED = {
    "decoder.lfm.embedding_norm.weight": ("codec.dec.out_norm.weight", None),
    "encoder.lfm.embedding_norm.weight": ("codec.enc.out_norm.weight", None),
    "decoder.lin.weight": ("codec.dec.lin.weight", None),
    "decoder.lin.bias": ("codec.dec.lin.bias", None),
    "decoder.istft.window": ("codec.istft.window", None),
    "quantizer.project_out.weight": ("codec.q_out.weight", None),
    "quantizer.project_out.bias": ("codec.q_out.bias", None),
    "quantizer.project_in.weight": ("codec.q_in.weight", None),
    "quantizer.project_in.bias": ("codec.q_in.bias", None),
    "from_quantizer.weight": ("codec.from_q.weight", None),
    "from_quantizer.bias": ("codec.from_q.bias", None),
    "to_quantizer.weight": ("codec.to_q.weight", None),
    "to_quantizer.bias": ("codec.to_q.bias", None),
    "frontend.in_proj.weight": ("codec.frontend.in_proj.weight", "squeeze_last"),  # [256, 1923, 1]
    "frontend.in_proj.bias": ("codec.frontend.in_proj.bias", None),
    "frontend.conv.weight": ("codec.frontend.conv.weight", None),
    "frontend.conv.bias": ("codec.frontend.conv.bias", None),
    "frontend.out.weight": ("codec.frontend.out.weight", None),
    "frontend.out.bias": ("codec.frontend.out.bias", None),
}


def map_key(key: str):
    """(gguf name, transform) for a checkpoint key (training or HF names); ContractError if unmapped."""
    k = rename_key(key)
    if k in _FIXED:
        return _FIXED[k]
    m = _RE_LAYER.match(k)
    if m:
        side, idx, rest = m.groups()
        if rest in _LFM3_TABLE:
            sub, transform = _LFM3_TABLE[rest]
            return f"codec.{'dec' if side == 'decoder' else 'enc'}.blk.{idx}.{sub}", transform
    raise ContractError(f"unmapped codec checkpoint key: {key}")


@dataclass
class Entry:
    name: str
    src: str
    transform: object
    shape: tuple
    storage: str


def build_plan(header: dict, hp: CodecHP) -> list:
    mapped = []
    for key in sorted(header):
        name, transform = map_key(key)
        mapped.append((key, name, transform, apply_shape_transform(tuple(header[key]), transform)))
    check_unique((k, n) for k, n, _, _ in mapped)
    expected = expected_tensors(hp)
    got = {n for _, n, _, _ in mapped}
    missing, extra = sorted(set(expected) - got), sorted(got - set(expected))
    if missing or extra:
        raise ContractError(f"GGUF name set != config-derived set: missing={missing[:8]} ({len(missing)}) "
                            f"extra={extra[:8]} ({len(extra)})")
    entries = []
    for key, name, transform, shape in mapped:
        exp_shape, storage = expected[name]
        if tuple(exp_shape) != tuple(shape):
            raise ContractError(f"{name} (from {key}): shape {shape} != config-derived {exp_shape}")
        entries.append(Entry(name, key, transform, tuple(shape), storage))
    return entries


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------


def build_metadata(hp: CodecHP, main_cfg: dict | None) -> dict:
    u = lambda v: ("u32", int(v))  # noqa: E731
    f = lambda v: ("f32", float(v))  # noqa: E731
    a = lambda v: ("arr", [int(x) for x in v])  # noqa: E731
    eos = hp.codebook_size  # LFM3 depth decoder vocabulary = codec codes + 1 EOS code
    if main_cfg is not None:  # cross-check against the LM's config when the snapshot carries it
        lm_cb = main_cfg.get("codebook_size", main_cfg.get("audio_vocab_size"))
        lm_eos = main_cfg.get("audio_eos_code", None if lm_cb is None else lm_cb - 1)
        lm_nq = main_cfg.get("num_codebooks", main_cfg.get("codebooks"))
        if lm_cb is not None and lm_cb != hp.codebook_size + 1:
            raise ContractError(f"LM codebook_size {lm_cb} != codec codes {hp.codebook_size} + 1 (EOS)")
        if lm_eos is not None and lm_eos != eos:
            raise ContractError(f"LM audio_eos_code {lm_eos} != {eos}")
        if lm_nq is not None and lm_nq != hp.n_q:
            raise ContractError(f"LM codebooks {lm_nq} != codec n_q {hp.n_q}")
    md = {
        "sample_rate": u(hp.sample_rate), "n_q": u(hp.n_q), "codebook_size": u(hp.codebook_size),
        "audio_eos_code": u(eos), "fsq_levels": a(hp.fsq_levels), "quantizer_dim": u(hp.quantizer_dim),
        "encoder_dim": u(hp.encoder_dim), "encoder_conv_dim": u(hp.encoder_conv_dim),
        "frame_stack": u(hp.frame_stack), "n_fft": u(hp.n_fft), "hop_length": u(hp.hop), "win_length": u(hp.win),
        "decoder_window": u(hp.decoder_window),
        "lfm_n_layers": u(hp.n_layers), "lfm_ffn": u(hp.ffn), "lfm_n_heads": u(hp.heads),
        "lfm_n_kv_heads": u(hp.kv), "lfm_head_dim": u(hp.hd), "lfm_conv_kernel": u(hp.conv_k),
        "lfm_rope_theta": f(hp.rope_theta), "lfm_norm_eps": f(hp.eps),
        # decoder trunk (the decode path); the encoder trunk is full attention at the same indices
        "lfm_layer_types": a(LAYER_TYPE_CODE[t] for t in hp.dec_types),
        "enc_lfm_layer_types": a(LAYER_TYPE_CODE[t] for t in hp.enc_types),
        "lfm_sandwich_norm": u(1 if hp.sandwich else 0),
    }
    return {KP + k: v for k, v in md.items()}


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------


def resolve_codec_dir(spec: str, revision: str | None = None) -> tuple:
    """(codec dir with config.json + model.safetensors, model snapshot dir or None)."""
    p = Path(spec)
    if not p.exists():
        from huggingface_hub import snapshot_download
        print(f"Downloading {spec} audio_tokenizer/ ...", file=sys.stderr)
        p = Path(snapshot_download(spec, revision=revision,
                                   allow_patterns=["audio_tokenizer/*", "config.json", "*liquid_codec.py"]))
    if (p / "audio_tokenizer" / "config.json").exists():
        return p / "audio_tokenizer", p
    if (p / "config.json").exists():
        parent = p.parent if (p.parent / "modeling_liquid_codec.py").exists() else None
        return p, parent
    raise ContractError(f"{spec}: no audio_tokenizer/config.json")


def read_header(codec_dir: Path) -> dict:
    """{key: shape} (and {key: dtype}) from the safetensors JSON header, else st_header.json."""
    st = codec_dir / "model.safetensors"
    if st.exists():
        with open(st, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            h = json.loads(fh.read(n))
    else:
        h = json.loads((codec_dir / "st_header.json").read_text(encoding="utf-8"))
    return {k: tuple(v["shape"]) for k, v in h.items() if k != "__metadata__"}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None


def verify_sources(snap: Path | None) -> None:
    """Re-derive LFM_LITERALS / RENAMES from the upstream files when present."""
    if snap is None:
        print("note: configuration_liquid_codec.py / modeling_liquid_codec.py not alongside; using the built-in "
              "literals and rename table (verified by --self-test)", file=sys.stderr)
        return
    for fname, check in (("configuration_liquid_codec.py", check_lfm_literals),
                         ("modeling_liquid_codec.py", check_rename_table)):
        fp = snap / fname
        if fp.exists():
            check(fp.read_text(encoding="utf-8"))
            print(f"verified {fname} against the converter")
        else:
            print(f"note: {fname} not in the snapshot; built-in values used", file=sys.stderr)


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------


def convert(spec: str, out_path: Path, revision: str | None = None, dtype: str = "f16") -> None:
    import gguf
    import torch
    from safetensors import safe_open

    codec_dir, snap = resolve_codec_dir(spec, revision)
    verify_sources(snap)
    hp = codec_hparams(load_json(codec_dir / "config.json"))
    header = read_header(codec_dir)
    entries = build_plan(header, hp)
    if dtype == "f32":  # reference-precision artifact (tiny parity tests): every F16 slot written as F32
        for e in entries:
            e.storage = "f32"
    md = build_metadata(hp, load_json(snap / "config.json") if snap else None)
    print(f"dtype {dtype}; plan: {len(entries)} codec tensors; codebook {hp.codebook_size} = prod{hp.fsq_levels}; "
          f"decoder layers {hp.dec_types}")

    np_dtype = {"f16": np.float16, "f32": np.float32}
    w = gguf.GGUFWriter(str(out_path), ARCH)
    w.add_name("LiquidCodec (LFM3-Audio-2B / LFM3-Omni-2B audio_tokenizer)")
    for k, (kind, v) in md.items():
        if kind == "u32":
            w.add_uint32(k, v)
        elif kind == "f32":
            w.add_float32(k, v)
        else:
            w.add_array(k, v)
    for e in entries:
        dt = np.dtype(np_dtype[e.storage])
        w.add_tensor_info(e.name, e.shape, dt, int(np.prod(e.shape)) * dt.itemsize)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    counts = {"f16": 0, "f32": 0}
    with safe_open(str(codec_dir / "model.safetensors"), framework="pt") as sf:
        for e in entries:
            t = sf.get_tensor(e.src).float()
            if e.transform == "squeeze1":
                t = t.squeeze(1)
            elif e.transform == "squeeze_last":
                t = t.squeeze(-1)
            if e.name == "codec.istft.window":
                ref = torch.hann_window(hp.win, dtype=torch.float32)
                err = float((t - ref).abs().max())
                if err > 1e-6:
                    raise ContractError(f"decoder.istft.window is not the periodic Hann({hp.win}) (max err {err})")
            arr = t.numpy().astype(np_dtype[e.storage])
            if tuple(arr.shape) != e.shape:
                raise ContractError(f"{e.name}: runtime shape {arr.shape} != plan {e.shape}")
            if not np.isfinite(arr).all():
                raise ContractError(f"{e.name}: non-finite values after cast to {e.storage}")
            w.write_tensor_data(np.ascontiguousarray(arr))
            counts[e.storage] += 1
    w.close()
    print(f"wrote {out_path}: {len(entries)} tensors ({counts['f16']} F16, {counts['f32']} F32), "
          f"{os.path.getsize(out_path) / 1e6:.1f} MB")


# ---------------------------------------------------------------------------
# weight-free self-test
# ---------------------------------------------------------------------------


def self_test(spec: str) -> None:
    codec_dir, snap = resolve_codec_dir(spec)
    cfg = load_json(codec_dir / "config.json")
    header = read_header(codec_dir)
    print(f"self-test: {codec_dir} ({len(header)} checkpoint tensors)")
    if snap is not None and (snap / "configuration_liquid_codec.py").exists():
        lit = parse_lfm_literals((snap / "configuration_liquid_codec.py").read_text(encoding="utf-8"))
        if {k: lit[k] for k in LFM_LITERALS} != LFM_LITERALS:
            raise AssertionError(f"lfm_config literals {lit} != {LFM_LITERALS}")
        print(f"  ok  lfm_config() literals re-read from configuration_liquid_codec.py: {lit}")
    else:
        print("  --  configuration_liquid_codec.py absent: literals not re-read")
    if snap is not None and (snap / "modeling_liquid_codec.py").exists():
        src = (snap / "modeling_liquid_codec.py").read_text(encoding="utf-8")
        check_rename_table(src)
        print(f"  ok  rename table re-read from modeling_liquid_codec.py: {parse_rename_table(src)}")
        _expect_fail("rename table changed",
                     lambda: check_rename_table(src.replace('target_patterns="frontend."', 'target_patterns="fe."')))
    hp = codec_hparams(cfg)
    entries = build_plan(header, hp)
    assert len(entries) == len(header), (len(entries), len(header))
    exp = expected_tensors(hp)
    print(f"  ok  {len(entries)} keys -> {len(exp)} GGUF names, every shape config-derived; "
          f"layers dec={hp.dec_types} enc={hp.enc_types}")
    dec_names = [n for n in exp if n.startswith(("codec.dec.", "codec.q_out.", "codec.from_q.", "codec.istft."))]
    print(f"  ok  decode path: {len(dec_names)} tensors; encode path: {len(exp) - len(dec_names)}")
    md = build_metadata(hp, load_json(snap / "config.json") if snap else None)
    want = {"liquidcodec.codebook_size": ("u32", 2016), "liquidcodec.audio_eos_code": ("u32", 2016),
            "liquidcodec.fsq_levels": ("arr", [8, 7, 6, 6]), "liquidcodec.n_q": ("u32", 12),
            "liquidcodec.lfm_layer_types": ("arr", [0, 0, 2, 0, 2, 0, 2, 0]),
            "liquidcodec.enc_lfm_layer_types": ("arr", [0, 0, 1, 0, 1, 0, 1, 0]),
            "liquidcodec.frame_stack": ("u32", 6), "liquidcodec.hop_length": ("u32", 320),
            "liquidcodec.decoder_window": ("u32", 30), "liquidcodec.sample_rate": ("u32", 24000)}
    bad = {k: (md.get(k), v) for k, v in want.items() if md.get(k) != v}
    if bad:
        raise AssertionError(f"metadata != contract: {bad}")
    print(f"  ok  {len(md)} metadata keys; contract values {sorted(want)} match")
    # storage policy: matmuls F16, everything else F32
    for e in entries:
        mat = e.name.endswith((".weight",)) and len(e.shape) == 2 and not e.name.endswith(".conv.kernel")
        if (e.storage == "f16") != mat:
            raise AssertionError(f"storage policy: {e.name} {e.shape} -> {e.storage}")
    print("  ok  storage: 2-D matmul weights F16; norms, biases, conv kernels, window F32")
    # FSQ decode basis (contract: latent = ((code // basis) % levels - levels//2) / (levels//2))
    basis = [math.prod(hp.fsq_levels[:i]) for i in range(len(hp.fsq_levels))]
    codes = np.arange(hp.codebook_size)
    digits = np.stack([(codes // b) % lv for b, lv in zip(basis, hp.fsq_levels)], -1)
    assert len({tuple(r) for r in digits}) == hp.codebook_size, "FSQ code -> digit map not bijective"
    print(f"  ok  FSQ basis {basis}: codes 0..{hp.codebook_size - 1} map bijectively to level tuples")

    # negative controls
    _expect_fail("unmapped key", lambda: build_plan({**header, "decoder.lin.extra": (1,)}, hp))
    _expect_fail("missing key", lambda: build_plan({k: v for k, v in header.items() if k != "decoder.lin.bias"}, hp))
    _expect_fail("wrong shape", lambda: build_plan({**header, "decoder.lin.weight": (1282, 256)}, hp))
    k0 = next(k for k in header if k.startswith("frontend."))
    renamed = {("_" + k if k == k0 else k): v for k, v in header.items()}
    build_plan(renamed, hp)  # training name `_frontend.` maps too
    print("  ok  training-name `_frontend.` key maps through the rename table")
    _expect_fail("duplicate after rename", lambda: build_plan({**header, "_" + k0: header[k0]}, hp))
    _expect_fail("decoder_window/types tampered",
                 lambda: build_plan(header, codec_hparams(cfg, {**LFM_LITERALS, "attention_layers": (1, 3, 5)})))
    if snap is not None and (snap / "configuration_liquid_codec.py").exists():
        src = (snap / "configuration_liquid_codec.py").read_text(encoding="utf-8")
        _expect_fail("lfm_config intermediate_size changed",
                     lambda: check_lfm_literals(src.replace("intermediate_size=2304", "intermediate_size=2048")))
        _expect_fail("lfm_config attention layers changed",
                     lambda: check_lfm_literals(src.replace("i in (2, 4, 6)", "i in (1, 4, 6)")))
    if snap is not None and load_json(snap / "config.json") is not None:
        mc = load_json(snap / "config.json")
        bad_cfg = dict(mc)
        bad_cfg["audio_vocab_size" if "audio_vocab_size" in mc else "codebook_size"] = 2049
        _expect_fail("LM codebook size disagrees", lambda: build_metadata(hp, bad_cfg))
    print("self-test PASSED")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", required=True, help="model snapshot dir, audio_tokenizer dir, or HF id")
    ap.add_argument("--output", type=Path, help="output GGUF (lfm3-liquid-codec-f16.gguf)")
    ap.add_argument("--revision", default=None, help="HF revision when --input is a repo id")
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16", help="matmul storage (default f16, the contract)")
    ap.add_argument("--self-test", action="store_true", help="weight-free mapping/metadata checks")
    args = ap.parse_args()
    if args.self_test:
        self_test(args.input)
        return 0
    if args.output is None:
        ap.error("--output is required unless --self-test")
    convert(args.input, args.output, args.revision, args.dtype)
    return 0


if __name__ == "__main__":
    sys.exit(main())
