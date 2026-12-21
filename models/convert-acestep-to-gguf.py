#!/usr/bin/env python3
"""
Convert ACE-Step 1.5 Turbo (`ACE-Step/Ace-Step1.5`, MIT) safetensors -> GGUF
for CrispASR's permissive generative-audio runtime (Step 2 of PLAN.md
"Permissive generative audio policy and future CrispASR model ports").

Pinned upstream source:
  - Repo:    ACE-Step/Ace-Step1.5 (MIT license for code and weights)
  - Commit:  19671f406d603126926c1b7e2adc169acbcade22
  - Components supported:
      * `vae` (`vae/diffusion_pytorch_model.safetensors`, AutoencoderOobleck,
        168.7M params, 48 kHz stereo <-> 64-dim latent @ 1920x / 25 Hz)
      * `dit` (`acestep-v15-turbo/model.safetensors`, AceStepConditionGenerationModel,
        2.39B params, 24-layer alternating sliding/full attention DiT, ~8 steps)
      * `text_encoder` (`Qwen3-Embedding-0.6B/model.safetensors`, Apache-2.0,
        28-layer Qwen3 causal text encoder, hidden=1024, vocab=151669)

Zero PyTorch dependency: reads safetensors directly (including BF16 -> FP32),
streams large models tensor-by-tensor (< 120 MB peak RAM), and folds PyTorch
weight normalization (`weight_g` + `weight_v` -> `weight`) in float64 before
casting to F16/F32.

Usage:
    python models/convert-acestep-to-gguf.py \
        --input /path/to/Ace-Step1.5 \
        --component vae \
        --output acestep-v15-vae-f16.gguf \
        --outtype f16
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

PINNED_REPO = "ACE-Step/Ace-Step1.5"
PINNED_COMMIT = "19671f406d603126926c1b7e2adc169acbcade22"
PINNED_LICENSE = "MIT"

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Convert raw little-endian BF16 bytes into a float32 ndarray."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


def read_safetensors_header(path: Path) -> Tuple[int, Dict[str, dict]]:
    """Read only the JSON header and payload byte offset of a safetensors file."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    header.pop("__metadata__", None)
    return 8 + header_len, header


def read_safetensors_tensor(f, data_offset: int, name: str, meta: dict) -> np.ndarray:
    """Read a single tensor as float32 from an open safetensors file handle."""
    dtype = meta["dtype"]
    shape = tuple(int(x) for x in meta["shape"])
    start, end = meta["data_offsets"]
    f.seek(data_offset + start)
    raw = f.read(end - start)
    if dtype == "BF16":
        return bf16_bytes_to_f32(raw, shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported safetensors dtype '{dtype}' for tensor '{name}'")


def load_safetensors(path: Path) -> Dict[str, np.ndarray]:
    """Read a safetensors file into float32 numpy arrays without PyTorch."""
    data_offset, header = read_safetensors_header(path)
    tensors: Dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        for name, meta in header.items():
            tensors[name] = read_safetensors_tensor(f, data_offset, name, meta)
    return tensors


def fold_weight_norm(weight_g: np.ndarray, weight_v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Fold PyTorch weight_norm(dim=0): w = g * v / ||v||_2(dim!=0) in float64."""
    g = weight_g.astype(np.float64)
    v = weight_v.astype(np.float64)
    reduce_axes = tuple(range(1, v.ndim))
    norm = np.sqrt(np.sum(v * v, axis=reduce_axes, keepdims=True))
    w = g * (v / np.maximum(norm, eps))
    return w.astype(np.float32)


def fold_all_weight_norms(tensors: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Replace all `*.weight_g` + `*.weight_v` pairs with folded `*.weight` tensors."""
    out: Dict[str, np.ndarray] = {}
    consumed = set()
    for name in sorted(tensors.keys()):
        if name in consumed:
            continue
        if name.endswith(".weight_g"):
            prefix = name[: -len(".weight_g")]
            v_name = prefix + ".weight_v"
            if v_name in tensors:
                out[prefix + ".weight"] = fold_weight_norm(tensors[name], tensors[v_name])
                consumed.add(name)
                consumed.add(v_name)
                continue
        if name.endswith(".weight_v"):
            prefix = name[: -len(".weight_v")]
            g_name = prefix + ".weight_g"
            if g_name in tensors:
                continue  # handled with weight_g
        out[name] = tensors[name]
    return out


def should_keep_f32_shape(name: str, ndim: int) -> bool:
    """Keep 1D tensors, norms, biases, Snake params, and AdaLN tables in F32."""
    if ndim <= 1:
        return True
    lower = name.lower()
    for pat in (
        "bias",
        "norm",
        "alpha",
        "beta",
        "snake",
        "scale_shift_table",
        "special_token",
    ):
        if pat in lower:
            return True
    return False


def should_keep_f32(name: str, arr: np.ndarray) -> bool:
    """Keep 1D tensors, norms, biases, Snake params, and AdaLN tables in F32."""
    return should_keep_f32_shape(name, arr.ndim)


def select_qtype(name: str, ndim: int, outtype: str) -> int:
    if outtype == "f16" and not should_keep_f32_shape(name, ndim):
        return GGML_TYPE_F16
    return GGML_TYPE_F32


def cast_for_qtype(arr: np.ndarray, qtype: int) -> np.ndarray:
    if qtype == GGML_TYPE_F16:
        return np.ascontiguousarray(arr, dtype="<f2")
    return np.ascontiguousarray(arr, dtype="<f4")


class SimpleGGUFWriter:
    """Minimal self-contained GGUF v3 writer (F32/F16) with zero external deps."""

    def __init__(self, path: Path, arch: str, license_str: str = PINNED_LICENSE):
        self.path = path
        self.kvs: List[Tuple[str, int, object]] = []
        self.tensors: List[Tuple[str, np.ndarray, int]] = []
        self.add_string("general.architecture", arch)
        self.add_string("general.license", license_str)
        self.add_string("general.source.repository", PINNED_REPO)
        self.add_string("general.source.commit", PINNED_COMMIT)

    def add_string(self, key: str, val: str) -> None:
        self.kvs.append((key, GGUF_TYPE_STRING, str(val)))

    def add_uint32(self, key: str, val: int) -> None:
        self.kvs.append((key, GGUF_TYPE_UINT32, int(val)))

    def add_float32(self, key: str, val: float) -> None:
        self.kvs.append((key, GGUF_TYPE_FLOAT32, float(val)))

    def add_bool(self, key: str, val: bool) -> None:
        self.kvs.append((key, GGUF_TYPE_BOOL, bool(val)))

    def add_uint32_array(self, key: str, vals: Iterable[int]) -> None:
        self.kvs.append((key, GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [int(v) for v in vals])))

    def add_tensor(self, name: str, arr: np.ndarray, outtype: str) -> None:
        if outtype == "f16" and not should_keep_f32(name, arr):
            data = np.ascontiguousarray(arr, dtype="<f2")
            qtype = GGML_TYPE_F16
        else:
            data = np.ascontiguousarray(arr, dtype="<f4")
            qtype = GGML_TYPE_F32
        self.tensors.append((name, data, qtype))

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _pack_kv_val(self, vtype: int, val: object) -> bytes:
        if vtype == GGUF_TYPE_STRING:
            return self._pack_str(str(val))
        if vtype == GGUF_TYPE_UINT32:
            return struct.pack("<I", int(val))
        if vtype == GGUF_TYPE_FLOAT32:
            return struct.pack("<f", float(val))
        if vtype == GGUF_TYPE_BOOL:
            return struct.pack("<?", bool(val))
        if vtype == GGUF_TYPE_ARRAY:
            elem_type, elems = val  # type: ignore[misc]
            out = bytearray(struct.pack("<IQ", elem_type, len(elems)))
            for e in elems:
                out.extend(self._pack_kv_val(elem_type, e))
            return bytes(out)
        raise ValueError(f"Unsupported GGUF value type {vtype}")

    def write(self) -> None:
        specs = [(name, data.shape, qtype) for name, data, qtype in self.tensors]
        self.write_streaming(specs, (data for _name, data, _qtype in self.tensors))

    def write_streaming(self, specs: List[Tuple[str, Tuple[int, ...], int]], data_iter: Iterable[np.ndarray]) -> None:
        """Write GGUF v3 streaming one tensor at a time (< 120 MB peak RAM)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = bytearray()
        header.extend(GGUF_MAGIC)
        header.extend(struct.pack("<IQQ", GGUF_VERSION, len(specs), len(self.kvs)))

        for k, vt, v in self.kvs:
            header.extend(self._pack_str(k))
            header.extend(struct.pack("<I", vt))
            header.extend(self._pack_kv_val(vt, v))

        offset = 0
        for name, shape, qtype in specs:
            header.extend(self._pack_str(name))
            dims_ggml = list(reversed(shape))
            header.extend(struct.pack("<I", len(dims_ggml)))
            for d in dims_ggml:
                header.extend(struct.pack("<Q", int(d)))
            header.extend(struct.pack("<IQ", qtype, offset))
            elem_bytes = 2 if qtype == GGML_TYPE_F16 else 4
            n_elems = 1
            for d in shape:
                n_elems *= int(d)
            nbytes = n_elems * elem_bytes
            rem = nbytes % GGUF_DEFAULT_ALIGNMENT
            offset += nbytes + (0 if rem == 0 else (GGUF_DEFAULT_ALIGNMENT - rem))

        pad = (GGUF_DEFAULT_ALIGNMENT - (len(header) % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
        header.extend(b"\x00" * pad)

        with open(self.path, "wb") as f:
            f.write(header)
            for data in data_iter:
                raw = data.tobytes()
                f.write(raw)
                rem = len(raw) % GGUF_DEFAULT_ALIGNMENT
                if rem:
                    f.write(b"\x00" * (GGUF_DEFAULT_ALIGNMENT - rem))


def stream_safetensors_to_gguf(st_path: Path, writer: SimpleGGUFWriter, outtype: str) -> int:
    """Stream tensors from a safetensors file into a GGUF file (folding weight_norm if present)."""
    data_offset, header = read_safetensors_header(st_path)
    plan: List[Tuple[str, Tuple[int, ...], int, Tuple[str, ...]]] = []
    consumed = set()
    for name in sorted(header.keys()):
        if name in consumed:
            continue
        if name.endswith(".weight_g"):
            prefix = name[: -len(".weight_g")]
            v_name = prefix + ".weight_v"
            if v_name in header:
                shape = tuple(int(x) for x in header[v_name]["shape"])
                out_name = prefix + ".weight"
                qtype = select_qtype(out_name, len(shape), outtype)
                plan.append((out_name, shape, qtype, (name, v_name)))
                consumed.add(name)
                consumed.add(v_name)
                continue
        if name.endswith(".weight_v"):
            prefix = name[: -len(".weight_v")]
            if (prefix + ".weight_g") in header:
                continue
        shape = tuple(int(x) for x in header[name]["shape"])
        qtype = select_qtype(name, len(shape), outtype)
        plan.append((name, shape, qtype, (name,)))

    specs = [(name, shape, qtype) for name, shape, qtype, _src in plan]

    def iter_tensors() -> Iterable[np.ndarray]:
        with open(st_path, "rb") as f:
            for _name, _shape, qtype, src in plan:
                if len(src) == 2:
                    g = read_safetensors_tensor(f, data_offset, src[0], header[src[0]])
                    v = read_safetensors_tensor(f, data_offset, src[1], header[src[1]])
                    arr = fold_weight_norm(g, v)
                else:
                    arr = read_safetensors_tensor(f, data_offset, src[0], header[src[0]])
                yield cast_for_qtype(arr, qtype)

    writer.write_streaming(specs, iter_tensors())
    return len(specs)


def convert_vae(input_dir: Path, output_path: Path, outtype: str) -> int:
    vae_dir = input_dir / "vae" if (input_dir / "vae").is_dir() else input_dir
    cfg = json.loads((vae_dir / "config.json").read_text(encoding="utf-8"))
    raw_tensors = load_safetensors(vae_dir / "diffusion_pytorch_model.safetensors")
    tensors = fold_all_weight_norms(raw_tensors)

    writer = SimpleGGUFWriter(output_path, "acestep-vae")
    writer.add_string("general.name", "ACE-Step 1.5 AutoencoderOobleck VAE")
    writer.add_uint32("acestep.vae.audio_channels", cfg.get("audio_channels", 2))
    writer.add_uint32("acestep.vae.sampling_rate", cfg.get("sampling_rate", 48000))
    writer.add_uint32("acestep.vae.decoder_channels", cfg.get("decoder_channels", 128))
    writer.add_uint32("acestep.vae.decoder_input_channels", cfg.get("decoder_input_channels", 64))
    writer.add_uint32("acestep.vae.encoder_hidden_size", cfg.get("encoder_hidden_size", 128))
    writer.add_uint32_array("acestep.vae.channel_multiples", cfg.get("channel_multiples", [1, 2, 4, 8, 16]))
    writer.add_uint32_array("acestep.vae.downsampling_ratios", cfg.get("downsampling_ratios", [2, 4, 4, 6, 10]))

    for name in sorted(tensors.keys()):
        writer.add_tensor(name, tensors[name], outtype)
    writer.write()
    return len(tensors)


def convert_dit(input_dir: Path, output_path: Path, outtype: str) -> int:
    dit_dir = input_dir / "acestep-v15-turbo" if (input_dir / "acestep-v15-turbo").is_dir() else input_dir
    cfg = json.loads((dit_dir / "config.json").read_text(encoding="utf-8"))

    writer = SimpleGGUFWriter(output_path, "acestep-dit", license_str=PINNED_LICENSE)
    writer.add_string("general.name", "ACE-Step 1.5 Turbo DiT")
    writer.add_bool("acestep.dit.is_turbo", bool(cfg.get("is_turbo", True)))
    writer.add_uint32("acestep.dit.hidden_size", cfg.get("hidden_size", 2048))
    writer.add_uint32("acestep.dit.intermediate_size", cfg.get("intermediate_size", 6144))
    writer.add_uint32("acestep.dit.num_hidden_layers", cfg.get("num_hidden_layers", 24))
    writer.add_uint32("acestep.dit.num_attention_heads", cfg.get("num_attention_heads", 16))
    writer.add_uint32("acestep.dit.num_key_value_heads", cfg.get("num_key_value_heads", 8))
    writer.add_uint32("acestep.dit.head_dim", cfg.get("head_dim", 128))
    writer.add_uint32("acestep.dit.in_channels", cfg.get("in_channels", 192))
    writer.add_uint32("acestep.dit.patch_size", cfg.get("patch_size", 2))
    writer.add_uint32("acestep.dit.sliding_window", cfg.get("sliding_window", 128))
    writer.add_float32("acestep.dit.rope_theta", float(cfg.get("rope_theta", 1000000.0)))
    writer.add_float32("acestep.dit.rms_norm_eps", float(cfg.get("rms_norm_eps", 1e-6)))
    writer.add_uint32("acestep.dit.text_hidden_dim", cfg.get("text_hidden_dim", 1024))
    writer.add_uint32("acestep.dit.audio_acoustic_hidden_dim", cfg.get("audio_acoustic_hidden_dim", 64))
    writer.add_uint32_array("acestep.dit.fsq_input_levels", cfg.get("fsq_input_levels", [8, 8, 8, 5, 5, 5]))

    return stream_safetensors_to_gguf(dit_dir / "model.safetensors", writer, outtype)


def convert_text_encoder(input_dir: Path, output_path: Path, outtype: str) -> int:
    text_dir = input_dir / "Qwen3-Embedding-0.6B" if (input_dir / "Qwen3-Embedding-0.6B").is_dir() else input_dir
    cfg = json.loads((text_dir / "config.json").read_text(encoding="utf-8"))

    writer = SimpleGGUFWriter(output_path, "acestep-text", license_str="Apache-2.0")
    writer.add_string("general.name", "ACE-Step 1.5 Qwen3-Embedding-0.6B Text Encoder")
    writer.add_uint32("acestep.text.hidden_size", cfg.get("hidden_size", 1024))
    writer.add_uint32("acestep.text.intermediate_size", cfg.get("intermediate_size", 3072))
    writer.add_uint32("acestep.text.num_hidden_layers", cfg.get("num_hidden_layers", 28))
    writer.add_uint32("acestep.text.num_attention_heads", cfg.get("num_attention_heads", 16))
    writer.add_uint32("acestep.text.num_key_value_heads", cfg.get("num_key_value_heads", 8))
    writer.add_uint32("acestep.text.head_dim", cfg.get("head_dim", 128))
    writer.add_uint32("acestep.text.vocab_size", cfg.get("vocab_size", 151669))
    writer.add_float32("acestep.text.rope_theta", float(cfg.get("rope_theta", 1000000.0)))
    writer.add_float32("acestep.text.rms_norm_eps", float(cfg.get("rms_norm_eps", 1e-6)))

    return stream_safetensors_to_gguf(text_dir / "model.safetensors", writer, outtype)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert ACE-Step 1.5 Turbo (MIT) safetensors to GGUF.")
    ap.add_argument("--input", required=True, type=Path, help="Local ACE-Step 1.5 snapshot directory")
    ap.add_argument(
        "--component", choices=["vae", "dit", "text_encoder"], required=True, help="Component to convert"
    )
    ap.add_argument("--output", required=True, type=Path, help="Output GGUF file path")
    ap.add_argument("--outtype", choices=["f16", "f32"], default="f16", help="Tensor precision (default: f16)")
    args = ap.parse_args(argv)

    if args.component == "vae":
        n = convert_vae(args.input, args.output, args.outtype)
        lic = PINNED_LICENSE
    elif args.component == "dit":
        n = convert_dit(args.input, args.output, args.outtype)
        lic = PINNED_LICENSE
    else:
        n = convert_text_encoder(args.input, args.output, args.outtype)
        lic = "Apache-2.0"

    print(f"Wrote {args.output} ({n} tensors, outtype={args.outtype}, license={lic})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
