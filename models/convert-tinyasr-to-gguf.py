#!/usr/bin/env python3
"""Convert an uncompressed Telegram TinyASR TZF3–7 pack to GGUF.

Follow Tensors::parse_cursor, Ints::code and Data::f32 in dkaraush/tinyasr
c2e03f26442ab2e4b9e14c3919a85eede2f86d84. Preserve the file's logical
PyTorch layouts. The Rust kernel's load-time packing is implementation-specific.
F32 here means dequantized *published* weights, not a pre-quantization checkpoint.
With --provider-bundle, store the exact TZF and VAD bytes for the Rust provider.

python models/convert-tinyasr-to-gguf.py --model en-ru-uk.tzf --output en.gguf
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import math
import mmap
import os
from pathlib import Path
import tempfile

import gguf
import numpy as np


class Cursor:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def skip(self, size):
        offset = self.pos
        if size > len(self.data) - offset:
            raise ValueError(f"truncated TZF at byte {offset}")
        self.pos += size
        return offset

    def aligned(self, size):
        self.skip(-self.pos % 4)
        return self.skip(size)

    def read(self, size):
        offset = self.skip(size)
        return self.data[offset:self.pos]

    def number(self, size=4, signed=False):
        return int.from_bytes(self.read(size), "little", signed=signed)

    def string(self):
        return self.read(self.number(2)).decode("utf-8")

    def mapping(self, value):
        result = {}
        for _ in range(self.number()):
            key = self.string()
            if key in result or not key or "\0" in key:
                raise ValueError(f"invalid or duplicate key {key!r}")
            result[key] = value()
        return result


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, ...]
    offset: int
    bits: int = 32
    group: int = 0
    scales: int = 0
    scale_dtype: str = "<f4"

    @staticmethod
    def parse(r):
        kind, rank = r.number(1), r.number(1)
        if rank > 4 or kind not in (0, 1) or (kind and not rank):
            raise ValueError("invalid TZF tensor header")
        shape = tuple(r.number() for _ in range(rank)) or (1,)
        n = math.prod(shape)
        if not n:
            raise ValueError("empty TZF tensor")
        if not kind:
            return Tensor(shape, r.aligned(n * 4))
        bits, group, st = r.number(1), r.number(), r.number(1)
        if bits not in (4, 8) or group == 0 or st not in (0, 1):
            raise ValueError("unsupported TZF quantization")
        # Groups start afresh each row. Padding codes still occupy space.
        groups = shape[0] * ((n // shape[0] + group - 1) // group)
        offset = r.aligned((groups * group * bits + 7) // 8)
        scales = r.aligned(groups * (2 if st else 4))
        return Tensor(shape, offset, bits, group, scales, "<f2" if st else "<f4")

    def f32(self, data):
        n = math.prod(self.shape)
        if self.bits == 32:
            return np.frombuffer(data, "<f4", n, self.offset).astype(np.float32).reshape(self.shape)
        rows, k = self.shape[0], n // self.shape[0]
        groups = rows * ((k + self.group - 1) // self.group)
        count = groups * self.group
        if self.bits == 4:
            packed = np.frombuffer(data, np.uint8, (count + 1) // 2, self.offset)
            codes = np.empty(count, dtype=np.int8)
            codes[0::2] = packed & 15
            codes[1::2] = packed[:count // 2] >> 4
            codes -= 8
        else:
            codes = np.frombuffer(data, np.int8, count, self.offset)
        scales = np.frombuffer(data, self.scale_dtype, groups, self.scales).astype(np.float32)
        values = codes.reshape(groups, self.group) * scales[:, None]
        return np.ascontiguousarray(values.reshape(rows, -1)[:, :k]).reshape(self.shape)


def tensor_name(key):
    # Zipformer has keys up to 85 bytes. Shorten all stacks consistently.
    name = (key.replace("encoder.encoders.", "enc.")
            .replace(".encoder.layers.", ".l.")
            .replace(".layers.", ".l.")
            .replace(".depthwise_conv.", ".dw.") if key.startswith("encoder.encoders.") else key)
    if len(name.encode()) >= 64:
        raise ValueError(f"name exceeds GGML_MAX_NAME: {name}")
    return name


def convert(pack: Path, output: Path, frontend_only=False, bundle_vad: Path | None = None):
    if output.resolve() == pack.resolve() or (bundle_vad is not None and output.resolve() == bundle_vad.resolve()):
        raise ValueError("output must differ from the inputs")
    if frontend_only and bundle_vad is not None:
        raise ValueError("a provider bundle contains the whole recognizer")
    vad = bundle_vad.read_bytes() if bundle_vad is not None else None
    if vad == b"":
        raise ValueError("empty Silero VAD file")
    with pack.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data:
        r = Cursor(data)
        version = r.read(4)
        if version not in (b"TZF3", b"TZF4", b"TZF5", b"TZF6", b"TZF7"):
            raise ValueError("expected an uncompressed TZF3–7 model")
        cfg = r.mapping(lambda: r.number(signed=True))
        text = r.mapping(r.string)
        tensors = r.mapping(lambda: Tensor.parse(r))
        pieces = [r.string() for _ in range(r.number())]
        if r.pos != len(data) or not pieces or not tensors:
            raise ValueError("invalid TZF tensor or vocabulary table")
        zap = text.get("arch") == "zapformer" or cfg.get("arch") == 1
        encoder = "zapformer" if zap else "zipformer"
        n_langs = cfg.get("n_langs", 0)
        if not 1 <= n_langs <= 256 or not all(text.get(f"lang.{i}") for i in range(n_langs)):
            raise ValueError("invalid TZF language table")
        if frontend_only:
            tensors = {k: v for k, v in tensors.items()
                       if k.startswith("encoder_embed.") or k == "lang_embed.weight"}
        if "encoder_embed.out.weight" not in tensors or "lang_embed.weight" not in tensors:
            raise ValueError("missing frontend or language table")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            target = Path(tmp) / "model.gguf"
            w = gguf.GGUFWriter(str(target), arch="tinyasr")
            w.add_string("tinyasr.encoder_type", encoder)
            w.add_string("tinyasr.source_format", version.decode())
            w.add_string("tinyasr.source_sha256", hashlib.sha256(data).hexdigest())
            w.add_bool("tinyasr.frontend_only", frontend_only)
            for k, v in cfg.items():
                (w.add_uint32 if v >= 0 else w.add_int32)(f"tinyasr.{k}", v)
            for k, v in text.items():
                if k == "arch":
                    continue
                w.add_string(f"tinyasr.{k}", v)
            if not frontend_only:
                w.add_token_list(pieces)
            try:
                if vad is not None:
                    # I8 is a byte storage type here and has no numerical meaning.
                    w.add_uint32("tinyasr.provider_bundle_version", 1)
                    w.add_string("tinyasr.vad_sha256", hashlib.sha256(vad).hexdigest())
                    w.add_tensor_info("tinyasr.recognizer", (len(data),), np.dtype(np.int8), len(data))
                    w.add_tensor_info("tinyasr.vad", (len(vad),), np.dtype(np.int8), len(vad))
                else:
                    for k, t in tensors.items():
                        w.add_tensor_info(tensor_name(k), t.shape, np.dtype(np.float32), math.prod(t.shape) * 4)
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_ti_data_to_file()
                if vad is not None:
                    w.write_tensor_data(np.frombuffer(data, np.int8))
                    w.write_tensor_data(np.frombuffer(vad, np.int8))
                else:
                    for k, t in tensors.items():
                        x = t.f32(data)
                        if not np.isfinite(x).all():
                            raise ValueError(f"nonfinite values in {k}")
                        w.write_tensor_data(x)
            finally:
                w.close()
            os.replace(target, output)
        contents = "provider bundle" if vad is not None else f"{len(tensors)} dequantized F32 tensors"
        print(f"{encoder}, {n_langs} languages, {contents} -> {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--frontend-only", action="store_true", help="emit encoder_embed.* and lang_embed.weight only")
    mode.add_argument("--provider-bundle", action="store_true", help="package the original TZF for the Rust provider")
    p.add_argument("--vad", type=Path, help="uncompressed Silero VAD ONNX for --provider-bundle")
    args = p.parse_args()
    if args.provider_bundle != (args.vad is not None):
        p.error("--provider-bundle requires --vad and vice versa")
    convert(args.model, args.output, args.frontend_only, args.vad)
