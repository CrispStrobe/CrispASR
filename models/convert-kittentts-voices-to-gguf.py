#!/usr/bin/env python3
"""
Convert KittenTTS Nano 0.8 (`KittenML/kitten-tts-nano-0.8-fp32`, Apache-2.0)
`voices.npz` into CrispASR `kokoro-voice` GGUF files (`[max_phonemes, 1, 256]`, F32).

Zero PyTorch and zero external `gguf` pip dependency — reads NumPy `.npz`
directly and writes GGUF v3 files compatible with `src/kokoro.cpp` (`--voice`).

Pinned upstream source:
  - Repo:    KittenML/kitten-tts-nano-0.8-fp32 (Apache-2.0)
  - Commit:  e73cfb095bd949c786ccdcf3b8ab04eb36c47442

Usage:
    python models/convert-kittentts-voices-to-gguf.py \
        --input /path/to/kitten-tts-nano-0.8/voices.npz \
        --config /path/to/kitten-tts-nano-0.8/config.json \
        --output-dir voices_gguf/
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PINNED_REPO = "KittenML/kitten-tts-nano-0.8-fp32"
PINNED_COMMIT = "e73cfb095bd949c786ccdcf3b8ab04eb36c47442"
PINNED_LICENSE = "Apache-2.0"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_kokoro_voice_gguf(out_path: Path, voice_name: str, arr_n_1_d: np.ndarray, speaker_identity: str = "synthetic") -> None:
    """Write a single `kokoro-voice` GGUF v3 file with `voice.pack` [N, 1, D] F32."""
    if arr_n_1_d.ndim != 3 or arr_n_1_d.shape[1] != 1:
        raise ValueError(f"Expected (N, 1, D) voice array, got {arr_n_1_d.shape}")
    data = np.ascontiguousarray(arr_n_1_d, dtype="<f4")
    max_phonemes, _, style_dim = data.shape

    kvs: List[Tuple[str, int, object]] = [
        ("general.architecture", GGUF_TYPE_STRING, "kokoro-voice"),
        ("general.name", GGUF_TYPE_STRING, f"kokoro-voice-{voice_name}"),
        ("general.license", GGUF_TYPE_STRING, PINNED_LICENSE),
        ("general.source.repository", GGUF_TYPE_STRING, PINNED_REPO),
        ("general.source.commit", GGUF_TYPE_STRING, PINNED_COMMIT),
        ("crispasr.speaker_identity", GGUF_TYPE_STRING, speaker_identity),
        ("kokoro_voice.name", GGUF_TYPE_STRING, voice_name),
        ("kokoro_voice.max_phonemes", GGUF_TYPE_UINT32, int(max_phonemes)),
        ("kokoro_voice.style_dim", GGUF_TYPE_UINT32, int(style_dim)),
    ]

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, 1, len(kvs)))
    for k, vt, v in kvs:
        header.extend(_pack_str(k))
        header.extend(struct.pack("<I", vt))
        if vt == GGUF_TYPE_STRING:
            header.extend(_pack_str(str(v)))
        elif vt == GGUF_TYPE_UINT32:
            header.extend(struct.pack("<I", int(v)))

    # Tensor header: `voice.pack` in reversed ggml ne0..ne2 order: [style_dim, 1, max_phonemes]
    header.extend(_pack_str("voice.pack"))
    dims_ggml = list(reversed(data.shape))
    header.extend(struct.pack("<I", len(dims_ggml)))
    for d in dims_ggml:
        header.extend(struct.pack("<Q", int(d)))
    header.extend(struct.pack("<IQ", GGML_TYPE_F32, 0))

    pad = (GGUF_DEFAULT_ALIGNMENT - (len(header) % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
    header.extend(b"\x00" * pad)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        raw = data.tobytes()
        f.write(raw)
        rem = len(raw) % GGUF_DEFAULT_ALIGNMENT
        if rem:
            f.write(b"\x00" * (GGUF_DEFAULT_ALIGNMENT - rem))


def convert_voices_npz(npz_path: Path, output_dir: Path, config_path: Path | None = None, use_aliases: bool = True) -> List[Path]:
    """Convert all voices in a KittenTTS `voices.npz` archive into `kokoro-voice-*.gguf` files."""
    alias_by_key: Dict[str, str] = {}
    if use_aliases and config_path is not None and config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        for alias, raw_key in cfg.get("voice_aliases", {}).items():
            alias_by_key[str(raw_key)] = str(alias).lower()

    written: List[Path] = []
    with np.load(npz_path) as npz:
        for key in sorted(npz.files):
            arr = np.asarray(npz[key], dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[:, np.newaxis, :]  # (N, 256) -> (N, 1, 256)
            elif arr.ndim != 3 or arr.shape[1] != 1:
                raise ValueError(f"Unsupported voice shape for '{key}': {arr.shape}")
            out_name = alias_by_key.get(key, key)
            out_path = output_dir / f"kitten-voice-{out_name}.gguf"
            write_kokoro_voice_gguf(out_path, out_name, arr)
            written.append(out_path)
    return written


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert KittenTTS voices.npz to CrispASR kokoro-voice GGUF files.")
    ap.add_argument("--input", required=True, type=Path, help="Path to KittenTTS voices.npz")
    ap.add_argument("--config", type=Path, default=None, help="Optional config.json for friendly voice_aliases")
    ap.add_argument("--output-dir", required=True, type=Path, help="Output directory for GGUF voice packs")
    ap.add_argument("--no-aliases", action="store_true", help="Keep raw npz keys instead of config.json aliases")
    args = ap.parse_args(argv)

    cfg = args.config if args.config is not None else (args.input.parent / "config.json")
    paths = convert_voices_npz(args.input, args.output_dir, config_path=cfg, use_aliases=not args.no_aliases)
    print(f"Wrote {len(paths)} KittenTTS voice GGUF file(s) to {args.output_dir} (license={PINNED_LICENSE})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
