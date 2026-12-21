#!/usr/bin/env python3
"""Hermetic unit tests for models/convert-kittentts-voices-to-gguf.py (zero downloads)."""

from __future__ import annotations

import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "models" / "convert-kittentts-voices-to-gguf.py"


def load_module():
    spec = importlib.util.spec_from_file_location("convert_kittentts_voices_to_gguf", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_gguf_header_and_tensor(path: Path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        assert version == 3 and n_tensors == 1

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")

        kvs = {}
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            if vt == 4:
                kvs[k] = struct.unpack("<I", f.read(4))[0]
            elif vt == 8:
                kvs[k] = read_str()
            else:
                raise ValueError(f"Unexpected GGUF type {vt}")

        tname = read_str()
        ndims = struct.unpack("<I", f.read(4))[0]
        dims_ggml = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndims)]
        qtype, offset = struct.unpack("<IQ", f.read(12))
        pos = f.tell()
        aligned = (pos + 31) & ~31
        f.seek(aligned + offset)
        n_elems = 1
        for d in dims_ggml:
            n_elems *= d
        payload = np.frombuffer(f.read(n_elems * 4), dtype="<f4").reshape(tuple(reversed(dims_ggml)))
        return kvs, tname, dims_ggml, qtype, payload


class TestKittenTtsVoicesConverter(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_module()

    def test_converts_npz_with_aliases_and_preserves_f32_payload(self) -> None:
        rng = np.random.default_rng(123)
        v_bella = rng.normal(size=(16, 256)).astype(np.float32)
        v_jasper = rng.normal(size=(16, 256)).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            npz_path = root / "voices.npz"
            cfg_path = root / "config.json"
            out_dir = root / "out"
            np.savez(npz_path, **{"expr-voice-2-f": v_bella, "expr-voice-2-m": v_jasper})
            cfg_path.write_text(
                json.dumps({"voice_aliases": {"Bella": "expr-voice-2-f", "Jasper": "expr-voice-2-m"}}),
                encoding="utf-8",
            )

            paths = self.mod.convert_voices_npz(npz_path, out_dir, config_path=cfg_path)
            self.assertEqual(len(paths), 2)
            bella_gguf = out_dir / "kitten-voice-bella.gguf"
            self.assertTrue(bella_gguf.is_file())

            kvs, tname, dims_ggml, qtype, payload = read_gguf_header_and_tensor(bella_gguf)
            self.assertEqual(kvs["general.architecture"], "kokoro-voice")
            self.assertEqual(kvs["general.license"], "Apache-2.0")
            self.assertEqual(kvs["kokoro_voice.name"], "bella")
            self.assertEqual(kvs["kokoro_voice.max_phonemes"], 16)
            self.assertEqual(kvs["kokoro_voice.style_dim"], 256)
            self.assertEqual(tname, "voice.pack")
            self.assertEqual(dims_ggml, [256, 1, 16])
            self.assertEqual(qtype, 0)
            np.testing.assert_array_equal(payload, v_bella[:, np.newaxis, :])


if __name__ == "__main__":
    unittest.main()
