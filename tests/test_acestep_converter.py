#!/usr/bin/env python3
"""Hermetic unit tests for models/convert-acestep-to-gguf.py (zero weight downloads)."""

from __future__ import annotations

import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "models" / "convert-acestep-to-gguf.py"


def load_module():
    spec = importlib.util.spec_from_file_location("convert_acestep_to_gguf", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a minimal valid safetensors file (supports F32 and BF16)."""
    header = {}
    blobs = bytearray()
    for name, (dtype_tag, arr) in tensors.items():
        if dtype_tag == "BF16":
            u32 = np.ascontiguousarray(arr, dtype="<f4").view(np.uint32)
            raw = (u32 >> 16).astype("<u2").tobytes()
        elif dtype_tag == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        else:
            raise ValueError(dtype_tag)
        start = len(blobs)
        blobs.extend(raw)
        header[name] = {"dtype": dtype_tag, "shape": list(arr.shape), "data_offsets": [start, len(blobs)]}
    hbytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(blobs)


def read_gguf_summary(path: Path) -> tuple[dict[str, object], dict[str, tuple[list[int], int]]]:
    """Parse GGUF v3 header KVs and tensor metadata."""
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Bad magic: {magic!r}"
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        assert version == 3

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")

        def read_val(vt: int) -> object:
            if vt == 4:
                return struct.unpack("<I", f.read(4))[0]
            if vt == 6:
                return struct.unpack("<f", f.read(4))[0]
            if vt == 7:
                return struct.unpack("<?", f.read(1))[0]
            if vt == 8:
                return read_str()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [read_val(et) for _ in range(cnt)]
            raise ValueError(f"Unsupported GGUF type {vt}")

        kvs: dict[str, object] = {}
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            kvs[k] = read_val(vt)

        tensors: dict[str, tuple[list[int], int]] = {}
        for _ in range(n_tensors):
            tname = read_str()
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndims)]
            qtype, _off = struct.unpack("<IQ", f.read(12))
            tensors[tname] = (dims, qtype)
    return kvs, tensors


class TestAceStepConverter(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_module()

    def test_weight_norm_folding_exact(self) -> None:
        rng = np.random.default_rng(7)
        g = rng.uniform(0.5, 2.0, size=(4, 1, 1)).astype(np.float32)
        v = rng.normal(size=(4, 3, 5)).astype(np.float32)
        folded = self.mod.fold_weight_norm(g, v)
        expected = g * v / np.linalg.norm(v.reshape(4, -1), axis=1).reshape(4, 1, 1)
        np.testing.assert_allclose(folded, expected, atol=1e-6, rtol=1e-6)

    def test_vae_conversion_folds_weight_norm_and_writes_mit_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vae_dir = root / "vae"
            vae_dir.mkdir()
            (vae_dir / "config.json").write_text(
                json.dumps(
                    {
                        "audio_channels": 2,
                        "sampling_rate": 48000,
                        "decoder_channels": 128,
                        "decoder_input_channels": 64,
                        "encoder_hidden_size": 128,
                        "channel_multiples": [1, 2, 4, 8, 16],
                        "downsampling_ratios": [2, 4, 4, 6, 10],
                    }
                ),
                encoding="utf-8",
            )
            write_safetensors(
                vae_dir / "diffusion_pytorch_model.safetensors",
                {
                    "decoder.block.0.conv_t1.weight_g": ("BF16", np.ones((4, 1, 1), dtype=np.float32)),
                    "decoder.block.0.conv_t1.weight_v": ("BF16", np.ones((4, 2, 3), dtype=np.float32)),
                    "decoder.block.0.conv_t1.bias": ("BF16", np.zeros((2,), dtype=np.float32)),
                    "decoder.block.0.snake1.alpha": ("F32", np.ones((1, 2, 1), dtype=np.float32)),
                },
            )
            out_gguf = root / "acestep-v15-vae-f16.gguf"
            n = self.mod.convert_vae(root, out_gguf, "f16")
            self.assertEqual(n, 3)

            kvs, tensors = read_gguf_summary(out_gguf)
            self.assertEqual(kvs["general.architecture"], "acestep-vae")
            self.assertEqual(kvs["general.license"], "MIT")
            self.assertEqual(kvs["acestep.vae.sampling_rate"], 48000)
            self.assertEqual(kvs["acestep.vae.downsampling_ratios"], [2, 4, 4, 6, 10])
            self.assertIn("decoder.block.0.conv_t1.weight", tensors)
            self.assertNotIn("decoder.block.0.conv_t1.weight_g", tensors)
            # Conv weight stored F16 (1); bias & snake alpha kept F32 (0).
            self.assertEqual(tensors["decoder.block.0.conv_t1.weight"][1], 1)
            self.assertEqual(tensors["decoder.block.0.conv_t1.bias"][1], 0)
            self.assertEqual(tensors["decoder.block.0.snake1.alpha"][1], 0)

    def test_dit_conversion_writes_turbo_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dit_dir = root / "acestep-v15-turbo"
            dit_dir.mkdir()
            (dit_dir / "config.json").write_text(
                json.dumps(
                    {
                        "is_turbo": True,
                        "hidden_size": 2048,
                        "intermediate_size": 6144,
                        "num_hidden_layers": 24,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 8,
                        "head_dim": 128,
                        "in_channels": 192,
                        "patch_size": 2,
                        "sliding_window": 128,
                        "rope_theta": 1000000,
                        "rms_norm_eps": 1e-6,
                    }
                ),
                encoding="utf-8",
            )
            write_safetensors(
                dit_dir / "model.safetensors",
                {
                    "decoder.layers.0.self_attn.q_proj.weight": ("BF16", np.ones((8, 8), dtype=np.float32)),
                    "decoder.layers.0.scale_shift_table": ("BF16", np.zeros((1, 6, 8), dtype=np.float32)),
                    "decoder.layers.0.self_attn_norm.weight": ("BF16", np.ones((8,), dtype=np.float32)),
                },
            )
            out_gguf = root / "acestep-v15-dit-f16.gguf"
            n = self.mod.convert_dit(root, out_gguf, "f16")
            self.assertEqual(n, 3)

            kvs, tensors = read_gguf_summary(out_gguf)
            self.assertEqual(kvs["general.architecture"], "acestep-dit")
            self.assertEqual(kvs["general.license"], "MIT")
            self.assertTrue(kvs["acestep.dit.is_turbo"])
            self.assertEqual(kvs["acestep.dit.num_hidden_layers"], 24)
            # Projection weight F16; scale_shift_table & norm kept F32.
            self.assertEqual(tensors["decoder.layers.0.self_attn.q_proj.weight"][1], 1)
            self.assertEqual(tensors["decoder.layers.0.scale_shift_table"][1], 0)
            self.assertEqual(tensors["decoder.layers.0.self_attn_norm.weight"][1], 0)

    def test_text_encoder_conversion_writes_apache2_metadata_and_streams(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            text_dir = root / "Qwen3-Embedding-0.6B"
            text_dir.mkdir()
            (text_dir / "config.json").write_text(
                json.dumps(
                    {
                        "hidden_size": 1024,
                        "intermediate_size": 3072,
                        "num_hidden_layers": 28,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 8,
                        "head_dim": 128,
                        "vocab_size": 151669,
                        "rope_theta": 1000000,
                        "rms_norm_eps": 1e-6,
                    }
                ),
                encoding="utf-8",
            )
            write_safetensors(
                text_dir / "model.safetensors",
                {
                    "embed_tokens.weight": ("BF16", np.ones((16, 8), dtype=np.float32)),
                    "layers.0.input_layernorm.weight": ("BF16", np.ones((8,), dtype=np.float32)),
                    "layers.0.self_attn.q_proj.weight": ("BF16", np.ones((16, 8), dtype=np.float32)),
                    "norm.weight": ("BF16", np.ones((8,), dtype=np.float32)),
                },
            )
            out_gguf = root / "acestep-v15-text-f16.gguf"
            n = self.mod.convert_text_encoder(root, out_gguf, "f16")
            self.assertEqual(n, 4)

            kvs, tensors = read_gguf_summary(out_gguf)
            self.assertEqual(kvs["general.architecture"], "acestep-text")
            self.assertEqual(kvs["general.license"], "Apache-2.0")
            self.assertEqual(kvs["acestep.text.hidden_size"], 1024)
            self.assertEqual(kvs["acestep.text.num_hidden_layers"], 28)
            self.assertEqual(kvs["acestep.text.vocab_size"], 151669)
            self.assertEqual(tensors["embed_tokens.weight"][1], 1)
            self.assertEqual(tensors["layers.0.self_attn.q_proj.weight"][1], 1)
            self.assertEqual(tensors["layers.0.input_layernorm.weight"][1], 0)
            self.assertEqual(tensors["norm.weight"][1], 0)


if __name__ == "__main__":
    unittest.main()
