#!/usr/bin/env python3
"""Hermetic unit tests for models/convert-kittentts-to-gguf.py (zero downloads)."""

from __future__ import annotations

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "models" / "convert-kittentts-to-gguf.py"


def load_module():
    spec = importlib.util.spec_from_file_location("convert_kittentts_to_gguf", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestKittenTtsModelConverter(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_module()

    def test_lstm_iofc_to_ifgo_permutation(self) -> None:
        # 4 gates of size 2: i=[0,1], o=[2,3], f=[4,5], c=[6,7] -> i,f,c,o = [0,1,4,5,6,7,2,3]
        arr = np.arange(8, dtype=np.float32).reshape(8, 1)
        out = self.mod.permute_onnx_lstm_iofc_to_ifgo(arr).ravel()
        np.testing.assert_array_equal(out, np.array([0, 1, 4, 5, 6, 7, 2, 3], dtype=np.float32))

    def test_extract_and_write_kokoro_gguf_metadata(self) -> None:
        inits = {
            "kmodel.bert.embeddings.word_embeddings.weight": np.zeros((178, 128), dtype=np.float32),
            "kmodel.bert.embeddings.position_embeddings.weight": np.zeros((512, 128), dtype=np.float32),
            "kmodel.predictor.text_encoder.lstms.1.fc.weight": np.zeros((256, 128), dtype=np.float32),
            "kmodel.text_encoder.cnn.0.0.weight": np.zeros((128, 128, 5), dtype=np.float32),
            "kmodel.decoder.generator.ups.0.weight": np.zeros((256, 128, 20), dtype=np.float32),
            "kmodel.decoder.generator.ups.1.weight": np.zeros((128, 64, 12), dtype=np.float32),
            "kmodel.decoder.generator.resblocks.0.convs1.0.weight": np.zeros((128, 128, 3), dtype=np.float32),
            "kmodel.decoder.generator.resblocks.1.convs1.0.weight": np.zeros((128, 128, 3), dtype=np.float32),
            "kmodel.decoder.generator.resblocks.2.convs1.0.weight": np.zeros((64, 64, 3), dtype=np.float32),
            "kmodel.decoder.generator.resblocks.3.convs1.0.weight": np.zeros((64, 64, 3), dtype=np.float32),
            "kmodel.decoder.generator.conv_post.weight": np.zeros((22, 64, 7), dtype=np.float32),
            "onnx::MatMul_emb": np.ones((128, 768), dtype=np.float32),
            "onnx::MatMul_ffn": np.ones((768, 2048), dtype=np.float32),
            "onnx::MatMul_proj": np.ones((768, 128), dtype=np.float32),
            "onnx::MatMul_dur": np.ones((128, 50), dtype=np.float32),
            "onnx::LSTM_w": np.ones((2, 256, 256), dtype=np.float32),
            "onnx::LSTM_r": np.ones((2, 256, 64), dtype=np.float32),
            "onnx::LSTM_b": np.ones((2, 512), dtype=np.float32),
        }
        nodes = [
            ("MatMul", "/bert/encoder/embedding_hidden_mapping_in/MatMul", ["x", "onnx::MatMul_emb"]),
            ("MatMul", "/bert/encoder/albert_layer_groups.0/albert_layers.0/ffn/MatMul", ["x", "onnx::MatMul_ffn"]),
            ("MatMul", "/bert_encoder/MatMul", ["x", "onnx::MatMul_proj"]),
            ("MatMul", "/duration_proj/linear_layer/MatMul", ["x", "onnx::MatMul_dur"]),
            ("LSTM", "/text_encoder/lstms.0/LSTM", ["x", "onnx::LSTM_w", "onnx::LSTM_r", "onnx::LSTM_b"]),
            ("LSTM", "/text_encoder/lstms.2/LSTM", ["x", "onnx::LSTM_w", "onnx::LSTM_r", "onnx::LSTM_b"]),
        ]
        tensors = self.mod.extract_kokoro_tensors(inits, nodes)
        self.assertEqual(tensors["bert_proj.weight"].shape, (128, 768))
        self.assertEqual(tensors["pred.dur_proj.weight"].shape, (50, 128))
        self.assertIn("pred.dur_enc.0.lstm.weight_ih_l0", tensors)
        self.assertIn("pred.dur_enc.1.lstm.weight_ih_l0_reverse", tensors)

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "kitten-test.gguf"
            n = self.mod.write_kokoro_gguf(out_path, tensors, outtype="f16")
            self.assertEqual(n, len(tensors))
            with open(out_path, "rb") as f:
                self.assertEqual(f.read(4), b"GGUF")
                ver, nt, _nkv = struct.unpack("<IQQ", f.read(20))
                self.assertEqual(ver, 3)
                self.assertEqual(nt, len(tensors))


if __name__ == "__main__":
    unittest.main()
