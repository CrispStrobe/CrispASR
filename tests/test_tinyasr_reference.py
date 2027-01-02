"""Model-free TinyASR conversion and trace layout controls."""

import importlib.util
from pathlib import Path
import runpy
import struct
import tempfile
import unittest

if __name__ == "__main__" and not importlib.util.find_spec("numpy"):
    raise SystemExit(77)

import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = runpy.run_path(str(ROOT / "tools/reference_backends/tinyasr.py"))


def string(s):
    data = s.encode()
    return struct.pack("<H", len(data)) + data


def fixture(magic=b"TZF7"):
    data = bytearray(magic)

    def align():
        data.extend(bytes(-len(data) % 4))

    data += struct.pack("<I", 1) + string("n_langs") + struct.pack("<i", 1)
    data += struct.pack("<I", 2) + string("lang.0") + string("ko") + string("arch") + string("zapformer")
    data += struct.pack("<I", 4)
    data += string("encoder_embed.out.weight") + struct.pack("<BBIIBIB", 1, 2, 2, 3, 8, 4, 0)
    align()
    data += struct.pack("<8b2f", -128, 0, 127, 99, -4, 2, -1, 99, 0.25, 4.0)
    data += string("lang_embed.weight") + struct.pack("<BBIIBIB", 1, 2, 2, 3, 4, 2, 1)
    align()
    data += bytes([0xF0, 0xD8, 0x97, 0xE2]) + struct.pack("<4e", 0.5, 1.0, 2.0, 4.0)
    data += string("encoder_embed.out_norm.log_scale") + bytes([0, 0])
    align()
    data += struct.pack("<f", 0.25)
    data += string("encoder.encoders.0.encoder.layers.1.conv_module2.depthwise_conv.chunkwise_conv.weight")
    data += struct.pack("<BBIIBIB", 1, 2, 1, 3, 4, 3, 1)
    align()
    data += bytes([0x98, 0xF7])
    align()
    data += struct.pack("<e", 0.25)
    data += struct.pack("<I", 2) + string("<blk>") + string("▁안녕")
    return data


@unittest.skipUnless(importlib.util.find_spec("gguf"), "requires gguf")
class Conversion(unittest.TestCase):
    def setUp(self):
        self.module = runpy.run_path(str(ROOT / "models/convert-tinyasr-to-gguf.py"))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "model.tzf"
        self.output = Path(tmp.name) / "model.gguf"

    def test_roundtrip(self):
        import gguf

        self.model.write_bytes(fixture())
        self.module["convert"](self.model, self.output)
        reader = gguf.GGUFReader(self.output)
        self.assertEqual(reader.get_field("tinyasr.encoder_type").contents(), "zapformer")
        self.assertEqual(reader.get_field("tinyasr.n_langs").contents(), 1)
        self.assertEqual(reader.get_field("tokenizer.ggml.tokens").contents(), ["<blk>", "▁안녕"])
        t = {a.name: a.data for a in reader.tensors}
        np.testing.assert_array_equal(t["encoder_embed.out.weight"], [[-32, 0, 31.75], [-16, 8, -4]])
        np.testing.assert_array_equal(t["lang_embed.weight"], [[-4, 3.5, 0], [-2, 2, -24]])
        np.testing.assert_array_equal(t["encoder_embed.out_norm.log_scale"], [0.25])
        np.testing.assert_array_equal(t["enc.0.l.1.conv_module2.dw.chunkwise_conv.weight"], [[0, 0.25, -0.25]])

    def test_invalid_pack_preserves_output(self):
        self.output.write_bytes(b"old")
        for payload in [fixture(b"TZF8"), fixture()[:-1], fixture()[:45], fixture() + b"x"]:
            self.model.write_bytes(payload)
            with self.assertRaises(ValueError):
                self.module["convert"](self.model, self.output)
            self.assertEqual(self.output.read_bytes(), b"old")

    def test_provider_bundle_keeps_original_bytes(self):
        import gguf

        payload = fixture()
        vad = self.model.with_suffix(".onnx")
        vad_payload = b"\x00\xff\x84VAD"
        self.model.write_bytes(payload)
        vad.write_bytes(vad_payload)
        self.module["convert"](self.model, self.output, bundle_vad=vad)
        reader = gguf.GGUFReader(self.output)
        self.assertEqual(reader.get_field("tinyasr.provider_bundle_version").contents(), 1)
        tensors = {tensor.name: tensor for tensor in reader.tensors}
        self.assertEqual(set(tensors), {"tinyasr.recognizer", "tinyasr.vad"})
        self.assertEqual(tensors["tinyasr.recognizer"].data.tobytes(), payload)
        self.assertEqual(tensors["tinyasr.vad"].data.tobytes(), vad_payload)


class Trace(unittest.TestCase):
    def test_layout_and_missing_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "transcript.txt").write_text("안녕", encoding="utf-8")
            conv = np.arange(2 * 80 * 8, dtype="<f4").reshape(2, 80, 8)
            (work / "conv0.bin").write_bytes(struct.pack("<Q", 2) + conv.tobytes())
            (work / "language_id.bin").write_bytes(struct.pack("<Qf", 1, 2))
            audio = np.zeros(4000, dtype=np.float32)
            x = REFERENCE["read_trace"](work, audio, {"conv0", "language_id", "generated_text"})
            np.testing.assert_array_equal(x["conv0"], conv.transpose(2, 0, 1))
            self.assertEqual(x["language_id"].shape, (1,))
            self.assertEqual(x["generated_text"], "안녕")
            with self.assertRaisesRegex(ValueError, "encoder_layer_0"):
                REFERENCE["read_trace"](work, audio, {"encoder_layers"})

    def test_first_layer_attention_layout(self):
        # Both routes must yield head, query, key; the two flattened inputs
        # arrive in different forms. Keep entries distinct to catch transposes.
        scores = np.arange(18, dtype="<f4").reshape(2, 3, 3)
        pos = np.arange(20, dtype="<f4").reshape(5, 4)
        for zap in (False, True):
            with self.subTest(zap=zap), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)

                def capture(name, array):
                    (work / f"{name}.bin").write_bytes(struct.pack("<Q", len(array)) + array.tobytes())

                (work / "transcript.txt").write_text("ok", encoding="utf-8")
                for name in ["encoder_input", "l0_input", "l0_qkp", "l0_pe", "l0_ff1", "l0_sa1",
                             "encoder_layer_0", "encoder_layer_1"]:
                    capture(name, np.ones((3, 4), dtype="<f4"))
                capture("language_id", np.zeros(1, dtype="<f4"))
                if zap:
                    capture("l0_pos_t", pos.T)
                    capture("l0_head_1", scores[1])
                    capture("l0_head_0", scores[0])
                else:
                    capture("l0_pos", pos)
                    capture("l0_attention", scores)
                data = REFERENCE["read_trace"](work, np.zeros(80), {"layer0"})
                np.testing.assert_array_equal(data["l0_attention"], scores)
                np.testing.assert_array_equal(data["l0_pos"], pos)
                self.assertIn("encoder_layer_0", data)
                self.assertNotIn("encoder_layer_1", data)
                self.assertNotIn("l0_head_1", data)
                self.assertNotIn("l0_pos_t", data)
                self.assertNotIn("layer0", REFERENCE["DEFAULT_STAGES"])

    def test_encoder_precision_scope(self):
        expand = REFERENCE["_expanded_prefixes"]
        self.assertEqual(expand("packed", "packed", "packed"), [])
        self.assertEqual(expand("packed", "f32", "packed"), ["encoder.encoders.0.layers.0."])
        self.assertEqual(expand("f32", "packed", "packed"), ["encoder_embed."])
        prefixes = tuple(expand("packed", "packed", "f32"))
        for name in ("encoder.encoders.0.layers.0.norm.bias", "encoder.encoders.5.encoder.layers.1.norm.bias",
                     "encoder.downsample_output.bias"):
            self.assertTrue(name.startswith(prefixes))
        for name in ("encoder_embed.out.weight", "lang_embed.weight", "decoder.embed.weight", "joiner.enc.weight"):
            self.assertFalse(name.startswith(prefixes))
        for options in (("packed", "packed", "f16"), ("f32", "packed", "f32"), ("packed", "f32", "f32")):
            with self.assertRaisesRegex(ValueError, "ENCODER"):
                expand(*options)

    def test_encoder_only_without_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name in ("encoder_input", "encoder_layer_0", "encoder_layer_1", "encoder_output"):
                (work / f"{name}.bin").write_bytes(struct.pack("<Qff", 1, 0.125, -0.5))
            result = REFERENCE["read_trace"](work, np.zeros(80),
                                             {"encoder_input", "encoder_layers", "encoder_output"})
            self.assertEqual(list(result), ["encoder_input", "encoder_layer_0", "encoder_layer_1", "encoder_output"])

    def test_unpinned_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "unmodified"):
                REFERENCE["prepare_source"](root, root / "work")


if __name__ == "__main__":
    unittest.main()
