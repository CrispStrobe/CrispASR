"""Model-free shape/coverage controls for the pinned reference GGUF bundle."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "converter", Path(__file__).resolve().parents[1] / "models/convert-nemotron-fa-reference-to-gguf.py")
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.layout = converter.acoustic_layout()
        self.inventory = {name: {"dtype": dtype, "shape": list(shape)}
                          for name, (_, dtype, shape) in self.layout.items()}

    def test_exact_acoustic_shapes_and_unique_outputs(self):
        self.assertEqual(len(set(x[0] for x in self.layout.values())), len(self.layout))
        self.assertEqual(self.layout["perception.encoder.asr_encoder.layers.31.attn.q_norm.weight"][2],
                         (128,))
        self.assertEqual(self.layout["ctc_timestamp.decoder.transformer.layers.1.attn.q_norm.weight"][2],
                         (80,))
        self.assertEqual(self.layout["ctc_timestamp.decoder.decoder_layers.0.weight"][2],
                         (23863, 1280, 1))
        self.assertEqual(converter.validate_layout(self.inventory), self.layout)

    def test_reject_missing_wrong_shape_dtype_and_unmapped_acoustic_tensor(self):
        key = "perception.encoder.asr_encoder.layers.31.attn.q_norm.weight"
        for changed in (
            {k: v for k, v in self.inventory.items() if k != key},
            {**self.inventory, key: {"dtype": "BF16", "shape": [80]}},
            {**self.inventory, key: {"dtype": "F32", "shape": [128]}},
            {**self.inventory, "ctc_timestamp.decoder.extra": {"dtype": "F32", "shape": [1]}},
        ):
            with self.subTest(changed=len(changed)), self.assertRaises(ValueError):
                converter.validate_layout(changed)

    def test_diarization_scope_explicitly_not_converted(self):
        self.inventory["perception.encoder.diarization_model.encoder.x"] = {"dtype": "BF16", "shape": [1]}
        self.assertEqual(converter.validate_layout(self.inventory), self.layout)
        self.assertNotIn("perception.encoder.diarization_model.encoder.x", self.layout)


if __name__ == "__main__":
    unittest.main()
