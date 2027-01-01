"""Model-free controls for the optional English TinyASR decoder capture."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

if not find_spec("gguf") or not find_spec("numpy"):
    raise unittest.SkipTest("requires gguf and NumPy")

from gguf import GGUFReader
import numpy as np

from tools.reference_backends import tinyasr_decoder as decoder


class TeacherForcedLayout(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        self.fixture = json.loads(decoder.FIXTURE.read_text(encoding="utf-8"))
        self.plan = decoder.case_plan(self.fixture)

    def write(self, name, value):
        array = np.asarray(value, dtype="<f4")
        (self.work / (name + ".bin")).write_bytes(array.shape[0].to_bytes(8, "little") + array.tobytes())

    def write_capture(self):
        self.write("decoder_allowed_ids", [[0, 12, 1055]])
        for stage in ("decoder_encoder_input", "decoder_encoder_proj"):
            self.write(stage, np.zeros((3, 512)))
        for case, plan in self.plan.items():
            prefix = "decoder_" + case + "_"
            self.write(prefix + "context", [plan["last_context"]])
            self.write(prefix + "lstm_gates", np.zeros((1, 2048)))
            self.write(prefix + "lstm_h", np.full((1, 512), int(case == "suffix_b")))
            for name in ("grouped_conv", "lstm_c", "mixed_predictor", "decoder_proj"):
                self.write(prefix + name, np.zeros((1, 512)))
            self.write(prefix + "joiner_hidden", np.zeros((3, 512)))
            self.write(prefix + "token_logits", np.zeros((3, 3)))
            self.write(prefix + "duration_logits", np.zeros((3, 5)))

    def test_pinned_histories_include_blank_and_same_suffix_controls(self):
        self.assertEqual(self.plan["start"]["emitted_token_ids"], [])
        self.assertEqual(self.plan["blank"]["emitted_token_ids"], [0])
        self.assertEqual(self.plan["blank"]["last_context"], [0, 0])
        self.assertEqual(self.plan["blank"]["lstm_input_ids"], [0])
        self.assertEqual(self.plan["suffix_a"]["last_context"], self.plan["suffix_b"]["last_context"])
        self.assertNotEqual(self.plan["suffix_a"]["lstm_input_ids"], self.plan["suffix_b"]["lstm_input_ids"])

    def test_capture_keeps_ordered_ids_and_token_duration_matrices(self):
        self.write_capture()
        got = decoder.read_decoder_trace(self.work, self.fixture)
        self.assertEqual(got["decoder_allowed_ids"].tolist(), [0, 12, 1055])
        self.assertEqual(got["decoder_encoder_row_ids"].tolist(), [0, 136, 272])
        self.assertEqual(got["decoder_suffix_a_token_logits"].shape, (3, 3))
        self.assertEqual(got["decoder_suffix_a_duration_logits"].shape, (3, 5))
        path = self.work / "decoder.gguf"
        decoder.write_gguf_archive(got, {"backend": "tinyasr_decoder"}, path)
        tensors = {tensor.name: tensor for tensor in GGUFReader(path).tensors}
        self.assertEqual(tensors["decoder_suffix_a_duration_logits"].shape.tolist(), [5, 3])
        self.assertEqual(tensors["decoder_allowed_ids"].data.tolist(), [0, 12, 1055])

    def test_capture_rejects_reordered_ids_changed_blank_state_and_bad_width(self):
        self.write_capture()
        self.write("decoder_allowed_ids", [[0, 1055, 12]])
        with self.assertRaisesRegex(ValueError, "allowed-ID map"):
            decoder.read_decoder_trace(self.work, self.fixture)
        self.write("decoder_allowed_ids", [[0, 12, 1055]])
        self.write("decoder_blank_lstm_h", np.ones((1, 512)))
        with self.assertRaisesRegex(ValueError, "blank changed lstm_h"):
            decoder.read_decoder_trace(self.work, self.fixture)
        self.write("decoder_blank_lstm_h", np.zeros((1, 512)))
        self.write("decoder_suffix_a_duration_logits", np.zeros((3, 4)))
        with self.assertRaisesRegex(ValueError, "capture width"):
            decoder.read_decoder_trace(self.work, self.fixture)
        self.write("decoder_suffix_a_duration_logits", np.zeros((5, 3)))
        with self.assertRaisesRegex(ValueError, "capture row count"):
            decoder.read_decoder_trace(self.work, self.fixture)


if __name__ == "__main__":
    unittest.main()
