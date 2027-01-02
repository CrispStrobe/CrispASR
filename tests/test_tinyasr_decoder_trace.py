"""Model-free controls for the TinyASR decoder and search captures."""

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
from tools.reference_backends import tinyasr_search as search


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


class FrozenSearchFrames(unittest.TestCase):
    def archive(self, language, rows, value=0.0, wav=False):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        path = Path(scratch.name) / "encoder.gguf"
        fixture = search.search_fixture(language)
        metadata = {"tinyasr_language": language, "tinyasr_revision": search.REVISION,
                    "tinyasr_source_sha256": fixture["pack_sha256"]}
        if wav:
            metadata["tinyasr_encoder_input"] = "wav"
        decoder.write_gguf_archive(
            {"encoder_output": np.full((rows, 512), value, dtype=np.float32)},
            metadata, path)
        fixture["v2_packed_encoder_reference_sha256"] = search.sha256(path)
        return path, fixture

    def test_exact_preset_frames(self):
        for language, rows in (("en", 273), ("ko", 80)):
            with self.subTest(language=language):
                path, fixture = self.archive(language, rows)
                self.assertEqual(search.encoder_frames(path, fixture).shape, (rows, 512))
                with self.assertRaisesRegex(ValueError, "exact packed"):
                    search.encoder_frames(path, search.search_fixture(language))

    def test_reject_crossed_language_and_frame_count(self):
        path, fixture = self.archive("ko", 273)
        with self.assertRaisesRegex(ValueError, "encoder output shape"):
            search.encoder_frames(path, fixture)
        fixture["language"]["code"] = "en"
        with self.assertRaisesRegex(ValueError, "tinyasr_language"):
            search.encoder_frames(path, fixture)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            search.search_fixture("unknown")

    def test_native_frames_require_their_own_digest_and_wav_metadata(self):
        path, _ = self.archive("ko", 80, wav=True)
        original = search.search_fixture("ko")
        digest = search.sha256(path)
        self.assertEqual(search.encoder_frames(path, original, digest).shape, (80, 512))
        with self.assertRaisesRegex(ValueError, "exact packed"):
            search.encoder_frames(path, original)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            search.encoder_frames(path, original, "0" * 64)
        unstamped, fixture = self.archive("ko", 80)
        with self.assertRaisesRegex(ValueError, "tinyasr_encoder_input"):
            search.encoder_frames(unstamped, fixture, search.sha256(unstamped))

    def test_reject_nonfinite_encoder_frames(self):
        path, fixture = self.archive("ko", 80, np.nan)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            search.encoder_frames(path, fixture)


if __name__ == "__main__":
    unittest.main()
