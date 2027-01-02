"""Model-free TinyASR window, token and timestamp controls."""

import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest
import wave

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("requires NumPy")

import numpy as np

from tools.validation.tinyasr.file_replay import (
    read_window,
    text_scores,
    timed_words,
    time_scores,
    token_rows,
    write_window_wav,
)


class TinyasrFileReplay(unittest.TestCase):
    def test_map_copies_original_frames_and_requires_zero_tail(self):
        pcm = np.arange(1280, dtype=np.float32) / 32768
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "window.tsv").write_text("0\t0\t2\t0\t13440\t1\t0\t4\n")
            (path / "frames").write_text("20\n")
            np.asarray([1], dtype="<i8").tofile(path / "map.i64")
            captured = np.concatenate((pcm[640:], np.zeros(12800, dtype="<f4")))
            captured.tofile(path / "pcm.f32")
            actual, frames, summary = read_window(path, pcm)
            np.testing.assert_array_equal(actual, captured)
            self.assertEqual((frames, summary["map_count"]), (20, 1))
            captured[-1] = 0.25
            captured.tofile(path / "pcm.f32")
            with self.assertRaisesRegex(ValueError, "PCM/map mismatch"):
                read_window(path, pcm)

    def test_wav_preserves_exact_pcm16(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "window.wav"
            samples = np.asarray([-32768, 0, 2048, 32767], dtype="<i2")
            write_window_wav(path, samples.astype("<f4") / 32768)
            with wave.open(str(path), "rb") as wav:
                self.assertEqual(wav.getframerate(), 16000)
                self.assertEqual(wav.readframes(4), samples.tobytes())
            with self.assertRaisesRegex(ValueError, "lose information"):
                write_window_wav(path, np.asarray([0.1234567], dtype="<f4"))

    def test_search_tokens_and_timed_words_preserve_boundaries(self):
        self.assertEqual(token_rows("W 2\nW 10 0 -0.5\nW 23 1 -0.25\n", "W", 2),
                         [(10, 0, -0.5), (23, 1, -0.25)])
        with self.assertRaisesRegex(ValueError, "unordered"):
            token_rows("native_token 10 1 -0.5\nnative_token 23 0 -0.25", "native_token", 2)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "words.tsv"
            first = struct.unpack("<I", struct.pack("<f", .25))[0]
            last = struct.unpack("<I", struct.pack("<f", .5))[0]
            path.write_text(f"0\t{first}\t{last}\t0\t{'내일'.encode().hex()}\n")
            decoded = timed_words(path)
            self.assertTrue(time_scores(decoded, decoded, 1)["exact_timed_units"])
            moved = [(0, .3125, .5, False, "내일")]
            self.assertEqual(time_scores(decoded, moved, 1)["max_start_drift_ms"], 62.5)
        self.assertEqual(text_scores("보내 주세요.", "보내주세요.")["character_edits"], 0)
        self.assertGreater(text_scores("보내 주세요.", "보내주세요.")["word_edits"], 0)


if __name__ == "__main__":
    unittest.main()
