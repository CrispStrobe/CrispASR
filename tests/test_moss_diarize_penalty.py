"""Opt-in CPU test for #767. Set CRISPASR_MOSS_JA_MODEL to the v1.1 f16 or Q8_0 GGUF."""

import os
from pathlib import Path
import sys
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
MODEL = os.environ.get("CRISPASR_MOSS_JA_MODEL")


@unittest.skipUnless(MODEL, "requires MOSS-Transcribe-Diarize-JA-NSFW v1.1")
class MossDiarizePenalty(unittest.TestCase):
    def test_session_penalty(self):
        import crispasr
        import numpy as np

        clip = ROOT / "tools/kaggle/whisper-ja-760M-convert/ja_test.wav"
        with wave.open(str(clip)) as wav:
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768
        session = crispasr.Session(MODEL, n_threads=4, use_gpu=False)
        self.addCleanup(session.close)
        session.set_do_sample(False)
        session.set_max_new_tokens(96)

        def decode():
            return " ".join(seg.text for seg in session.transcribe(pcm)).strip()

        default = decode()
        session.set_repetition_penalty(1.10)
        self.assertRegex(decode(), r"[ぁ-んァ-ン一-龯]")
        # A stronger control catches unsupported (-2) setters silently ignored
        # by Python even when a mild penalty leaves greedy text unchanged.
        session.set_repetition_penalty(2.0)
        self.assertNotEqual(decode(), default)
        session.set_repetition_penalty(1.0)
        self.assertEqual(decode(), default)


if __name__ == "__main__":
    unittest.main()
