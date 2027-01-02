"""Offline checks with synthetic data. Run python3 -m unittest test_pack."""

import hashlib
import io
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

import numpy as np

import encode
import pack


class VoiceTests(unittest.TestCase):
    def setUp(self):
        chars = ["<unk>", "ά", "ς", "α", "|", "ο"]
        chars.extend(chr(0x10000 + i) for i in range(120 - len(chars)))
        self.vocab = {char: i for i, char in reversed(list(enumerate(chars)))}
        self.path = Path("synthetic-vocab.json")

    def provide(self, vocab):
        raw = json.dumps({"vocab": vocab}).encode()
        for mock in (patch.object(Path, "read_bytes", return_value=raw),
                     patch.object(encode, "VOCAB_SHA256", hashlib.sha256(raw).hexdigest())):
            mock.start()
            self.addCleanup(mock.stop)

    def test_unicode_and_boundaries(self):
        self.provide(self.vocab)
        self.assertEqual(encode.encode(" Α\u0301\tΟΣ! ", self.path), [121, 2, 5, 6, 3, 122])
        self.assertEqual(len(encode.encode("α" * 254, self.path)), 256)
        for text in ("", "  ", "! ?", "αZ", "α" * 255):
            with self.subTest(text=text), self.assertRaises(ValueError):
                encode.encode(text, self.path)

    def test_long_phrase_boundaries(self):
        self.provide(self.vocab)
        full = " ".join("α" * n for n in (170, 170, 168))
        self.assertEqual(len(encode.encode(full, self.path)), 512)
        with self.assertRaisesRegex(ValueError, "exceeds 512"):
            encode.encode(full + "ο", self.path)

    def test_space_precedes_bar(self):
        self.vocab[" "] = self.vocab.pop("ο")
        self.provide(self.vocab)
        self.assertEqual(encode.encode("α\nα", self.path), [121, 4, 6, 4, 122])

    def test_vocab_bytes(self):
        self.provide(self.vocab)
        stream = io.BytesIO()
        pack.write_voice(stream, [("VOCAB", pack.vocabulary_tensor(self.path))])
        expected = struct.pack("<8sII5sII", b"CFVOICE1", 1, 5, b"VOCAB", 1, 120)
        points = [0, ord("ά"), ord("ς"), ord("α"), ord("|"), ord("ο")]
        points.extend(range(0x10000, 0x10000 + 114))
        self.assertEqual(stream.getvalue(), expected + struct.pack("<120f", *points))

    def test_bad_hash(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                pack.vocabulary_tensor(self.path)

    def test_repeated_index(self):
        self.vocab["α"] = self.vocab["ο"]
        self.provide(self.vocab)
        with self.assertRaises(ValueError):
            encode.load_vocab(self.path)

    def test_duplicate_tensor(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pack.write_voice(io.BytesIO(), [("a", [1]), ("a", [2])])

    def test_frontend_padding_and_scales(self):
        rows = np.full((26, 32), -2, dtype="i1")
        rows[:, 29:] = 99
        scales = np.arange(1, 27, dtype="<f4")
        data = rows.tobytes() + scales.tobytes() + bytes(123 * 48 * 4)
        definitions = b"""
#define NOFF_DUR_EMB_F32 0
#define NOFF_AC_EMB_F32 0
#define NANO_DUR_PROJ_N16 32
#define NOFF_DUR_PROJ_W8 0
#define NOFF_DUR_PROJ_SCALE 832
#define NOFF_DUR_PROJ_BIAS 936
"""
        tensors = pack.frontend(data, definitions)
        next(tensors)
        next(tensors)
        name, weights = next(tensors)
        self.assertEqual(name, "DUR_PROJ_W")
        np.testing.assert_array_equal(weights, np.repeat(-2 * scales[:, None], 29, axis=1))
        np.testing.assert_array_equal(next(tensors)[1], np.zeros(26))


if __name__ == "__main__":
    unittest.main()
