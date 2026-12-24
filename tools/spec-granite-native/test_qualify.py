#!/usr/bin/env python3
"""Unit and mock-live tests; SPEC_GRANITE_MOCK points to compiled probe."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
import wave

from fetch_audio import pcm16_wav
from qualify import check_info, compare, parse_native, pcm


class Tests(unittest.TestCase):
    def test_pins(self):
        info = SimpleNamespace(id="fixture", sha="a" * 40, card_data=SimpleNamespace(license="apache-2.0"))
        self.assertEqual(check_info(info, "apache-2.0"), info.sha)
        for license_, rev in [("cc-by-nc-4.0", None), ("apache-2.0", "b" * 40)]:
            with self.assertRaises(ValueError):
                check_info(info, license_, rev)

    def test_dataset_licence(self):
        card = SimpleNamespace(license=["cc-by-4.0"])
        info = SimpleNamespace(id="fixture", sha="a" * 40, card_data=card)
        self.assertEqual(check_info(info, "cc-by-4.0", "a" * 40), info.sha)
        for card.license in (None, [], ["cc-by-4.0", "cc-by-nc-4.0"], ["cc-by-nc-4.0"]):
            with self.assertRaises(ValueError):
                check_info(info, "cc-by-4.0")

    def test_fleurs_wav(self):
        def riff(data, rate=16000):
            fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
            chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
            return b"RIFF" + struct.pack("<I", len(chunks) + 4) + b"WAVE" + chunks
        data = struct.pack("<ffff", -1.0, -0.5, 0.25, 1.0) * 4000
        converted = pcm16_wav(riff(data))
        self.assertEqual(pcm16_wav(converted), converted)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "clip.wav"
            path.write_bytes(converted)
            self.assertEqual(pcm(path)[:4].tolist(), [-1, -0.5, 0.25, 32767 / 32768])
        for bad in (riff(data)[:-1], riff(data, 8000), riff(data[:-4]), riff(struct.pack("<f", float("nan")) * 16000)):
            self.assertIsNone(pcm16_wav(bad))

    def test_exact(self):
        self.assertTrue(compare(" Grüße! ", "Grüße!"))
        for a, b in [("grüße!", "Grüße!"), ("Grusse!", "Grüße!"), ("", ""), ("a\0", "a\0"), ("a", "a.")]:
            self.assertFalse(compare(a, b))

    def test_native_records(self):
        line = "SPEC_GRANITE\t0\t0\t1.5\t" + "Grüße\t!".encode().hex()
        self.assertEqual(parse_native(line, 1, 1)[0, 0]["text"], "Grüße\t!")
        for bad in (line + "\n" + line, line.replace("1.5", "nan"), line.replace("1.5", "-1"),
                    line.replace("\t0\t0", "\t1\t0"), line + "ff", ""):
            with self.assertRaises(ValueError):
                parse_native(bad, 1, 1)

    def test_pcm(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "clip.wav"
            with wave.open(str(path), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                w.writeframes(struct.pack("<hh", -32768, 32767))
            self.assertEqual(pcm(path).tolist(), [-1.0, 32767 / 32768])
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                pcm(path)

    def test_mock_live(self):
        probe = os.environ.get("SPEC_GRANITE_MOCK")
        self.assertIsNotNone(probe, "compile mock probe first")
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.write_bytes(struct.pack("<ff", 0.5, 0.0))
            b.write_bytes(struct.pack("<ff", -0.5, 0.0))
            base = [probe, "fixture", "2", "3", str(a), str(b)]
            proc = subprocess.run(base, capture_output=True, check=True, text=True)
            rows = parse_native(proc.stdout, 2, 3)
            self.assertEqual([rows[i, 2]["text"] for i in range(2)], ["Hello!", "Grüße\tWelt."])
            for key in ("MOCK_WRONG_ARCH", "MOCK_WRONG_BACKEND", "MOCK_INFER_FAIL"):
                proc = subprocess.run(base, capture_output=True, env={**os.environ, key: "1"})
                self.assertNotEqual(proc.returncode, 0)
            for args in ([probe, "fail", *base[2:]], [*base[:2], "0", *base[3:]]):
                self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            for bad in (b"", b"bad", struct.pack("<ff", float("nan"), 0), struct.pack("<ff", 1.1, 0)):
                b.write_bytes(bad)
                self.assertNotEqual(subprocess.run(base, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
