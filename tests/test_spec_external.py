#!/usr/bin/env python3
"""All four external combinations through native C ABI with mocked model stages."""
import argparse
import ctypes as C
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark_spec_external as bench
import fetch_spec_external_inputs as fetch


@unittest.skipUnless(shutil.which("c++") and sys.platform in ("linux", "darwin"), "POSIX C++ compiler required")
class TestExternal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.lib = cls.root / "probe.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", "-O2",
                        str(ROOT / "tests/spec-external-probe.cpp"),
                        str(ROOT / "tests/fixtures/spec-external-stub.cpp"), "-o", str(cls.lib)], check=True)
        cls.audio = cls.root / "clip.wav"
        with wave.open(str(cls.audio), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            w.writeframes(bytes(32000))
        cls.model = cls.root / "model.gguf"
        cls.model.write_bytes(b"fixture")
        cls.pins = cls.root / "pins.json"
        cls.granite = cls.root / "granite"
        cls.granite.mkdir()
        (cls.granite / "model.safetensors").write_bytes(b"fixture")
        cls.pins.write_text(json.dumps({
            "target": {"sha256": bench.sha256(cls.model)},
            "draft": {"sha256": bench.sha256(cls.model),
                      "files": {"model.safetensors": bench.sha256(cls.granite / "model.safetensors")}},
            "german": {"sha256": bench.sha256(cls.audio)}}))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_four_matrix_paths(self):
        for target in ("qwen", "cohere"):
            for draft in ("parakeet", "granite"):
                with self.subTest(target=target, draft=draft):
                    output = self.root / f"{target}-{draft}"
                    args = argparse.Namespace(target=target, draft=draft, lib=self.lib,
                                              target_model=self.model, draft_model=self.model if draft == "parakeet" else self.granite,
                                              pins=self.pins,
                                              output=output, threads=1, runs=3, warmups=1, widths=[8],
                                              audio=[("en", str(self.audio)), ("de", str(self.audio))])
                    # Granite's real pretrained Transformer is exercised by live CI.
                    with patch.object(bench, "Granite", return_value=lambda pcm: "ABXD"):
                        self.assertEqual(bench.run(args), 0)
                    r = json.loads((output / "report.json").read_text())
                    self.assertTrue(r["pass"])
                    self.assertEqual(len(r["pairs"]), 8)
                    for row in r["pairs"]:
                        # The draft is ABXD: B, then D again right after the correction.
                        self.assertEqual((row["exact"], row["eos"], row["accepted"], row["corrections"]),
                                         (1, 1, 2, 1))
                        self.assertEqual(row["draft_tokens"], 4)
                        self.assertEqual(row["proposed"], 4)
                        self.assertGreater(row["candidate_stage_ms"], row["draft_ms"])

    def test_qwen_control_and_nonroundtrip_fallback(self):
        native = bench.Native(self.lib)
        ctx = native.open_target(b"qwen", b"fixture", 1)
        self.addCleanup(native.close_target, ctx)
        pcm = np.zeros(16000, np.float32)
        for text, usable in [(b"", 1), (b"<|im_end|>", 0), (b"\xc3\xa4", 0), (b"A"*32769, 0)]:
            r = bench.Result()
            self.assertTrue(native.run(ctx, bench.address(pcm), len(pcm), b"en", text, 8, C.byref(r)))
            self.assertEqual((r.usable, r.proposed, r.accepted, r.exact, r.eos), (usable, 0, 0, 1, 1))

    def test_failure_does_not_report_speedup(self):
        r = bench.Result()
        r.exact, r.eos = 0, 1
        self.assertFalse(bench.assess(True, r, 1)["pass"])
        self.assertFalse(bench.aggregate([{"pass": False, "warmup": False}])["pass"])


class TestInputs(unittest.TestCase):
    def test_licence_as_string_or_list(self):
        def check(value):
            fetch.license_is(SimpleNamespace(id="x", card_data=SimpleNamespace(license=value)), "cc-by-4.0")
        check("cc-by-4.0")
        check(["cc-by-4.0"])
        for wrong in ("mit", ["mit"], ["cc-by-4.0", "mit"], [], None):
            with self.assertRaises(ValueError):
                check(wrong)
        with self.assertRaises(ValueError):
            fetch.license_is(SimpleNamespace(id="x", card_data=None), "cc-by-4.0")

    def test_float_wav_becomes_pcm16(self):
        def riff(kind, data, bits, rate=16000):
            align = bits // 8
            body = (b"WAVEfmt " + struct.pack("<IHHIIHH", 18, kind, 1, rate, rate * align, align, bits) +
                    b"\0\0fact" + struct.pack("<II", 4, len(data) // align) +
                    b"data" + struct.pack("<I", len(data)) + data)
            return b"RIFF" + struct.pack("<I", len(body)) + body
        samples = np.zeros(16000, "<f4")
        samples[:4] = 0.5, -1.0, 1.0, -2.0
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "a.wav"
        path.write_bytes(fetch.pcm16_wav(riff(3, samples.tobytes(), 32)))
        with wave.open(str(path), "rb") as w:
            self.assertEqual(w.getparams()[:4], (1, 2, 16000, 16000))
            got = np.frombuffer(w.readframes(4), "<i2")
        self.assertEqual(got.tolist(), [16384, -32768, 32767, -32768])
        pcm = np.arange(16000, dtype="<i2").tobytes()
        self.assertTrue(fetch.pcm16_wav(riff(1, pcm, 16)).endswith(pcm))
        samples[0] = np.nan
        for bad in (riff(3, samples.tobytes(), 32), riff(1, pcm, 16, rate=8000), riff(1, pcm[:200], 16),
                    riff(1, pcm, 16)[:-10], b"", b"ID3"):
            self.assertIsNone(fetch.pcm16_wav(bad))


if __name__ == "__main__":
    unittest.main()
