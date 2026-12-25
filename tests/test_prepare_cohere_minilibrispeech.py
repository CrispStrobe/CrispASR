#!/usr/bin/env python3
"""Tiny locally generated FLACs, never a downloaded corpus."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

TOOL = Path(__file__).resolve().parents[1] / "tools" / "prepare_cohere_minilibrispeech.py"
SPEC = importlib.util.spec_from_file_location("prepare_mini", TOOL)
mini = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mini)
FFMPEG = shutil.which("ffmpeg")


@unittest.skipUnless(FFMPEG, "local ffmpeg required for tiny synthetic FLAC fixtures")
class PrepareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.train = self.root / "train-clean-5"
        self.val = self.root / "dev-clean-2"
        self.out = self.root / "output"
        self.train.mkdir()
        self.val.mkdir()
        self.clip(self.train, 12, 100, 1, 123)
        self.clip(self.train, 12, 100, 0, 100)
        self.clip(self.train, 2, 200, 0, 321)
        self.clip(self.val, 3, 300, 0, 144)

    def tearDown(self):
        self.temp.cleanup()

    def clip(self, root, speaker, chapter, utterance, value, samples=1600):
        folder = root / str(speaker) / str(chapter)
        folder.mkdir(parents=True, exist_ok=True)
        wav = self.root / "tmp.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(struct.pack("<h", value) * samples)
        flac = folder / f"{speaker}-{chapter}-{utterance:04d}.flac"
        subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-i", str(wav), "-c:a", "flac", "-n", str(flac)], check=True)
        wav.unlink()
        return flac

    def run_tool(self, extra=(), success=True):
        cmd = [sys.executable, str(TOOL), "--train-dir", str(self.train), "--val-dir", str(self.val),
               "--train-archive-sha256", "a" * 64, "--val-archive-sha256", "b" * 64,
               "--teacher-sha256", "c" * 64, "--rights-attestation", "synthetic fixture; attribution retained",
               "--ffmpeg", FFMPEG, "--output", str(self.out)]
        cp = subprocess.run(cmd + list(extra), text=True, capture_output=True)
        self.assertEqual(cp.returncode == 0, success, cp.stdout + cp.stderr)
        return cp

    def test_selection_and_hashes(self):
        self.run_tool(["--max-train", "2", "--max-val", "1"])
        data = json.loads((self.out / "audio.json").read_text())
        self.assertEqual(data["teacher_sha256"], "c" * 64)
        self.assertEqual([x["id"] for x in data["samples"]], ["2-200-0000", "12-100-0000", "3-300-0000"])
        row = data["samples"][0]
        wav = self.out / row["path"]
        self.assertEqual(row["audio_sha256"], hashlib.sha256(wav.read_bytes()).hexdigest())
        self.assertEqual(row["source_flac_sha256"], hashlib.sha256((self.train / "2/200/2-200-0000.flac").read_bytes()).hexdigest())
        self.assertEqual(row["license"], "CC-BY-4.0")
        self.assertIn("LibriVox", row["rights"])
        self.assertIn("a" * 64, row["source"])
        self.assertEqual(row["group"], "librispeech-speaker-2")
        with wave.open(str(wav), "rb") as w:
            self.assertEqual((w.getframerate(), w.getnchannels(), w.getsampwidth()), (16000, 1, 2))

    def test_speaker_overlap_checks_even_uncapped_rows(self):
        self.clip(self.val, 12, 999, 0, 33)
        cp = self.run_tool(["--max-train", "1", "--max-val", "1"], success=False)
        self.assertIn("speaker leakage", cp.stderr)
        self.assertFalse(self.out.exists())

    def test_independent_test_clean_split(self):
        test = self.root / "test-clean"
        test.mkdir()
        self.clip(test, 4, 400, 0, 414)
        args = ["--test-dir", str(test), "--test-archive-sha256", "d" * 64]
        self.clip(test, 12, 999, 0, 555)
        self.assertIn("speaker leakage", self.run_tool(args + ["--max-test", "1"], False).stderr)
        shutil.rmtree(test / "12")
        self.run_tool(args)
        result = json.loads((self.out / "audio.json").read_text())
        self.assertEqual(result["preparation"]["test_archive_sha256"], "d" * 64)
        rows = [r for r in result["samples"] if r["split"] == "test"]
        self.assertEqual(len(rows), 1)
        self.assertIn("https://openslr.org/12/", rows[0]["source"])

    def test_used_test_readers_are_excluded(self):
        test = self.root / "test-clean"
        test.mkdir()
        self.clip(test, 4, 400, 0, 414)
        self.clip(test, 5, 500, 0, 515)
        args = ["--test-dir", str(test), "--test-archive-sha256", "d" * 64, "--exclude-test-speakers"]
        self.assertIn("not found: 6", self.run_tool(args + ["6"], False).stderr)
        self.assertIn("every test speaker", self.run_tool(args + ["4,5"], False).stderr)
        self.assertIn("unique comma-separated", self.run_tool(args + ["4,4"], False).stderr)
        self.assertIn("requires a test split", self.run_tool(["--exclude-test-speakers", "4"], False).stderr)
        self.assertFalse(self.out.exists())
        self.run_tool(args + ["4"])
        result = json.loads((self.out / "audio.json").read_text())
        self.assertEqual([r["speaker_id"] for r in result["samples"] if r["split"] == "test"], ["5"])
        self.assertEqual(result["preparation"]["excluded_test_speakers"], ["4"])

    def test_full_corpus_names_and_attribution(self):
        self.assertIn("named train-clean-100", self.run_tool(["--corpus", "librispeech-100"], False).stderr)
        self.train = self.train.rename(self.root / "train-clean-100")
        self.val = self.val.rename(self.root / "dev-clean")
        self.assertIn("named train-clean-5", self.run_tool(success=False).stderr)
        self.run_tool(["--corpus", "librispeech-100"])
        result = json.loads((self.out / "audio.json").read_text())
        self.assertEqual(result["preparation"]["source"], "https://openslr.org/12/")
        self.assertTrue(all("https://openslr.org/12/" in r["source"] and "SLR12" in r["rights"]
                            for r in result["samples"]))

    def test_bad_path_identity(self):
        p = self.train / "12/100/12-100-0001.flac"
        p.rename(p.with_name("99-100-0001.flac"))
        self.assertIn("invalid utterance identity", self.run_tool(success=False).stderr)
        self.assertFalse(self.out.exists())

    def test_overlong_excluded(self):
        self.clip(self.val, 4, 400, 0, 99, samples=16000 * 36)
        self.run_tool()
        data = json.loads((self.out / "audio.json").read_text())
        self.assertEqual([r["reason"] for r in data["excluded"]], ["empty_or_over_35_seconds"])
        self.assertFalse((self.out / "clips/4-400-0000.wav").exists())

    def test_bad_archive_and_rights(self):
        self.assertIn("archive hashes must differ", self.run_tool(["--val-archive-sha256", "a" * 64], False).stderr)
        self.assertIn("attestation required", self.run_tool(["--rights-attestation", " "], False).stderr)
        self.assertFalse(self.out.exists())

    def test_bad_flac_no_manifest(self):
        (self.val / "3/300/3-300-0000.flac").write_bytes(b"not a FLAC")
        self.assertIn("conversion failed", self.run_tool(success=False).stderr)
        self.assertFalse((self.out / "audio.json").exists())
        self.assertFalse(json.loads((self.out / "incomplete.json").read_text())["complete"])


if __name__ == "__main__":
    unittest.main()
