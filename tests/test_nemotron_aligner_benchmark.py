"""Model-free controls for #813 paired capture and scoring."""

import importlib.util
import json
from pathlib import Path
import tempfile
import struct
import unittest
import wave

spec = importlib.util.spec_from_file_location("bench", Path(__file__).resolve().parents[1] /
                                              "tools/benchmark_nemotron_aligner.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def word(text, start, end):
    return {"word": text, "start": start, "end": end}


class PairedBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        with wave.open(str(root / "audio.wav"), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            w.writeframes(b"\0\0" * 32000)
        self.manifest = root / "manifest.json"
        self.manifest.write_text(json.dumps({"schema": 1, "cases": [
            {"id": "g1", "scene": "s1", "grouping": "2.5", "language": "ja", "audio": "audio.wav",
             "lines": [{"id": "l1", "units": ["日本", "語"], "start": 0.1, "end": 0.7},
                       {"id": "l2", "units": ["話す"], "start": 1.0, "end": 1.5}]},
            {"id": "g2", "scene": "s2", "grouping": "2.5", "language": "en", "audio": "audio.wav",
             "lines": [{"id": "l1", "units": ["hello"], "start": 0.25, "end": 0.6}]}
        ]}), encoding="utf-8")
        self.cases = bench.load_manifest(self.manifest)

    def record(self, rows):
        return {"schema": 1, "manifest_sha256": bench.fingerprint(self.cases), "cases": rows}

    def test_japanese_character_and_word_outputs_project_to_same_lines(self):
        case = self.cases[0]
        a = [word("日本", .1, .5), word("語", .5, .7), word("話す", 1, 1.5)]
        b = [word("日", .1, .2), word("本", .2, .5), word("語", .5, .7),
             word("話", 1, 1.2), word("す。", 1.2, 1.5)]
        self.assertEqual(bench.project_lines(case, a), bench.project_lines(case, b))
        for bad in ([word("日本語話す", .1, 1.5)], a[:-1], [word("日本", 0, float("nan"))],
                    [word("日本", .1, .7), word("語", .5, .7), a[-1]],
                    [word("日本", .1, .5), word("語", .5, .7), word("話す", 1, 3)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.project_lines(case, bad)

    def test_common_denominator_counts_failures_and_exact_threshold(self):
        a = self.record([{"id": "g1", "words": [word("日本語", .35, .7), word("話す", 1, 1.5)]},
                         {"id": "g2", "words": [word("hello", .25, .6)]}])
        b = self.record([{"id": "g1", "words": [word("日本語", .36, .8), word("話す", 1, 1.5)]},
                         {"id": "g2", "error": "failed"}])
        report = bench.score(self.cases, {"a": a, "b": b})
        group = report["groups"]["2.5"]
        self.assertEqual((group["reference_count"], group["common_count"]), (3, 2))
        self.assertEqual(group["arms"]["a"]["covered"], 3)
        self.assertEqual(group["arms"]["b"]["missing"], 1)
        self.assertEqual(group["arms"]["a"]["start"]["within_250ms"], 2)
        self.assertEqual(group["arms"]["b"]["start"]["within_250ms"], 1)
        self.assertAlmostEqual(group["arms"]["b"]["end"]["mae_ms"], 50)
        self.assertEqual(group["scenes"][1]["common_count"], 0)
        self.assertEqual(report["failures"]["b"]["g2"], "failed")

    def test_zero_span_and_empty_common_are_not_successes(self):
        a = self.record([{"id": "g2", "words": [word("hello", .25, .25)]}])
        b = self.record([{"id": "g2", "words": [word("hello", .25, .6)]}])
        group = bench.score(self.cases, {"a": a, "b": b})["groups"]["2.5"]
        self.assertEqual(group["common_count"], 0)
        self.assertEqual(group["arms"]["a"]["covered"], 0)
        self.assertIsNone(group["arms"]["b"]["start"]["mae_ms"])

    def test_rejects_mismatched_manifests_and_duplicate_cases(self):
        a = self.record([])
        b = dict(a, manifest_sha256="wrong")
        with self.assertRaises(ValueError):
            bench.score(self.cases, {"a": a, "b": b})
        b = self.record([{"id": "g1", "words": []}, {"id": "g1", "words": []}])
        with self.assertRaises(ValueError):
            bench.score(self.cases, {"a": a, "b": b})

    def test_capture_preserves_invalid_raw_output_and_reports_failure(self):
        raw = [word("missing", .1, .7)]
        record = bench.capture(self.cases, lambda case: {"words": raw}, {})
        self.assertEqual(record["cases"][0]["words"], raw)
        self.assertIn("error", record["cases"][0])
        self.assertEqual(record["manifest_sha256"], bench.fingerprint(self.cases))

    def test_audio_bytes_participate_in_fingerprint(self):
        changed = [dict(c) for c in self.cases]
        changed[0]["audio_sha256"] = "changed"
        self.assertNotEqual(bench.fingerprint(changed), bench.fingerprint(self.cases))

    def test_inventory_reads_header_not_tensor_data(self):
        path = Path(self.tmp.name) / "weights.safetensors"
        header = b'{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)
        self.assertEqual(bench.safetensors_inventory(path),
                         {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
        path.write_bytes(struct.pack("<Q", 99999) + header)
        with self.assertRaises(ValueError):
            bench.safetensors_inventory(path)


if __name__ == "__main__":
    unittest.main()
