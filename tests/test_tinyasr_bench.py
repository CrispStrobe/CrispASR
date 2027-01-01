"""Model-free TinyASR CPU benchmark controls."""

from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "validation" / "tinyasr"))
import bench


def probe_result(cosine=0.9995):
    return (
        "timing load_ms=9 build_ms=1 graph_bytes=1024 nodes=3\n"
        "timing run=0 compute_ms=20\n"
        "timing run=1 compute_ms=11\n"
        "timing run=2 compute_ms=1\n"
        "timing run=3 compute_ms=10\n"
        f"encoder_output 5 max_abs=0.1 rms=0.001 cos_min={cosine} cos_mean=0.9999 norm_ratio=1.0\n"
    )


class TinyASRBenchmark(unittest.TestCase):
    def test_graph(self):
        for cos, passed in [(0.9995, True), (0.95, False)]:
            with patch.object(bench, "run", return_value=(probe_result(cos), dict(peak_rss_kib=1024))) as run:
                result = bench.compare_graphs(
                    "probe", "model", "reference", {"encoder_output": 5}, [0, 1], lambda runs: None
                )
                self.assertEqual(10, run.call_count)
                for call, row in zip(run.call_args_list, result["runs"]):
                    self.assertIn("--allocator=arena", call.args[0])
                    self.assertIn("--depthwise=" + row["variant"], call.args[0])
                    self.assertIn("--attention=materialized", call.args[0])
                self.assertEqual(
                    ["taps", "ssm", "ssm", "taps"] * 2, [r["variant"] for r in result["runs"][2:]]
                )
                self.assertEqual(passed, result["quality_pass"])
                self.assertEqual(passed, "paired_ratio" in result["summary"])
                self.assertEqual(10, result["summary"]["ssm"]["hot_median_ms"]["median"])
                self.assertEqual(4, result["summary"]["ssm"]["hot_median_ms"]["n"])

    def test_missing_or_invalid_graph_data(self):
        valid = probe_result()
        for bad in [
            valid.replace("run=3", "run=4"),
            valid.replace("output 5", "output 4"),
            valid.replace("cos_min=0.9995", "cos_min=nan"),
            valid.split("encoder_")[0],
        ]:
            with self.assertRaises(ValueError):
                bench.parse_graph(bad, {"encoder_output": 5})

    def test_file(self):
        source = [
            json.dumps(
                [
                    {"text": "Hello", "start": 0.125, "end": 0.2},
                    {"text": "!", "start": 0.2, "end": 1.5, "join": True},
                ]
            )
        ]
        expected = [
            dict(
                text="Hello!",
                words=[dict(text="Hello", start_cs=13, end_cs=20), dict(text="!", start_cs=20, end_cs=100)],
            )
        ]
        runs = []
        for pair in range(-1, 8):
            direct = dict(arm="direct", pair=pair, ms=100, output=source)
            adapter = dict(arm="adapter", pair=pair, ms=125, output=expected)
            runs.extend([adapter, direct] if pair in (1, 3, 5, 7) else [direct, adapter])

        def result():
            return bench.parse_files(
                json.dumps(dict(n_samples=16000, threads=2, beam=4, runs=runs)),
                dict(transcript="Hello!", words=2),
                16000,
            )

        data = result()
        self.assertEqual(8, data["adapter"]["rtfx"])
        self.assertEqual(10, data["direct"]["rtfx"])
        self.assertEqual(0.8, data["paired_ratio"]["median"])
        expected[0]["words"][0]["start_cs"] = 12
        with self.assertRaisesRegex(ValueError, "timestamps changed"):
            result()


if __name__ == "__main__":
    unittest.main()
