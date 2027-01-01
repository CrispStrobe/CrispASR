"""Model-free controls for scheduler allocation comparisons."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/validation/tinyasr"))
import scheduler_bench as scheduler


def sample(sched=False, change=None):
    line = "timing load_ms=9 build_ms=1 graph_bytes=100 nodes=5 "
    line += "ctx_bytes=20 sched_bytes=80\n" if sched else "ctx_bytes=100 sched_bytes=0\n"
    for i in range(4):
        cosine = change if i == 1 and change is not None else 0.9995
        line += f"timing run={i} compute_ms={10+i}\nverification run={i}\n"
        line += f"encoder_output 5 max_abs=0.01 rms=0.001 cos_min={cosine} cos_mean=0.9999 norm_ratio=1.0\n"
    return line


class SchedulerChecks(unittest.TestCase):
    def test_pairs_and_gate(self):
        for changed in [None, 0.9996, 0.996]:

            def fake(cmd, affinity):
                self.assertIn("--verify-repeats", cmd)
                self.assertIn("--depthwise=ssm", cmd)
                self.assertIn("--attention=materialized", cmd)
                sched = "--allocator=sched" in cmd
                self.assertEqual(not sched, "--allocator=arena" in cmd)
                return sample(sched, changed if sched else None), dict(peak_rss_kib=512)

            with patch.object(scheduler, "run", side_effect=fake):
                result = scheduler.compare(
                    "probe", "model", "reference", {"encoder_output": 5}, [0, 1], lambda runs: None
                )
            self.assertEqual(
                ["arena", "sched"] + ["arena", "sched", "sched", "arena"] * 2,
                [r["arm"] for r in result["runs"]],
            )
            self.assertEqual(changed is None, result["quality_pass"])
            self.assertEqual(changed is None, "paired_ratio" in result["summary"])
            self.assertEqual(4, result["summary"]["arena"]["hot_median_ms"]["n"])
            self.assertEqual([0, 0 if changed is None else 1, 0, 0], result["runs"][1]["repeat_indices"])
            self.assertEqual(
                ["encoder_output"] if changed == 0.996 else [], result["runs"][1]["below_gate"][1]
            )

    def test_attention_pairs(self):
        def fake(cmd, affinity):
            self.assertIn("--allocator=sched", cmd)
            self.assertIn("--depthwise=ssm", cmd)
            self.assertIn("--verify-repeats", cmd)
            self.assertEqual(len(cmd), 8)
            self.assertEqual("--attention=materialized" in cmd, "--attention=flash" not in cmd)
            return sample(True), dict(peak_rss_kib=512)

        with patch.object(scheduler, "run", side_effect=fake) as probe:
            result = scheduler.compare(
                "probe",
                "model",
                "reference",
                {"encoder_output": 5},
                [0, 1],
                lambda runs: None,
                attention=True,
            )
        arms = ["materialized", "flash"] + ["materialized", "flash", "flash", "materialized"] * 2
        self.assertEqual([r["arm"] for r in result["runs"]], arms)
        self.assertEqual(
            ["--attention=flash" in c.args[0] for c in probe.call_args_list], [a == "flash" for a in arms]
        )
        self.assertEqual([1.0] * 4, result["summary"]["paired_materialized_over_flash"])

    def test_defaults_and_fused_softmax(self):
        for mismatch in [False, True]:

            def fake(cmd, affinity):
                if "--benchmark" in cmd:
                    self.assertIn(
                        cmd[3:],
                        [
                            ["--benchmark", "--verify-repeats"],
                            ["--benchmark", "--verify-repeats", "--attention=fused-softmax"],
                        ],
                    )
                    return sample(True), dict(peak_rss_kib=512)
                line = sample(True).splitlines()[-1]
                if mismatch and "--depthwise=ssm" in cmd:
                    line = line.replace("0.9995", "0.9996")
                return line, dict(peak_rss_kib=512)

            with patch.object(scheduler, "run", side_effect=fake) as probe:
                result = scheduler.compare(
                    "probe",
                    "model",
                    "reference",
                    {"encoder_output": 5},
                    [0, 1],
                    lambda runs: None,
                    softmax_case="ko",
                )
            self.assertEqual(14, probe.call_count)
            self.assertEqual(["probe", "model", "reference"], probe.call_args_list[0].args[0])
            self.assertEqual(
                ["--depthwise=ssm", "--allocator=sched", "--attention=materialized"],
                probe.call_args_list[1].args[0][3:],
            )
            self.assertEqual(
                ["--depthwise=taps", "--allocator=arena", "--attention=materialized"],
                probe.call_args_list[2].args[0][3:],
            )
            self.assertEqual(["--attention=flash"], probe.call_args_list[3].args[0][3:])
            self.assertEqual(not mismatch, result["quality_pass"])
            self.assertEqual(not mismatch, "paired_ratio" in result["summary"])
            self.assertEqual(5, sum("--attention=fused-softmax" in c.args[0] for c in probe.call_args_list))
        with patch.object(scheduler, "run", side_effect=fake) as probe:
            scheduler.check_defaults(
                "probe", "model", "reference", {"encoder_output": 5}, [0, 1], "multispeaker-15s"
            )
        self.assertEqual(2, probe.call_count)

    def test_cpu_pairs_and_baseline(self):
        counts = {"encoder_output": 5}
        baseline = scheduler.parse_repeats(sample(True), counts, "sched")["stage_reports"][0]

        def fake(cmd, affinity):
            self.assertIn("--allocator=sched", cmd)
            self.assertIn("--attention=materialized", cmd)
            cpu = "--depthwise=cpu" in cmd
            self.assertEqual(not cpu, "--depthwise=ssm" in cmd)
            return (("depthwise_frame avx2_fma\n" if cpu else "") + sample(True), dict(peak_rss_kib=512))

        with patch.object(scheduler, "run", side_effect=fake):
            for expected, ok in [(baseline, True), ({}, False)]:
                result = scheduler.compare(
                    "probe", "model", "reference", counts, [0, 1], lambda runs: None, cpu_baseline=expected
                )
                self.assertEqual(result["summary"]["ssm_matches_v12"], ok)
                self.assertEqual(result["quality_pass"], ok)
                self.assertEqual("paired_ratio" in result["summary"], ok)
                self.assertEqual("avx2_fma", result["summary"]["depthwise_frame"])
                self.assertEqual(
                    ["ssm", "cpu"] + ["ssm", "cpu", "cpu", "ssm"] * 2, [v["arm"] for v in result["runs"]]
                )
        with patch.object(scheduler, "run", return_value=(sample(True), dict(peak_rss_kib=512))):
            with self.assertRaisesRegex(ValueError, "dispatch"):
                scheduler.compare(
                    "probe", "model", "reference", counts, [0, 1], lambda runs: None, cpu_baseline=baseline
                )

    def test_invalid_blocks(self):
        valid = sample()
        for bad in [
            sample(True),
            sample(False, "nan"),
            valid.replace("run=1", "run=0", 1),
            valid.replace("verification run=2", ""),
            valid.replace("graph_bytes=100", "graph_bytes=999"),
            valid.replace("output 5", "output 4", 1),
            valid.split("timing run=3")[0],
        ]:
            with self.assertRaises(ValueError):
                scheduler.parse_repeats(bad, {"encoder_output": 5}, "arena")

    def test_prefix(self):
        with tempfile.TemporaryDirectory() as work:
            wav = Path(work) / "prefix.wav"
            pcm = scheduler.prefix(scheduler.ROOT / "samples/multispeaker.wav", wav)
            self.assertEqual("608a29278f9554d02b62530b12aa16a1fb5515ab0dd2472f26a3e6a4a701d243", pcm)
            with self.assertRaisesRegex(ValueError, "multispeaker"):
                scheduler.prefix(wav, Path(work) / "bad.wav")
        self.assertEqual((373, 512), scheduler.prefix_shapes()["encoder_output"])


if __name__ == "__main__":
    unittest.main()
