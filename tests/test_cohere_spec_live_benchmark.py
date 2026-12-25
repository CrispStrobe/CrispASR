"""Integrity checks for the real, trained-head decode benchmark."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_cohere_spec_decode as live
import test_cohere_spec_holdout as mocks
from test_cohere_spec_benchmark import FAKE_NATIVE, PHASE, arm

TRACE = ("cohere_v2: spec-decode K=4 tokens=2 forwards=1 accepted=1 proposed=1 "
         "corrections=0 eos=1 draft_tokens=2 draft_ms=0.027\n")
BLANK = ("cohere_v2: spec-decode fallback K=4 reason=empty tokens=2 forwards=2 accepted=0 proposed=0 "
         "corrections=0 eos=1 draft_tokens=0 draft_ms=0.027\n")


def sample(trace=""):
    a = arm(PHASE + trace)
    a["log"] = a.pop("native_log")
    return a


class TestLive(unittest.TestCase):
    def test_reference_binding(self):
        clips = [Path("one/a.wav"), Path("two/a.wav")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "refs.json"
            path.write_text('{"a":"Hallo"}')
            self.assertEqual(live.load_references(path, clips[:1]), {"a": "Hallo"})
            with self.assertRaises(ValueError):
                live.load_references(path, clips)
            for bad in ('{"a":"alt","a":"neu"}', '{"a":"…"}', '{"b":"Hallo"}'):
                path.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    live.load_references(path, clips[:1])

    def test_accounting(self):
        for trace in (TRACE, BLANK):
            p = live.compare(sample(), sample(trace), [10, 11], 4, 1, "Test, words!")
            self.assertEqual(p["word_errors"], 0)
            self.assertEqual(p["empty_fallback"], trace == BLANK)
        for trace in ("", TRACE * 2, TRACE.replace("eos=1", "eos=0"), TRACE.replace("K=4", "K=8"),
                      TRACE.replace("accepted=1", "accepted=0"), TRACE.replace("proposed=1", "proposed=9"),
                      BLANK.replace("empty", "verify"), BLANK.replace("empty", "invalid"),
                      BLANK.replace("proposed=0", "proposed=1"), TRACE + "cohere_v2: spec-head K=4\n"):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                live.compare(sample(), sample(trace), [10, 11], 4, 1)

    def test_compare_fails_closed(self):
        for field, value in (("text", "wrong"), ("tokens", [10, 3]), ("logprobs", [None, -2]),
                             ("logprobs", [-1.001, -2]), ("transcribe_ms", float("nan"))):
            result = sample(TRACE)
            result[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                live.compare(sample(), result, [10, 11], 4, 1)
        for first, expected in ((sample(TRACE), [10, 11]), (sample(), [11, 10])):
            with self.assertRaises(ValueError):
                live.compare(first, sample(TRACE), expected, 4, 1)

    def test_teacher_drift_still_needs_exact_greedy(self):
        # The frozen targets may be stale; the two live arms may not differ.
        p = live.compare(sample(), sample(TRACE), [11, 10], 4, 1, teacher_drift=True)
        self.assertFalse(p["teacher_match"])
        self.assertEqual(live.summary([dict(p, clip=0, rep=n) for n in range(4)], 1, 1, 3)["teacher_drift_clips"], 1)
        wrong = sample(TRACE)
        wrong["tokens"] = [10, 3]
        with self.assertRaises(ValueError):
            live.compare(sample(), wrong, [11, 10], 4, 1, teacher_drift=True)

    def test_reporting(self):
        p = live.compare(sample(), sample(TRACE), [10, 11], 4, 1, "a b")
        pairs = [dict(p, clip=0, rep=n) for n in range(4)]
        report = live.summary(pairs, 1, 1, 3)
        self.assertEqual(report["pairs_with_proposals"], 3)
        self.assertEqual(report["word_errors"], 2)
        self.assertEqual(report["teacher_drift_clips"], 0)
        for invalid in (pairs[:3], pairs + pairs[:1], [dict(pairs[0], error="warmup"), *pairs[1:]]):
            with self.assertRaises(ValueError):
                live.summary(invalid, 1, 1, 3)
        self.assertEqual(live.words("MÜNCHEN, ４  It's!"), ["münchen", "4", "it's"])


@unittest.skipIf(getattr(mocks.HoldoutTest, "__unittest_skip__", False), "needs native mock compiler")
class LiveIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mocks.HoldoutTest.setUpClass()

    @classmethod
    def tearDownClass(cls):
        mocks.HoldoutTest.tearDownClass()

    def test_real_decode_cli_and_wrong_language(self):
        fixture = mocks.HoldoutTest(methodName="test_native_test_only_benchmark")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        root = fixture.stub.root
        c, lib = root / "fake.c", root / "fake.so"
        injection = 'if (getenv("CRISPASR_COHERE_V2_SPEC_DECODE")) fprintf(stderr, ' + json.dumps(TRACE) + ');'
        c.write_text(FAKE_NATIVE.replace("pcm[0] != 0.0f || n != 16000", "pcm[0] != 9.0f/32768.0f || n != 128")
                     .replace("bench 1.00 s audio:", "bench 0.01 s audio:").replace("{10,11}", "{2,3}")
                     .replace("CPU, shadow only", "CPU").replace('char *w = getenv', injection + ' char *w = getenv'))
        subprocess.run(["cc", "-shared", "-fPIC", str(c), "-o", str(lib)], check=True)
        args = [sys.executable, live.__file__, "--lib", str(lib), "--model", str(fixture.stub.teacher),
                "--model-revision", "test", "--build-revision", "test", "--device-label", "test",
                "--training-dir", str(fixture.trained), "--width", "4",
                "--heldout-audio-manifest", str(fixture.stub.manifest), "--heldout-features", str(fixture.manifest)]
        for lang in ("de", "en"):
            cmd = args + ["--output", str(root / lang), "--language", lang]
            result = subprocess.run(cmd, text=True, capture_output=True, timeout=30)
            if lang == "de":
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("language mismatch", result.stderr)
                continue
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((root / lang / "report.json").read_text())
            self.assertTrue(report["passed"] and report["complete"])
            self.assertEqual(report["summary"]["accepted"], 3)
            self.assertEqual([p["order"][0] for p in report["pairs"]], ["greedy", "spec"] * 2)


if __name__ == "__main__":
    unittest.main()
