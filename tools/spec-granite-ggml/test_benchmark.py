#!/usr/bin/env python3
"""Model-free CLI tests using the SPEC-08 target probe and a native draft stub."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as runner
from attention_ab import timing_summary


class AttentionTimingTests(unittest.TestCase):
    def test_paired_ratio_not_ratio_of_unpaired_extremes(self):
        rows = [[10, 5], [100, 100], [20, 10]]
        self.assertEqual(timing_summary(rows), dict(padded_ms=20., ragged_ms=10., paired_speedup=2.))
        for invalid in ([], [[0, 1]], [[1, 2, 3]], [[1, float('nan')]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                timing_summary(invalid)


@unittest.skipUnless(shutil.which("c++") and sys.platform in ("linux", "darwin"), "POSIX C++ compiler required")
class TestNativeGranite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        tests = Path(runner.bench.__file__).resolve().parents[1] / "tests"
        cls.lib, cls.granite = cls.root / "probe.so", cls.root / "granite.so"
        cc = ["c++", "-std=c++17", "-shared", "-fPIC", "-O2"]
        subprocess.run(cc + [str(tests / "spec-external-probe.cpp"),
                             str(tests / "fixtures/spec-external-stub.cpp"), "-o", str(cls.lib)], check=True)
        subprocess.run(cc + ["-x", "c++", "-", "-o", str(cls.granite)], check=True, text=True, input=r"""
#include <cstdlib>
static int ctx;
extern "C" void* granite5_open(const char*, int t) { return t == 4 ? &ctx : nullptr; }
extern "C" int granite5_repacked(void*) { return 147; }
extern "C" void granite5_close(void*) {}
extern "C" const char* granite5_transcribe(void* p, const float* pcm, int n) {
    if (p != &ctx || !pcm || n <= 0 || std::getenv("MOCK_NULL")) return nullptr;
    return std::getenv("MOCK_DRAFT");
}
""")
        cls.wav = runner.ROOT / "samples/jfk.wav"
        cls.model = cls.root / "fixture.gguf"
        cls.model.write_bytes(b"fixture")
        cls.argv = ["--granite-lib", str(cls.granite), "--lib", str(cls.lib), "--german", str(cls.wav)]
        for kind in ("granite", "qwen", "cohere"):
            cls.argv.extend([f"--{kind}-model", str(cls.model)])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "results"
        self.args = self.argv + ["--output", str(self.output)]
        digest = runner.bench.sha256(self.model)
        self.pins = dict(granite=digest, qwen=digest, cohere=digest, de=runner.PINS["en"])
        env = patch.dict(os.environ, MOCK_DRAFT="ABXD")
        env.start()
        self.addCleanup(env.stop)

    def report(self):
        return json.loads((self.output / "report.json").read_text())

    def test_both_targets(self):
        with patch.dict(runner.PINS, self.pins), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(self.args), 0)
        report = self.report()
        self.assertTrue(report["complete"] and report["pass"])
        self.assertEqual(report["granite_repacked"], 147)
        self.assertEqual(len(report["pairs"]), 32)
        self.assertEqual({(s["target"], s["language"], s["width"]) for s in report["summary"]},
                         {(t, l, w) for t in ("qwen", "cohere") for l in ("en", "de") for w in (8, 16)})
        for cell in report["summary"]:
            # Draft ABXD: B X D, then D again after the correction. Three runs.
            self.assertEqual((cell["pairs"], cell["proposed"], cell["accepted"], cell["corrections"]), (3, 12, 6, 3))

    def test_bad_digest(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            runner.main(self.args)
        self.assertFalse(self.report()["pass"])

    def test_null_draft(self):
        os.environ["MOCK_NULL"] = "1"
        with patch.dict(runner.PINS, self.pins), self.assertRaisesRegex(ValueError, "invalid native"):
            runner.main(self.args)
        self.assertFalse(self.report()["complete"])

    def test_fallback_is_not_verification(self):
        os.environ["MOCK_DRAFT"] = "<|im_end|>"
        with patch.dict(runner.PINS, self.pins), self.assertRaisesRegex(RuntimeError, "verification failed"):
            runner.main(self.args)
        report = self.report()
        self.assertFalse(report["pass"])
        self.assertEqual((report["pairs"][0]["exact"], report["pairs"][0]["usable"]), (1, 0))

    def test_incomplete_or_mismatched_target_fails_even_on_warmup(self):
        native = runner.bench.Native(self.lib)
        run = native.run
        for field in ("eos", "exact", "proposed"):
            def corrupt(*args):
                ok = run(*args)
                result = runner.C.cast(args[-1], runner.C.POINTER(runner.bench.Result)).contents
                setattr(result, field, 0)
                return ok

            native.run = corrupt
            with self.subTest(field=field), patch.dict(runner.PINS, self.pins), \
                    patch.object(runner.bench, "Native", return_value=native):
                output = self.output / field
                with self.assertRaisesRegex(RuntimeError, "rep=0: verification failed"):
                    runner.main(self.argv + ["--output", str(output)])
                report = json.loads((output / "report.json").read_text())
                self.assertFalse(report["pass"])
                self.assertFalse(report["summary"])


if __name__ == "__main__":
    unittest.main()
