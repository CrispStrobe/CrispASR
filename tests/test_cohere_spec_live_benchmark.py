"""Integrity checks for the real, trained-head decode benchmark."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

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

    def test_default_arm_environment_and_order(self):
        head = Path("head.gguf")
        with patch.dict(os.environ, {live.bench.PREFIX + "STEP_CACHE": "1", live.DECODE: "99",
                                    live.bench.HEAD_PATH: "old.gguf"}):
            live.configure_arm("default", head, 4)
            self.assertEqual({k: v for k, v in os.environ.items() if k.startswith(live.bench.PREFIX)},
                             {live.bench.PREFIX + "BENCH": "1"})
            live.configure_arm("spec", head, 4)
            self.assertEqual(os.environ[live.DECODE], "4")
            self.assertEqual(os.environ[live.bench.HEAD_PATH], str(head.resolve()))
            live.configure_arm("greedy", head, 4)
            self.assertNotIn(live.DECODE, os.environ)
            self.assertEqual(os.environ[live.bench.PREFIX + "BATCH"], "1")
            live.configure_arm("default", head, 4)
            self.assertNotIn(live.bench.HEAD_PATH, os.environ)
        orders = [live.arm_order(0, n, True) for n in range(6)]
        self.assertEqual(len(set(orders)), 6)
        for position in range(3):
            self.assertEqual(sorted(order[position] for order in orders), ["default", "default", "greedy", "greedy", "spec", "spec"])

    def test_default_comparison_and_coverage(self):
        default = sample()
        default["transcribe_ms"] = 62.
        p = live.compare(sample(), sample(TRACE), [10, 11], 4, 1, "test words", default=default)
        pairs = [dict(p, clip=0, rep=n) for n in range(4)]
        result = live.summary(pairs, 1, 1, 3, True)
        self.assertEqual(result["default_total_wall_ratio"], 2.)
        self.assertEqual(result["default_wer"], 0.)
        self.assertEqual(result["default_max_abs_logprob_error"], 0.)
        for key, value in (("tokens", [10, 12]), ("text", "wrong"), ("logprobs", [-1.01, -2.]),
                           ("transcribe_ms", float("nan")), ("log", PHASE + TRACE), ("log", "")):
            bad = dict(default, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                live.compare(sample(), sample(TRACE), [10, 11], 4, 1, default=bad)
        for key, val in (("default_ms", None), ("default_decode_ms", 0), ("default_max_abs_logprob_error", 1e-3)):
            bad = dict(pairs[0], **{key: val})
            if val is None:
                del bad[key]
            with self.assertRaises(ValueError):
                live.summary([bad, *pairs[1:]], 1, 1, 3, True)

    def test_correctness_only_has_no_speed_aggregates_or_relaxed_gates(self):
        p = live.compare(sample(), sample(TRACE), [10, 11], 4, 1, "test words", default=sample())
        pair = dict(p, clip=0, rep=0)
        result = live.summary([pair], 1, 0, 1, True, True)
        self.assertEqual(result["default_wer"], 0.)
        self.assertEqual(result["accepted"], 1)
        self.assertFalse(any("ratio" in k or k.endswith("_ms") for k in result))
        for invalid in ([], [dict(pair, teacher_match=False)], [dict(pair, error="decode")],
                        [dict(pair, reference_words=0)], [dict(pair, default_max_abs_logprob_error=.01)]):
            with self.assertRaises(ValueError):
                live.summary(invalid, 1, 0, 1, True, True)
        with self.assertRaises(ValueError):
            live.summary([pair], 1, 0, 1, False, True)
        with self.assertRaises(ValueError):
            live.summary([pair], 1, 1, 3, True, True)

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

    def test_validation_binding_never_reads_test(self):
        import cohere_spec_draft as draft
        import cohere_spec_extract as extract
        from types import SimpleNamespace
        fixture = mocks.HoldoutTest(methodName="test_native_test_only_benchmark")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        args = SimpleNamespace(heldout_features=fixture.manifest, heldout_audio_manifest=fixture.stub.manifest,
                               training_dir=fixture.trained, model=fixture.stub.teacher, head=fixture.head,
                               language="en")
        read_feature, read_audio = draft.read_sample, extract.read_pcm
        seen = []

        def only_val_feature(dataset, sample):
            self.assertEqual(sample.split, "val")
            seen.append(sample.id)
            return read_feature(dataset, sample)

        def only_val_audio(path, sha):
            self.assertEqual(path.name, "audio2.wav")
            return read_audio(path, sha)

        with patch.object(draft, "read_sample", side_effect=only_val_feature), \
                patch.object(extract, "read_pcm", side_effect=only_val_audio), \
                patch.object(live.bench, "bind_holdout", side_effect=AssertionError("test access")):
            report, clips = live.bind_validation(args)
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["samples"], 1)
        self.assertEqual(seen, ["2"])
        self.assertEqual([p.name for p in clips], ["audio2.wav"])
        fixture.stub.manifest.write_text(fixture.stub.manifest.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            live.bind_validation(args)

    def test_real_decode_cli_and_wrong_language(self):
        fixture = mocks.HoldoutTest(methodName="test_native_test_only_benchmark")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        root = fixture.stub.root
        c, lib = root / "fake.c", root / "fake.so"
        injection = 'if (getenv("CRISPASR_COHERE_V2_SPEC_DECODE")) fprintf(stderr, ' + json.dumps(TRACE) + ');'
        # Default context must have neither a head nor constrained tuning at initialization and request time.
        native_source = FAKE_NATIVE.replace('strcmp(getenv("CRISPASR_COHERE_V2_BATCH"),"1")',
                                           '(getenv("CRISPASR_COHERE_V2_BATCH") && strcmp(getenv("CRISPASR_COHERE_V2_BATCH"),"1"))')
        native_source = native_source.replace('void *cohere_v2_init_from_file', 'static int live_contexts;\nvoid *cohere_v2_init_from_file')
        native_source = native_source.replace('void cohere_v2_free(void *ctx) { free(ctx); }', 'void cohere_v2_free(void *ctx) { --live_contexts; free(ctx); }')
        native_source = native_source.replace('return malloc(1);', 'if (++live_contexts > 1 && getenv("SPEC_MOCK_SINGLE_RESIDENT")) abort(); unsigned char *ctx = malloc(1); *ctx = getenv("CRISPASR_COHERE_V2_SPEC_HEAD") != NULL;\n    if (!*ctx && getenv("CRISPASR_COHERE_V2_BATCH")) abort(); return ctx;')
        native_source = native_source.replace('(void)ctx;\n    if (pcm', 'if (!*(unsigned char *)ctx && (getenv("CRISPASR_COHERE_V2_SPEC_HEAD") || getenv("CRISPASR_COHERE_V2_BATCH") || getenv("CRISPASR_COHERE_V2_SPEC_DECODE"))) abort();\n    if (pcm')
        c.write_text(native_source.replace("pcm[0] != 0.0f || n != 16000", "pcm[0] != 9.0f/32768.0f || n != 128")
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
        result = subprocess.run(args + ["--output", str(root / "default"), "--language", "en", "--compare-defaults"],
                                text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((root / "default/report.json").read_text())
        self.assertTrue(report["complete"] and report["passed"] and report["compare_defaults"])
        self.assertEqual(report["summary"]["default_max_abs_logprob_error"], 0.)
        self.assertGreater(report["summary"]["default_total_wall_ratio"], 0.)
        self.assertEqual([p["order"] for p in report["pairs"]], [list(live.arm_order(0, n, True)) for n in range(4)])
        self.assertNotIn("spec-head", (root / "default/default-startup.log").read_text())
        self.assertEqual(set(report["pairs"][0]["loadavg"]), {"greedy", "spec", "default"})
        rejected = subprocess.run(args + ["--output", str(root / "drift"), "--compare-defaults", "--allow-teacher-drift"],
                                  text=True, capture_output=True, timeout=30)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("requires frozen teacher IDs", rejected.stderr)
        self.assertFalse((root / "drift").exists())
        # This source is a model-free test fixture, not a real corpus receipt.
        refs = root / "refs.json"
        refs.write_text(json.dumps({"audio9": "test words"}))
        receipt = root / "refs-receipt.json"
        receipt.write_text(json.dumps(dict(schema_version=1, ready_for_wer=True,
            reference_file=refs.name, reference_sha256=live.bench.sha256(refs),
            audio_manifest_sha256=live.bench.sha256(fixture.stub.manifest),
            feature_manifest_sha256=live.bench.sha256(fixture.manifest),
            teacher_sha256=live.bench.sha256(fixture.stub.teacher), language="en",
            selected_test=1, reserved_test=2, excluded=[{"id": "audio4"}],
            source_sha256="a" * 64, source="mock", license="MIT", license_url="mock", attribution="mock")))
        audit = args + ["--language", "en", "--compare-defaults", "--correctness-only"]
        reference_args = ["--references", str(refs), "--reference-receipt", str(receipt)]
        result = subprocess.run(audit + reference_args + ["--output", str(root / "audit")],
                                text=True, capture_output=True, timeout=30,
                                env=dict(os.environ, SPEC_MOCK_SINGLE_RESIDENT="1"))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((root / "audit/report.json").read_text())
        self.assertTrue(report["complete"] and report["passed"])
        self.assertEqual(report["evaluation_mode"], "correctness-only")
        self.assertFalse(report["timing_sample"])
        self.assertEqual(report["resident_contexts"], 1)
        self.assertEqual(report["pairs"][0]["order"], ["default", "greedy", "spec"])
        self.assertEqual((report["warmups"], report["runs"], len(report["pairs"])), (0, 1, 1))
        self.assertEqual(report["summary"]["default_wer"], 0.)
        self.assertFalse(any("ratio" in k or k.endswith("_ms") for k in report["summary"]))
        # Recompile the same C ABI stub to accept ONLY the validation WAV.
        c.write_text(c.read_text().replace("9.0f/32768.0f", "2.0f/32768.0f"))
        subprocess.run(["cc", "-shared", "-fPIC", str(c), "-o", str(lib)], check=True)
        validation = audit + ["--development-validation"]
        result = subprocess.run(validation + ["--output", str(root / "validation")],
                                text=True, capture_output=True, timeout=30,
                                env=dict(os.environ, SPEC_MOCK_SINGLE_RESIDENT="1"))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((root / "validation/report.json").read_text())
        self.assertTrue(report["passed"] and report["complete"])
        self.assertEqual(report["evaluation_mode"], "development-validation-correctness-only")
        self.assertFalse(report["production_qualified"] or report["timing_sample"])
        self.assertNotIn("heldout", report)
        self.assertNotIn("default_wer", report["summary"])
        self.assertEqual(report["validation"]["samples"], 1)
        self.assertEqual(report["summary"]["accepted"], 1)
        for bad, label in ((validation + reference_args, "dev-with-refs"),
                           (args + ["--development-validation"], "dev-without-default"),
                           (audit, "no-refs"), (audit + reference_args + ["--runs", "3"], "extra-runs"),
                           (args + ["--runs", "1", "--warmups", "0"], "weak-timing")):
            rejected = subprocess.run(bad + ["--output", str(root / label)], text=True, capture_output=True, timeout=30)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertFalse((root / label).exists())


if __name__ == "__main__":
    unittest.main()
