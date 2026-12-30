#!/usr/bin/env python3
"""Mock native extraction and shadow replay with a pinned three-way corpus."""
import dataclasses
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import test_cohere_spec_extract as extraction_tests
from test_cohere_spec_benchmark import FAKE_NATIVE, RUNNER
from test_cohere_spec_draft import draft


@unittest.skipUnless(sys.platform in ("linux", "darwin") and shutil.which("cc"), "POSIX C compiler required")
class HoldoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        extraction_tests.ExtractTest.setUpClass()

    @classmethod
    def tearDownClass(cls):
        extraction_tests.ExtractTest.tearDownClass()

    def setUp(self):
        self.stub = extraction_tests.ExtractTest(methodName="test_identity_and_valid_extract")
        self.stub.setUp()
        self.addCleanup(self.stub.tearDown)
        self.stub.rows.append(self.stub.row(9, "test"))
        self.stub.rows.append(self.stub.row(4, "test"))  # EOS-only, explicitly excluded
        self.stub.write_manifest()
        self.stub.run_tool()
        self.manifest = self.stub.output / "manifest.json"
        self.dataset = draft.manifest_dataset(self.manifest)
        self.trained = self.stub.root / "mock-training"
        self.trained.mkdir()
        c = draft._contract_for(self.dataset, 4, 1, 3, "MIT")
        weights = {k: np.zeros(shape, np.float32) for k, shape in c.shapes().items()}
        weights["output.bias"][2] = 1  # nonblank, permitted ID
        self.head = self.trained / "head.gguf"
        draft.write_gguf(self.head, c, weights)
        np.savez(self.trained / "weights.npz", **weights)
        # Fixture only: manufacture the receipt to exercise integrity checks
        # without requiring PyTorch. Actual training is covered separately.
        self.receipt = dict(schema_version=1, operator_attested_derivative_rights=True,
                            manifest_sha256=self.dataset.sha256, teacher_sha256=c.teacher_sha256,
                            tokenizer_sha256=c.tokenizer_sha256, contract=dataclasses.asdict(c), license="MIT",
                            train_samples=1, val_samples=1, test_samples_reserved=1,
                            head_sha256=draft.digest_file(self.head),
                            weights_sha256=draft.digest_file(self.trained / "weights.npz"))
        self.receipt_path = self.trained / "training-report.json"
        self.receipt_path.write_text(json.dumps(self.receipt))

    def test_independent_reference_metrics_and_integrity(self):
        result = draft.evaluate_test(self.manifest, self.trained)
        self.assertEqual(result["samples"], 1)
        self.assertEqual(result["target_tokens"], 2)
        self.assertEqual(result["token_error_rate"], .5)
        self.assertEqual(result["matching_prefix_fraction"], .5)
        self.receipt["test_samples_reserved"] = 2
        self.receipt_path.write_text(json.dumps(self.receipt))
        with self.assertRaisesRegex(ValueError, "split count"):
            draft.evaluate_test(self.manifest, self.trained)
        self.receipt["test_samples_reserved"] = 1
        self.head.write_bytes(b"swapped")
        self.receipt["head_sha256"] = draft.digest_file(self.head)
        self.receipt_path.write_text(json.dumps(self.receipt))
        with self.assertRaisesRegex(ValueError, "GGUF does not match"):
            draft.evaluate_test(self.manifest, self.trained)

    @unittest.skipUnless(shutil.which("c++"), "C++ compiler required for real cursor replay")
    def test_validation_only_cursor_replay(self):
        import cohere_spec_validation_replay as replay
        original = draft.read_sample
        accessed = []

        def read_without_test(dataset, sample):
            self.assertNotEqual(sample.split, "test")
            accessed.append(sample.split)
            return original(dataset, sample)

        with patch.object(draft, "read_sample", side_effect=read_without_test):
            report = replay.compute(self.manifest, self.trained, shutil.which("c++"))
        self.assertIn("val", accessed)
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["samples"], 1)
        self.assertFalse(report["timing_sample"] or report["production_qualified"])
        self.assertEqual([x["width"] for x in report["widths"]], list(replay.WIDTHS))
        self.assertEqual(report["widths"][0]["passes"], report["widths"][0]["tokens"])
        self.assertEqual(report["widths"][0]["accepted"], 0)
        self.assertIsNone(report["widths"][0]["hypothetical_fixed_to_row_break_even"])
        with tempfile.TemporaryDirectory() as work:
            exe = replay.build_helper(Path(work), shutil.which("c++"))
            perfect = replay.replay(exe, [2, 3, 4, 5], [2, 3, 4, 5])
            self.assertEqual(perfect[1]["passes"], 4)
            self.assertEqual(perfect[8]["passes"], 1)
            self.assertEqual(perfect[8]["accepted"], 3)
            mismatch = replay.replay(exe, [2, 3, 4, 5], [9, 9, 9])
            self.assertEqual(mismatch[8]["accepted"], 0)
            self.assertEqual(mismatch[8]["passes"], 4)
            empty = replay.replay(exe, [2, 3, 4, 5], [])
            self.assertTrue(all(x["passes"] == 4 and x["proposed"] == 0 for x in empty.values()))
            with self.assertRaises(subprocess.CalledProcessError):
                replay.replay(exe, [], [2])

    def test_native_test_only_benchmark(self):
        c = self.stub.root / "fake-benchmark.c"
        c.write_text(FAKE_NATIVE.replace("pcm[0] != 0.0f || n != 16000",
                                         "pcm[0] != 9.0f/32768.0f || n != 128")
                     .replace("bench 1.00 s audio:", "bench 0.01 s audio:")
                     .replace("{10,11}", "{2,3}"))
        lib = self.stub.root / "fake-benchmark.so"
        subprocess.run(["cc", "-shared", "-fPIC", str(c), "-o", str(lib)], check=True)
        output = self.stub.root / "benchmark"
        args = [sys.executable, str(RUNNER), "--lib", str(lib), "--model", str(self.stub.teacher),
                "--model-revision", "test", "--build-revision", "test", "--build-label", "mock C",
                "--quant", "q8_0", "--language", "en", "--device", "cpu", "--device-label", "test",
                "--draft", "head", "--head", str(self.head), "--runs", "3", "--widths", "4",
                "--heldout-audio-manifest", str(self.stub.manifest), "--heldout-features", str(self.manifest),
                "--training-dir", str(self.trained), "--output", str(output)]
        run = subprocess.run(args, text=True, capture_output=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads((output / "report.json").read_text())
        self.assertTrue(result["pass"])
        self.assertEqual(result["heldout"]["test_audio_eligible"], 1)
        self.assertEqual(result["heldout"]["test_audio_excluded"], 1)
        self.assertEqual(len(result["pairs"]), 4)
        width = result["heldout"]["by_width"][0]
        self.assertTrue(width["passed"])
        self.assertEqual(width["proposed"], 3)
        self.assertEqual(width["proposal_acceptance"], 1.)
        self.assertEqual(width["loop_ratio"], 2.)
        self.assertEqual([row["name"] for row in result["clips"]], ["audio9.wav"])
        # Shadow and baseline can agree with each other while both differ
        # from the extraction teacher. Such a pair is not test evidence.
        c.write_text(c.read_text().replace("{2,3}", "{2,2}"))
        subprocess.run(["cc", "-shared", "-fPIC", str(c), "-o", str(lib)], check=True)
        args[-1] = str(self.stub.root / "wrong-ids")
        run = subprocess.run(args, text=True, capture_output=True, timeout=30)
        self.assertNotEqual(run.returncode, 0)
        failed = json.loads((Path(args[-1]) / "report.json").read_text())
        self.assertFalse(failed["pass"])
        self.assertFalse(failed["heldout"]["by_width"][0]["passed"])
        self.assertNotIn("loop_ratio", failed["heldout"]["by_width"][0])
        self.assertTrue(all("native greedy IDs differ" in " ".join(p["assessment"]["reasons"])
                            for p in failed["pairs"]))
        # Changing the original corpus manifest cannot silently select new test rows.
        self.stub.manifest.write_text(self.stub.manifest.read_text() + "\n")
        args[-1] = str(self.stub.root / "bad")
        run = subprocess.run(args, text=True, capture_output=True, timeout=30)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("manifest digest mismatch", run.stderr)


if __name__ == "__main__":
    unittest.main()
