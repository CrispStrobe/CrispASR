#!/usr/bin/env python3
"""Exercise the val-only parity tool. Set COHERE_SPEC_HEAD_PROBE for a custom build."""
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from test_cohere_spec_draft import draft, small_fixture_manifest
import check_cohere_spec_head as parity


DEFAULT_PROBE = Path(__file__).resolve().parents[1] / "build/bin/test-cohere-spec-head"
PROBE = os.environ.get("COHERE_SPEC_HEAD_PROBE") or (str(DEFAULT_PROBE) if DEFAULT_PROBE.is_file() else None)


class HeadParityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "manifest.json"
        obj = small_fixture_manifest(self.root)
        # A deliberately unreadable archive catches accidental use of the test split.
        reserved = self.root / "reserved.npz"
        reserved.write_bytes(b"reserved")
        obj["samples"].append(dict(obj["samples"][1], id="reserved", split="test", path=reserved.name,
                                   audio_sha256="cc" * 32, feature_sha256=draft.digest_file(reserved)))
        for i, row in enumerate(obj["samples"]):
            row.update(group=str(i), pcm_sha256=f"{i:064x}", language="de")
        obj["language"] = "de"
        draft.write_json(self.manifest, obj)
        dataset = draft.manifest_dataset(self.manifest, validate_arrays=False)
        self.pin = dataset.sha256
        self.contract = c = draft._contract_for(dataset, 4, 1, 3, "MIT")
        rng = np.random.default_rng(42)
        weights = {k: rng.normal(0, .1, size=s).astype(np.float32) for k, s in c.shapes().items()}
        # Packing these constant rows must still restore every original class,
        # including the winning ID 2, which follows two suppressed rows.
        weights["output.weight"][[0, 1, 3, 4]] = 0
        weights["output.bias"][[0, 1, 3, 4]] = -draft.MAX_ABS_VALUE
        weights["output.bias"][2] = 2
        # A synthetic receipt avoids requiring a trainer or any model download.
        draft.write_gguf(self.root / "head.gguf", c, weights)
        np.savez(self.root / "weights.npz", **weights)
        draft.write_json(self.root / "training-report.json", dict(
            schema_version=1, operator_attested_derivative_rights=True, manifest_sha256=self.pin,
            teacher_sha256=c.teacher_sha256, tokenizer_sha256=c.tokenizer_sha256,
            contract=dataclasses.asdict(c), license=c.license, train_samples=1, val_samples=1,
            test_samples_reserved=1, head_sha256=draft.digest_file(self.root / "head.gguf"),
            weights_sha256=draft.digest_file(self.root / "weights.npz")))
        self.features, _ = draft.read_sample(dataset, dataset.samples[1])
        self.logits = draft.reference(c, weights, self.features)

    def test_pins_and_val_only(self):
        def probe(argv, **kwargs):
            tmp = Path(argv[2])
            self.assertEqual(argv[-4:], ["de", "4", "5", "3"])
            np.testing.assert_array_equal(np.fromfile(tmp / "features.f32", "<f4"), self.features.ravel())
            np.testing.assert_array_equal(np.fromfile(tmp / "logits.f32", "<f4"), self.logits.ravel())
            np.testing.assert_array_equal(np.fromfile(tmp / "ids.i32", "<i4"), [2])
            return subprocess.CompletedProcess(argv, 0, json.dumps(dict(
                logits=36, max_abs=0, max_relative_nonzero=0, max_scaled=0, outside_tolerance=0,
                native_ids=1, ids_exact=True)))

        with mock.patch.object(parity.subprocess, "run", side_effect=probe) as run:
            report = parity.compare(self.manifest, self.pin, self.root, sys.executable)
            self.assertTrue(report["pass"])
            self.assertEqual(report["split"], "val")
            self.assertEqual(report["feature_sha256"], draft.digest_file(self.root / "1.npz"))
            self.assertNotIn(str(self.root), json.dumps(report))
            with self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
                parity.compare(self.manifest, "ff" * 32, self.root, sys.executable)
            (self.root / "1.npz").write_bytes(b"swapped")
            with self.assertRaisesRegex(ValueError, "changed feature"):
                parity.compare(self.manifest, self.pin, self.root, sys.executable)
            (self.root / "head.gguf").write_bytes(b"swapped")
            with self.assertRaisesRegex(ValueError, "head digest mismatch"):
                parity.compare(self.manifest, self.pin, self.root, sys.executable)
            run.assert_called_once()

    def test_probe_must_agree(self):
        def check(**changes):
            data = dict(logits=36, max_abs=0, max_relative_nonzero=0, max_scaled=0, outside_tolerance=0,
                        native_ids=1, ids_exact=True)
            data.update(changes)
            return parity.check_metrics(subprocess.CompletedProcess([], 0, json.dumps(data)), 36, [2], 6)

        self.assertFalse(check(ids_exact=False)["pass"])
        self.assertFalse(check(outside_tolerance=1)["pass"])
        self.assertFalse(check(max_scaled=1e-4)["pass"])
        for bad in (dict(native_ids=2), dict(logits=35), dict(max_abs=float("nan")), dict(ids_exact=1)):
            with self.assertRaises(ValueError):
                check(**bad)

    @unittest.skipUnless(PROBE, "build test-cohere-spec-head to run native checks")
    def test_native_cli_and_legacy_fixture(self):
        output = self.root / "parity.json"
        argv = [sys.executable, parity.__file__, "--probe", PROBE, "--manifest", self.manifest,
                "--manifest-sha256", self.pin, "--training-dir", self.root, "--output", output]
        run = subprocess.run(argv, capture_output=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(output.read_text())
        self.assertEqual(report, json.loads(run.stdout))
        self.assertTrue(report["pass"] and report["ids_exact"])
        self.assertEqual(report["reference_ids"], 1)
        self.assertLessEqual(report["max_scaled"], 5e-5)
        self.assertNotEqual(subprocess.run(argv, capture_output=True, timeout=30).returncode, 0)
        fixture = draft.fixture(self.root / "synthetic")
        subprocess.run([PROBE, fixture], check=True, capture_output=True, timeout=30)

    @unittest.skipUnless(PROBE, "build test-cohere-spec-head to run native checks")
    def test_constant_ties_and_blank(self):
        c = self.contract
        weights = {k: np.zeros(shape, np.float32) for k, shape in c.shapes().items()}
        weights["input.bias"][:] = 1
        weights["output.bias"][:] = -draft.MAX_ABS_VALUE
        self.features.astype("<f4").tofile(self.root / "features.f32")
        # The first constant wins all ties. A nonconstant row with the same
        # bias may score below that constant or win, including the CTC blank.
        for i, ids in enumerate(([0], [1], [])):
            if i == 1:
                weights["output.weight"][0, :] = -1
            if i == 2:
                weights["output.weight"][c.vocab_size, :] = 1
            path = self.root / f"case{i}.gguf"
            draft.write_gguf(path, c, weights, synthetic=True)
            draft.reference(c, weights, self.features).astype("<f4").tofile(self.root / "logits.f32")
            np.asarray(ids, dtype="<i4").tofile(self.root / "ids.i32")
            run = subprocess.run([PROBE, "--parity", self.root, path, c.teacher_sha256, c.tokenizer_sha256,
                                  "de", "4", "5", "3"], capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 0, (i, run.stderr, run.stdout))

    @unittest.skipUnless(PROBE, "build test-cohere-spec-head to run native checks")
    def test_native_rejects_bad_inputs_and_reports_mismatch(self):
        def run(*dims):
            return subprocess.run([PROBE, "--parity", self.root, self.root / "head.gguf",
                                   "11" * 32, "22" * 32, *(dims or ("de", "4", "5", "3"))],
                                  capture_output=True, timeout=30)

        self.features.astype("<f4").tofile(self.root / "features.f32")
        self.logits.astype("<f4").tofile(self.root / "logits.f32")
        ids = self.root / "ids.i32"
        np.asarray([2], dtype="<i4").tofile(ids)
        self.assertEqual(run().returncode, 0)
        for args in (("en", "4", "5", "3"), ("de", "4x", "5", "3"), ("de", "4", "5", "0"),
                     ("de", "4", "5", "1025"), ("de", "4", "65536", "1024")):
            self.assertEqual(run(*args).returncode, 1)
        ids.write_bytes(b"X")
        self.assertEqual(run().returncode, 1)
        np.asarray([1], dtype="<i4").tofile(ids)
        mismatch = run()
        self.assertEqual(mismatch.returncode, 1)
        self.assertFalse(json.loads(mismatch.stdout)["ids_exact"])
        np.asarray([2], dtype="<i4").tofile(ids)
        self.logits[0, 0] += 1
        self.logits.astype("<f4").tofile(self.root / "logits.f32")
        mismatch = run()
        self.assertEqual(mismatch.returncode, 1)
        self.assertEqual(json.loads(mismatch.stdout)["outside_tolerance"], 1)
        self.logits[0, 0] = np.nan
        self.logits.astype("<f4").tofile(self.root / "logits.f32")
        self.assertEqual(run().returncode, 1)
        (self.root / "logits.f32").write_bytes(b"truncated")
        self.assertEqual(run().returncode, 1)


if __name__ == "__main__":
    unittest.main()
