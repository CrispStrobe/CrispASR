#!/usr/bin/env python3
"""Compact CTC training, full-vocabulary export and optional native GGUF parity."""
import contextlib
import dataclasses
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from test_cohere_spec_draft import draft, parse_gguf, small_fixture_manifest


class CompactVocabularyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "manifest.json"
        self.trained = self.root / "trained"
        # Train on IDs {0, 2}. Validation alone uses 1, test alone uses
        # 3, 4 is forbidden, 5 is blank. Keep the existing native probe's
        # 4-wide inputs, 5 AR IDs and teacher/tokenizer fingerprints.
        self.obj = small_fixture_manifest(self.root)
        test = self.root / "test.npz"
        np.savez(test, features=np.ones((5, 4), dtype=np.float32), target_ids=np.array([3], dtype=np.int32))
        self.obj["samples"].append(dict(self.obj["samples"][0], id="clip2", split="test", path=test.name,
                                        audio_sha256="ab" * 32, feature_sha256=draft.digest_file(test)))
        for i, sample in enumerate(self.obj["samples"]):
            sample.update(group=f"group-{i}", pcm_sha256=f"{i:064x}")
        self.path.write_text(json.dumps(self.obj))
        self.data = draft.manifest_dataset(self.path)

    def test_only_training_rows_in_mapping(self):
        with mock.patch.object(draft, "read_sample", wraps=draft.read_sample) as read:
            compact = draft.CompactVocabulary.from_train(self.data)
        read.assert_called_once_with(self.data, self.data.samples[0])
        self.assertEqual(compact.rows.tolist(), [0, 2, 5])
        self.assertEqual(compact.inverse.tolist(), [0, -1, 1, -1, -1])
        self.assertEqual(compact.targets(np.array([2, 0, 0, 2])).tolist(), [1, 0, 0, 1])
        for target in [1, 3, 4]:
            with self.assertRaisesRegex(ValueError, "unseen training ID"):
                compact.targets(np.array([target]))
        invalid = dataclasses.replace(self.data, forbidden_ids=frozenset({2, 4}))
        with self.assertRaisesRegex(ValueError, "forbidden"):
            draft.CompactVocabulary.from_train(invalid)

    def test_expanded_outputs_keep_rows_and_blank(self):
        compact = draft.CompactVocabulary.from_train(self.data)
        c = draft._contract_for(self.data, 3, 1, 3, "MIT")
        small = dataclasses.replace(c, vocab_size=2)
        rng = np.random.default_rng(42)
        w = {k: rng.normal(0, .3, shape).astype(np.float32) for k, shape in small.shapes().items()}
        full = compact.expand_weights(c, w)
        x = rng.normal(size=(5, 4)).astype(np.float32)
        small_logits = draft.reference(small, w, x)
        logits = draft.reference(c, full, x)
        np.testing.assert_allclose(logits[:, [0, 2, 5]], small_logits, atol=1e-6)
        np.testing.assert_array_equal(logits[:, [1, 3, 4]], -draft.MAX_ABS_VALUE)
        np.testing.assert_array_equal(logits.argmax(-1), compact.rows[small_logits.argmax(-1)])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
    def test_train_and_evaluate_unseen_labels(self):
        with contextlib.redirect_stdout(io.StringIO()):
            draft.main(["train", "--manifest", str(self.path), "--output-dir", str(self.trained),
                        "--license", "MIT", "--attest-derivative-rights", "--compact-vocab",
                        "--epochs", "1", "--threads", "1", "--hidden-dim", "3", "--layers", "1",
                        "--kernel-size", "3", "--device", "cpu"])
        receipt = self.trained / "training-report.json"
        report = json.loads(receipt.read_text())
        self.assertTrue(report["compact_vocab"])
        self.assertEqual(report["training_classes"], 3)
        self.assertEqual(report["contract"]["vocab_size"], 5)
        epoch = report["epochs"][0]
        self.assertEqual((epoch["unseen_target_tokens"], epoch["target_tokens"]), (1, 3))
        self.assertGreaterEqual(epoch["edit_operations"], 1)
        self.assertTrue(np.isfinite(epoch["val_ctc_loss"]))
        self.assertGreater(epoch["val_ctc_loss"], 300)
        test = draft.evaluate_test(self.path, self.trained)
        self.assertEqual(test["target_tokens"], 1)
        self.assertEqual(test["exact"], 0)
        self.assertEqual(test["forbidden_drafts"], 0)
        self.assertGreaterEqual(test["token_error_rate"], 1.)
        meta, w = parse_gguf(self.trained / "head.gguf")
        self.assertEqual(meta[draft.PREFIX + "blank_id"], 5)
        np.testing.assert_array_equal(w["output.weight"][[1, 3, 4]], 0.)
        np.testing.assert_array_equal(w["output.bias"][[1, 3, 4]], -draft.MAX_ABS_VALUE)
        # Set COHERE_SPEC_HEAD_TEST to the CMake test-cohere-spec-head
        # executable for a real GGUF loader, logits and CTC IDs comparison.
        native = os.environ.get("COHERE_SPEC_HEAD_TEST")
        if native:
            x = np.arange(20, dtype=np.float32).reshape(5, 4) / 10
            logits = draft.reference(draft.Contract(**report["contract"]), w, x)
            ids = draft.ctc_collapse(logits.argmax(-1), 5)
            self.assertTrue(ids)
            x.astype("<f4").tofile(self.trained / "features.f32")
            logits.astype("<f4").tofile(self.trained / "logits.f32")
            (self.trained / "ids.txt").write_text(" ".join(map(str, ids)))
            subprocess.run([native, str(self.trained)], check=True, timeout=30)
        report["training_rows_sha256"] = "ee" * 32
        receipt.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "compact vocabulary mismatch"):
            draft.evaluate_test(self.path, self.trained)


if __name__ == "__main__":
    unittest.main()
