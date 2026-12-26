#!/usr/bin/env python3
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cohere_spec_draft as draft


def parse_gguf(path):
    """Independent narrow parser for the test fixtures, no gguf dependency."""
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

        def string():
            (n,) = rd("<Q")
            return f.read(n).decode("utf-8")

        assert f.read(4) == b"GGUF"
        version, nt, nk = rd("<IQQ")
        assert version == 3
        meta = {}
        for _ in range(nk):
            key = string()
            (kind,) = rd("<I")
            if kind == 8:
                val = string()
            elif kind == 4:
                (val,) = rd("<I")
            elif kind == 6:
                (val,) = rd("<f")
            else:
                raise AssertionError(kind)
            meta[key] = val
        desc = {}
        for _ in range(nt):
            k = string()
            (rank,) = rd("<I")
            shape = tuple(reversed([rd("<Q")[0] for _ in range(rank)]))
            typ, offset = rd("<IQ")
            assert typ == 0 and offset % 32 == 0
            desc[k] = (shape, offset)
        base = (f.tell() + 31) // 32 * 32
        weights = {}
        for key, (shape, offset) in desc.items():
            f.seek(base + offset)
            n = int(np.prod(shape))
            weights[key] = np.frombuffer(f.read(n * 4), dtype="<f4").reshape(shape).copy()
        return meta, weights


def small_fixture_manifest(root):
    root = Path(root)
    rows = []
    for i, split in enumerate(("train", "val")):
        p = root / f"{i}.npz"
        x = (np.arange(12, dtype=np.float32).reshape(3, 4) + i) / 10
        y = np.array([0, 0, 2 if not i else 1], dtype=np.int32)
        np.savez(p, features=x, target_ids=y)
        rows.append(dict(id=f"clip{i}", split=split, path=p.name, source=f"synthetic:{i}",
                         rights="Original synthetic data; CC0", license="CC0-1.0", language="en", mode="verbatim",
                         audio_sha256=hashlib.sha256(str(i).encode()).hexdigest(),
                         feature_sha256=draft.digest_file(p)))
    return dict(schema_version=1, teacher_sha256="11" * 32, tokenizer_sha256="22" * 32, input_dim=4,
                vocab_size=5, tap="final_norm", language="en", mode="verbatim", forbidden_ids=[4], samples=rows)


class ContractTests(unittest.TestCase):
    def test_hash_order_and_bytes(self):
        expected = hashlib.sha256(struct.pack("<I", 2) + struct.pack("<I", 1) + b"a" +
                                  struct.pack("<I", 2) + "é".encode()).hexdigest()
        self.assertEqual(draft.tokenizer_sha256(["a", "é"]), expected)
        self.assertNotEqual(draft.tokenizer_sha256(["é", "a"]), expected)
        self.assertEqual(draft.tokenizer_sha256([b"a", "é".encode()]), expected)

    def test_phase_projection_golden_and_collapse(self):
        c = draft.Contract(1, 1, 1, 3, 2, "11" * 32, "22" * 32, "33" * 32, "MIT")
        w = {k: np.zeros(s, dtype=np.float32) for k, s in c.shapes().items()}
        w["input.weight"][:, 0] = [1, 2]
        w["output.weight"][:, 0] = [1, -1, 0]
        expected = [[3, -3, 0], [6, -6, 0], [-4, 4, 0], [-8, 8, 0]]
        logits = draft.reference(c, w, np.array([[3], [-4]], dtype=np.float32))
        np.testing.assert_array_equal(logits, expected)
        self.assertEqual(draft.ctc_collapse(logits.argmax(-1), 2), [0, 1])
        self.assertEqual(draft.ctc_collapse([0, 0, 2, 0, 1, 1, 2, 2, 1], 2), [0, 0, 1, 1])
        w["input.weight"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            draft.reference(c, w, np.ones((1, 1), dtype=np.float32))

    def test_gguf_roundtrip_and_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = draft.fixture(Path(tmp) / "fixture")
            spec = json.loads((path / "fixture.json").read_text())
            c = draft.Contract(**spec["contract"])
            meta, w = parse_gguf(path / "head.gguf")
            self.assertEqual(meta["general.architecture"], draft.ARCH)
            self.assertEqual(meta[draft.PREFIX + "synthetic_only"], 1)
            self.assertEqual(meta[draft.PREFIX + "teacher_sha256"], c.teacher_sha256)
            self.assertAlmostEqual(meta[draft.PREFIX + "rms_eps"], draft.RMS_EPS)
            self.assertEqual(spec["head_sha256"], draft.digest_file(path / "head.gguf"))
            original = draft.read_weights_npz(path / "weights.npz", c)
            for k in w:
                np.testing.assert_array_equal(w[k], original[k])
            x = np.fromfile(path / "features.f32", dtype="<f4").reshape(5, 4)
            y = np.fromfile(path / "logits.f32", dtype="<f4").reshape(10, 6)
            np.testing.assert_array_equal(draft.reference(c, w, x), y)
            self.assertEqual(draft.ctc_collapse(y.argmax(-1), 5), [0, 3, 0, 3, 2, 0])
            new = Path(tmp) / "export.gguf"
            draft.export(argparse.Namespace(attest_derivative_rights=True, contract=path / "fixture.json",
                                           weights=path / "weights.npz", output=new))
            self.assertEqual(draft.digest_file(new), spec["head_sha256"])
            with self.assertRaises(FileExistsError):
                draft.write_gguf(new, c, w)

    def test_invalid_contract_and_weight_arrays(self):
        c = draft.Contract(4, 3, 2, 3, 5, "11" * 32, "22" * 32, "33" * 32, "MIT")
        for kwargs in ({"kernel_size": 2}, {"hidden_dim": draft.MAX_HIDDEN + 1}, {"license": "unknown"},
                       {"teacher_sha256": "X" * 64}, {"layers": 0}, {"vocab_size": 0}):
            with self.assertRaises(ValueError):
                draft.dataclasses.replace(c, **kwargs).validate()
        w = {k: np.zeros(s, dtype=np.float32) for k, s in c.shapes().items()}
        w["output.bias"] = w["output.bias"].astype(np.float64)
        with self.assertRaises(ValueError):
            draft.validate_weights(c, w)
        w["output.bias"] = np.full(c.shapes()["output.bias"], 1025, dtype=np.float32)
        with self.assertRaises(ValueError):
            draft.validate_weights(c, w)
        del w["output.bias"]
        with self.assertRaises(ValueError):
            draft.validate_weights(c, w)

    def test_synthetic_identity_no_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            identity = dict(schema_version=1, teacher_sha256="11" * 32, tokenizer_sha256="22" * 32,
                            input_dim=4, vocab_size=5, tap="final_norm", language="en", mode="verbatim")
            (p / "identity.json").write_text(json.dumps(identity))
            result = draft.synthetic_head(p / "identity.json", p / "synthetic.gguf")
            self.assertTrue(result["synthetic_only"])
            meta, w = parse_gguf(p / "synthetic.gguf")
            self.assertEqual(meta[draft.PREFIX + "provenance_sha256"], draft.digest_file(p / "identity.json"))
            c = draft.Contract(4, 4, 1, 3, 5, "11" * 32, "22" * 32,
                               meta[draft.PREFIX + "provenance_sha256"], "MIT")
            y = draft.reference(c, w, np.ones((7, 4), dtype=np.float32))
            self.assertTrue(np.all(y.argmax(-1) == 5))
            self.assertEqual(draft.ctc_collapse(y.argmax(-1), 5), [])

    def test_correction_fixture(self):
        identity = dict(input_dim=4, vocab_size=6, teacher_sha256="11"*32, tokenizer_sha256="22"*32,
                        forbidden_ids=[0, 1, 5], frames=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "correction.gguf"
            for targets in ([2, 3], [2, 3, 5], [2, 3, 4]):
                with self.assertRaises(ValueError):
                    draft.correction_fixture(identity, targets, path)
                self.assertFalse(path.exists())
            result = draft.correction_fixture(identity, [2, 2, 3], path)
            self.assertEqual(result["head_sha256"], draft.digest_file(path))
            meta, w = parse_gguf(path)
            self.assertEqual(meta[draft.PREFIX + "synthetic_only"], 1)
            c = draft.Contract(4, 4, 1, 11, 6, "11"*32, "22"*32,
                               meta[draft.PREFIX + "provenance_sha256"], "MIT")
            for n in (3, 20, 1024):
                features = np.random.default_rng(n).normal(size=(n, 4))
                ids = draft.reference(c, w, features).argmax(-1)
                self.assertEqual(draft.ctc_collapse(ids, 6), [2, 2, 4])
            with self.assertRaises(FileExistsError):
                draft.correction_fixture(identity, [2, 2, 3], path)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.obj = small_fixture_manifest(self.root)
        self.path = self.root / "manifest.json"

    def check(self):
        self.path.write_text(json.dumps(self.obj))
        return draft.manifest_dataset(self.path)

    def test_per_language_contract(self):
        for lang in ("de", "fr"):
            self.obj["language"] = lang
            for row in self.obj["samples"]:
                row["language"] = lang
            if lang == "fr":
                with self.assertRaises(ValueError):
                    self.check()
                continue
            c = draft._contract_for(self.check(), 3, 1, 3, "MIT")
            self.assertEqual(c.metadata()[draft.PREFIX + "language"], "de")
            out = self.root / "de.gguf"
            draft.synthetic_head(self.path, out)
            self.assertEqual(parse_gguf(out)[0][draft.PREFIX + "language"], "de")

    def test_good_dataset(self):
        d = self.check()
        self.assertEqual((d.total_frames, d.total_tokens), (6, 6))
        self.assertEqual(d.sha256, draft.digest_file(self.path))
        x, y = draft.read_sample(d, d.samples[0])
        self.assertEqual(x.shape, (3, 4))
        self.assertEqual(y.tolist(), [0, 0, 2])

    def test_dataset_rights_gate(self):
        row = self.obj["samples"][0]
        for v in ("CC-BY-NC-4.0", "CC-BY-SA-4.0", "unknown", "MIT OR nonsense"):
            with self.subTest(v=v):
                row["license"] = v
                with self.assertRaises(ValueError):
                    self.check()
        row["license"] = "MIT"
        row["rights"] = ""
        with self.assertRaises(ValueError):
            self.check()

    def test_cross_split_leakage_and_digest_mismatch(self):
        a, b = self.obj["samples"]
        for key in ("id", "audio_sha256", "feature_sha256"):
            with self.subTest(key=key):
                previous = b[key]
                b[key] = a[key]
                with self.assertRaises(ValueError):
                    self.check()
                b[key] = previous
        b["feature_sha256"] = "00" * 32
        with self.assertRaises(ValueError):
            self.check()

    def test_optional_extractor_audits(self):
        a, b = self.obj["samples"]
        self.obj["complete"] = False
        with self.assertRaises(ValueError):
            self.check()
        self.obj["complete"] = True
        a["group"] = b["group"] = "same speaker"
        with self.assertRaises(ValueError):
            self.check()
        b["group"] = "other speaker"
        a["pcm_sha256"] = b["pcm_sha256"] = "aa" * 32
        with self.assertRaises(ValueError):
            self.check()
        b["pcm_sha256"] = "bb" * 32
        a["frames"] = 1
        with self.assertRaises(ValueError):
            self.check()
        a["frames"] = 3
        self.check()

    def test_split_scope_and_path(self):
        row = self.obj["samples"][1]
        for k, v in (("split", "train"), ("language", "de"), ("mode", "clean"), ("path", "../outside.npz")):
            with self.subTest(k=k):
                prev = row[k]
                row[k] = v
                with self.assertRaises(ValueError):
                    self.check()
                row[k] = prev

    def test_ctc_repeats_scope_and_nonfinite(self):
        row = self.obj["samples"][0]
        p = self.root / row["path"]
        cases = [(np.zeros((1, 4), dtype=np.float32), [0, 0]),
                 (np.zeros((2, 4), dtype=np.float32), [4]),
                 (np.zeros((2, 4), dtype=np.float32), [5]),
                 (np.zeros((2, 4), dtype=np.float32), [-1]),
                 (np.full((2, 4), np.nan, dtype=np.float32), [0]),
                 (np.full((2, 4), 1025, dtype=np.float32), [0]),
                 (np.ones((2, 3), dtype=np.float32), [0])]
        for x, y in cases:
            with self.subTest(y=y, shape=x.shape):
                np.savez(p, features=x, target_ids=np.asarray(y, dtype=np.int32))
                row["feature_sha256"] = draft.digest_file(p)
                with self.assertRaises(ValueError):
                    self.check()

    def test_unsafe_npz_rejects_pickle_and_extra(self):
        row = self.obj["samples"][0]
        p = self.root / row["path"]
        np.savez(p, features=np.array(["object"], dtype=object), target_ids=np.array([0], dtype=np.int32))
        row["feature_sha256"] = draft.digest_file(p)
        with self.assertRaises(ValueError):
            self.check()
        np.savez(p, features=np.zeros((1, 4), dtype=np.float32), target_ids=np.array([0], dtype=np.int32), extra=np.zeros(1))
        row["feature_sha256"] = draft.digest_file(p)
        with self.assertRaises(ValueError):
            self.check()

    def add_test_sample(self):
        path = self.root / "test.npz"
        np.savez(path, features=np.ones((3, 4), dtype=np.float32), target_ids=np.array([2], dtype=np.int32))
        row = dict(self.obj["samples"][0], id="clip2", split="test", path=path.name,
                   audio_sha256="ab" * 32, feature_sha256=draft.digest_file(path))
        self.obj["samples"].append(row)
        for i, sample in enumerate(self.obj["samples"]):
            sample.update(group=f"g{i}", pcm_sha256=f"{i:064x}")
        return self.check()

    def test_test_split_requires_groups_and_pcm(self):
        d = self.add_test_sample()
        self.assertEqual(draft._dataset_summary(d)["test_samples_reserved"], 1)
        row = self.obj["samples"][-1]
        row["group"] = self.obj["samples"][0]["group"]
        with self.assertRaisesRegex(ValueError, "group split leakage"):
            self.check()
        row["group"] = "test"
        row.pop("pcm_sha256")
        with self.assertRaisesRegex(ValueError, "PCM"):
            self.check()

    def test_metrics_count_exact_prefix_and_error(self):
        m = draft.metrics_totals([[1, 2], [1, 2, 3]], [[1, 2], [1, 4]])
        self.assertEqual(m["exact_rate"], .5)
        self.assertEqual(m["token_error_rate"], .4)
        self.assertEqual(m["matching_prefix_fraction"], .6)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
    def test_optional_torch_train_and_reference(self):
        import torch
        d = self.add_test_sample()
        c = draft._contract_for(d, 3, 1, 3, "MIT")
        torch.manual_seed(3)
        h = draft.torch_model(c).eval()
        x, _ = draft.read_sample(d, d.samples[0])
        with torch.no_grad():
            ref = h(torch.from_numpy(x)).numpy()
        np.testing.assert_allclose(draft.reference(c, h.export_weights(), x), ref, atol=1e-5, rtol=1e-5)
        a = argparse.Namespace(attest_derivative_rights=True, manifest=self.path, hidden_dim=3, layers=1,
                               kernel_size=3, license="MIT", epochs=1, seed=3, threads=1, lr=1e-3,
                               weight_decay=0., device="cpu", output_dir=self.root / "trained")
        report = draft.train(a)
        self.assertEqual(report["best_epoch"], 1)
        self.assertEqual(report["test_samples_reserved"], 1)
        result = draft.evaluate_test(self.path, a.output_dir)
        self.assertEqual(result["samples"], 1)
        self.assertEqual(result["target_tokens"], 1)

        self.assertEqual(report["head_sha256"], draft.digest_file(a.output_dir / "head.gguf"))
        meta, w = parse_gguf(a.output_dir / "head.gguf")
        self.assertNotIn(draft.PREFIX + "synthetic_only", meta)
        self.assertTrue(np.isfinite(draft.reference(c, w, x)).all())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
    def test_interrupted_training_continues_with_the_same_result(self):
        # Several training clips, so that their order after the interruption matters.
        first = next(row for row in self.obj["samples"] if row["split"] == "train")
        for i in range(6):
            path = self.root / f"train{i}.npz"
            np.savez(path, features=np.full((4, 4), i - 2.5, dtype=np.float32),
                     target_ids=np.array([i % 3], dtype=np.int32))
            self.obj["samples"].append({**first, "id": f"more{i}", "path": path.name, "audio_sha256": f"{i + 9:064x}",
                                        "feature_sha256": draft.digest_file(path)})
        self.add_test_sample()

        def options(name, **changes):
            values = {"attest_derivative_rights": True, "manifest": self.path, "hidden_dim": 3, "layers": 1,
                      "kernel_size": 3, "license": "MIT", "epochs": 5, "seed": 3, "threads": 1, "lr": 1e-2,
                      "weight_decay": .01, "device": "cpu", "compact_vocab": True, "checkpoint": True,
                      "output_dir": self.root / name}
            return argparse.Namespace(**{**values, **changes})

        class Interrupted(Exception):
            pass

        def stop_after(epochs):
            save, saved = draft.save_training_state, []

            def wrapped(*a):
                save(*a)
                saved.append(1)
                if len(saved) == epochs:
                    raise Interrupted
            return mock.patch.object(draft, "save_training_state", wrapped)

        whole = draft.train(options("whole", checkpoint=False))
        parts = options("parts")
        for _ in range(2):
            with stop_after(2), self.assertRaises(Interrupted):
                draft.train(parts)
        self.assertEqual([p.name for p in parts.output_dir.iterdir()], ["checkpoint.npz"])
        for changes in ({"lr": 1e-3}, {"seed": 4}, {"epochs": 3}):
            with self.assertRaises(ValueError):
                draft.train(options("parts", **changes))
        self.assertEqual(draft.train(parts), whole)
        self.assertFalse((parts.output_dir / "checkpoint.npz").exists())
        with self.assertRaises(FileExistsError):  # a finished run is never overwritten
            draft.train(parts)


if __name__ == "__main__":
    unittest.main()
