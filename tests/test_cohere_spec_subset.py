#!/usr/bin/env python3
"""Model-free checks for nested training subsets."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from cohere_spec_subset import main, subset  # noqa: E402


class SubsetTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "manifest.json"
        self.rows = [dict(id=f"{split}{i}", split=split) for split, n in (("train", 4), ("val", 2), ("test", 1))
                     for i in range(n)]
        self.write(dict(complete=True, teacher_sha256="a" * 64, samples=self.rows))

    def write(self, data):
        self.path.write_text(json.dumps(data))

    def test_nested_and_bound_to_parent(self):
        parent = hashlib.sha256(self.path.read_bytes()).hexdigest()
        ids = {}
        for n in (1, 3):
            data = json.loads(subset(self.path, n).read_text())
            self.assertEqual(data["subset"]["parent_manifest_sha256"], parent)
            self.assertEqual(data["teacher_sha256"], "a" * 64)
            self.assertEqual([r for r in data["samples"] if r["split"] != "train"], self.rows[4:])
            ids[n] = [r["id"] for r in data["samples"] if r["split"] == "train"]
        self.assertEqual(ids, {1: ["train0"], 3: ["train0", "train1", "train2"]})

    def test_rejects_bad_counts_overwrite_and_parents(self):
        for n in (0, 4, 5):
            with self.assertRaises(ValueError):
                subset(self.path, n)
        path = subset(self.path, 2)
        with self.assertRaises(FileExistsError):
            subset(self.path, 2)
        with self.assertRaises(ValueError):  # no subsets of subsets
            subset(path, 1)
        self.write(dict(complete=False, samples=self.rows))
        self.assertEqual(main(["--manifest", str(self.path), "--train", "1"]), 1)


if __name__ == "__main__":
    unittest.main()
