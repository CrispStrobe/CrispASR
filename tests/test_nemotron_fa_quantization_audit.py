"""Model-free coverage for protected tensor auditing of GGML GGUF outputs."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "ci-heavy"))
from issue813_quantization_probe import audit_protected_tensor


class ProtectedTensorAudit(unittest.TestCase):
    def tensor(self, dimensions, *, tensor_type="f32", edit=False):
        data = np.arange(6, dtype=np.float32)
        if edit:
            data[0] = 100
        return SimpleNamespace(name="frontend.fb", shape=np.array(dimensions), tensor_type=tensor_type, data=data)

    def test_preserved_extents_and_canonical_rank(self):
        source = self.tensor((3, 2, 1))
        self.assertIsNone(audit_protected_tensor(source, self.tensor((3, 2, 1))))
        self.assertEqual(audit_protected_tensor(source, self.tensor((3, 2))), {
            "source_gguf_dims": (3, 2, 1), "candidate_gguf_dims": (3, 2),
        })

    def test_only_trailing_singletons_can_disappear(self):
        for source, output in (
                ((1, 3, 2), (3, 2)), ((3, 2, 1), (2, 3)), ((3, 2), (3, 2, 1)), ((3, 2, 1, 1), (3, 2, 1))):
            with self.subTest(source=source, output=output):
                with self.assertRaisesRegex(ValueError, "changed logical shape: frontend.fb"):
                    audit_protected_tensor(self.tensor(source), self.tensor(output))

    def test_precision_and_bytes_checked_after_canonicalization(self):
        for output in (self.tensor((3, 2), tensor_type="f16"), self.tensor((3, 2), edit=True)):
            with self.assertRaisesRegex(ValueError, "changed protected tensor: frontend.fb"):
                audit_protected_tensor(self.tensor((3, 2, 1)), output)


if __name__ == "__main__":
    unittest.main()
