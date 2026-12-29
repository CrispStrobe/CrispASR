# SPDX-License-Identifier: MIT
"""Model-free bounded local input integrity controls."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/spec-granite-ggml'))
from granite5_first_layer_ab import verify_local_model, copy_local_range


class LocalRanges(unittest.TestCase):
    def test_digest_size_and_bounds(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / 'model'
            dst = Path(work) / 'slice'
            data = bytes(range(20))
            source.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            verify_local_model(source, len(data), digest)
            copy_local_range(source, 3, 10, dst)
            self.assertEqual(dst.read_bytes(), data[3:11])
            with self.assertRaises(FileExistsError):
                copy_local_range(source, 3, 10, dst)
            for a, b in ((-1, 1), (10, 9), (0, 20)):
                with self.assertRaises(ValueError):
                    copy_local_range(source, a, b, Path(work) / 'bad')
            for invalid in (b'x' * 20, data[:-1]):
                source.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    verify_local_model(source, len(data), digest)


if __name__ == '__main__':
    unittest.main()
