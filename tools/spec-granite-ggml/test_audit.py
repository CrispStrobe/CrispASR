"""Small in-memory FLEURS selection controls. Run with the optional PyArrow dependency."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import pyarrow as pa
import pyarrow.parquet as pq

import audit


class Selection(unittest.TestCase):
    def test_select_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "audio.wav"
            with wave.open(str(src), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                w.writeframes(b"\x00\x40" * 16000)
            raw = src.read_bytes()
            target = Path(tmp) / "shard.parquet"
            ids = [1904, 1738, 2, 3, 3, *range(4, 12)]
            rows = [{"id": i, "audio": {"bytes": b"bad" if i == 2 else raw}} for i in ids]
            pq.write_table(pa.Table.from_pylist(rows), target)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                list(audit.clips(target, "en_us"))
            with patch.dict(audit.DATA, en_us=audit.bench.sha256(target)):
                chosen = list(audit.clips(target, "en_us"))
            self.assertEqual([r["id"] for _, r in chosen], list(range(3, 11)))
            self.assertTrue(all(len(pcm) == 16000 and (pcm == 0.5).all() for pcm, _ in chosen))
            pq.write_table(pa.Table.from_pylist(rows[:4]), target)
            with patch.dict(audit.DATA, en_us=audit.bench.sha256(target)):
                with self.assertRaisesRegex(ValueError, "insufficient"):
                    list(audit.clips(target, "en_us"))


if __name__ == "__main__":
    unittest.main()
