#!/usr/bin/env python3
"""Model-free source provenance and eligible-WER selection controls."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
if sys.platform not in ("linux", "darwin"):
    raise unittest.SkipTest("local Cohere extraction/reference tools require POSIX")
import prepare_cohere_spec_references as refs
from benchmark_cohere_spec_decode import bind_reference_receipt

TEACHER = "a" * 64


def digest(b):
    return hashlib.sha256(b).hexdigest()


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.audio = self.root / "audio.json"
        self.row_index = 0

    def row(self, ident, split, language, **meta):
        self.row_index += 1
        path = self.root / (ident + ".wav")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(struct.pack("<64h", *([self.row_index] * 64)))
        return dict(id=ident, split=split, group=meta.pop("group", ident), language=language,
                    mode="verbatim", path=path.name, audio_sha256=refs.sha256(path),
                    source=meta.pop("source", "synthetic"), rights="original synthetic test fixture",
                    license="CC-BY-4.0", **meta)

    def write_audio(self, rows):
        self.audio.write_text(json.dumps(dict(schema_version=1, teacher_sha256=TEACHER, samples=rows)))

    def make_features(self, exclusions):
        _, loaded = refs.load_input(self.audio, TEACHER, "en")
        samples, removed = [], []
        for i, (row, _, pcm) in enumerate(loaded):
            audit = {k: row[k] for k in ("id", "split", "language", "mode", "license",
                                         "source", "rights", "audio_sha256", "group")}
            if row["id"] in exclusions:
                removed.append(dict(audit, reason="forbidden_teacher_target"))
                continue
            path = self.root / f"{i}.npz"
            np.savez(path, features=np.full((2, 3), i + 1, dtype=np.float32), target_ids=np.array([2, 3], np.int32))
            samples.append(dict(audit, pcm_sha256=pcm, path=path.name, feature_sha256=refs.sha256(path),
                                frames=2, tokens=2))
        value = dict(schema_version=1, complete=True, tap="final_norm", language="en", mode="verbatim",
                     teacher_sha256=TEACHER, tokenizer_sha256="b" * 64, input_dim=3, vocab_size=6,
                     forbidden_ids=[0, 1, 4, 5], samples=samples, excluded=removed,
                     audio_manifest_sha256=refs.sha256(self.audio))
        path = self.root / "features.json"
        path.write_text(json.dumps(value))
        return path, value

    def make_libri(self):
        archive = self.root / "test-clean.tar.gz"
        chapter = "LibriSpeech/test-clean/1/2/"
        originals = {"1-2-0000": b"first-flac", "1-2-0001": b"second-flac"}
        with tarfile.open(archive, "w:gz") as t:
            for name, raw in [(chapter + "1-2.trans.txt", b"1-2-0000 ONE TWO\n1-2-0001 THREE FOUR\n1-2-0002 EXTRA\n"),
                              *((chapter + k + ".flac", v) for k, v in originals.items())]:
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                t.addfile(info, io.BytesIO(raw))
        pin = refs.sha256(archive)
        rows = [self.row("train", "train", "en"), self.row("val", "val", "en")]
        for ident, raw in originals.items():
            source = (f"{refs.TEST_URL}; test-clean/1/2/{ident}.flac; operator-attested archive SHA256={pin}; "
                      f"original FLAC SHA256={digest(raw)}")
            rows.append(self.row(ident, "test", "en", group="librispeech-speaker-1",
                                 speaker_id="1", chapter_id="2", source=source,
                                 source_archive_sha256=pin, source_flac_sha256=digest(raw)))
        self.write_audio(rows)
        return archive, pin, rows

    def args(self, source, output, language="en", features=None):
        return argparse.Namespace(audio_manifest=self.audio, source=source, output=self.root / output,
                                  language=language, features=features)

    def test_libri_reserve_and_exact_feature_selection(self):
        source, pin, _ = self.make_libri()
        with patch.object(refs, "LIBRI_TEST_SHA", pin):
            refs.prepare(self.args(source, "reserve"))
            reserved = json.loads((self.root / "reserve/reserve.json").read_text())
            self.assertFalse(reserved["ready_for_wer"])
            self.assertEqual(reserved["references"], {"1-2-0000": "ONE TWO", "1-2-0001": "THREE FOUR"})
            self.assertFalse((self.root / "reserve/references.json").exists())
            features, meta = self.make_features({"1-2-0001"})
            refs.prepare(self.args(source, "selected", features=features))
            ref_path = self.root / "selected/references.json"
            receipt_path = self.root / "selected/receipt.json"
            self.assertEqual(json.loads(ref_path.read_text()), {"1-2-0000": "ONE TWO"})
            receipt = json.loads(receipt_path.read_text())
            self.assertTrue(receipt["ready_for_wer"])
            self.assertEqual(receipt["excluded"], [{"id": "1-2-0001", "reason": "forbidden_teacher_target"}])
            pins = dict(references=refs.sha256(ref_path), heldout_audio_manifest=refs.sha256(self.audio),
                        heldout_features=refs.sha256(features), model=TEACHER)
            holdout = dict(test_audio_eligible=1, test_audio_excluded=1)
            self.assertEqual(bind_reference_receipt(receipt_path, ref_path, pins, holdout, "en"), receipt)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                bind_reference_receipt(receipt_path, ref_path, {**pins, "references": "c" * 64}, holdout, "en")
            with self.assertRaises(ValueError):
                bind_reference_receipt(self.root / "reserve/receipt.json", ref_path, pins, holdout, "en")
            for update, error in (({"complete": False}, "incomplete"),
                                  ({"excluded": []}, "incomplete"),
                                  ({"excluded": meta["excluded"] * 2}, "duplicate"),
                                  ({"audio_manifest_sha256": "c" * 64}, "mismatched")):
                features.write_text(json.dumps({**meta, **update}))
                with self.assertRaisesRegex(ValueError, error):
                    refs.prepare(self.args(source, "invalid", features=features))
                self.assertFalse((self.root / "invalid").exists())

    def test_libri_original_flac_mismatch_and_wrong_archive(self):
        source, pin, rows = self.make_libri()
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            refs.prepare(self.args(source, "incorrect"))
        row = rows[-1]
        bad = "c" * 64
        row["source"] = row["source"].replace(row["source_flac_sha256"], bad)
        row["source_flac_sha256"] = bad
        self.write_audio(rows)
        with patch.object(refs, "LIBRI_TEST_SHA", pin), self.assertRaisesRegex(ValueError, "FLAC digest"):
            refs.prepare(self.args(source, "incorrect"))

    def test_mls_exact_source_and_nonmatching_test_archive(self):
        source = self.root / "transcripts.txt"
        source.write_text("1_2_000000\tGuten Tag\n1_2_000001\tAuf Wiedersehen\n", encoding="utf-8")
        raw_pin = refs.sha256(source)
        audio_pin = "d" * 64
        rows = [self.row("train", "train", "de"), self.row("val", "val", "de"),
                self.row("1_2_000000", "test", "de", group="mls-speaker-1", speaker_id="1", book_id="2",
                         source_split="test", source=refs.ROOT + "/test/audio/1_2_000.tar.gz#1_2_000000.flac",
                         source_archive_sha256=audio_pin, source_flac_sha256="e" * 64)]
        self.write_audio(rows)
        with patch.object(refs, "MLS_TEST_SHA", raw_pin), patch.object(refs, "MLS_TEST_BYTES", source.stat().st_size):
            with patch.object(refs, "mls_test_pins", return_value={"1_2_000.tar.gz": audio_pin}):
                refs.prepare(self.args(source, "reserve", "de"))
                record = json.loads((self.root / "reserve/reserve.json").read_text())
                self.assertEqual(record["references"], {"1_2_000000": "Guten Tag"})
            with patch.object(refs, "mls_test_pins", return_value={}), self.assertRaisesRegex(ValueError, "provenance"):
                refs.prepare(self.args(source, "incorrect", "de"))

    def test_malformed_and_duplicate_published_rows(self):
        for raw in (b"1-2-0000 ONE\n1-2-0000 TWO\n", b"1-2-0000\n", b"1-2-0000 ...\n",
                    b"bad ID\n"):
            with self.assertRaises(ValueError):
                refs.parse_transcripts(raw, " ", refs.EN_ID)


if __name__ == "__main__":
    unittest.main()
