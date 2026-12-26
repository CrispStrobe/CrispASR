#!/usr/bin/env python3
"""Offline MLS German intake tests. No network or downloaded recordings."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cohere_spec_extract as extractor
import prepare_cohere_mls_de as mls


def archive(entries):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, payload in entries:
            entry = tarfile.TarInfo(name)
            if payload is None:
                entry.type = tarfile.SYMTYPE
                entry.linkname = "elsewhere"
                tar.addfile(entry)
            else:
                entry.size = len(payload)
                tar.addfile(entry, io.BytesIO(payload))
    return buf.getvalue()


class PrepareGerman(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "input"
        self.output = root / "out"
        self.args = argparse.Namespace(source_dir=self.source, output=self.output, download=False,
                                       rights_attestation="Test only", per_train_speaker=1,
                                       per_heldout_speaker=1, min_train_speaker=None, shards=None,
                                       teacher_sha256="b" * 64, ffmpeg=Path(shutil.which("ffmpeg") or sys.executable))

    def test_pins_bounded_and_disjoint(self):
        readers, books = set(), set()
        for split, name, size, digest in mls.SHARDS:
            self.assertIn(split, mls.SPLIT)
            self.assertRegex(name, r"^[0-9]+_[0-9]+_000\.tar\.gz$")
            speaker, book, _ = name.split("_")
            self.assertNotIn(speaker, readers)
            self.assertNotIn(book, books)
            readers.add(speaker)
            books.add(book)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            self.assertGreater(size, 0)
        self.assertEqual(len(readers), 15)
        self.assertLess(sum(item[-2] for item in (*mls.SHARDS, *mls.DOCUMENTS)), 42_300_000)

    def test_larger_pinned_selection(self):
        path = ROOT / "tools/cohere_mls_de_shards.json"
        shards = mls.load_shards(path)
        pilot_test = {name.split("_")[0] for split, name, _, _ in mls.SHARDS if split == "test"}
        readers = [name.split("_")[0] for _, name, _, _ in shards]
        books = [name.split("_")[1] for _, name, _, _ in shards]
        self.assertEqual(len(set(readers)), len(readers))
        self.assertEqual(len(set(books)), len(books))
        self.assertFalse(pilot_test.intersection(readers))  # already used to debug and choose K
        self.assertEqual({split for split, *_ in shards}, set(mls.SPLIT))
        large = mls.load_shards(path.with_name("cohere_mls_de_shards_large.json"))
        self.assertLess(set(shards), set(large))
        self.assertEqual([x for x in large if x[0] != "train"], [x for x in shards if x[0] != "train"])
        self.assertEqual(len({x[1].split("_")[0] for x in large}), len(large))
        held = {x[1].split("_")[1] for x in large if x[0] != "train"}
        self.assertFalse(held.intersection(x[1].split("_")[1] for x in large if x[0] == "train"))
        good = json.loads(path.read_text())
        bad = Path(self.source.parent) / "shards.json"
        for field, value in (("split", "all"), ("name", "../1_2_000.tar.gz"), ("bytes", 0), ("sha256", "A" * 64)):
            data = dict(good, shards=[dict(good["shards"][0], **{field: value})])
            bad.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "invalid shard pin"):
                mls.load_shards(bad)
        bad.write_text(json.dumps(dict(good, revision="0" * 40)))
        with self.assertRaisesRegex(ValueError, "revision"):
            mls.load_shards(bad)
        for name in ("per_train_speaker", "per_heldout_speaker"):  # built-in pins stay bounded
            with self.assertRaisesRegex(ValueError, "with --shards"):
                mls.prepare(argparse.Namespace(**{**vars(self.args), name: 9}))

    def test_download_is_opt_in_bounded_and_pinned(self):
        raw = b"fixture"
        fields = self.source, "LICENSE", len(raw), hashlib.sha256(raw).hexdigest()
        with mock.patch.object(mls, "urlopen") as request:
            with self.assertRaisesRegex(ValueError, "missing"):
                mls.verified_source(*fields, False)
            request.assert_not_called()
            for bad in (raw[:-1], raw + b"x", raw.upper()):
                request.return_value = io.BytesIO(bad)
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    mls.verified_source(*fields, True)
                self.assertFalse((self.source / "LICENSE").exists())
            request.return_value = io.BytesIO(raw)
            self.assertEqual(mls.verified_source(*fields, True), raw)
            request.assert_called_with(f"{mls.ROOT}/LICENSE", timeout=90)
            request.reset_mock()
            self.assertEqual(mls.verified_source(*fields, False), raw)
            (self.source / "LICENSE").write_bytes(raw.upper())
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                mls.verified_source(*fields, True)
            request.assert_not_called()

    def test_validates_all_members_before_selection(self):
        good = "1_2_000000.flac"
        later = "1_2_000001.flac"
        buf = archive([(later, b"b"), (good, b"a")])
        self.assertEqual(list(mls.clips(buf, "1", "2", 1)), [(good, b"a")])
        with self.assertRaisesRegex(ValueError, "insufficient"):
            list(mls.clips(buf, "1", "2", 3))
        self.assertEqual(len(list(mls.clips(buf, "1", "2", 3, minimum=2))), 2)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            list(mls.clips(buf, "1", "2", 4, minimum=3))
        with self.assertRaisesRegex(ValueError, "invalid or duplicate"):
            next(mls.clips(buf, "1", "2", 1, limit=1))
        for name, content in [(good, b"c"), (later, None), ("../" + later, b"c"),
                              ("3_2_000001.flac", b"c"), ("1_3_000000.flac", b"d")]:
            with self.assertRaisesRegex(ValueError, "invalid or duplicate"):
                next(mls.clips(archive([(good, b"a"), (name, content)]), "1", "2", 1))

    def test_attestation_and_no_success_on_missing_inputs(self):
        self.args.rights_attestation = " "
        with self.assertRaisesRegex(ValueError, "attestation"):
            mls.prepare(self.args)
        self.assertFalse(self.output.exists())
        self.args.rights_attestation = "Test only"
        with self.assertRaisesRegex(ValueError, "missing"):
            mls.prepare(self.args)
        self.assertFalse((self.output / "audio.json").exists())
        self.assertFalse(json.loads((self.output / "incomplete.json").read_text())["complete"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs local ffmpeg")
    def test_only_training_readers_share_a_book(self):
        def pin(start, split, reader, book):
            cmd = [str(self.args.ffmpeg), "-nostdin", "-v", "error", "-ss", str(start),
                   "-i", str(ROOT / "samples/jfk.wav"), "-t", "0.1", "-threads", "1", "-f", "flac", "-"]
            stem = f"{reader}_{book}"
            path = self.source / split / "audio" / f"{stem}_000.tar.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive([(stem + "_000000.flac", subprocess.check_output(cmd))]))
            return split, path.name, path.stat().st_size, mls.sha256(path)
        pins = [pin(1, "train", 1, 7), pin(2, "train", 2, 7), pin(3, "dev", 3, 8), pin(4, "test", 4, 9)]
        with mock.patch.object(mls, "SHARDS", pins), mock.patch.object(mls, "DOCUMENTS", ()):
            mls.prepare(self.args)
            for number, extra in enumerate((("test", 5, 7), ("train", 6, 8), ("dev", 8, 9))):
                self.args.output = self.output.with_name(f"bad{number}")
                pins.append(pin(5 + number, *extra))
                with self.assertRaisesRegex(ValueError, "duplicate MLS speaker or book"):
                    mls.prepare(self.args)
                pins.pop()

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs local ffmpeg")
    def test_ffmpeg_and_de_extractor(self):
        # Exercise only the container format with disjoint cuts of the repo
        # sample. These short fixtures are never used as German speech data.
        pins = []
        for reader, split in enumerate(("train", "dev", "test"), 1):
            cmd = [str(self.args.ffmpeg), "-nostdin", "-v", "error", "-ss", str(reader),
                   "-i", str(ROOT / "samples/jfk.wav"), "-t", "0.1", "-threads", "1", "-f", "flac", "-"]
            audio = subprocess.check_output(cmd)
            stem = f"{reader}_{reader + 10}"
            data = archive([(stem + "_000000.flac", audio)])
            path = self.source / split / "audio" / (stem + "_000.tar.gz")
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
            pins.append((split, path.name, len(data), mls.sha256(path)))
        with mock.patch.object(mls, "SHARDS", pins), mock.patch.object(mls, "DOCUMENTS", ()):
            mls.prepare(self.args)
            with self.assertRaises(FileExistsError):
                mls.prepare(self.args)
            self.args.output = self.output.with_name("bad")
            pins[1] = ("dev", "1_16_000.tar.gz", 100, "c" * 64)
            with self.assertRaisesRegex(ValueError, "duplicate MLS speaker or book"):
                mls.prepare(self.args)
        manifest = self.output / "audio.json"
        record, rows = extractor.load_input(manifest, self.args.teacher_sha256, "de")
        self.assertTrue(record["complete"])
        self.assertEqual([r["split"] for r, _, _ in rows], ["train", "val", "test"])
        for row, path, _ in rows:
            self.assertIn(mls.REVISION, row["source"])
            self.assertIn(mls.LICENSE, row["rights"])
            self.assertEqual(row["audio_sha256"], mls.sha256(path))
            self.assertEqual(row["audio_samples"], 1600)
        with self.assertRaises(ValueError):
            extractor.load_input(manifest, self.args.teacher_sha256, "en")


if __name__ == "__main__":
    unittest.main()
