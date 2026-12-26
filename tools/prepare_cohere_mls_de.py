#!/usr/bin/env python3
"""Bounded MLS German pilot for Cohere SPEC-10. Offline unless --download is supplied.

The source directory mirrors data/mls_german at the pinned revision. No
dataset scripts, transcripts, or complete MLS distribution are needed.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen
import wave

from prepare_cohere_minilibrispeech import LICENSE, convert, digest_arg, sha256, write_json

REVISION = "2e83e61823b4c47dcbcb1980bb88601274127609"
ROOT = f"https://huggingface.co/datasets/facebook/multilingual_librispeech/resolve/{REVISION}/data/mls_german"
SLR = "https://www.openslr.org/94/"
ATTRIBUTION = ("Multilingual LibriSpeech (MLS), German, Pratap, Xu, Sriram, Synnaeve and Collobert (2020), "
               "from LibriVox audiobooks. Copyright (c) Facebook, Inc. and its affiliates. CC BY 4.0.")
DOCUMENTS = (
    ("LICENSE", 266, "53773bd73afd5df50b7a7355994e39698628c420afc2c56a6845ce7a405c5557"),
    ("README", 3017, "24ceb895cea84af32615cee37164046ba8d3d87036b4c2951bd6ed0fd053f70e"),
)
# Small, distinct reader/book pairs chosen by archive size before inference.
# Pin both byte length and the publisher's LFS SHA-256 for each complete shard.
SHARDS = (
    ("train", "12500_13361_000.tar.gz", 1864594, "9d009c2282de129d082750c4e220366f47cc78742cd7a478ad8335604d7d8716"),
    ("train", "11869_11990_000.tar.gz", 1905846, "7febacc5b48b77c3a074e903852998f0ff20b7b7a2bd4b6111f8c2079c913e67"),
    ("train", "8294_10840_000.tar.gz", 1928005, "b0f98270b9a399cea80d01ee01d3d63d0c099606638275108bdd0df9f56d8e4b"),
    ("train", "13755_14593_000.tar.gz", 1959384, "3bb4a46bb2639cfb162fc0a6966a7902408b44d7d60db138b31fd58538667ba9"),
    ("train", "10148_11710_000.tar.gz", 2023203, "a1960d0f9a1690b01006001632340423bb6fe3f30138841cc88c12d730232111"),
    ("train", "10947_10388_000.tar.gz", 2044479, "de0f4155123254a6cd8981ab87ae458169b8977e1c7d4da058d916716598270b"),
    ("train", "7006_5880_000.tar.gz", 2070479, "2cb594d99127bc45085e0f2b950f97d3f5941a1b5befa5fe15127eea7f90f494"),
    ("train", "8567_7958_000.tar.gz", 2090609, "3a6ffd43c8d09e73e385722dc17faa75c8ba47ae4db44a9d925e126fffc5c0f7"),
    ("dev", "1946_1712_000.tar.gz", 182586, "7f656433d5390aedb0de1e4fdf1cabd8c0f22c8cbb63be1a5cd4959d7a54ce0e"),
    ("dev", "1593_2620_000.tar.gz", 4225428, "cda9deeae93e5abbbfbbc33f2a5267d0f29f9ba0a38eeba425ceaf85e9884cf3"),
    ("dev", "9514_12264_000.tar.gz", 4366765, "5044e6af61c3b277f11d1d7ca0c05aa485c81782d511ca1cf3d5426607c77f42"),
    ("dev", "8743_8270_000.tar.gz", 6671388, "c9ed2963a71ba5031420c86c50768c409d1fa241387f6ff2167590985f675160"),
    ("test", "144_698_000.tar.gz", 829440, "9a62d6ffa469c3c14e76de112a7724a7e275cbe3bd1fc7504af5fa4f178c16fa"),
    ("test", "6067_5154_000.tar.gz", 4735601, "b7be08eab0da75df4ca6196e461b07f881f63b953cd9c60fa0a85610d6d65ed3"),
    ("test", "1844_1599_000.tar.gz", 5329948, "fe7a3f200d7b6f5f3c12081d6a079534752623fd162e3dc635a926f13f842b0b"),
)
SPLIT = {"train": "train", "dev": "val", "test": "test"}
SHARD_NAME = re.compile(r"[1-9][0-9]{0,9}_[1-9][0-9]{0,9}_[0-9]{3}\.tar\.gz")


def load_shards(path):
    """Read a larger pinned selection of the same revision, with the built-in pins' guarantees."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("revision") != REVISION:
        raise ValueError("shard list must pin the supported MLS revision")
    shards = tuple((x["split"], x["name"], x["bytes"], x["sha256"]) for x in data["shards"])
    for split, name, size, digest in shards:
        if (split not in SPLIT or not SHARD_NAME.fullmatch(name) or type(size) is not int
                or not 0 < size <= 64_000_000 or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError(f"invalid shard pin: {name}")
    return shards


def verified_source(root, relative, size, digest, download):
    path = root / relative
    # compare resolved paths on both sides: a root reached through a symlinked directory is not unsafe
    if path.is_symlink() or root.resolve() not in path.resolve().parents:
        raise ValueError(f"unsafe source path: {relative}")
    if not path.exists() and download:
        with urlopen(f"{ROOT}/{relative}", timeout=90) as response:
            data = response.read(size + 1)
    else:
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"missing or wrong-size source: {relative}")
        data = path.read_bytes()
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"size or SHA256 mismatch: {relative}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
    return data


def clips(data, reader, book, count, limit=100, minimum=None):
    """Use only individual regular FLAC members, at most limit. Never extract paths from a tar.

    Yields count clips, or with a minimum as many as there are up to count."""
    pattern = re.compile(rf"{reader}_{book}_[0-9]{{6}}\.flac")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        members = {}
        for entry in archive:
            if (not entry.isfile() or not pattern.fullmatch(entry.name) or entry.name in members
                    or not 0 < entry.size <= 2_000_000 or len(members) >= limit):
                raise ValueError(f"invalid or duplicate MLS member: {entry.name}")
            members[entry.name] = entry
        if len(members) < (count if minimum is None else minimum):
            raise ValueError("insufficient MLS clips")
        for name in sorted(members)[:count]:
            with archive.extractfile(members[name]) as stream:
                yield name, stream.read()


def prepare(args):
    source, output = args.source_dir.resolve(), args.output.resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("keep the source and converted directories separate")
    if not args.rights_attestation.strip():
        raise ValueError("explicit source review and attribution attestation required")
    shards = load_shards(args.shards) if args.shards else SHARDS
    # The built-in shards are small. Only a pinned list can offer more clips.
    if not 1 <= args.per_train_speaker <= (100 if args.shards else 8):
        raise ValueError("expected 1..8 training clips per reader, or 1..100 with --shards")
    if not 1 <= args.per_heldout_speaker <= (100 if args.shards else 1):
        raise ValueError("expected one clip per dev and test reader, or 1..100 with --shards")
    if args.min_train_speaker is not None and not (args.shards and 1 <= args.min_train_speaker <= args.per_train_speaker):
        raise ValueError("--min-train-speaker needs --shards and a value from 1 to --per-train-speaker")
    ffmpeg = args.ffmpeg.resolve(strict=True)
    if not ffmpeg.is_file() or not os.access(ffmpeg, os.X_OK):
        raise ValueError("expected an executable local ffmpeg")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / "clips").mkdir(mode=0o700)
    info = dict(source=SLR, revision=REVISION, root=ROOT, attribution=ATTRIBUTION, license="CC-BY-4.0",
                license_url=LICENSE, rights_attestation=args.rights_attestation, ffmpeg_sha256=sha256(ffmpeg),
                documents={}, archives=[], per_train_speaker=args.per_train_speaker,
                per_heldout_speaker=args.per_heldout_speaker, min_train_speaker=args.min_train_speaker,
                shards_sha256=sha256(args.shards) if args.shards else None,
                selection="lexicographic FLAC names per reader, round-robin over readers in shard order",
                conversion="FLAC to mono 16000 Hz PCM16 WAV, metadata removed, no text used")
    samples = []
    record = dict(schema_version=1, teacher_sha256=args.teacher_sha256, preparation=info, samples=samples)
    readers, books, source_hashes, pcm_hashes = set(), {}, set(), set()
    turns = {}
    try:
        for name, size, digest in DOCUMENTS:
            doc = verified_source(source, name, size, digest, args.download)
            (output / name).write_bytes(doc)
            info["documents"][name] = digest
        for split, name, size, digest in shards:
            reader, book, _ = name.split("_")
            # Two training readers may read one book. Held-out books must be new to everyone.
            if reader in readers or (book in books and not split == books[book] == "train"):
                raise ValueError("duplicate MLS speaker or book")
            readers.add(reader)
            books[book] = split
            relative = f"{split}/audio/{name}"
            data = verified_source(source, relative, size, digest, args.download)
            info["archives"].append(dict(path=relative, bytes=size, sha256=digest))
            count = args.per_train_speaker if split == "train" else args.per_heldout_speaker
            minimum = args.min_train_speaker if split == "train" else None
            for turn, (member, flac) in enumerate(clips(data, reader, book, count,
                                                        400 if args.shards else 100, minimum)):
                original = hashlib.sha256(flac).hexdigest()
                if original in source_hashes:
                    raise ValueError("duplicate MLS source FLAC")
                source_hashes.add(original)
                ident = member.removesuffix(".flac")
                path = f"clips/{ident}.wav"
                dest = output / path
                with tempfile.TemporaryDirectory(dir=output) as temp:
                    local = Path(temp) / "clip.flac"
                    local.write_bytes(flac)
                    converted = convert(ffmpeg, local, dest)
                if converted is None:
                    raise ValueError(f"empty or overlong MLS clip: {ident}")
                turns[ident] = turn
                frames, pcm = converted
                if pcm in pcm_hashes:
                    raise ValueError("duplicate MLS PCM")
                pcm_hashes.add(pcm)
                samples.append(dict(id=ident, split=SPLIT[split], group=f"mls-speaker-{reader}",
                                    speaker_id=reader, book_id=book, source_split=split,
                                    source=f"{ROOT}/{relative}#{member}", source_archive_sha256=digest,
                                    source_flac_sha256=original, path=path, audio_sha256=sha256(dest),
                                    pcm16_sha256=pcm, audio_samples=frames, language="de", mode="verbatim",
                                    license="CC-BY-4.0",
                                    rights=f"{ATTRIBUTION} {LICENSE} {info['conversion']}. {args.rights_attestation}"))
        if {row["split"] for row in samples} != set(SPLIT.values()) or sha256(ffmpeg) != info["ffmpeg_sha256"]:
            raise ValueError("incomplete MLS splits or changed ffmpeg")
        # One clip per reader per round, so nested training subsets keep reader variety.
        order = list(SPLIT.values())
        samples.sort(key=lambda row: (order.index(row["split"]), turns[row["id"]]))
        write_json(output / "audio.json", dict(record, complete=True))
    except (OSError, ValueError, RuntimeError, wave.Error, EOFError, tarfile.TarError, subprocess.SubprocessError) as exc:
        write_json(output / "incomplete.json", dict(record, complete=False, error=str(exc)))
        raise
    print(f"Prepared {len(samples)} German MLS clips in {output / 'audio.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="directory for the pinned MLS German shards")
    parser.add_argument("--download", action="store_true", help="fetch missing pinned files only (42.3 MB for the built-in shards)")
    parser.add_argument("--shards", type=Path, help="JSON list of additional pinned shards replacing the built-in pilot")
    parser.add_argument("--per-heldout-speaker", type=int, default=1, help="clips per dev and test reader, default 1")
    parser.add_argument("--per-train-speaker", type=int, default=3, help="clips per training reader, default 3")
    parser.add_argument("--min-train-speaker", type=int,
                        help="with --shards: accept training readers with at least this many clips")
    parser.add_argument("--teacher-sha256", type=digest_arg, required=True)
    parser.add_argument("--rights-attestation", required=True, help="record actual source and attribution review")
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="fresh private directory")
    args = parser.parse_args(argv)
    try:
        prepare(args)
    except (OSError, ValueError, RuntimeError, wave.Error, EOFError, tarfile.TarError, subprocess.SubprocessError) as exc:
        print(f"prepare_cohere_mls_de: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
