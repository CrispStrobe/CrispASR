#!/usr/bin/env python3
"""Prepare a bounded, local Mini LibriSpeech (OpenSLR SLR31) or LibriSpeech
(SLR12, --corpus librispeech-100) extractor manifest.

No downloads. The caller attests the archive pins and the source/rights review
of already-unpacked train and development trees. Local source FLAC and
converted WAV bytes are hashed independently. Uses an explicit local ffmpeg.
"""

import argparse
from collections import defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import wave


URL = "https://openslr.org/31/"
TEST_URL = "https://openslr.org/12/"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
ATTRIBUTION = ("Mini LibriSpeech (OpenSLR SLR31), subset of LibriSpeech prepared by "
               "Vassil Panayotov with assistance from Daniel Povey, derived from LibriVox audiobooks; CC BY 4.0.")
TEST_ATTRIBUTION = ("LibriSpeech (OpenSLR SLR12), Vassil Panayotov et al.; "
                    "derived from LibriVox audiobooks; CC BY 4.0.")
# Training tree, validation tree, source page, attribution. Mini LibriSpeech is a
# subset of the larger corpus, so one manifest must never combine the two.
CORPORA = {
    "mini": ("train-clean-5", "dev-clean-2", URL, ATTRIBUTION),
    "librispeech-100": ("train-clean-100", "dev-clean", TEST_URL, TEST_ATTRIBUTION),
}
HASH = re.compile(r"[0-9a-f]{64}\Z")
NUMERIC = re.compile(r"[1-9][0-9]{0,9}\Z")
UTT = re.compile(r"([1-9][0-9]{0,9})-([1-9][0-9]{0,9})-([0-9]{4})\.flac\Z")
MAX_SCANNED = 100_000
MAX_SECONDS = 35
RATE = 16000


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_arg(value):
    if not HASH.fullmatch(value):
        raise argparse.ArgumentTypeError("expected a lowercase 64-digit SHA256")
    return value


def speakers_arg(value):
    speakers = value.split(",")
    if not all(NUMERIC.fullmatch(s) for s in speakers) or len(set(speakers)) != len(speakers):
        raise argparse.ArgumentTypeError("expected unique comma-separated numeric reader IDs")
    return speakers


def local_dir(path, expected):
    if path.name != expected or path.is_symlink() or not path.is_dir():
        raise ValueError(f"expected local unpacked directory named {expected}")
    return path.resolve(strict=True)


def discover(root):
    by_speaker = defaultdict(list)
    seen = set()
    count = 0
    for speaker in sorted(root.iterdir(), key=lambda p: p.name):
        if speaker.is_symlink() or not speaker.is_dir() or not NUMERIC.fullmatch(speaker.name):
            raise ValueError(f"invalid speaker directory: {speaker.name}")
        for chapter in sorted(speaker.iterdir(), key=lambda p: p.name):
            if chapter.is_symlink() or not chapter.is_dir() or not NUMERIC.fullmatch(chapter.name):
                raise ValueError(f"invalid chapter directory: {speaker.name}/{chapter.name}")
            found = False
            for file in sorted(chapter.iterdir(), key=lambda p: p.name):
                if file.is_symlink() or not file.is_file():
                    raise ValueError(f"non-regular chapter file: {file.name}")
                if file.name == f"{speaker.name}-{chapter.name}.trans.txt":
                    # No transcript text is reused as teacher labels.
                    continue
                match = UTT.fullmatch(file.name)
                if not match or match.group(1, 2) != (speaker.name, chapter.name):
                    raise ValueError(f"invalid utterance identity: {file.name}")
                ident = file.stem
                if ident in seen:
                    raise ValueError(f"duplicate utterance identity: {ident}")
                seen.add(ident)
                count += 1
                if count > MAX_SCANNED:
                    raise ValueError("unexpectedly large Mini LibriSpeech tree")
                by_speaker[speaker.name].append((ident, chapter.name, file))
                found = True
            if not found:
                raise ValueError(f"empty chapter: {speaker.name}/{chapter.name}")
        if not by_speaker[speaker.name]:
            raise ValueError(f"empty speaker: {speaker.name}")
    if not by_speaker:
        raise ValueError(f"empty input directory: {root.name}")
    return by_speaker


def round_robin(by_speaker):
    # Deterministic speaker-balanced order; caps should not consume every clip
    # of the first lexicographic speaker before sampling other speakers.
    queues = deque((speaker, deque(sorted(rows))) for speaker, rows in
                   sorted(by_speaker.items(), key=lambda kv: int(kv[0])))
    while queues:
        speaker, queue = queues.popleft()
        ident, chapter, file = queue.popleft()
        yield speaker, chapter, ident, file
        if queue:
            queues.append((speaker, queue))


def convert(ffmpeg, source, output):
    # Explicit file/pipe-only protocols and local path prevent remote decoding.
    # Decode just past the limit so overlong recordings are never silently cut
    # into valid <=35-s samples. A native error aborts rather than guessing.
    cmd = [str(ffmpeg), "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file,pipe",
           "-f", "flac", "-i", str(source), "-map", "0:a:0", "-map_metadata", "-1",
           "-threads", "1", "-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le", "-t", "35.1",
           "-n", str(output)]
    cp = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    if cp.returncode:
        raise RuntimeError(f"ffmpeg conversion failed for {source.name}: {cp.stderr.decode(errors='replace').strip()}")
    with wave.open(str(output), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (RATE, 1, 2, "NONE"):
            raise RuntimeError("ffmpeg did not produce expected 16 kHz mono PCM16")
        count = wav.getnframes()
        if count <= 0 or count > MAX_SECONDS * RATE:
            return None
        raw = wav.readframes(count)
        if len(raw) != count * 2:
            raise RuntimeError("truncated converted WAV")
    return count, hashlib.sha256(raw).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    tmp.rename(path)


def prepare(args):
    train_name, val_name, corpus_url, corpus_attribution = CORPORA[args.corpus]
    splits = [("train", local_dir(args.train_dir, train_name), args.train_archive_sha256, args.max_train),
              ("val", local_dir(args.val_dir, val_name), args.val_archive_sha256, args.max_val)]
    if bool(args.test_dir) != bool(args.test_archive_sha256):
        raise ValueError("test-dir and test-archive-sha256 must be supplied together")
    if args.exclude_test_speakers and not args.test_dir:
        raise ValueError("exclude-test-speakers requires a test split")
    if args.test_dir:
        splits.append(("test", local_dir(args.test_dir, "test-clean"), args.test_archive_sha256, args.max_test))
    if len({archive for _, _, archive, _ in splits}) != len(splits):
        raise ValueError("split archive hashes must differ")
    if not args.rights_attestation.strip():
        raise ValueError("explicit rights/attribution attestation required")
    speakers = {}
    discovered = []
    for split, root, archive, cap in splits:
        rows = discover(root)
        for speaker in rows:
            if speaker in speakers:
                raise ValueError(f"{speakers[speaker]}/{split} speaker leakage: {speaker}")
            speakers[speaker] = split
        if split == "test":
            # Readers already used to debug or tune an earlier model. Require each
            # to exist so that a typo cannot silently leave a used reader in place.
            for speaker in args.exclude_test_speakers:
                if rows.pop(speaker, None) is None:
                    raise ValueError(f"excluded test speaker not found: {speaker}")
            if not rows:
                raise ValueError("every test speaker was excluded")
        discovered.append((split, rows, archive, cap))
    ffmpeg = args.ffmpeg.resolve(strict=True)
    if not ffmpeg.is_file() or not os.access(ffmpeg, os.X_OK):
        raise ValueError("--ffmpeg must identify an executable local file")
    ffmpeg_sha = sha256(ffmpeg)
    output = args.output.resolve()
    if any(output == root or root in output.parents for _, root, _, _ in splits):
        raise ValueError("output must be separate from source trees")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / "clips").mkdir(mode=0o700)
    samples, excluded = [], []
    record = dict(schema_version=1, teacher_sha256=args.teacher_sha256, samples=samples, excluded=excluded,
                  preparation={"corpus": args.corpus, "source": corpus_url, "license": "CC-BY-4.0",
                               "attribution": corpus_attribution,
                               "license_url": LICENSE, "archive_hash_basis": "operator-attested unpacked source archives",
                               "train_archive_sha256": args.train_archive_sha256,
                               "val_archive_sha256": args.val_archive_sha256,
                               "rights_attestation": args.rights_attestation, "ffmpeg_sha256": ffmpeg_sha,
                               "selection": "ascending numeric speaker round-robin, lexicographic utterance within speaker",
                               "max_train": args.max_train, "max_val": args.max_val,
                               "conversion": "FLAC to mono 16000 Hz PCM16 WAV; metadata removed; max 35 s; no text reused"})
    if args.test_dir:
        record["preparation"].update(test_source=TEST_URL, test_archive_sha256=args.test_archive_sha256,
                                     max_test=args.max_test,
                                     excluded_test_speakers=args.exclude_test_speakers)
    source_hashes, audio_hashes, pcm_hashes = set(), set(), set()
    try:
        for split, rows, archive, cap in discovered:
            # Cap attempted conversions, not only successful ones, so runtime
            # remains bounded even if every clip is invalid or too long.
            for i, (speaker, chapter, ident, file) in enumerate(round_robin(rows)):
                if i >= cap:
                    break
                original = sha256(file)
                if original in source_hashes:
                    raise ValueError("duplicate source FLAC digest")
                source_hashes.add(original)
                relative = f"clips/{ident}.wav"
                dest = output / relative
                info = convert(ffmpeg, file, dest)
                if sha256(file) != original:
                    raise RuntimeError("source FLAC changed during conversion")
                source_url = TEST_URL if split == "test" else corpus_url
                attribution = TEST_ATTRIBUTION if split == "test" else corpus_attribution
                provenance = (f"{source_url}; {file.parent.parent.parent.name}/{speaker}/{chapter}/{file.name}; "
                              f"operator-attested archive SHA256={archive}; original FLAC SHA256={original}")
                row = dict(id=ident, split=split, group=f"librispeech-speaker-{speaker}",
                           speaker_id=speaker, chapter_id=chapter, source=provenance,
                           source_archive_sha256=archive, source_flac_sha256=original,
                           license="CC-BY-4.0",
                           rights=f"{attribution} {LICENSE}; converted to PCM16 WAV; curator attestation: {args.rights_attestation}",
                           language="en", mode="verbatim")
                if info is None:
                    dest.unlink()
                    excluded.append(dict(row, reason="empty_or_over_35_seconds"))
                    continue
                count, pcm_sha = info
                audio_sha = sha256(dest)
                if audio_sha in audio_hashes or pcm_sha in pcm_hashes:
                    raise ValueError("duplicate converted WAV or PCM digest")
                audio_hashes.add(audio_sha)
                pcm_hashes.add(pcm_sha)
                samples.append(dict(row, path=relative, audio_sha256=audio_sha, audio_samples=count))
        if {row["split"] for row in samples} != {split for split, _, _, _ in splits}:
            raise ValueError("every requested split must retain at least one prepared clip")
        if sha256(ffmpeg) != ffmpeg_sha:
            raise RuntimeError("ffmpeg changed during conversion")
        write_json(output / "audio.json", record)
    except (OSError, ValueError, RuntimeError, wave.Error, EOFError, subprocess.SubprocessError) as error:
        write_json(output / "incomplete.json", dict(record, complete=False, error=str(error)))
        raise
    print(f"wrote {len(samples)} clips, excluded {len(excluded)}: {output / 'audio.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=CORPORA, default="mini",
                        help="mini: train-clean-5/dev-clean-2; librispeech-100: train-clean-100/dev-clean")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--train-archive-sha256", type=digest_arg, required=True)
    parser.add_argument("--val-archive-sha256", type=digest_arg, required=True)
    parser.add_argument("--teacher-sha256", type=digest_arg, required=True)
    parser.add_argument("--rights-attestation", required=True, help="document source/rights review and commitment to retain attribution")
    parser.add_argument("--ffmpeg", type=Path, required=True, help="path to an installed local ffmpeg binary")
    parser.add_argument("--output", type=Path, required=True, help="fresh private directory")
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--max-val", type=int, default=500)
    parser.add_argument("--test-dir", type=Path, help="optional unpacked full LibriSpeech test-clean tree")
    parser.add_argument("--test-archive-sha256", type=digest_arg)
    parser.add_argument("--max-test", type=int, default=100)
    parser.add_argument("--exclude-test-speakers", type=speakers_arg, default=[],
                        help="comma-separated test readers already used by an earlier evaluation")
    args = parser.parse_args(argv)
    if not 1 <= args.max_train <= 10000 or not 1 <= args.max_val <= 2000 or not 1 <= args.max_test <= 2000:
        parser.error("max-train must be 1..10000, max-val 1..2000")
    try:
        prepare(args)
    except (OSError, ValueError, RuntimeError, wave.Error, EOFError, subprocess.SubprocessError) as error:
        print(f"prepare_cohere_minilibrispeech: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
