#!/usr/bin/env python3
"""Pin independent, licensed test references for Cohere SPEC-10 (local only).

Reads the published LibriSpeech test-clean archive or the pinned MLS German
test transcript file. Never supplies text to the teacher or trainer. Before
extraction completes, writes a private reserve; only a complete, matching
feature manifest can produce the eligible WER reference mapping.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

from cohere_spec_extract import (
    MAX_MANIFEST, check_pin, load_input, local_file, read_json, require_hash, sha256,
)
from benchmark_cohere_spec_decode import words
from prepare_cohere_minilibrispeech import TEST_ATTRIBUTION, TEST_URL, LICENSE, write_json
from prepare_cohere_mls_de import ATTRIBUTION as MLS_ATTRIBUTION, REVISION, ROOT, SHARDS, load_shards

LIBRI_TEST_SHA = "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"
MLS_TEST_SHA = "767437e5873ab8403a7b89ee1e44443964c3688234d4145b6542471e7f58c628"
MLS_TEST_BYTES = 813045
MLS_TRANSCRIPTS = ROOT + "/test/transcripts.txt"
EN_ID = re.compile(r"([1-9][0-9]{0,9})-([1-9][0-9]{0,9})-([0-9]{4})")
DE_ID = re.compile(r"([1-9][0-9]{0,9})_([1-9][0-9]{0,9})_([0-9]{6})")
EXCLUSIONS = {"no_eos_before_generation_limit", "empty_teacher_target",
              "forbidden_teacher_target", "ctc_infeasible_at_2x_upsampling"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_transcripts(raw, separator, pattern):
    """Reject duplicate or malformed keys, including unused corpus rows."""
    out = {}
    for line in raw.decode("utf-8").splitlines():
        ident, sep, text = line.partition(separator)
        require(sep and pattern.fullmatch(ident) and words(text), "malformed transcript record")
        require(ident not in out, "duplicate transcript ID")
        out[ident] = text.strip()
    return out


def libri_references(source, rows):
    pending_text, pending_audio = {}, {}
    for row in rows:
        ident = row["id"]
        match = EN_ID.fullmatch(ident)
        require(match and row.get("speaker_id") == match[1] and row.get("chapter_id") == match[2]
                and row.get("group") == f"librispeech-speaker-{match[1]}",
                "invalid LibriSpeech test ID or speaker/chapter")
        require(row.get("source_archive_sha256") == LIBRI_TEST_SHA,
                "LibriSpeech test archive pin mismatch")
        chapter = f"LibriSpeech/test-clean/{match[1]}/{match[2]}"
        relative = f"{chapter}/{ident}.flac"
        expected = (f"{TEST_URL}; test-clean/{match[1]}/{match[2]}/{ident}.flac; "
                    f"operator-attested archive SHA256={LIBRI_TEST_SHA}; "
                    f"original FLAC SHA256={require_hash(row.get('source_flac_sha256'), 'FLAC')}")
        require(row["source"] == expected, "LibriSpeech test source provenance mismatch")
        pending_audio[relative] = row["source_flac_sha256"]
        pending_text.setdefault(f"{chapter}/{match[1]}-{match[2]}.trans.txt", set()).add(ident)
    wanted = set(pending_audio) | set(pending_text)
    seen, texts = set(), {}
    # Do not unpack the archive or import any other text. Verify the selected
    # original FLAC bytes against the exact manifest before taking references.
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            if member.name not in wanted:
                continue
            require(member.name not in seen and member.isfile(), "duplicate or invalid test archive member")
            seen.add(member.name)
            limit = 64 * 1024 * 1024 if member.name in pending_audio else 8 * 1024 * 1024
            require(0 < member.size <= limit, "oversized or empty test archive member")
            stream = archive.extractfile(member)
            require(stream is not None, "cannot read test archive member")
            with stream:
                raw = stream.read(member.size + 1)
            require(len(raw) == member.size, "truncated test archive member")
            if member.name in pending_audio:
                require(hashlib.sha256(raw).hexdigest() == pending_audio[member.name],
                        "original test FLAC digest mismatch")
            else:
                found = parse_transcripts(raw, " ", EN_ID)
                for ident in pending_text[member.name]:
                    require(ident in found, "missing LibriSpeech test transcript")
                    texts[ident] = found[ident]
    require(seen == wanted, "missing selected LibriSpeech transcript or FLAC member")
    return texts


def mls_test_pins():
    pins = {}
    for entries in (SHARDS, load_shards(Path(__file__).with_name("cohere_mls_de_shards_large.json"))):
        for split, name, _, digest in entries:
            if split == "test":
                require(pins.setdefault(name, digest) == digest, "inconsistent MLS test archive pins")
    return pins


def mls_references(source, rows):
    require(source.stat().st_size == MLS_TEST_BYTES, "MLS test transcript size mismatch")
    found = parse_transcripts(source.read_bytes(), "\t", DE_ID)
    pins = mls_test_pins()
    texts = {}
    for row in rows:
        ident = row["id"]
        match = DE_ID.fullmatch(ident)
        require(match and row.get("speaker_id") == match[1] and row.get("book_id") == match[2]
                and row.get("source_split") == "test" and row.get("group") == f"mls-speaker-{match[1]}",
                "invalid MLS test ID or speaker/book")
        expected = re.fullmatch(re.escape(ROOT) + r"/test/audio/("
                                + re.escape(match[1] + "_" + match[2])
                                + r"_[0-9]{3}\.tar\.gz)#" + re.escape(ident) + r"\.flac", row["source"])
        require(expected and pins.get(expected[1]) == row.get("source_archive_sha256")
                and expected[1] in pins, "MLS test archive provenance mismatch")
        require_hash(row.get("source_flac_sha256"), "FLAC")
        require(ident in found, "missing MLS test transcript")
        texts[ident] = found[ident]
    return texts


def eligible_test(features, audio_sha, teacher_sha, language, rows):
    """Match the exact test partition, including every explicit exclusion."""
    from cohere_spec_draft import manifest_dataset

    require(features.stat().st_size <= MAX_MANIFEST, "oversized feature manifest")
    feature_sha = sha256(features)
    metadata = read_json(features)
    require(isinstance(metadata, dict) and metadata.get("complete") is True and metadata.get("audio_manifest_sha256") == audio_sha,
            "incomplete or mismatched feature/audio manifest")
    dataset = manifest_dataset(features, validate_arrays=False)
    require(dataset.sha256 == feature_sha and dataset.teacher_sha256 == teacher_sha
            and dataset.language == language, "feature teacher/language mismatch")
    reserved = {row["id"]: (row, path, pcm) for row, path, pcm in rows if row["split"] == "test"}
    result, seen, excluded = set(), set(), []
    for key in ("samples", "excluded"):
        records = metadata.get(key, [])
        require(isinstance(records, list), "invalid feature records")
        for record in records:
            require(isinstance(record, dict), "invalid feature record")
            if record.get("split") != "test":
                require(record.get("id") not in reserved, "reserved ID escaped the test split")
                continue
            ident = record.get("id")
            require(ident in reserved and ident not in seen, "duplicate or unexpected test feature record")
            seen.add(ident)
            row, _, pcm = reserved[ident]
            require(all(record.get(k) == row[k] for k in
                        ("audio_sha256", "group", "license", "source", "rights", "language", "mode")),
                    "test feature provenance differs from original audio")
            if key == "samples":
                require(record.get("pcm_sha256") == pcm, "test feature PCM digest mismatch")
                result.add(ident)
            else:
                require(record.get("reason") in EXCLUSIONS, "invalid test exclusion reason")
                excluded.append({"id": ident, "reason": record["reason"]})
    require(seen == reserved.keys() and result, "incomplete or empty eligible test partition")
    check_pin(features, feature_sha, "feature manifest")
    return result, excluded, feature_sha


def prepare(args):
    audio = local_file(args.audio_manifest)
    source = local_file(args.source)
    require(audio.stat().st_size <= MAX_MANIFEST, "oversized audio manifest")
    audio_sha = sha256(audio)
    meta = read_json(audio)
    require(isinstance(meta, dict), "invalid audio manifest")
    teacher_sha = require_hash(meta.get("teacher_sha256"), "teacher")
    _, rows = load_input(audio, teacher_sha, args.language)
    test = [row for row, _, _ in rows if row["split"] == "test"]
    require(test and all(row["license"] == "CC-BY-4.0" for row in test),
            "no CC BY 4.0 reserved test split")
    require(len({Path(row["path"]).stem for row in test}) == len(test), "duplicate test WAV stem")
    digest = LIBRI_TEST_SHA if args.language == "en" else MLS_TEST_SHA
    check_pin(source, digest, "published test reference source")
    texts = (libri_references if args.language == "en" else mls_references)(source, test)
    check_pin(source, digest, "published test reference source after reading")
    require(set(texts) == {row["id"] for row in test}, "reference/test ID mismatch")
    feature_sha = None
    excluded = []
    eligible = set(texts)
    if args.features:
        eligible, excluded, feature_sha = eligible_test(local_file(args.features), audio_sha,
                                                       teacher_sha, args.language, rows)
    check_pin(audio, audio_sha, "audio manifest")
    refs = {Path(row["path"]).stem: texts[row["id"]] for row in test if row["id"] in eligible}
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    destination = args.output / ("references.json" if args.features else "reserve.json")
    # Reserve is deliberately not in the benchmark's plain mapping format.
    write_json(destination, refs if args.features else {"ready_for_wer": False, "references": refs})
    receipt = dict(schema_version=1, ready_for_wer=bool(args.features), language=args.language,
                   teacher_sha256=teacher_sha, audio_manifest_sha256=audio_sha,
                   feature_manifest_sha256=feature_sha, source_sha256=digest,
                   source=TEST_URL if args.language == "en" else MLS_TRANSCRIPTS,
                   source_revision=None if args.language == "en" else REVISION,
                   license="CC-BY-4.0", license_url=LICENSE,
                   attribution=TEST_ATTRIBUTION if args.language == "en" else MLS_ATTRIBUTION,
                   reserved_test=len(test), selected_test=len(refs), excluded=excluded,
                   reference_file=destination.name, reference_sha256=sha256(destination),
                   normalization="published corpus text; normalized by the native benchmark's words()",
                   purpose="held-out scoring only; not teacher labels or checkpoint selection")
    write_json(args.output / "receipt.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("ready_for_wer", "reserved_test", "selected_test",
                                             "source_sha256", "reference_sha256")}, sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="local pinned test-clean.tar.gz or MLS test/transcripts.txt")
    parser.add_argument("--language", choices=("en", "de"), required=True)
    parser.add_argument("--features", type=Path, help="completed matching feature manifest; omit to reserve only")
    parser.add_argument("--output", type=Path, required=True)
    try:
        prepare(parser.parse_args(argv))
    except (OSError, RuntimeError, ValueError, tarfile.TarError, EOFError) as exc:
        print(f"prepare_cohere_spec_references: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
