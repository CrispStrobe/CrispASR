#!/usr/bin/env python3
"""Materialize one pinned FLEURS Japanese development speech parity fixture.

FLEURS is CC BY 4.0, Google, https://huggingface.co/datasets/google/fleurs.
Not the #813 reporter corpus; no independent word timing labels are implied.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile

from huggingface_hub import hf_hub_download

REPO = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
TSV_BLOB = "0bba0bbe0a5189b9c6c6db327f380c42f869a727"
FILENAME = "11052728666022746352.wav"
TRANSCRIPT = "自然主義者や哲学者たちは、古典書、特にラテン語で書かれた聖書に注目していました。"
UNITS = ["自然主義者", "や", "哲学者", "たち", "は、", "古典書、", "特に", "ラテン語", "で",
         "書かれた", "聖書", "に", "注目", "していました。"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    tsv = Path(hf_hub_download(REPO, "data/ja_jp/dev.tsv", repo_type="dataset", revision=REVISION))
    raw = tsv.read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != TSV_BLOB:
        raise ValueError("pinned Japanese TSV mismatch")
    with tsv.open(encoding="utf-8") as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if r[1] == FILENAME]
    if len(rows) != 1 or rows[0][2] != TRANSCRIPT or "".join(UNITS) != TRANSCRIPT:
        raise ValueError("Japanese transcript mismatch")
    archive = hf_hub_download(REPO, "data/ja_jp/audio/dev.tar.gz", repo_type="dataset", revision=REVISION)
    with tarfile.open(archive, "r:gz") as tar:
        matches = [m for m in tar if m.isfile() and Path(m.name).name == FILENAME]
        if len(matches) != 1 or not 0 < matches[0].size < 4 * 1024 * 1024:
            raise ValueError("expected one bounded Japanese audio member")
        stream = tar.extractfile(matches[0])
        if stream is None:
            raise ValueError("Japanese audio member not readable")
        audio = stream.read()
    wav = args.output_dir / "audio.wav"
    wav.write_bytes(audio)
    (args.output_dir / "units.json").write_text(json.dumps(UNITS, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output_dir / "provenance.json").write_text(json.dumps({
        "dataset": REPO, "revision": REVISION, "license": "CC-BY-4.0", "split": "dev", "config": "ja_jp",
        "source_file": FILENAME, "tsv_git_blob": TSV_BLOB, "transcript": TRANSCRIPT,
        "audio_sha256": hashlib.sha256(audio).hexdigest(), "units": UNITS,
        "scope": "Japanese speech implementation parity fixture, not subtitle accuracy evaluation"},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
