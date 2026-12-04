#!/usr/bin/env python3
"""Compare bounded Parler fixture settings with the same qualified Linux CLI."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests" / "regression"))
from run_one import tts_roundtrip_for

NAME = "parler-tts-mini-v1.1"
SOURCE = "62907112190abb196642485717f9e8d142f807e8"
RUN = "47406178268"
ASSET = "crispasr-linux-x86_64"
ARCHIVE_SHA256 = "d4983d2110fda6cce5ceaef8b503a65bc6d83458a7c184e45ddf4edeb87d586e"


def main() -> int:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The pinned candidate package requires Linux x86-64")

    out = Path(os.environ["HEAVY_OUT"])
    scratch = Path(os.environ["HEAVY_SCRATCH"]) / "parler-fixture-compare"
    scratch.mkdir(parents=True, exist_ok=True)
    metadata = subprocess.check_output(
        ["gh", "run", "view", RUN, "--repo", "CrispStrobe/CrispASR", "--json", "headSha"],
        text=True,
    )
    if json.loads(metadata)["headSha"] != SOURCE:
        raise RuntimeError("Linux package workflow source mismatch")
    subprocess.run(
        ["gh", "run", "download", RUN, "--repo", "CrispStrobe/CrispASR", "-n", ASSET, "-D", str(scratch)],
        check=True,
    )
    archive = scratch / f"{ASSET}.tar.gz"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise RuntimeError("Linux package digest mismatch")
    with tarfile.open(archive, "r:gz") as payload:
        payload.extractall(scratch, filter="data")
    cli = scratch / ASSET / "crispasr"
    subprocess.run([str(cli), "--version"], check=True)

    original = json.loads((REPO / "tests" / "regression" / "manifest.json").read_text())
    phrase = next(entry["tts_phrase"] for entry in original["tts_backends"] if entry["name"] == NAME)
    overrides = [
        ("original", phrase, []),
        ("punctuated", phrase + ".", []),
        ("moderate-temperature", phrase, ["--temperature", "0.7"]),
    ]
    results = []
    os.environ["REGRESSION_KEEP_TTS_WAV"] = "1"
    for label, text, args in overrides:
        manifest = deepcopy(original)
        entry = next(item for item in manifest["tts_backends"] if item["name"] == NAME)
        entry.update(tts_phrase=text, tts_extra_args=args)
        directory = scratch / label
        directory.mkdir(exist_ok=True)
        os.environ["REGRESSION_DIAGNOSTICS_DIR"] = str(out / label)
        print(f"\n--- {label} ---", flush=True)
        start = time.monotonic()
        try:
            passed = tts_roundtrip_for(NAME, manifest, directory, cli) == 0
        except SystemExit as error:
            print(f"{label} exited with status {error.code}", flush=True)
            passed = False
        results.append({
            "label": label,
            "phrase": text,
            "tts_args": args,
            "wer_max": entry["wer_max"],
            "passed": passed,
            "seconds": round(time.monotonic() - start, 2),
        })
        (out / "comparison.json").write_text(json.dumps({
            "source": SOURCE, "archive_sha256": ARCHIVE_SHA256, "results": results,
        }, indent=2) + "\n")

    if not any(row["passed"] for row in results if row["label"] != "original"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
