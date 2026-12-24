#!/usr/bin/env python3
"""Acquire two deterministic short FLEURS test clips with attribution/pins."""
import argparse
import io
import json
from pathlib import Path
import wave

from qualify import check_info, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from datasets import Audio, load_dataset
    from huggingface_hub import dataset_info
    repo = "google/fleurs"
    info = dataset_info(repo)
    revision = check_info(info, "cc-by-4.0")
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {"repo": repo, "revision": revision, "license": "cc-by-4.0", "clips": {}}
    for lang, config in (("en", "en_us"), ("de", "de_de")):
        data = load_dataset(repo, config, split="test", revision=revision, streaming=True)
        for i, row in enumerate(data.cast_column("audio", Audio(decode=False)).take(16)):
            raw = row["audio"]["bytes"]
            if not raw:
                continue
            try:
                with wave.open(io.BytesIO(raw)) as w:
                    if ((w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype())
                            != (16000, 1, 2, "NONE") or not 16000 <= w.getnframes() <= 15 * 16000):
                        continue
                    if len(w.readframes(w.getnframes())) != 2 * w.getnframes():
                        continue
            except (wave.Error, EOFError):
                continue
            path = args.output / f"{lang}.wav"
            path.write_bytes(raw)
            receipt["clips"][lang] = {"config": config, "split": "test", "row": i,
                                      "id": str(row["id"]), "sha256": sha(path)}
            break
        if lang not in receipt["clips"]:
            raise RuntimeError(f"no suitable {config} clip")
    (args.output / "audio.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
