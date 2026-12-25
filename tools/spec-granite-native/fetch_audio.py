#!/usr/bin/env python3
"""Acquire two deterministic short FLEURS test clips with attribution/pins."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import wave

from qualify import FLEURS_REV, check_info, sha


def pcm16_wav(raw):
    """Mono 16 kHz PCM16 WAV of 1 to 15 s from PCM16 or float32 WAV bytes, else None."""
    import numpy as np
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    fmt = data = None
    at = 12
    while at + 8 <= len(raw):
        size = struct.unpack_from("<I", raw, at + 4)[0]
        chunk = raw[at + 8:at + 8 + size]
        if len(chunk) != size:
            return None
        if raw[at:at + 4] == b"fmt " and size >= 16:
            fmt = struct.unpack_from("<HHIIHH", chunk)
        elif raw[at:at + 4] == b"data":
            data = chunk
        at += 8 + size + size % 2
    if fmt is None or data is None:
        return None
    kind, channels, rate, _, align, bits = fmt
    if (channels, rate) != (1, 16000) or (kind, align, bits) not in ((1, 2, 16), (3, 4, 32)):
        return None
    if len(data) % align or not 16000 <= len(data) // align <= 15 * 16000:
        return None
    if kind == 3:
        samples = np.frombuffer(data, "<f4")
        if not np.isfinite(samples).all():
            return None
        data = np.clip(np.rint(samples * 32768.0), -32768, 32767).astype("<i2").tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(data)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from datasets import Audio, load_dataset
    from huggingface_hub import dataset_info
    repo = "google/fleurs"
    info = dataset_info(repo, revision=FLEURS_REV)
    revision = check_info(info, "cc-by-4.0", FLEURS_REV)
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {"repo": repo, "revision": revision, "license": "cc-by-4.0", "clips": {}}
    for lang, config in (("en", "en_us"), ("de", "de_de")):
        data = load_dataset(repo, config, split="test", revision=revision, streaming=True)
        for i, row in enumerate(data.cast_column("audio", Audio(decode=False)).take(16)):
            raw = row["audio"]["bytes"]
            converted = pcm16_wav(raw) if raw else None
            if converted is None:
                continue
            path = args.output / f"{lang}.wav"
            path.write_bytes(converted)
            receipt["clips"][lang] = {"config": config, "split": "test", "row": i,
                                      "id": str(row["id"]), "sha256": sha(path),
                                      "source_sha256": hashlib.sha256(raw).hexdigest(),
                                      "changes": "stored as PCM16"}
            break
        if lang not in receipt["clips"]:
            raise RuntimeError(f"no suitable {config} clip")
    (args.output / "audio.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
