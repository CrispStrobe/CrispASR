#!/usr/bin/env python3
"""CI-only acquisition of explicit permissive SPEC-08 reference checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import wave
import io

from benchmark_spec_external import sha256

# Default variants already in the CrispASR registry. An unpinned alias is
# resolved once to an immutable Hub commit; every file digest is recorded.
TARGETS = {
    "cohere": ("cstr/cohere-transcribe-2.0-GGUF", "2965d8452a2b9f951439f66bc287ec469a4118af",
               "cohere-transcribe-2-q8_0.gguf", "CohereLabs/cohere-transcribe-2.0", "apache-2.0",
               "4f9e7fa9b5af1f4f993d6984f2218ffa38502a8578dc821f99aecefbea561820"),
    "qwen": ("cstr/qwen3-asr-1.7b-GGUF", "e03b1343bb603f92efe9318381465c080634f4f6",
             "qwen3-asr-1.7b-q4_k.gguf", "Qwen/Qwen3-ASR-1.7B", "apache-2.0", None),
}
PARAKEET = ("cstr/parakeet-tdt-0.6b-v3-GGUF", None, "parakeet-tdt-0.6b-v3-q4_k.gguf",
            "nvidia/parakeet-tdt-0.6b-v3", "cc-by-4.0", None)
GRANITE = "ibm-granite/granite-speech-5.0-470m-turboctc"
FLEURS = "google/fleurs"


def revision(info):
    if not info.sha or not re.fullmatch(r"[a-f0-9]{40}", info.sha):
        raise ValueError("Hub did not resolve an immutable revision")
    return info.sha


def license_is(info, expected):
    # Dataset cards give a list, model cards usually a string. Several licences
    # would leave open which one applies.
    declared = getattr(info.card_data, "license", None)
    if declared not in (expected, [expected]):
        raise ValueError(f"{info.id}: expected declared {expected} licence")


def lfs_digest(sibling):
    value = getattr(sibling, "lfs", None)
    if value is None:
        return None
    return value.get("sha256") if isinstance(value, dict) else value.sha256


def get_gguf(spec, root):
    from huggingface_hub import hf_hub_download, model_info
    repo, rev, filename, upstream, license_, expected = spec
    original = model_info(upstream)
    license_is(original, license_)
    info = model_info(repo, revision=rev, files_metadata=True)
    commit = revision(info)
    if rev is not None and commit != rev:
        raise ValueError("GGUF revision changed")
    sibling = next(x for x in info.siblings if x.rfilename == filename)
    digest = lfs_digest(sibling)
    if not digest or (expected and digest != expected):
        raise ValueError(f"{filename}: missing or mismatched Hub digest")
    file = Path(hf_hub_download(repo, filename, revision=commit, local_dir=root))
    if sha256(file) != digest:
        raise ValueError("GGUF bytes differ from published digest")
    return dict(path=str(file), repo=repo, revision=commit, sha256=digest, upstream=upstream,
                upstream_license=license_, upstream_license_revision=revision(original))


def get_granite(root):
    from huggingface_hub import model_info, snapshot_download
    info = model_info(GRANITE, files_metadata=True)
    license_is(info, "apache-2.0")
    commit = revision(info)
    # No repository Python or pickled weight files. Only native Transformers
    # supported configs, tokenizer, safetensors and attribution.
    patterns = ["*.json", "*.safetensors", "*.model", "*.txt", "README.md", "LICENSE*"]
    path = Path(snapshot_download(GRANITE, revision=commit, local_dir=root, allow_patterns=patterns))
    hashes = {}
    for sibling in info.siblings:
        file = path / sibling.rfilename
        if not file.is_file():
            continue
        digest = sha256(file)
        if file.suffix == ".safetensors" and digest != lfs_digest(sibling):
            raise ValueError("Granite weights differ from published digest")
        hashes[sibling.rfilename] = digest
    if not any(k.endswith(".safetensors") for k in hashes) or "config.json" not in hashes:
        raise ValueError("incomplete Granite reference")
    return dict(path=str(path), repo=GRANITE, revision=commit, upstream_license="apache-2.0", files=hashes)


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


def get_german(root):
    from datasets import Audio, load_dataset
    from huggingface_hub import dataset_info
    info = dataset_info(FLEURS)
    license_is(info, "cc-by-4.0")
    commit = revision(info)
    dataset = load_dataset(FLEURS, "de_de", split="test", revision=commit, streaming=True)
    dataset = dataset.cast_column("audio", Audio(decode=False))
    for index, row in enumerate(dataset.take(16)):
        raw = row["audio"]["bytes"]
        # FLEURS publishes float32 WAV; the native probes read PCM16.
        converted = pcm16_wav(raw) if raw else None
        if converted is None:
            continue
        path = root / "fleurs-de.wav"
        path.write_bytes(converted)
        return dict(path=str(path), repo=FLEURS, revision=commit, license="cc-by-4.0",
                    split="de_de/test", row=index, id=str(row["id"]), sha256=sha256(path),
                    source_sha256=hashlib.sha256(raw).hexdigest(), changes="stored as PCM16")
    raise RuntimeError("no suitable German WAV among first 16 pinned FLEURS rows")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=TARGETS, required=True)
    p.add_argument("--draft", choices=("parakeet", "granite"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pins = dict(schema=1, target=get_gguf(TARGETS[args.target], args.output / "target"),
                draft=get_gguf(PARAKEET, args.output / "draft") if args.draft == "parakeet"
                else get_granite(args.output / "draft"), german=get_german(args.output))
    (args.output / "pins.json").write_text(json.dumps(pins, indent=2) + "\n")


if __name__ == "__main__":
    main()
