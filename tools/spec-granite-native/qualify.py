#!/usr/bin/env python3
"""Compare resident native Granite TurboCTC with its pinned official reference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import time
import wave

IBM = "ibm-granite/granite-speech-5.0-470m-turboctc"
IBM_REV = "1dd23f46f6d4e6eae2531982ba2e33220086dd97"
GGUF = "vladers/granite-speech-5.0-470m-turboctc-GGUF"
GGUF_REV = "88845afaa7beadca4b9ec545df0dd7332349ab88"
FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
GGUF_FILE = "granite-speech-5.0-470m-turboctc-Q8_0.gguf"
RUNTIME_REV = "fcdf11ce393741db1bf7a84c9d3b6d74c6684866"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_info(info, license_, revision=None):
    if (getattr(info.card_data, "license", None) not in (license_, [license_])
            or not re.fullmatch(r"[a-f0-9]{40}", info.sha or "")
            or (revision and info.sha != revision)):
        raise ValueError(f"{info.id}: unverified licence or revision")
    return info.sha


def verified_file(info, filename, root):
    from huggingface_hub import hf_hub_download

    sibling = next(x for x in info.siblings if x.rfilename == filename)
    lfs = sibling.lfs
    expected = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    if not expected or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError(f"missing LFS digest: {filename}")
    path = Path(hf_hub_download(info.id, filename, revision=info.sha, local_dir=root))
    if sha(path) != expected:
        raise ValueError(f"wrong weight bytes: {filename}")
    return path, expected


def acquire(root):
    from huggingface_hub import hf_hub_download, model_info

    original = model_info(IBM, revision=IBM_REV, files_metadata=True)
    check_info(original, "apache-2.0", IBM_REV)
    conversion = model_info(GGUF, revision=GGUF_REV, files_metadata=True)
    conversion_rev = check_info(conversion, "apache-2.0", GGUF_REV)
    card = Path(hf_hub_download(GGUF, "README.md", revision=conversion_rev)).read_text()
    if IBM not in card or IBM_REV not in card:
        raise ValueError("conversion does not identify the multilingual source revision")
    model_path, model_sha = verified_file(conversion, GGUF_FILE, root / "gguf")
    reference = root / "reference"
    _, weights_sha = verified_file(original, "model.safetensors", reference)
    ref_files = {"model.safetensors": weights_sha}
    for name in ("config.json", "generation_config.json", "processor_config.json",
                 "tokenizer.json", "tokenizer_config.json"):
        path = hf_hub_download(IBM, name, revision=IBM_REV, local_dir=reference)
        ref_files[name] = sha(path)
    return model_path, reference, {"native": {"repo": GGUF, "revision": conversion_rev,
                                             "sha256": model_sha, "license": "apache-2.0"},
                                   "reference": {"repo": IBM, "revision": IBM_REV,
                                                 "files": ref_files, "license": "apache-2.0"}}


def pcm(path):
    import numpy as np
    with wave.open(str(path), "rb") as stream:
        if ((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getcomptype())
                != (1, 2, 16000, "NONE") or not 1 <= stream.getnframes() <= 35 * 16000):
            raise ValueError("expected short 16kHz mono PCM16 WAV")
        n = stream.getnframes()
        data = stream.readframes(n)
        if len(data) != n * 2:
            raise ValueError("truncated WAV")
    return np.frombuffer(data, dtype="<i2").astype("<f4") / 32768


def parse_native(stdout, clips, repeats):
    rows = {}
    for line in stdout.splitlines():
        if not line.startswith("SPEC_GRANITE\t"):
            continue
        _, i, rep, timing, raw = line.split("\t")
        key = (int(i), int(rep))
        ms = float(timing)
        text = bytes.fromhex(raw).decode("utf-8", errors="strict")
        if (key in rows or not 0 <= key[0] < clips or not 0 <= key[1] < repeats
                or ms < 0 or not math.isfinite(ms) or "\0" in text):
            raise ValueError("invalid native result record")
        rows[key] = {"ms": ms, "text": text}
    if len(rows) != clips * repeats:
        raise ValueError("missing native result records")
    return rows


def compare(native, reference):
    # Outer whitespace removal only: no punctuation/case/diacritic normalization.
    exact = native.strip() == reference.strip()
    return exact and bool(reference.strip()) and "\0" not in reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--runtime-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio", action="append", nargs=2, required=True, metavar=("LANG", "WAV"))
    parser.add_argument("--clip-receipt", type=Path, help="FLEURS attribution and digest receipt")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if {lang for lang, _ in args.audio} != {"en", "de"} or not 1 <= args.threads <= 64 or not 2 <= args.repeats <= 32:
        parser.error("require EN and DE audio, 1..64 threads, 2..32 repeats")
    checkout = args.runtime_checkout.resolve()
    git = lambda *a: subprocess.check_output(["git", "-C", str(checkout), *a], text=True).strip()
    if git("rev-parse", "HEAD") != RUNTIME_REV or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("unexpected or modified native source checkout")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = {"schema": 1, "runtime_source": RUNTIME_REV, "probe_sha256": sha(args.probe), "complete": False,
              "threads": args.threads, "repeats": args.repeats, "rows": [],
              "runtime_license_sha256": sha(checkout / "LICENSE")}

    def save():
        (root / "report.tmp").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        (root / "report.tmp").replace(root / "report.json")

    save()
    try:
        if args.clip_receipt:
            receipt = json.loads(args.clip_receipt.read_text())
            if (receipt.get("repo") != "google/fleurs" or receipt.get("license") != "cc-by-4.0"
                    or receipt.get("revision") != FLEURS_REV
                    or any(receipt["clips"][lang]["sha256"] != sha(path) for lang, path in args.audio)):
                raise ValueError("invalid input audio receipt")
            report["audio_attribution"] = receipt
        model, reference, pins = acquire(root / "weights")
        report["pins"] = pins
        raw_paths, arrays = [], []
        for i, (lang, path) in enumerate(args.audio):
            array = pcm(path)
            arrays.append(array)
            raw = root / f"clip-{i}.f32le"
            array.astype("<f4").tofile(raw)
            raw_paths.append(raw)
            report["rows"].append({"language": lang, "audio_sha256": sha(path), "pcm_sha256": sha(raw)})
        save()
        proc = subprocess.run([str(args.probe.resolve()), str(model), str(args.threads), str(args.repeats),
                               *map(str, raw_paths)], capture_output=True, timeout=1800)
        (root / "native.stdout").write_bytes(proc.stdout)
        (root / "native.stderr").write_bytes(proc.stderr)
        proc.check_returncode()
        native = parse_native(proc.stdout.decode("utf-8"), len(arrays), args.repeats)
        import torch
        from transformers import AutoModelForCTC, AutoProcessor
        torch.set_num_threads(args.threads)
        processor = AutoProcessor.from_pretrained(reference, local_files_only=True, trust_remote_code=False)
        ref = AutoModelForCTC.from_pretrained(reference, local_files_only=True, trust_remote_code=False,
                                             use_safetensors=True).cpu().eval()
        if processor.feature_extractor.sampling_rate != 16000:
            raise ValueError("unexpected reference sampling rate")
        with torch.inference_mode():
            for i, audio in enumerate(arrays):
                row = report["rows"][i]
                refs = []
                for rep in range(args.repeats):
                    start = time.perf_counter()
                    inputs = processor([audio], sampling_rate=16000, device=ref.device)
                    inputs.to(ref.device, dtype=ref.dtype)
                    texts = processor.batch_decode(ref.generate(**inputs), skip_special_tokens=True)
                    if len(texts) != 1 or not isinstance(texts[0], str):
                        raise ValueError("invalid reference transcript")
                    refs.append({"text": texts[0], "ms": (time.perf_counter() - start) * 1000})
                outputs = [native[i, rep] for rep in range(args.repeats)]
                row.update(reference=refs, native=outputs,
                           exact=all(compare(x["text"], refs[0]["text"]) for x in refs + outputs),
                           reference_median_ms=statistics.median(x["ms"] for x in refs[1:]),
                           native_median_ms=statistics.median(x["ms"] for x in outputs[1:]))
                save()
        if sha(model) != pins["native"]["sha256"] or any(
                sha(reference / name) != digest for name, digest in pins["reference"]["files"].items()):
            raise ValueError("checkpoint altered during qualification")
        if sha(args.probe) != report["probe_sha256"] or any(
                sha(path) != row["audio_sha256"] or sha(raw) != row["pcm_sha256"]
                for (_, path), raw, row in zip(args.audio, raw_paths, report["rows"])):
            raise ValueError("probe or audio altered")
        report["complete"] = True
        report["pass"] = all(row["exact"] for row in report["rows"])
        save()
        return 0 if report["pass"] else 1
    except Exception as exc:
        report["error"] = str(exc)
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
