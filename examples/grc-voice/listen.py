"""Prepare an offline randomized speech comparison. No changes to the production voice."""
import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import subprocess
import tempfile
from urllib.request import Request, urlopen

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from encode import encode
from quality import ANCIENT, MODEL, VOICE, check, native, reference, verify_inputs

# Yokocentaur, Classical Attic reconstructions, CC BY-SA 4.0. See listening.md.
ATTIC = [
    ("ταῖς", "8/81/%CE%A4%CE%B1%E1%BF%96%CF%82_Attic.ogg",
     "a510602b9f490d50e5d26b417b55650e8f5d9ea1578dc02ad5acce80592855e1"),
    ("ἡ", "2/20/%E1%BC%A9_Attic.ogg",
     "eacfaacacce73e2554625ed86d2ccc762b4716374c92e8329ae83f5e2588c9ca"),
    ("τὰ", "3/3a/%CE%A4%E1%BD%B0_Attic.ogg",
     "4a25bff766e7bf22e5312d138c2ea14a1aee79b55a831b77bd0bec3d47b89464"),
]


def prompts(fetch):
    for i, (text, suffix, digest) in enumerate(ATTIC):
        path = Path(f"controls/attic-{i}.ogg")
        if fetch and not path.exists():
            req = Request("https://upload.wikimedia.org/wikipedia/commons/" + suffix,
                          headers={"User-Agent": "CrispASR research/1.0 (https://github.com/CrispStrobe/CrispASR)"})
            with urlopen(req, timeout=30) as reply:
                raw = reply.read(100000)
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"Unexpected reference audio for {text}")
            path.write_bytes(raw)
        check(path, digest)
        yield "attic", str(i), text, path
    for i, text in enumerate(ANCIENT):
        yield "phrases", str(i), text, None
    for key, item in json.loads(Path("controls/manifest.json").read_text()).items():
        yield "modern", key, item["text"], Path("controls") / item["filename"]


def measure(text, source, port):
    # Dump the source tensors first. Reuse identical IDs in the standalone C++ probe.
    stages = {}
    expected = source(text, stages=stages)
    ids = ",".join(map(str, encode(text, VOICE / "vocab.json")))
    result = {}
    with tempfile.TemporaryDirectory() as where:
        stem = Path(where) / "probe"
        subprocess.run(["./grc-probe", "--model", str(MODEL), "--ids", ids,
                        "--output", str(stem) + ".wav", "--dump", str(stem)], check=True)
        for key, values in stages.items():
            probe = np.fromfile(stem.with_suffix("." + key), dtype="<i4" if key == "dur" else "<f4")
            # The upstream mel is channels first, while the probe writes frames first.
            original = np.asarray(values.T if key == "mel" else values).ravel()
            if probe.shape != original.shape or not np.all(np.isfinite(probe + original)):
                raise ValueError(f"Invalid {key} probe")
            if key == "dur" and not np.array_equal(probe, original):
                raise ValueError("Token durations diverged")
            result[key + "_max_abs"] = float(np.max(np.abs(probe - original)))
        if result["mel_max_abs"] > 1e-4:
            raise ValueError("Mel activations diverged")
        raw = np.fromfile(stem.with_suffix(".raw"), dtype="<f4")
    actual = port(text)
    if not np.array_equal(np.clip(raw, -1, 1), actual):
        raise ValueError("Probe and reader disagree")
    peak = float(np.max(np.abs(raw)))
    correlation = float(np.corrcoef(expected, actual)[0, 1])
    if not correlation >= 0.999:
        raise ValueError("Insufficient waveform agreement for this comparison")
    result.update(samples=len(actual), peak=peak, rms=float(np.sqrt(np.mean(actual ** 2))),
                  clipped=int(np.sum(np.abs(raw) > 1)),
                  correlation=correlation)
    # The alternative is a diagnostic only, generated from the same raw C++ samples.
    alternative = raw / max(peak, 1.0)
    return result, {"reader": actual, "headroom": alternative}


def wav(signal, rate):
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
        raise ValueError("Invalid signal")
    samples = resample_poly(signal.astype(np.float64), 16000, rate)
    rms = np.sqrt(np.mean(samples ** 2))
    if rms <= 1e-6:
        raise ValueError("Silent signal")
    # Match the RMS to -23 dBFS where peak headroom permits, without new clipping.
    samples *= min(4.0, 10 ** (-23 / 20) / rms, 0.98 / np.max(np.abs(samples)))
    buffer = io.BytesIO()
    sf.write(buffer, samples, 16000, format="WAV", subtype="PCM_16")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def build(folder, fetch):
    verify_inputs(whisper=False)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    rng = random.SystemRandom()
    baseline = reference()
    port, close = native()
    cases, measurements = [], []
    try:
        for profile, key, text, human in prompts(fetch):
            report, pair = measure(text, baseline, port)
            clips = {name: wav(audio, 24000) for name, audio in pair.items()}
            if human:
                clips["human"] = wav(*sf.read(human, dtype="float32"))
            report.update(profile=profile, id=key)
            measurements.append(report)
            print(profile, key, report["samples"], flush=True)
            cases.append((profile, key, text, clips))
    finally:
        close()
    rng.shuffle(cases)
    public = []
    private = {}
    for profile, key, text, clips in cases:
        order = list(clips)
        rng.shuffle(order)
        public.append(dict(profile=profile, text=text, clips=[clips[name] for name in order]))
        private[str(len(public))] = dict(profile=profile, id=key, order=order)
    payload = json.dumps(public, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    packet = sha256(payload.encode()).hexdigest()
    template = Path(__file__).with_name("review.html").read_text()
    report = template.replace("__PACKET__", packet).replace("__PAYLOAD__", payload)
    (folder / "review.html").write_text(report)
    (folder / "coordinator.json").write_text(json.dumps(dict(packet=packet, cases=private), indent=2))
    (folder / "measurements.json").write_text(json.dumps(measurements, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fetch-attic", action="store_true", help="Download three pinned Commons references")
    args = parser.parse_args()
    build(args.folder, args.fetch_attic)
