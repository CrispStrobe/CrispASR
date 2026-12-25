#!/usr/bin/env python3
"""What does checking a speculative draft cost on this GPU, against one decoder step?

Self-contained: clones CrispASR, builds one benchmark program with CUDA, downloads the public
Nano Q8_0 model, runs it on samples/jfk.wav and prints a table and one JSON line. It needs no
account, token or upload. --cpu rehearses the same steps without a GPU.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = "https://github.com/CrispStrobe/CrispASR.git"
REF = "claude/wizardly-goldberg-0vwdzn"
MODEL = ("https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF/resolve/"
         "9a191d6b52e9f34aeb69411cb801c0ec4931f857/cohere-transcribe-2-nano-q8_0.gguf")
SHA256 = "190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037"


def sh(*command, **kwargs):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(c) for c in command], check=True, **kwargs)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch_model(path):
    if path.exists() and digest(path) == SHA256:
        return
    print(f"downloading {MODEL}", flush=True)
    part = path.with_suffix(".part")
    with urllib.request.urlopen(MODEL, timeout=60) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if digest(part) != SHA256:
        raise SystemExit("the downloaded model has the wrong SHA-256")
    part.rename(path)


def gpu_info():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("no NVIDIA GPU here. In Colab: Runtime > Change runtime type > T4 GPU") from None
    name, cap, memory, driver = [x.strip() for x in out.splitlines()[0].split(",")]
    return {"gpu": name, "compute_cap": cap, "memory_mib": int(memory), "driver": driver}


def report(rows):
    clip = next(r for r in rows if r["kind"] == "clip")
    share = clip["greedy_decode_ms"] / (clip["greedy_decode_ms"] + clip["encoder_ms"])
    print(f"\n{clip['backend']}: {clip['audio_s']} s of audio, {clip['tokens']} tokens. Encoder "
          f"{clip['encoder_ms']:.1f} ms, decoding {clip['greedy_decode_ms']:.1f} ms ({share:.0%} of both)")
    one = {r["batch"]: r["ms"] for r in rows if r["kind"] == "verify" and r.get("rows") == 1 and "ms" in r}
    print("\nclips  tokens checked  ms per pass  cost in decoder steps  same tokens as greedy")
    for r in rows:
        if "error" in r:
            print(f"{r['batch']:5}  stopped: {r['error']}")
        elif r["kind"] == "verify":
            print(f"{r['batch']:5}  {r['rows']:14}  {r['ms']:11.2f}  {r['ms'] / one[r['batch']]:21.2f}  "
                  f"{r['agree']}/{r['checked']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("/content" if Path("/content").is_dir() else ".") / "verify-cost")
    p.add_argument("--ref", default=REF)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--batches", default="1,8,32,64")
    p.add_argument("--rows", default="1,5,9,17")
    p.add_argument("--reps", type=int, default=15)
    a = p.parse_args()
    began = time.time()
    info = {"gpu": None} if a.cpu else gpu_info()
    print(json.dumps(info), flush=True)
    a.work.mkdir(parents=True, exist_ok=True)
    work = a.work.resolve()
    src, build, model = work / "CrispASR", work / ("build-cpu" if a.cpu else "build"), work / "nano-q8_0.gguf"
    if not src.exists():
        sh("git", "clone", "--depth", "1", "-b", a.ref, REPO, src)
        sh("git", "submodule", "update", "--init", "--recursive", "--depth", "1", cwd=src)
    info["source"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True,
                                    check=True).stdout.strip()
    if not shutil.which("ninja") or not shutil.which("cmake"):
        sh(sys.executable, "-m", "pip", "install", "-q", "ninja", "cmake")
    flags = ["-DGGML_CUDA=OFF"]
    if not a.cpu:
        arch = re.sub(r"\D", "", info["compute_cap"])  # this GPU only: a fraction of the build time
        flags = ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
    sh("cmake", "-S", src, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCRISPASR_BUILD_TESTS=ON",
       "-DCRISPASR_BUILD_SERVER=OFF", *flags, stdout=subprocess.DEVNULL)
    sh("cmake", "--build", build, "--target", "cohere-v2-verify-bench", "-j", os.cpu_count())
    info["build_s"] = round(time.time() - began)
    fetch_model(model)
    threads = str(min(8, os.cpu_count()))
    run = subprocess.run([str(build / "bin" / "cohere-v2-verify-bench"), str(model), str(src / "samples" / "jfk.wav"),
                          "cpu" if a.cpu else "gpu", threads, str(a.reps), a.batches, a.rows],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rows = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    if any(r["kind"] == "clip" for r in rows):
        report(rows)
    if run.returncode or not rows:
        print(run.stderr[-3000:], file=sys.stderr)
    print("\nPlease send back this line:\n" + json.dumps({**info, "exit": run.returncode, "rows": rows},
                                                      separators=(",", ":")))
    raise SystemExit(run.returncode)


if __name__ == "__main__":
    main()
