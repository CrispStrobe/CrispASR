#!/usr/bin/env python3
"""Haas-ja-v1.5 per-stage timing and decode-path A/B (CPU or CUDA, whichever the box has).

Builds crispasr (CUDA when nvidia-smi sees a GPU), downloads the published
cstr/Haas-ja-v1.5-GGUF Q8_0 and F16 and the pinned reazon_baseball_14s clip,
builds a ~140 s long clip from it (10x, so the 30 s long-form slicing runs),
then for every arm x quant x clip runs the CLI with CRISPASR_PARAKEET_BENCH=1
as a separate process, arms interleaved, REPS rounds. Reports the median mel /
encoder / decode ms (summed over long-form slices) and wall time, and fails if
any arm's transcript differs from the baseline arm's (a fast wrong answer is
not a win).

  python tools/ci-heavy/haas_bench.py [--arms '{"name": {"ENV": "1"}, ...}'] [--reps 3]

The first arm is the baseline. Output: $HEAVY_OUT/haas_bench.json + summary.md.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "heavy-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "heavy-scratch")) / "haas-bench"
OUT.mkdir(parents=True, exist_ok=True)
SCR.mkdir(parents=True, exist_ok=True)

GGUF_REPO = "cstr/Haas-ja-v1.5-GGUF"
FIXTURES = "cstr/crispasr-regression-fixtures"
CLIP = ("70853acda3351e3456f7ed53bd5845a221a6de69", "parakeet-tdt-0.6b-ja/reazon_baseball_14s/audio.wav")
REF_REVISION = "829b210aec470bc69f233b58ed48822a839f0a1b"  # NeMo stage references, both modes (run 51056181211)
BENCH = re.compile(r"parakeet_bench:\s+(\S+)\s+([\d.]+) ms")


def sh(cmd, log, env=None, timeout=7200):
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    return r.returncode, time.time() - t0, Path(log).read_text(errors="replace")


def has_gpu():
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=30).returncode == 0
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default='{"baseline": {}}')
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--quants", default="q8_0,f16")
    args = ap.parse_args()
    arms = json.loads(args.arms)
    gpu = has_gpu()
    info = {"gpu": gpu, "cpu": "", "threads": os.cpu_count()}
    if os.path.exists("/proc/cpuinfo"):
        m = re.search(r"model name\s*:\s*(.+)", open("/proc/cpuinfo").read())
        info["cpu"] = m.group(1) if m else ""
    if gpu:
        info["gpu_name"] = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                                          capture_output=True, text=True).stdout.strip()
    print("haas_bench:", info, flush=True)

    # ---- build ----
    bd = SCR / "build"
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DCRISPASR_BUILD_TESTS=OFF",
             "-DCRISPASR_BUILD_SERVER=OFF"]
    if gpu:
        sys.path.insert(0, str(ROOT / "tools" / "kaggle"))
        import kaggle_harness as kh
        flags += kh.cuda_build_flags(kh.detect_cuda_arch())
    rc, _, txt = sh(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", *flags], OUT / "cmake.log")
    assert rc == 0, txt[-2000:]
    rc, dt, txt = sh(["cmake", "--build", bd, "--target", "crispasr", "crispasr-diff", "-j", "2" if gpu else str(os.cpu_count() or 4)],
                     OUT / "build.log", timeout=10800)
    assert rc == 0, txt[-3000:]
    print(f"haas_bench: build {dt:.0f} s", flush=True)
    cli = bd / "bin" / "crispasr"

    # ---- model + clips ----
    from huggingface_hub import hf_hub_download
    quants = args.quants.split(",")
    models = {q: Path(hf_hub_download(GGUF_REPO, f"haas-ja-v1.5-{q}.gguf", local_dir=SCR / "m")) for q in quants}
    short = Path(hf_hub_download(FIXTURES, CLIP[1], revision=CLIP[0], local_dir=SCR / "fx"))
    long_wav = SCR / "reazon_x10.wav"
    with wave.open(str(short)) as w:
        params, frames = w.getparams(), w.readframes(w.getnframes())
    with wave.open(str(long_wav), "wb") as w:
        w.setparams(params)
        for _ in range(10):
            w.writeframes(frames)
    clips = {"short14s": short, "long140s": long_wav}

    # ---- runs ----
    rows, base_text, failures = {}, {}, []
    for rep in range(args.reps):
        for q in quants:
            for clip, wav in clips.items():
                for arm, aenv in arms.items():
                    tag = f"{arm}-{q}-{clip}-{rep}"
                    txt_stem = SCR / "txt" / tag
                    txt_stem.parent.mkdir(exist_ok=True)
                    env = dict(os.environ, CRISPASR_PARAKEET_BENCH="1", **aenv)
                    cmd = [cli, "--backend", "haas", "-m", models[q], "-f", wav, "-otxt", "-of", txt_stem,
                           "-t", str(os.cpu_count() or 4)]
                    if not gpu:
                        cmd.append("--no-gpu")
                    rc, wall, log = sh(cmd, OUT / f"run-{tag}.log", env=env)
                    out_txt = txt_stem.with_suffix(".txt")
                    text = " ".join(out_txt.read_text().split()) if out_txt.exists() else ""
                    stages = {}
                    for name, ms in BENCH.findall(log):
                        stages[name] = stages.get(name, 0.0) + float(ms)
                    key = f"{q}/{clip}/{arm}"
                    rows.setdefault(key, []).append({"wall_s": wall, **stages})
                    bk = f"{q}/{clip}"
                    base_text.setdefault(bk, text)
                    if rc != 0 or not text:
                        failures.append(f"{key} rep {rep}: rc={rc} empty={not text}")
                    elif text != base_text[bk]:
                        failures.append(f"{key} rep {rep}: transcript differs from the first arm")
                    print(f"{key:40s} rep{rep} wall {wall:6.2f}s {stages}", flush=True)

    # ---- token-level gate: every arm vs the NeMo references, both modes ----
    diffs = {}
    for mode in ("verbatim", "intended"):
        ref = Path(hf_hub_download(FIXTURES, f"haas-ja-v1.5/reazon_baseball_14s/ref-{mode}.gguf", repo_type="dataset",
                                   revision=REF_REVISION, local_dir=SCR / "refs"))
        for q in quants:
            for arm, aenv in arms.items():
                env = dict(os.environ, CRISPASR_HAAS_MODE=mode, **aenv)
                if not gpu:
                    env["CRISPASR_DIFF_USE_GPU"] = "0"
                rc, _, log = sh([bd / "bin" / "crispasr-diff", "haas", models[q], ref, short],
                                OUT / f"diff-{arm}-{q}-{mode}.log", env=env)
                summ = [ln for ln in log.splitlines() if ln.startswith("summary:")]
                fails = [ln[:140] for ln in log.splitlines() if ln.startswith(("[FAIL]", "[ERR"))]
                diffs[f"{q}/{mode}/{arm}"] = {"rc": rc, "summary": summ[-1] if summ else "", "fails": fails}
                if rc != 0 or fails or not summ:
                    failures.append(f"diff {q}/{mode}/{arm}: rc={rc} fails={len(fails)}")
                print(f"DIFF {q}/{mode}/{arm}: rc={rc} {summ[-1] if summ else 'no summary'}", flush=True)

    res = {"info": info, "arms": arms, "median": {}, "failures": failures, "diffs": diffs,
           "transcripts": {k: v for k, v in base_text.items()}}
    for key, rs in rows.items():
        cols = sorted({c for r in rs for c in r})
        res["median"][key] = {c: statistics.median(r.get(c, 0.0) for r in rs) for c in cols}
    (OUT / "haas_bench.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    lines = [f"## Haas-ja-v1.5 timing ({'GPU ' + info.get('gpu_name', '') if gpu else 'CPU'}; {info['cpu']}, "
             f"{info['threads']} threads; median of {args.reps})", "",
             "| quant / clip / arm | wall s | mel ms | encoder ms | decode ms | decode share |", "|---|---|---|---|---|---|"]
    for key, m in res["median"].items():
        tot = m.get("mel", 0) + m.get("encoder", 0) + m.get("decode", 0)
        share = m.get("decode", 0) / tot if tot else 0
        lines.append(f"| {key} | {m['wall_s']:.2f} | {m.get('mel', 0):.0f} | {m.get('encoder', 0):.0f} | "
                     f"{m.get('decode', 0):.0f} | {share:.1%} |")
    lines += ["", "failures: " + ("; ".join(failures) if failures else "none")]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
