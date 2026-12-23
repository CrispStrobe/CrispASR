#!/usr/bin/env python3
"""#743 follow-up on Kaggle (CPU): a 4/5-bit LFM3-Omni-2B / LFM3-Audio-2B quant that passes the gate.

MODE "screen": tools/ci-heavy/lfm3_q4mix_screen.py — quantize the candidate mixes from the
published, sha256-checked F16 GGUFs of both models; per clip crispasr-diff against the pinned
blueprint references with the teacher-forced logit-rank probe, plus the CLI transcript. Nothing
is uploaded.

The HF token (read-only use here) comes from the crispasr-hf-token dataset.
Results: /kaggle/working/out (summary.md, result.json, logs).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_VERSION = "lfm3-q4mix-v2"
# v1 screened q4_k, q4_k-edge2, q4_k-vw2, q4_k-vow2, q5_k, q5_k-vw2 (reference mel in the diff): none passed.
# v2: own-mel probe (as the CLI), q5_k kept as the positive control for it.
SCREEN_ENV = {"LFM3_Q4MIX_CANDIDATES": "q5_k,q4_k-head8,q5_k-head8,q6_k-w13q5,q6_k", "LFM3_Q4MIX_OWN_MEL": "1"}
MODE = "screen"
REF = os.environ.get("CRISPASR_BRANCH", "feat/lfm3-q4mix")
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)

# pip BEFORE importing anything that pulls in kaggle_harness' dependencies.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gguf==0.17.1", "huggingface_hub", "requests"],
               check=True)

cands = [Path(p) for p in ("/kaggle/temp", "/tmp", "/kaggle/working")]
for c in cands:
    c.mkdir(parents=True, exist_ok=True)
ROOT = max(cands[:2], key=lambda p: shutil.disk_usage(p).free)
print(f"{SCRIPT_VERSION}: scratch {ROOT} free {shutil.disk_usage(ROOT).free / 2**30:.0f} GiB", flush=True)
CR = ROOT / "CrispASR"
if not CR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-b", REF, "https://github.com/CrispStrobe/CrispASR.git", str(CR)],
                   check=True)
    subprocess.run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=str(CR), check=True)
sys.path.insert(0, str(CR / "tools" / "kaggle"))
import kaggle_harness as kh  # noqa: E402

kh.init_progress()
kh.install_build_toolchain()
head = subprocess.run(["git", "-C", str(CR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"{SCRIPT_VERSION}: mode {MODE}, CrispASR {REF} {head}, {os.cpu_count()} CPUs", flush=True)
(OUT / "versions.txt").write_text(f"{SCRIPT_VERSION}\nmode {MODE}\nCrispASR {REF} {head}\n")

env = dict(os.environ)
env.update(HEAVY_SCRATCH=str(ROOT / "scratch"), HEAVY_OUT=str(OUT), HF_HOME=str(ROOT / "scratch" / "hf"),
           HF_TOKEN=kh.resolve_hf_token(require=True), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
           TMPDIR=str(ROOT / "scratch"))
Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)


def step(name, argv, extra_env=None):
    log = open(OUT / f"{name}.log", "w")
    p = subprocess.Popen([sys.executable, "-u", *argv], env={**env, **(extra_env or {})}, cwd=str(CR),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with kh.build_heartbeat(name, interval_s=300):
        for line in p.stdout:
            log.write(line)
            log.flush()
            if not line.startswith("+ "):
                print(line, end="", flush=True)
    rc = p.wait()
    print(f"{SCRIPT_VERSION}: {name} rc={rc}", flush=True)
    return rc


rc = step("screen", [str(CR / "tools" / "ci-heavy" / "lfm3_q4mix_screen.py")], SCREEN_ENV)
summary = OUT / "summary.md"
if summary.exists():
    print(summary.read_text(), flush=True)
sys.exit(rc)
