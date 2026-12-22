#!/usr/bin/env python3
"""#746 on a Kaggle CPU kernel: runs tools/ci-heavy/cohere_v2_boundary_casing.py.

Builds the CLI and the hermetic unit test from the feature branch, then A/Bs
CRISPASR_COHERE_V2_BOUNDARY_FIX on German clips with a forced mid-sentence chunk
cut (Transcribe 2 Q5_K and Nano Q5_K; de/verbatim/greedy and the reporter's
auto/clean/beam 5) and checks the checkpoint's parity set is unchanged.
Results: /kaggle/working/out (summary.md, boundary_casing.json, logs).
"""
import os, shutil, subprocess, sys
from pathlib import Path

SCRIPT_VERSION = "cohere-v2-boundary-746-v1"
REF = os.environ.get("CRISPASR_BRANCH", "feat/cohere2-746")
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
cands = [Path(p) for p in ("/kaggle/temp", "/tmp", "/kaggle/working")]
for c in cands:
    c.mkdir(parents=True, exist_ok=True)
ROOT = max(cands[:2], key=lambda p: shutil.disk_usage(p).free)
CR = ROOT / "CrispASR"
if not CR.exists():
    r = subprocess.run(["git", "clone", "--depth", "1", "-b", REF, "https://github.com/CrispStrobe/CrispASR.git", str(CR)])
    if r.returncode != 0:
        print(f"{SCRIPT_VERSION}: NO_INTERNET_OR_CLONE_FAILED rc={r.returncode}", flush=True)
        sys.exit(2)
    subprocess.run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=str(CR), check=True)
sys.path.insert(0, str(CR / "tools" / "kaggle"))
import kaggle_harness as kh  # noqa: E402

kh.init_progress()
kh.install_build_toolchain()
head = subprocess.run(["git", "-C", str(CR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"{SCRIPT_VERSION}: CrispASR {REF} {head}", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "numpy"], check=True)
env = dict(os.environ, HEAVY_SCRATCH=str(ROOT / "scratch"), HEAVY_OUT=str(OUT), HF_HOME=str(ROOT / "scratch" / "hf"),
           PYTHONUNBUFFERED="1")
log = open(OUT / "run.log", "w")
p = subprocess.Popen([sys.executable, "-u", str(CR / "tools" / "ci-heavy" / "cohere_v2_boundary_casing.py")],
                     env=env, cwd=str(CR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with kh.build_heartbeat("cohere_v2_boundary_casing", interval_s=300):
    for line in p.stdout:
        log.write(line); log.flush()
        print(line, end="", flush=True)
rc = p.wait()
print(f"{SCRIPT_VERSION}: cohere_v2_boundary_casing.py rc={rc}", flush=True)
sys.exit(rc)
