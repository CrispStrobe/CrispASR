#!/usr/bin/env python3
"""Haas-ja-v1.5 timing / decode A/B on a Kaggle CPU kernel: runs tools/ci-heavy/haas_bench.py.

Per-stage (mel / encoder / decode) medians for the published Q8_0 and F16 on a
14 s and a 140 s Japanese clip, for every arm in ARMS (env-var sets; the first is
the baseline; transcripts must match it). Results: /kaggle/working/out.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

SCRIPT_VERSION = "haas-bench-cpu-v2"
REF = os.environ.get("CRISPASR_BRANCH", "perf/haas-kda-ggml")
ARMS = {"baseline": {}, "cpu_blas": {"CRISPASR_PARAKEET_CPU_BLAS": "1"}, "ggml": {"CRISPASR_HAAS_GGML_DECODE": "1"}, "ggml_fused": {"CRISPASR_HAAS_GGML_DECODE": "1", "CRISPASR_HAAS_KDA_FUSED": "1"}}
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
cands = [Path(p) for p in ("/kaggle/temp", "/tmp", "/kaggle/working")]
for c in cands:
    c.mkdir(parents=True, exist_ok=True)
ROOT = max(cands[:2], key=lambda p: shutil.disk_usage(p).free)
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
print(f"{SCRIPT_VERSION}: CrispASR {REF} {head}", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
env = dict(os.environ, HEAVY_SCRATCH=str(ROOT / "scratch"), HEAVY_OUT=str(OUT), HF_HOME=str(ROOT / "scratch" / "hf"),
           PYTHONUNBUFFERED="1")
log = open(OUT / "run.log", "w")
p = subprocess.Popen([sys.executable, "-u", str(CR / "tools" / "ci-heavy" / "haas_bench.py"), "--arms", json.dumps(ARMS)],
                     env=env, cwd=str(CR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with kh.build_heartbeat("haas_bench", interval_s=300):
    for line in p.stdout:
        log.write(line); log.flush()
        print(line, end="", flush=True)
rc = p.wait()
print(f"{SCRIPT_VERSION}: haas_bench.py rc={rc}", flush=True)
sys.exit(rc)
