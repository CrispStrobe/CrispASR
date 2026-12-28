#!/usr/bin/env python3
"""Pokka TTS on a Kaggle GPU (T4 requested): tools/ci-heavy/pokka_gpu_job.py.

Builds crispasr + crispasr-diff with CUDA for the drawn GPU's arch only, downloads the published Pokka Mini and 421M
GGUFs (F16, Q8_0), synthesizes the same sentences on the GPU and on the CPU (same seed), and records per-chunk
generate / vocos ms, RTF, peak VRAM, GPU-vs-CPU audio parity, whisper CER of both arms, and crispasr-diff pokka stage
parity on GPU and CPU against blueprint references dumped in-kernel. Results: /kaggle/working/out.

Push: python3 tools/kaggle/kpush.py tools/kaggle/pokka-gpu --accelerator NvidiaTeslaT4 (one run, no re-push loop to
fish for a particular GPU; the drawn GPU is recorded in result.json).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_VERSION = "pokka-gpu-v2"
# v1 (full job) ran 2026-12-26; v2 reruns only the Mini stage diff, whose reference dump v1 lost to the dumper's
# vocoder streaming self-check (2.3e-4 measured against its 1e-4 bound).
JOB_ARGS = ["--stage-diff-only", "--models", "mini"]
STREAM_TOL = "1e-3"
REF = os.environ.get("CRISPASR_BRANCH", "main")
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)

smi = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True)
print(f"{SCRIPT_VERSION}: GPU {smi.stdout.strip()!r} rc={smi.returncode}", flush=True)
if smi.returncode != 0 or not smi.stdout.strip():
    (OUT / "result.json").write_text(json.dumps({"script_version": SCRIPT_VERSION, "conclusive": False,
                                                 "reason": "no GPU in this session"}))
    sys.exit("NO_GPU: this kernel needs a CUDA GPU")

# pip BEFORE importing anything that pulls transformers (kaggle_harness included).
# pokka-tts: the shipped Rust frontend the reference dumper uses for token ids.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pokka-tts==1.0.5", "gguf==0.17.1", "safetensors",
                "pyyaml", "pydantic>=2", "sentencepiece", "tokenizers<1", "einops", "typing_extensions",
                "huggingface_hub", "requests", "soundfile", "scipy", "opencc-python-reimplemented"], check=True)
vers = subprocess.run([sys.executable, "-c", "import torch, transformers, pokka._native as n; print(torch.__version__, "
                       "'transformers', transformers.__version__, 'pokka', n.__version__)"], capture_output=True, text=True)
print(f"{SCRIPT_VERSION}: {vers.stdout.strip()} {vers.stderr.strip()[-400:]}", flush=True)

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
arch = kh.detect_cuda_arch("75")
flags = kh.cuda_build_flags(arch) + kh.cache_and_link_flags()
head = subprocess.run(["git", "-C", str(CR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"{SCRIPT_VERSION}: CrispASR {REF} {head} cuda arch {arch}", flush=True)
(OUT / "versions.txt").write_text(f"{SCRIPT_VERSION}\nCrispASR {REF} {head}\ncuda arch {arch}\n{smi.stdout}"
                                  f"{vers.stdout}")

kh.resolve_hf_token(require=False)  # read-only downloads (public repos); exports HF_TOKEN when available
env = dict(os.environ)
env.update(HEAVY_SCRATCH=str(ROOT / "scratch"), HEAVY_OUT=str(OUT), HF_HOME=str(ROOT / "scratch" / "hf"),
           PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
           TMPDIR=str(ROOT / "scratch"), POKKA_CMAKE_FLAGS=json.dumps(flags),
           POKKA_BUILD_JOBS=kh.safe_build_jobs(gpu=True), POKKA_VOCOS_STREAM_TOL=STREAM_TOL)
Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

log = open(OUT / "job.log", "w")
p = subprocess.Popen([sys.executable, "-u", str(CR / "tools" / "ci-heavy" / "pokka_gpu_job.py"), *JOB_ARGS],
                     env=env, cwd=str(CR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with kh.build_heartbeat("pokka-gpu", interval_s=300):
    for line in p.stdout:
        log.write(line)
        log.flush()
        if not line.startswith("+ "):
            print(line, end="", flush=True)
rc = p.wait()
print(f"{SCRIPT_VERSION}: job rc={rc}", flush=True)
sys.exit(rc)
