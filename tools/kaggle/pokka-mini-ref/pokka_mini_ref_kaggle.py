#!/usr/bin/env python3
"""Pokka TTS Mini stage 1 on Kaggle (CPU): tools/ci-heavy/pokka_mini_job.py --publish.

Snapshot bgub/pokka (pinned, LFS sha256-checked), convert Mini to F32 + F16 GGUF (kernel output only),
dump the blueprint references (the pocket-tts fork's FlowLMModel + pokka Vocos, per-frame noise recorded)
for three English sentences -> pokka-mini/<stem>/ref.gguf in cstr/crispasr-regression-fixtures
(anonymous readback + sha256), and transcribe the blueprint WAVs with whisper-large-v3-turbo.
The write token comes from the crispasr-hf-token dataset.
Results: /kaggle/working/out (summary.md, result.json, gguf/, refdump/, logs).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_VERSION = "pokka-mini-ref-v1"
JOB_ARGS = ["--publish"]
REF = os.environ.get("CRISPASR_BRANCH", "feat/pokka-tts")
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)

# pip BEFORE importing anything that pulls transformers (kaggle_harness included).
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pokka-tts==1.0.5", "gguf==0.17.1", "safetensors",
                "pyyaml", "pydantic>=2", "sentencepiece", "tokenizers<1", "einops", "typing_extensions",
                "huggingface_hub", "requests", "soundfile", "scipy"], check=True)
vers = subprocess.run([sys.executable, "-c", "import torch, transformers, pokka._native as n; print(torch.__version__, "
                       "transformers.__version__, 'pokka', n.__version__)"], capture_output=True, text=True)
print(f"{SCRIPT_VERSION}: {vers.stdout.strip()} {vers.stderr.strip()[-400:]}", flush=True)
if vers.returncode != 0:
    sys.exit("torch/transformers/pokka import failed")

cands = [Path(p) for p in ("/kaggle/temp", "/tmp", "/kaggle/working")]
for c in cands:
    c.mkdir(parents=True, exist_ok=True)
ROOT = max(cands[:2], key=lambda p: shutil.disk_usage(p).free)
print(f"{SCRIPT_VERSION}: scratch {ROOT} free {shutil.disk_usage(ROOT).free / 2**30:.0f} GiB", flush=True)
CR = ROOT / "CrispASR"
if not CR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-b", REF, "https://github.com/CrispStrobe/CrispASR.git", str(CR)],
                   check=True)
sys.path.insert(0, str(CR / "tools" / "kaggle"))
import kaggle_harness as kh  # noqa: E402

kh.init_progress()
head = subprocess.run(["git", "-C", str(CR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"{SCRIPT_VERSION}: CrispASR {REF} {head}", flush=True)
(OUT / "versions.txt").write_text(f"{SCRIPT_VERSION}\nCrispASR {REF} {head}\n{vers.stdout}")

env = dict(os.environ)
env.update(HEAVY_SCRATCH=str(ROOT / "scratch"), HEAVY_OUT=str(OUT), HF_HOME=str(ROOT / "scratch" / "hf"),
           HF_TOKEN=kh.resolve_hf_token(require=True), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
           TMPDIR=str(ROOT / "scratch"))
Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

log = open(OUT / "job.log", "w")
p = subprocess.Popen([sys.executable, "-u", str(CR / "tools" / "ci-heavy" / "pokka_mini_job.py"), *JOB_ARGS], env=env,
                     cwd=str(CR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with kh.build_heartbeat("pokka-mini", interval_s=300):
    for line in p.stdout:
        log.write(line)
        log.flush()
        if not line.startswith("+ "):
            print(line, end="", flush=True)
rc = p.wait()
print(f"{SCRIPT_VERSION}: job rc={rc}", flush=True)
summary = OUT / "summary.md"
if summary.exists():
    print(summary.read_text(), flush=True)
sys.exit(rc)
