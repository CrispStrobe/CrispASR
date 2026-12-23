#!/usr/bin/env python3
"""Pokka 421M flagship validation + Pokka CPU speed bench on a Kaggle CPU kernel:
tools/ci-heavy/pokka_flagship_job.py --publish-private.

Builds crispasr, converts + quantizes the flagship, dumps the blueprint references (preset voices + a cloned
voice), runs crispasr-diff pokka for every quant x reference, TTS->ASR roundtrips, and the Mini/flagship speed
bench (legacy vs cached step graph). The flagship GGUFs go to a PRIVATE cstr/pokka-GGUF until reviewed.
The write token comes from the crispasr-hf-token dataset. Results: /kaggle/working/out.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_VERSION = "pokka-flagship-v1"
JOB_ARGS = ["--publish-private", "--reps", "3"]
REF = os.environ.get("CRISPASR_BRANCH", "main")
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)

# pip BEFORE importing anything that pulls transformers (kaggle_harness included).
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pokka-tts==1.0.5", "gguf==0.17.1", "safetensors",
                "pyyaml", "pydantic>=2", "sentencepiece", "tokenizers<1", "einops", "typing_extensions",
                "huggingface_hub", "requests", "soundfile", "scipy"], check=True)
vers = subprocess.run([sys.executable, "-c", "import torch, pokka._native as n; print(torch.__version__, 'pokka', "
                       "n.__version__)"], capture_output=True, text=True)
print(f"{SCRIPT_VERSION}: {vers.stdout.strip()} {vers.stderr.strip()[-400:]}", flush=True)
if vers.returncode != 0:
    sys.exit("torch/pokka import failed")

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
print(f"{SCRIPT_VERSION}: CrispASR {REF} {head}", flush=True)
(OUT / "versions.txt").write_text(f"{SCRIPT_VERSION}\nCrispASR {REF} {head}\n{vers.stdout}")

env = dict(os.environ)
env.update(HEAVY_SCRATCH=str(ROOT / "scratch"), HEAVY_OUT=str(OUT), HF_HOME=str(ROOT / "scratch" / "hf"),
           HF_TOKEN=kh.resolve_hf_token(require=True), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
           TMPDIR=str(ROOT / "scratch"))
Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

log = open(OUT / "job.log", "w")
p = subprocess.Popen([sys.executable, "-u", str(CR / "tools" / "ci-heavy" / "pokka_flagship_job.py"), *JOB_ARGS],
                     env=env, cwd=str(CR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with kh.build_heartbeat("pokka-flagship", interval_s=300):
    for line in p.stdout:
        log.write(line)
        log.flush()
        if not line.startswith("+ "):
            print(line, end="", flush=True)
rc = p.wait()
print(f"{SCRIPT_VERSION}: job rc={rc}", flush=True)
sys.exit(rc)
