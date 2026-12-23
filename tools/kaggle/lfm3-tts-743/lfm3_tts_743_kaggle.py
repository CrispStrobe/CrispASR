#!/usr/bin/env python3
"""#743 speech output (TTS) tools on Kaggle (CPU): tools/ci-heavy/lfm3_tts_job.py --publish.

LiquidCodec companion GGUF (converted from both LFM3-Audio-2B and LFM3-Omni-2B, published to
cstr/lfm3-audio-2b-GGUF and cstr/lfm3-omni-2b-GGUF), blueprint TTS references (lfm3-tts/<stem>/ref.gguf
in cstr/crispasr-regression-fixtures), whisper on the blueprint WAVs, then the native runtime:
crispasr-diff lfm3-tts on F16 + Q8_0, sampled synthesis, ASR roundtrip of every WAV.
The write token comes from the crispasr-hf-token dataset.
v2: --reuse --only-cli (see JOB_ARGS).
Results: /kaggle/working/out (summary.md, result.json, wav/, refdump/, logs).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_VERSION = "lfm3-tts-743-v2"
# v1 (2026-12-23, branch c03a4bc9e) ran everything and published the codec + references.
# v2 reuses them at their pinned commits and runs only the CLI speech-output roundtrip (step 8).
JOB_ARGS = ["--publish", "--reuse", "--only-cli"]
REF = os.environ.get("CRISPASR_BRANCH", "feat/lfm3-tts-tools")
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)

# pip BEFORE importing anything that pulls transformers (kaggle_harness included).
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "jinja2>=3.1.6", "gguf==0.17.1",
                "huggingface_hub", "safetensors", "requests", "soundfile", "scipy"], check=True)
vers = subprocess.run([sys.executable, "-c", "import torch, transformers, scipy; print(torch.__version__, "
                       "transformers.__version__, scipy.__version__)"], capture_output=True, text=True)
print(f"{SCRIPT_VERSION}: torch/transformers/scipy {vers.stdout.strip()} {vers.stderr.strip()[-400:]}", flush=True)
if vers.returncode != 0:
    sys.exit("torch/transformers import failed")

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
p = subprocess.Popen([sys.executable, "-u", str(CR / "tools" / "ci-heavy" / "lfm3_tts_job.py"), *JOB_ARGS], env=env,
                     cwd=str(CR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with kh.build_heartbeat("lfm3-tts", interval_s=300):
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
