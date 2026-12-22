#!/usr/bin/env python3
"""#744 third-intelligence/Haas-ja-v1.5 on Kaggle: run tools/ci-heavy/haas_ja_v15_publish.py --publish.

CPU kernel (owner ruling 2026-12-22: CPU work goes to Kaggle): build, convert the
pinned .nemo to F16, quantize Q8_0 / Q4_K, crispasr-diff per mode against the
hosted NeMo references, CLI transcripts per quant x mode (plus v1.0 Q8_0), gate,
then upload to cstr/Haas-ja-v1.5-GGUF with anonymous readback. The write token
comes from the crispasr-hf-token dataset.
Results: /kaggle/working/out (summary.md, result.json, logs).
"""
import os, shutil, subprocess, sys
from pathlib import Path

SCRIPT_VERSION = "haas15-744-v1"
REF = os.environ.get("CRISPASR_BRANCH", "feat/744-haas-ja-v1.5")
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
# Scratch on the largest local disk.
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
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "gguf", "sentencepiece", "pyyaml",
                "soundfile", "requests"], check=True)

env = dict(os.environ)
env.update(HEAVY_SCRATCH=str(ROOT / "scratch"), HEAVY_OUT=str(OUT), HF_HOME=str(ROOT / "scratch" / "hf"),
           HF_TOKEN=kh.resolve_hf_token(require=True), PYTHONUNBUFFERED="1")
log = open(OUT / "run.log", "w")
p = subprocess.Popen([sys.executable, "-u", str(CR / "tools" / "ci-heavy" / "haas_ja_v15_publish.py"), "--publish"],
                     env=env, cwd=str(CR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with kh.build_heartbeat("haas_ja_v15_publish", interval_s=300):
    for line in p.stdout:
        log.write(line); log.flush()
        if not line.startswith("+ "):
            print(line, end="", flush=True)
rc = p.wait()
print(f"{SCRIPT_VERSION}: haas_ja_v15_publish.py rc={rc}", flush=True)
summary = OUT / "summary.md"
if summary.exists():
    print(summary.read_text(), flush=True)
sys.exit(rc)
