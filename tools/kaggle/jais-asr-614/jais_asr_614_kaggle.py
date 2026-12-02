#!/usr/bin/env python3
"""#614 Jais-ASR on Kaggle: run tools/ci-heavy/jais_asr_port.py --publish.

The GitHub runners' HF token is read-only for cstr/, so the gated publish runs
here, where the crispasr-hf-token dataset supplies a write token. CPU kernel:
Kaggle's P100 is sm_60, which its torch dropped, so the reference ran on CPU
anyway (v2). The script is unchanged from CI: PyTorch reference, convert to
F16, quantize Q8_0 / Q4_K, crispasr-diff per stage, CLI transcripts, gates,
upload to cstr/jais-asr-GGUF with anonymous readback, then (--variants) the
report-only quantization sweep.
Results: /kaggle/working/out (summary.md, jais_asr.json, logs).
"""
import os, shutil, subprocess, sys
from pathlib import Path

SCRIPT_VERSION = "jais-614-v3"
REF = os.environ.get("CRISPASR_BRANCH", "main")
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
# Scratch on the largest local disk (model 11 GB + F16 11 GB + quants ~10 GB).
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
print(f"{SCRIPT_VERSION}: CrispASR {head}", flush=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "safetensors", "gguf", "tokenizers",
                "soundfile", "requests", "transformers>=5.5"], check=True)

env = dict(os.environ)
env.update(HEAVY_SCRATCH=str(ROOT / "scratch"), HEAVY_OUT=str(OUT), HF_HOME=str(ROOT / "scratch" / "hf"),
           HF_TOKEN=kh.resolve_hf_token(require=True))
log = open(OUT / "run.log", "w")
p = subprocess.Popen([sys.executable, "-u", str(CR / "tools" / "ci-heavy" / "jais_asr_port.py"), "--publish",
                      "--variants"],
                     env=env, cwd=str(CR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with kh.build_heartbeat("jais_asr_port", interval_s=300):
    for line in p.stdout:
        log.write(line); log.flush()
        if not line.startswith("+ "):
            print(line, end="", flush=True)
rc = p.wait()
print(f"{SCRIPT_VERSION}: jais_asr_port.py rc={rc}", flush=True)
summary = OUT / "summary.md"
if summary.exists():
    print(summary.read_text(), flush=True)
sys.exit(rc)
