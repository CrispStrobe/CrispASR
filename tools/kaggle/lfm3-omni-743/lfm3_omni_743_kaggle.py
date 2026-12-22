#!/usr/bin/env python3
"""#743 LiquidAI/LFM3-Omni-2B on Kaggle (CPU): references, then the gated publish.

v2: step 1 is skipped (the references from v1 are reused at their pinned commits);
LFM3_OMNI_REDUMP=1 restores it.

1. tools/ci-heavy/lfm3_omni_refdump.py --upload: the Omni blueprint (its own model +
   processor, fp32, eager, the card's ASR recipe) on jfk / ko-369 / FLEURS de_de/1581 ->
   lfm3-omni/<stem>/ref.gguf in cstr/crispasr-regression-fixtures (anonymous readback),
   plus the "Perform ASR." (no language) probe on jfk and de.
2. tools/ci-heavy/lfm3_omni_publish.py --publish, reading those same references
   (LFM3_OMNI_REFS_DIR): build, convert F16, quantize Q8_0, crispasr-diff F16, CLI
   transcripts per quant, per-quant gates, then the gated quants (Q8_0 default + F16;
   Q4_K withheld) to cstr/lfm3-omni-2b-GGUF with readback + sha256 + card licence check.

The write token comes from the crispasr-hf-token dataset.
Results: /kaggle/working/out (summary.md, result.json, refdump/, logs).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_VERSION = "lfm3-omni-743-v2"
REF = os.environ.get("CRISPASR_BRANCH", "feat/lfm3-omni-743")
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)

# pip BEFORE importing anything that pulls transformers (kaggle_harness included).
# torch / torchvision stay the preinstalled pair (the Omni processor imports torchvision).
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "jinja2>=3.1.6", "gguf==0.17.1",
                "huggingface_hub", "safetensors", "requests", "soundfile"], check=True)
vers = subprocess.run([sys.executable, "-c", "import torch, torchvision, transformers; print(torch.__version__, "
                       "torchvision.__version__, transformers.__version__)"], capture_output=True, text=True)
print(f"{SCRIPT_VERSION}: torch/torchvision/transformers {vers.stdout.strip()} {vers.stderr.strip()[-400:]}",
      flush=True)
if vers.returncode != 0:
    sys.exit("torch/torchvision/transformers import failed")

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


# v1 (2026-12-22) uploaded the blueprint references; v2 reuses them at their pinned commits
# (lfm3_omni_publish.py REFS, sha256-checked). LFM3_OMNI_REDUMP=1 re-dumps them identically first.
if os.environ.get("LFM3_OMNI_REDUMP") == "1":
    rc = step("refdump", [str(CR / "tools" / "ci-heavy" / "lfm3_omni_refdump.py"), "--upload"])
    extra = {"LFM3_OMNI_REFS_DIR": str(OUT / "refdump")}
else:
    rc, extra = 0, {}
if rc == 0:
    rc = step("publish", [str(CR / "tools" / "ci-heavy" / "lfm3_omni_publish.py"), "--publish"], extra)
else:
    print(f"{SCRIPT_VERSION}: references failed; publish pipeline not run", flush=True)
summary = OUT / "summary.md"
if summary.exists():
    print(summary.read_text(), flush=True)
sys.exit(rc)
