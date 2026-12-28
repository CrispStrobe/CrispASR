#!/usr/bin/env python3
"""Pokka Mini stage diff on a Colab GPU: colab run --gpu T4 --timeout 600 tools/colab/pokka_mini_stage_diff.py [branch]

Runs tools/ci-heavy/pokka_gpu_job.py --stage-diff-only --models mini: builds crispasr + crispasr-diff with CUDA,
dumps the fork's reference (CPU torch) for the job's preset-voice sentence, then crispasr-diff pokka on GPU and CPU
for F16 and Q8_0. The dumper's vocoder streaming self-check runs with a 1e-3 bound (it measured 2.3e-4 on a
Kaggle CPU against its 1e-4 default) and is reported. Heartbeat from the main thread (a Colab kernel does not
forward other threads' output); summary and RESULT-JSON at the end. Nothing is uploaded.
"""
import json, os, subprocess, sys, time
from pathlib import Path

BRANCH = sys.argv[1] if len(sys.argv) > 1 else "main"
W = Path("/content/pokka"); W.mkdir(parents=True, exist_ok=True)
CR = W / "CrispASR"
OUT = W / "out"; OUT.mkdir(exist_ok=True)


def run(cmd, env=None, cwd=None, log=None):
    t0 = last = time.time()
    with open(log or (W / ".run.out"), "w") as f:
        p = subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd)
        while p.poll() is None:
            time.sleep(1)
            if time.time() - last >= 20:
                last = time.time()
                print(f"[heartbeat {time.strftime('%T')} {int(last - t0)} s]", flush=True)
    return p.returncode, Path(log or (W / ".run.out")).read_text(errors="replace")


# pip before anything imports transformers (the dumper uses the pokka package's Rust frontend for token ids)
rc, out = run([sys.executable, "-m", "pip", "install", "-q", "ninja", "pokka-tts==1.0.5", "gguf==0.17.1", "safetensors",
               "pyyaml", "pydantic>=2", "sentencepiece", "tokenizers<1", "einops", "typing_extensions",
               "huggingface_hub", "requests", "soundfile", "scipy", "opencc-python-reimplemented"])
print("pip", rc, out[-500:] if rc else "", flush=True)
if not CR.exists():
    rc, out = run(["git", "clone", "--depth", "1", "-b", BRANCH, "https://github.com/CrispStrobe/CrispASR.git", CR])
    assert rc == 0, out[-1500:]
    rc, out = run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=CR)
    assert rc == 0, out[-1500:]
head = subprocess.run(["git", "-C", str(CR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("CrispASR", BRANCH, head, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
env = dict(os.environ, HEAVY_OUT=str(OUT), HEAVY_SCRATCH=str(W / "scratch"), HF_HOME=str(W / "scratch" / "hf"),
           TMPDIR=str(W / "scratch"), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
           POKKA_BUILD_JOBS=str(os.cpu_count() or 2), POKKA_VOCOS_STREAM_TOL="1e-3")
Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
rc, log = run([sys.executable, "-u", CR / "tools" / "ci-heavy" / "pokka_gpu_job.py", "--stage-diff-only", "--models", "mini"],
              env=env, cwd=CR, log=OUT / "job.log")
print("job rc", rc, flush=True)
print("\n".join(l for l in log.splitlines() if l.startswith(("diff ", "build ok", "stage diff failed")))[-4000:], flush=True)
summ = OUT / "summary.md"
print(summ.read_text() if summ.exists() else log[-3000:], flush=True)
res = next(OUT.glob("*.json"), None)
print("RESULT-JSON " + (res.read_text().replace("\n", " ") if res else json.dumps({"rc": rc})), flush=True)
