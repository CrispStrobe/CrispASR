#!/usr/bin/env python3
"""CUDA SSM_CONV widths 8, 16 and 31 (X-ASR's chunk-causal convolutions) on a Kaggle T4.

1. test-backend-ops -b CUDA0 -o SSM_CONV / SSM_CONV_BIAS_SILU (CUDA vs CPU), incl. widths 8, 16, 31 and 192 channels.
2. X-ASR zh-en F16 on samples/jfk.wav and a 6x repeat: CUDA vs --no-gpu transcripts, wall time, and the
   scheduler's graph splits with GGML_SCHED_DEBUG=2 (width 31 off the GPU shows up as extra splits).
Results: /kaggle/working/out/ssm31.json
"""
import json, os, re, shutil, subprocess, sys, time, wave
from pathlib import Path

SCRIPT_VERSION = "ssm-conv-31-gpu-v1"
REF = os.environ.get("CRISPASR_BRANCH", "diag/ssm-conv-31-20261228")
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
cands = [Path(p) for p in ("/kaggle/temp", "/tmp")]
for c in cands:
    c.mkdir(parents=True, exist_ok=True)
ROOT = max(cands, key=lambda p: shutil.disk_usage(p).free)
CR = ROOT / "CrispASR"
res = {"version": SCRIPT_VERSION, "ref": REF}


def save():
    (OUT / "ssm31.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def run(cmd, log, env=None, timeout=10800):
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    return r.returncode, time.time() - t0, Path(log).read_text(errors="replace")


if not CR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-b", REF, "https://github.com/CrispStrobe/CrispASR.git", str(CR)],
                   check=True)
    subprocess.run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=str(CR), check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
sys.path.insert(0, str(CR / "tools" / "kaggle"))
import kaggle_harness as kh  # noqa: E402

kh.init_progress()
kh.install_build_toolchain()
res["head"] = subprocess.run(["git", "-C", str(CR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
res["ggml"] = subprocess.run(["git", "-C", str(CR / "ggml"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
res["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip()
save()

bd = ROOT / "build"
flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DGGML_BUILD_TESTS=ON",
         "-DCRISPASR_BUILD_TESTS=OFF", "-DCRISPASR_BUILD_SERVER=OFF"] + kh.cuda_build_flags(kh.detect_cuda_arch()) \
    + kh.cache_and_link_flags()
rc, _, t = run(["cmake", "-S", CR, "-B", bd, *flags], OUT / "cmake.log")
assert rc == 0, t[-2000:]
with kh.build_heartbeat("build", interval_s=120):
    rc, dt, t = run(["cmake", "--build", bd, "--target", "crispasr", "test-backend-ops", "-j", kh.safe_build_jobs(gpu=True)],
                    OUT / "build.log")
res["build"] = [rc, round(dt)]
save()
assert rc == 0, t[-3000:]


def strip(t):
    return re.sub(r"\x1b\[[0-9;]*m", "", t)


tbo = sorted(bd.rglob("test-backend-ops"), key=lambda p: (not p.is_file(), len(str(p))))[0]
res["tbo"] = {}
for op in ("SSM_CONV", "SSM_CONV_BIAS_SILU"):
    rc, _, t = run([tbo, "test", "-b", "CUDA0", "-o", op], OUT / f"tbo-{op}.log", timeout=3600)
    t = strip(t)
    res["tbo"][op] = {"rc": rc, "ok": len(re.findall(r": OK$", t, re.M)), "fail": len(re.findall(r": FAIL", t)),
                      "passed": [ln.strip() for ln in t.splitlines() if "tests passed" in ln][:2],
                      "w31": len(re.findall(r"ne_b=\[(?:8|16|31),[^\]]*\].*: OK$", t, re.M)),
                      "w31_not_ok": [ln for ln in t.splitlines() if re.search(r"ne_b=\[(8|16|31),", ln) and not ln.endswith("OK")][:5]}
save()

from huggingface_hub import hf_hub_download  # noqa: E402
model = Path(hf_hub_download("cstr/x-asr-zh-en-GGUF", "x-asr-zh-en-f16.gguf", local_dir=ROOT / "m"))
jfk = CR / "samples" / "jfk.wav"
long_wav = ROOT / "jfk_x6.wav"
with wave.open(str(jfk)) as w:
    p, fr = w.getparams(), w.readframes(w.getnframes())
with wave.open(str(long_wav), "wb") as w:
    w.setparams(p)
    for _ in range(6):
        w.writeframes(fr)
cli = bd / "bin" / "crispasr"
res["xasr"] = {}
for clip, wav in (("jfk", jfk), ("jfk_x6", long_wav)):
    for dev in ("cuda", "cpu", "cuda"):  # cuda twice: the first run pays CUDA start-up
        env = dict(os.environ, GGML_SCHED_DEBUG="2")
        stem = ROOT / f"xasr-{clip}-{dev}"
        cmd = [cli, "--backend", "xasr", "-m", model, "-f", wav, "-np", "-t", "4", "-otxt", "-of", stem]
        if dev == "cpu":
            cmd.append("--no-gpu")
        rc, wall, log = run(cmd, OUT / f"xasr-{clip}-{dev}.log", env=env)
        splits = sorted(set(int(x) for x in re.findall(r"## SPLIT #(\d+)", log)))
        txt = stem.with_suffix(".txt")
        text = " ".join(txt.read_text().split()) if txt.exists() else ""
        res["xasr"][f"{clip}/{dev}"] = {"rc": rc, "wall_s": round(wall, 2), "max_split": splits[-1] if splits else None,
                                        "ssm_on_cpu": len(re.findall(r"SSM_CONV\).*\[\s*CPU", log)), "text": text[:600]}
        save()
res["finished"] = time.strftime("%F %T")
save()
print(json.dumps(res, ensure_ascii=False, indent=1)[:6000], flush=True)
