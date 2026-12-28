#!/usr/bin/env python3
"""CUDA SSM_CONV check on a Colab GPU (colab run --gpu G4 tools/colab/ssm_conv_cuda_check.py [branch]).

1. test-backend-ops -b CUDA0 -o SSM_CONV / SSM_CONV_BIAS_SILU (CUDA vs CPU).
2. X-ASR zh-en F16 (its chunk-causal convolutions use widths 8, 15, 16, 31): CUDA vs --no-gpu transcripts and
   time, and with GGML_SCHED_DEBUG=2 how many SSM_CONV nodes the scheduler put on the CPU.
3. Haas-ja-v1.5 Q8_0 (#800, 320 channels): CUDA decode label and transcript vs --no-gpu.
Prints a heartbeat while building (colab run fails after 30 s without output) and the result as
RESULT-JSON <json> on the last line. Nothing is uploaded anywhere.
"""
import json, os, re, subprocess, sys, time, wave
from pathlib import Path

BRANCH = sys.argv[1] if len(sys.argv) > 1 else "main"
W = Path("/content/ssmconv"); W.mkdir(parents=True, exist_ok=True)
CR = W / "CrispASR"
res = {"branch": BRANCH, "started": time.strftime("%F %T")}


def sh(cmd, log=None, env=None, cwd=None, timeout=7200):
    """Run cmd; print a heartbeat from this (the main) thread every 20 s: a Colab kernel does not forward
    output printed from other threads, and the CLI gives up after 30 s without output."""
    t0 = time.time()
    with open(W / ".sh.out", "w+") as f:
        p = subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, text=True, env=env, cwd=cwd)
        last = t0
        while p.poll() is None:
            time.sleep(1)
            if time.time() - last >= 20:
                last = time.time()
                print(f"[heartbeat {time.strftime('%T')} {int(last - t0)} s]", flush=True)
            if time.time() - t0 > timeout:
                p.kill()
        f.seek(0)
        out = f.read()
    if log:
        Path(log).write_text(out)
    return p.returncode, time.time() - t0, out


def strip(t):
    return re.sub(r"\x1b\[[0-9;]*m", "", t)


rc, _, out = sh(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"])
res["gpu"] = out.strip()
cap = out.strip().splitlines()[0].split(",")[1].strip().replace(".", "")
res["nvcc"] = sh(["nvcc", "--version"])[2].strip().splitlines()[-1]
res["nproc"] = os.cpu_count()
print(res, flush=True)
sh([sys.executable, "-m", "pip", "install", "-q", "ninja", "huggingface_hub"])
if not CR.exists():
    rc, _, out = sh(["git", "clone", "--depth", "1", "-b", BRANCH, "https://github.com/CrispStrobe/CrispASR.git", CR])
    assert rc == 0, out[-1500:]
    rc, _, out = sh(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=CR)
    assert rc == 0, out[-1500:]
res["head"] = sh(["git", "-C", CR, "rev-parse", "HEAD"])[2].strip()
res["ggml"] = sh(["git", "-C", CR / "ggml", "rev-parse", "HEAD"])[2].strip()
bd = W / "build"
rc, _, out = sh(["cmake", "-S", CR, "-B", bd, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON",
                 f"-DCMAKE_CUDA_ARCHITECTURES={cap}", "-DGGML_NATIVE=ON", "-DGGML_BUILD_TESTS=ON",
                 "-DCRISPASR_BUILD_TESTS=OFF", "-DCRISPASR_BUILD_SERVER=OFF"], W / "cmake.log")
assert rc == 0, out[-3000:]
rc, dt, out = sh(["cmake", "--build", bd, "--target", "crispasr", "test-backend-ops", "-j", str(os.cpu_count())],
                 W / "build.log")
res["build"] = [rc, round(dt)]
print("build", res["build"], flush=True)
assert rc == 0, out[-4000:]

tbo = sorted(bd.rglob("test-backend-ops"), key=lambda p: (not p.is_file(), len(str(p))))[0]
res["tbo"] = {}
for op in ("SSM_CONV", "SSM_CONV_BIAS_SILU"):
    rc, _, t = sh([tbo, "test", "-b", "CUDA0", "-o", op], W / f"tbo-{op}.log")
    t = strip(t)
    lines = t.splitlines()
    res["tbo"][op] = {"rc": rc, "ok": sum(1 for l in lines if l.rstrip().endswith(": OK")),
                      "not_ok": [l for l in lines if re.search(r": (FAIL|ERR)", l)][:8],
                      "not_supported": sum(1 for l in lines if "not supported" in l),
                      "by_width_ok": {k: sum(1 for l in lines if f"ne_b=[{k}," in l and l.rstrip().endswith(": OK"))
                                      for k in (8, 16, 31)},
                      "passed": [l.strip() for l in lines if "tests passed" in l][:2]}
print("tbo", res["tbo"], flush=True)

from huggingface_hub import hf_hub_download  # noqa: E402
cli = bd / "bin" / "crispasr"
jfk = CR / "samples" / "jfk.wav"
x6 = W / "jfk_x6.wav"
with wave.open(str(jfk)) as w:
    p, fr = w.getparams(), w.readframes(w.getnframes())
with wave.open(str(x6), "wb") as w:
    w.setparams(p)
    for _ in range(6):
        w.writeframes(fr)


def asr(backend, model, wav, dev, tag, extra_env=None):
    stem = W / f"{tag}-{dev}"
    cmd = [cli, "--backend", backend, "-m", model, "-f", wav, "-np", "-t", "8", "-otxt", "-of", stem]
    if dev == "cpu":
        cmd.append("--no-gpu")
    env = dict(os.environ, **(extra_env or {}))
    rc, wall, log = sh(cmd, W / f"{tag}-{dev}.log", env=env)
    txt = stem.with_suffix(".txt")
    return {"rc": rc, "wall_s": round(wall, 2), "text": " ".join(txt.read_text().split()) if txt.exists() else "",
            "ssm_conv_cpu_nodes": len(re.findall(r"SSM_CONV\).*?\[\s*CPU", log)),
            "ssm_conv_nodes": len(re.findall(r"\(\s*SSM_CONV\)", log)),
            "labels": sorted(set(re.findall(r"tdt_decode [\d.]+ ms \(([^)]*?), T_enc", log))),
            "rejects": [l for l in log.splitlines() if "rejects" in l or "CPU loops" in l][:3]}


xm = Path(hf_hub_download("cstr/x-asr-zh-en-GGUF", "x-asr-zh-en-f16.gguf", local_dir=W / "m"))
res["xasr"] = {}
for tag, wav in (("jfk", jfk), ("jfk_x6", x6)):
    for dev in ("cuda", "cpu", "cuda"):
        r = asr("xasr", xm, wav, dev, f"xasr-{tag}", {"GGML_SCHED_DEBUG": "2"} if dev == "cuda" else None)
        res["xasr"].setdefault(f"{tag}/{dev}", []).append(r)
        print("xasr", tag, dev, {k: v for k, v in r.items() if k != "text"}, flush=True)
hm = Path(hf_hub_download("cstr/Haas-ja-v1.5-GGUF", "haas-ja-v1.5-q8_0.gguf", local_dir=W / "m"))
clip = Path(hf_hub_download("cstr/crispasr-regression-fixtures", "parakeet-tdt-0.6b-ja/reazon_baseball_14s/audio.wav",
                            revision="70853acda3351e3456f7ed53bd5845a221a6de69", local_dir=W / "fx"))
res["haas"] = {}
for dev in ("cuda", "cpu", "cuda"):
    r = asr("haas", hm, clip, dev, "haas", {"CRISPASR_PARAKEET_DECODE_TIMING": "1"})
    res["haas"].setdefault(dev, []).append(r)
    print("haas", dev, {k: v for k, v in r.items() if k != "text"}, flush=True)
res["finished"] = time.strftime("%F %T")
print("RESULT-JSON " + json.dumps(res, ensure_ascii=False), flush=True)
