#!/usr/bin/env python3
"""#800 on a Kaggle T4: CUDA SSM_CONV with channel counts 128 does not divide, and Haas-ja on CUDA.

1. tools/ci-heavy/haas_bench.py, arms loops (CRISPASR_HAAS_GGML_DECODE=0) and ggml (=1),
   Q8_0: timing, transcripts equal across arms, token ids vs the NeMo references.
   The ggml arm must now build the KDA graph (no "rejects SSM_CONV" line) and its
   timing label must read "kda ggml, joint ggml".
2. test-backend-ops -b CUDA0 -o SSM_CONV and SSM_CONV_BIAS_SILU (CUDA vs CPU), which
   now include 320 (Haas), 200 and 64 channels.
3. The reporter's 834 s clip (issue attachment), both arms, two runs each: where do
   the transcripts differ, and are runs repeatable.

Results: /kaggle/working/out (haas_800.json, logs).
"""
import difflib, io, json, os, re, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

SCRIPT_VERSION = "haas-800-gpu-v1"
# v1 ran 2026-12-28 on diag/800-ssm-conv-20261228 (098b7ce03, ggml de9c5608): 150/150 + 160/160 kernel cases,
# NeMo ids 8/8 both modes and arms, 140 s decode 4.33 -> 0.39 s.
REF = os.environ.get("CRISPASR_BRANCH", "main")
CLIP_ZIP = "https://github.com/user-attachments/files/36908192/haas_ab_results.zip"
CLIP_ZIP_SHA = "6b5718e1f0aa2f0a"  # sha256 prefix of the attachment as downloaded for the issue
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
cands = [Path(p) for p in ("/kaggle/temp", "/tmp")]
for c in cands:
    c.mkdir(parents=True, exist_ok=True)
ROOT = max(cands, key=lambda p: shutil.disk_usage(p).free)
CR = ROOT / "CrispASR"
res = {"version": SCRIPT_VERSION, "ref": REF, "started": time.strftime("%F %T")}


def save():
    (OUT / "haas_800.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def run(cmd, log, env=None, timeout=10800):
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    return r.returncode, time.time() - t0, Path(log).read_text(errors="replace")


if not CR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-b", REF, "https://github.com/CrispStrobe/CrispASR.git", str(CR)],
                   check=True)
    subprocess.run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=str(CR), check=True)
sys.path.insert(0, str(CR / "tools" / "kaggle"))
import kaggle_harness as kh  # noqa: E402

kh.init_progress()
kh.install_build_toolchain()
res["head"] = subprocess.run(["git", "-C", str(CR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
res["ggml"] = subprocess.run(["git", "-C", str(CR / "ggml"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
res["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip()
print(SCRIPT_VERSION, res, flush=True)
save()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)

# ---- 1. haas_bench (builds crispasr + crispasr-diff with CUDA) ----
SCR = ROOT / "scratch"
BENCH_OUT = OUT / "bench"
env = dict(os.environ, HEAVY_SCRATCH=str(SCR), HEAVY_OUT=str(BENCH_OUT), HF_HOME=str(SCR / "hf"), PYTHONUNBUFFERED="1")
ARMS = {"loops": {"CRISPASR_HAAS_GGML_DECODE": "0", "CRISPASR_PARAKEET_DECODE_TIMING": "1"},
        "ggml": {"CRISPASR_HAAS_GGML_DECODE": "1", "CRISPASR_PARAKEET_DECODE_TIMING": "1"}}
with kh.build_heartbeat("haas_bench", interval_s=300):
    rc, dt, _ = run([sys.executable, "-u", CR / "tools" / "ci-heavy" / "haas_bench.py", "--arms", json.dumps(ARMS),
                     "--quants", "q8_0"], OUT / "haas_bench.log", env=env)
res["bench_rc"], res["bench_s"] = rc, round(dt)
bj = BENCH_OUT / "haas_bench.json"
if bj.exists():
    b = json.loads(bj.read_text())
    res["bench"] = {k: b.get(k) for k in ("median", "failures", "diffs")}
labels, rejects = {}, []
for log in sorted(BENCH_OUT.glob("run-*.log")):
    t = log.read_text(errors="replace")
    arm = log.name.split("-")[1]
    for m in re.findall(r"tdt_decode [\d.]+ ms \(([^,]+(?:, joint \w+)?), T_enc=\d+, \d+ tokens, enc_proj=[\d.]+ ms (\w+)\)", t):
        labels.setdefault(arm, set()).add(" / ".join(m))
    rejects += [f"{log.name}: {ln}" for ln in t.splitlines() if "rejects" in ln or "CPU loops" in ln]
res["labels"] = {k: sorted(v) for k, v in labels.items()}
res["kda_rejects"] = rejects[:20]
save()
print("bench rc", rc, res.get("labels"), "rejects", len(rejects), flush=True)

# ---- 2. test-backend-ops in the same build tree ----
bd = SCR / "haas-bench" / "build"
rc, _, t = run(["cmake", "-S", CR, "-B", bd, "-DGGML_BUILD_TESTS=ON"], OUT / "tbo-cmake.log")
with kh.build_heartbeat("test-backend-ops", interval_s=120):
    rc, dt, t = run(["cmake", "--build", bd, "--target", "test-backend-ops", "-j", "2"], OUT / "tbo-build.log")
res["tbo_build"] = [rc, round(dt)]
tbo = sorted(bd.rglob("test-backend-ops"), key=lambda p: (not p.is_file(), len(str(p))))
res["tbo"] = {}
if tbo and tbo[0].is_file():
    for op in ("SSM_CONV", "SSM_CONV_BIAS_SILU"):
        rc, _, t = run([tbo[0], "test", "-b", "CUDA0", "-o", op], OUT / f"tbo-{op}.log", timeout=3600)
        ok = len(re.findall(r"\bOK\b", t)); fail = len(re.findall(r"\bFAIL\b", t))
        unsup = len(re.findall(r"not supported", t))
        res["tbo"][op] = {"rc": rc, "ok": ok, "fail": fail, "not_supported": unsup,
                          "c320": [ln.strip() for ln in t.splitlines() if ",320," in ln.replace(" ", "")][:12],
                          "summary": [ln for ln in t.splitlines() if "tests passed" in ln or "Backend" in ln][-3:]}
save()
print("tbo", json.dumps(res["tbo"])[:1500], flush=True)

# ---- 3. the reporter's clip ----
cli = bd / "bin" / "crispasr"
model = next((SCR / "haas-bench" / "m").glob("haas-ja-v1.5-q8_0.gguf"))
data = urllib.request.urlopen(CLIP_ZIP, timeout=600).read()
import hashlib
res["clip_zip_sha"] = hashlib.sha256(data).hexdigest()
assert res["clip_zip_sha"].startswith(CLIP_ZIP_SHA), "attachment changed"
cd = ROOT / "clip"; cd.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(data)) as z:
    (cd / "base.mkv").write_bytes(z.read("base.mkv"))
    for arm in "AB":
        res[f"reporter_{arm}"] = z.read(f"haas_ab_results/pair_01_{arm}/transcript.txt").decode("utf-8")
wav = cd / "base.wav"
subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", cd / "base.mkv", "-ac", "1", "-ar", "16000", wav],
               check=True)
texts = {}
for rep in range(2):
    for arm, aenv in ARMS.items():
        stem = cd / f"{arm}-{rep}"
        rc, wall, log = run([cli, "--backend", "haas", "-m", model, "-f", wav, "-otxt", "-of", stem, "-t", "4"],
                            OUT / f"clip-{arm}-{rep}.log", env=dict(os.environ, **aenv))
        txt = stem.with_suffix(".txt").read_text() if stem.with_suffix(".txt").exists() else ""
        texts.setdefault(arm, []).append(txt)
        res.setdefault("clip_runs", []).append({"arm": arm, "rep": rep, "rc": rc, "wall_s": round(wall, 2),
                                                "labels": sorted(set(re.findall(r"\((kda [^)]*?|scalar|ggml), T_enc", log)))})
        save()


def cmp(a, b):
    a = "".join(a.split()); b = "".join(b.split())
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
    return {"len": [len(a), len(b)], "regions": len(ops), "ratio": round(sm.ratio(), 4),
            "first": [(a[max(0, i1 - 8):i2 + 8], b[max(0, j1 - 8):j2 + 8]) for _, i1, i2, j1, j2 in ops[:8]]}


res["clip"] = {
    "loops_repeatable": len(set(texts["loops"])) == 1, "ggml_repeatable": len(set(texts["ggml"])) == 1,
    "loops_vs_ggml": cmp(texts["loops"][0], texts["ggml"][0]),
    "loops_vs_reporter_A": cmp(texts["loops"][0], res["reporter_A"]),
    "ggml_vs_reporter_B": cmp(texts["ggml"][0], res["reporter_B"]),
    "texts": {k: v[0] for k, v in texts.items()},
}
res["finished"] = time.strftime("%F %T")
save()
print(json.dumps({k: res["clip"][k] for k in res["clip"] if k != "texts"}, ensure_ascii=False, indent=1), flush=True)
