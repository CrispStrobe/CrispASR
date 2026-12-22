#!/usr/bin/env python3
"""#743 LFM3-Audio-2B on a clean hosted CPU: acceptance + perf A/B of the gated levers.

Self-contained (no GGUF needs to be published): builds crispasr / crispasr-diff /
crispasr-quantize natively for the runner, downloads the pinned upstream
checkpoint, converts it with models/convert-lfm3-audio-to-gguf.py and quantizes
q8_0 + q4_k. Then:

  1. acceptance: the real CLI on jfk (en), ko-369 (ko) and the pinned FLEURS
     de_de/1581 clip, every quant (f16 once), transcripts recorded;
  2. parity: crispasr-diff against lfm3-audio/<stem>/ref.gguf from
     cstr/crispasr-regression-fixtures when the reference job has uploaded it;
  3. perf A/B: each arm is a separate process, arms interleaved, REPS rounds,
     median of encoder / prefill / per-token decode ms from the runtime's
     CRISPASR_LFM3_AUDIO_DEBUG summary line. Every arm must produce the
     baseline transcript or the run fails (a fast wrong answer is not a win).

  gh workflow run heavy-cpu.yml --ref <branch> -f script=tools/ci-heavy/lfm3_audio_bench.py \\
     -f timeout_minutes=200 \\
     -f pip="torch==2.11.0 transformers==5.27.1 numpy gguf==0.17.1 huggingface_hub safetensors"
"""
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "heavy-out"))
SCRATCH = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "heavy-scratch")) / "lfm3-bench"
OUT.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(SCRATCH)

MODEL_ID = "LiquidAI/LFM3-Audio-2B"
REVISION = "58b8831d"  # same pin as tools/reference_backends/lfm3_audio.py
FIXTURES = "cstr/crispasr-regression-fixtures"
FLEURS = ("cstr/crispasr-regression-fixtures", "0e0c4dfb541647af315f73c94c24c65394ccdabf",
          "fleurs-validation/de_de/1581.wav")
REPS = int(os.environ.get("LFM3_BENCH_REPS", "3"))
THREADS = str(os.cpu_count() or 4)

ARMS = {
    "legacy": {"CRISPASR_LFM3_AUDIO_FRESH_ALLOC": "1", "CRISPASR_LFM3_AUDIO_SPLIT_EMBED": "1"},
    "default": {},
    "repack": {"CRISPASR_LFM3_AUDIO_REPACK": "1"},
    "repack_kvf16": {"CRISPASR_LFM3_AUDIO_REPACK": "1", "CRISPASR_LFM3_AUDIO_KV_F16": "1"},
}
SUMMARY = re.compile(r"mel (\d+) frames ([\d.]+) ms \| encoder (\d+) tok ([\d.]+) ms \| prefill (\d+) tok ([\d.]+) ms"
                     r" \| decode (\d+) tok ([\d.]+) ms")


def run(cmd, tag, timeout=5400, env=None):
    log = OUT / (tag + ".log")
    with log.open("w") as f:
        r = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                           env=env)
    text = log.read_text(errors="replace")
    print(f"[{tag}] rc={r.returncode}\n{text[-1200:]}", flush=True)
    return r.returncode, text


def must(cmd, tag, **kw):
    rc, text = run(cmd, tag, **kw)
    assert rc == 0, f"{tag} failed rc={rc}"
    return text


# ---- build (native: the timings are for THIS runner's ISA) ----
build = SCRATCH / "build"
must(["cmake", "-S", ROOT, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON",
      "-DCRISPASR_BUILD_SERVER=OFF", "-DCRISPASR_BUILD_TESTS=OFF"], "configure")
must(["cmake", "--build", build, "--target", "crispasr", "crispasr-diff", "crispasr-quantize", "-j4"], "build",
     timeout=5400)
cli, diff, quant = build / "bin/crispasr", build / "bin/crispasr-diff", build / "bin/crispasr-quantize"

# ---- model: pinned checkpoint -> f16 -> q8_0, q4_k ----
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

src = Path(snapshot_download(MODEL_ID, revision=REVISION, cache_dir=SCRATCH / "hf",
                             allow_patterns=["*.json", "*.jinja", "model.safetensors", "*.py"]))
gg = {}
gg["f16"] = SCRATCH / "lfm3-audio-2b-f16.gguf"
conv_env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                PYTHONUNBUFFERED="1")
must([sys.executable, "-I", ROOT / "models/convert-lfm3-audio-to-gguf.py", "--input", src, "--output", gg["f16"]],
     "convert", env=conv_env)
for q in ("q8_0", "q4_k"):
    gg[q] = SCRATCH / f"lfm3-audio-2b-{q}.gguf"
    must([quant, gg["f16"], gg[q], q], "quantize-" + q)
sizes = {k: v.stat().st_size for k, v in gg.items()}

# ---- clips ----
clips = {"jfk": (ROOT / "samples/jfk.wav", "en"), "ko-369": (ROOT / "samples/ko-369.wav", "ko")}
try:
    de = hf_hub_download(FLEURS[0], FLEURS[2], revision=FLEURS[1], cache_dir=SCRATCH / "hf")
    clips["fleurs-de_de-1581"] = (Path(de), "de")  # stem of the hosted reference
except Exception as e:  # keep the run useful even if the pinned clip moved
    print("FLEURS clip unavailable:", e, flush=True)


def transcribe(model, wav, lang, env_extra, tag):
    env = dict(os.environ, CRISPASR_LFM3_AUDIO_DEBUG="1", **env_extra)
    stem = SCRATCH / "txt" / tag
    stem.parent.mkdir(exist_ok=True)
    txt = stem.with_suffix(".txt")
    if txt.exists():
        txt.unlink()
    rc, text = run([cli, "--backend", "lfm3-audio", "-m", model, "-f", wav, "-l", lang, "-t", THREADS, "-otxt", "-of",
                    stem], tag, env=env, timeout=3600)
    m = SUMMARY.search(text)
    out = " ".join(txt.read_text(errors="replace").split()) if txt.exists() else ""
    return rc, out, m


results = {"sizes": sizes, "threads": THREADS, "cpu": open("/proc/cpuinfo").read().split("model name")[1]
           .split("\n")[0].strip(": ") if os.path.exists("/proc/cpuinfo") else "", "acceptance": {}, "diff": {},
           "perf": {}}

# ---- 1. acceptance ----
for stem, (wav, lang) in clips.items():
    for q in ("f16", "q8_0", "q4_k"):
        rc, txt, _ = transcribe(gg[q], wav, lang, {}, f"asr-{stem}-{q}")
        results["acceptance"][f"{stem}/{q}"] = {"rc": rc, "text": txt}
        print(f"ACCEPT {stem:12s} {q:5s} rc={rc} {txt}", flush=True)

# ---- 2. parity vs the hosted blueprint reference (if uploaded) ----
for stem, (wav, _) in clips.items():
    try:
        ref = hf_hub_download(FIXTURES, f"lfm3-audio/{stem}/ref.gguf", repo_type="dataset",
                              cache_dir=SCRATCH / "hf")
    except Exception as e:
        print(f"no reference for {stem}: {type(e).__name__}", flush=True)
        continue
    for q in ("f16", "q4_k"):
        rc, text = run([diff, "lfm3-audio", gg[q], ref, wav], f"diff-{stem}-{q}", timeout=3600)
        summ = [ln for ln in text.splitlines() if ln.startswith("summary:")]
        fails = [ln for ln in text.splitlines() if ln.startswith("[FAIL]")]
        results["diff"][f"{stem}/{q}"] = {"rc": rc, "summary": summ[-1] if summ else "", "fails": fails[:20]}

# ---- 3. perf A/B (interleaved, separate processes) ----
wav, lang = clips["jfk"]
samples = {}
baseline = {}
for rep in range(REPS):
    for q in ("q4_k", "q8_0"):
        for arm, env in ARMS.items():
            rc, txt, m = transcribe(gg[q], wav, lang, env, f"perf-{q}-{arm}-{rep}")
            assert rc == 0 and m, f"{q}/{arm} rep {rep}: no result"
            key = f"{q}/{arm}"
            baseline.setdefault(q, txt)
            assert txt == baseline[q], f"{key}: transcript differs from the first arm: {txt!r} vs {baseline[q]!r}"
            n_dec = max(1, int(m.group(7)))
            samples.setdefault(key, []).append({"encoder_ms": float(m.group(4)), "prefill_ms": float(m.group(6)),
                                                "decode_ms_per_tok": float(m.group(8)) / n_dec})
for key, rows in samples.items():
    results["perf"][key] = {k: statistics.median(r[k] for r in rows) for k in rows[0]} | {"n": len(rows)}

(OUT / "lfm3_audio_bench.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
print("\n=== perf (median of %d, %s threads, %s) ===" % (REPS, THREADS, results["cpu"]))
print(f"{'arm':24s} {'encoder ms':>11s} {'prefill ms':>11s} {'decode ms/tok':>14s}")
for key, r in results["perf"].items():
    print(f"{key:24s} {r['encoder_ms']:11.0f} {r['prefill_ms']:11.0f} {r['decode_ms_per_tok']:14.1f}")
print("\n=== diff ===")
for key, r in results["diff"].items():
    print(key, r["summary"], *r["fails"][:5], sep="\n  ")
bad = [k for k, v in results["acceptance"].items() if v["rc"] != 0 or not v["text"]]
assert not bad, f"acceptance runs failed: {bad}"
