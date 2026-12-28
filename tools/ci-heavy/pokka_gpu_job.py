#!/usr/bin/env python3
"""Pokka TTS on a CUDA GPU: speed + GPU-vs-CPU parity (Mini + 421M, F16 + Q8_0), one heavy GPU job.

  1. build crispasr + crispasr-diff with GGML_CUDA (one CUDA arch; extra cmake flags from POKKA_CMAKE_FLAGS, a JSON
     list the Kaggle kernel fills from kaggle_harness: CUDA arch / compiler / ccache / mold)
  2. download the published GGUFs (cstr/pokka-mini-GGUF, cstr/pokka-GGUF: f16 + q8_0)
  3. per model x precision x sentence: crispasr pokka-tts on the GPU (--gpu-backend cuda) and on the CPU (--no-gpu),
     same seed (470), CRISPASR_POKKA_DEBUG=1 -> per-chunk generate / vocos ms, wall time, RTF, peak VRAM delta
     (nvidia-smi memory.used sampled during the GPU run)
  4. parity: GPU vs CPU audio (length, max |diff|, correlation, bit-identical flag) and whisper-large-v3-turbo CER
     of both arms vs the text (language forced; torch on CUDA when the GPU is sm_70+, else CPU)
  5. stage parity: blueprint references for one sentence per model (tools/dump_reference.py --backend pokka, the
     pocket-tts fork, CPU torch; no published pokka fixtures exist), then crispasr-diff pokka with
     CRISPASR_DIFF_USE_GPU=1 and =0 for every model x precision

  python tools/ci-heavy/pokka_gpu_job.py [--skip-stage-diff] [--langs en,de,...]
Env: HEAVY_OUT, HEAVY_SCRATCH, POKKA_CMAKE_FLAGS. Output: $HEAVY_OUT/result.json + summary.md.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pokka_mini_job as mj  # noqa: E402  (fork pin, HF pins)
import pokka_multilingual_job as ml  # noqa: E402  (sentences, CER, whisper ids)

ROOT = mj.ROOT
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "pokka-gpu-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "pokka-gpu-scratch"))
MODELS = {"mini": ("cstr/pokka-mini-GGUF", "pokka-mini"), "flagship": ("cstr/pokka-GGUF", "pokka")}
PRECS = ["f16", "q8_0"]
LANGS = ["en", "de", "fr", "es", "ru", "zh"]
BENCH_TEXT = ("The old lighthouse keeper climbed the spiral stairs every evening, lit the great lamp, and watched "
              "the ships pass safely through the narrow channel below.")  # == pokka_flagship_job.BENCH_TEXT
CHUNK = re.compile(r"pokka-tts: prefix (\d+), (\d+) frames \(eos at (-?\d+)\), generate (\d+) ms, vocos (\d+) ms")
SEED = 470
FRAME_S = 0.08  # one latent frame = 80 ms of audio
# stage-diff references: one preset-voice sentence per model (== pokka_mini_job / pokka_flagship_job "fox")
REF_STEM, REF_TEXT, REF_VOICE = "fox-en-us-f", "The quick brown fox jumps over the lazy dog.", "en-us-f"


def save(res):
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def sh(cmd, log, env=None, timeout=7200):
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                           env={**os.environ, **(env or {})})
    return p.returncode, time.time() - t0, Path(log).read_text(errors="replace")


def smi(query):
    p = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True,
                       text=True, timeout=30)
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]


def gpu_info():
    try:
        rows = smi("name,compute_cap,driver_version,memory.total")
    except Exception as e:
        return {"error": str(e)}
    gpus = [dict(zip(("name", "compute_cap", "driver", "memory_total_mib"), [x.strip() for x in r.split(",")]))
            for r in rows]
    return {"gpus": gpus}


class VramPeak:
    """Peak nvidia-smi memory.used on GPU 0 while the block runs, minus the value before it."""

    def __init__(self, period=0.1):
        self.period, self.peak, self.base, self._stop = period, None, None, threading.Event()

    def _read(self):
        try:
            return int(smi("memory.used")[0])
        except Exception:
            return None

    def _loop(self):
        while not self._stop.is_set():
            v = self._read()
            if v is not None and (self.peak is None or v > self.peak):
                self.peak = v
            self._stop.wait(self.period)

    def __enter__(self):
        self.base = self._read()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()

    def delta(self):
        return None if self.peak is None or self.base is None else self.peak - self.base


def build(res):
    bd = SCR / "build"
    extra = json.loads(os.environ.get("POKKA_CMAKE_FLAGS", "[]"))
    if not any(f.startswith("-DGGML_CUDA=") for f in extra):
        extra += ["-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75"]
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DCRISPASR_BUILD_TESTS=OFF",
             "-DCRISPASR_BUILD_SERVER=OFF", *extra]
    res["cmake_flags"] = flags
    rc, _, txt = sh(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", *flags], OUT / "cmake.log")
    if rc:
        raise SystemExit("cmake failed:\n" + txt[-3000:])
    jobs = os.environ.get("POKKA_BUILD_JOBS", "2")  # nvcc TUs are RAM-heavy (kaggle_harness.safe_build_jobs)
    rc, dt, txt = sh(["cmake", "--build", bd, "--target", "crispasr", "crispasr-diff", "-j", jobs],
                     OUT / "build.log", timeout=4 * 3600)
    if rc:
        raise SystemExit("build failed:\n" + txt[-4000:])
    res["build_seconds"] = round(dt)
    print(f"build ok ({dt:.0f} s)", flush=True)
    save(res)
    return bd / "bin"


def download(res, keys=tuple(MODELS)):
    from huggingface_hub import hf_hub_download
    files = {}
    for key, (repo, stem) in MODELS.items():
        if key not in keys:
            continue
        for q in PRECS:
            f = Path(hf_hub_download(repo, f"{stem}-{q}.gguf", local_dir=str(SCR / "gguf" / key)))
            files[(key, q)] = f
            res.setdefault("gguf", {})[f"{key}/{q}"] = {"repo": repo, "file": f.name, "bytes": f.stat().st_size,
                                                        "sha256": mj.sha256(f)}
    save(res)
    return files


def tts(bindir, model, text, lang, out, device):
    cmd = [bindir / "crispasr", "--backend", "pokka-tts", "-m", model, "-l", lang, "--tts", text, "--tts-output", out,
           "--seed", str(SEED), "-t", str(os.cpu_count() or 4), "--speaker-identity", "synthetic"]
    cmd += ["--gpu-backend", "cuda"] if device == "gpu" else ["--no-gpu"]
    env = {**os.environ, "CRISPASR_POKKA_DEBUG": "1", "CUDA_VISIBLE_DEVICES": "0"}
    t0 = time.time()
    if device == "gpu":
        with VramPeak() as vp:
            p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=3600, env=env)
        vram = vp.delta()
    else:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=3600, env=env)
        vram = None
    return p.returncode, time.time() - t0, p.stdout + p.stderr, vram


def read_wav(p):
    import numpy as np
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0, w.getframerate()


def compare(a_path, b_path):
    import numpy as np
    a, _ = read_wav(a_path)
    b, _ = read_wav(b_path)
    n = min(len(a), len(b))
    r = {"samples_gpu": len(a), "samples_cpu": len(b), "bit_identical": bool(len(a) == len(b) and np.array_equal(a, b))}
    if n:
        d = np.abs(a[:n] - b[:n])
        r["max_abs_diff"] = round(float(d.max()), 5)
        r["mean_abs_diff"] = round(float(d.mean()), 6)
        sa, sb = a[:n].std(), b[:n].std()
        r["corr"] = round(float(np.corrcoef(a[:n], b[:n])[0, 1]), 5) if sa > 0 and sb > 0 else None
    return r


def synth(bindir, files, langs, res):
    d = OUT / "wav"
    d.mkdir(parents=True, exist_ok=True)
    cases = [("bench", "en", BENCH_TEXT)] + [(lang, lang, ml.SENT[lang]) for lang in langs]
    res["runs"] = []
    for key in MODELS:
        for q in PRECS:
            for case, lang, text in cases:
                pair = {}
                for device in ("gpu", "cpu"):
                    wav = d / f"{key}-{q}-{case}-{device}.wav"
                    rc, wall, log, vram = tts(bindir, files[(key, q)], text, lang, wav, device)
                    (d / f"{key}-{q}-{case}-{device}.log").write_text(log)
                    m = [tuple(int(x) for x in g) for g in CHUNK.findall(log)]
                    frames, gen, voc = sum(x[1] for x in m), sum(x[3] for x in m), sum(x[4] for x in m)
                    row = {"model": key, "prec": q, "case": case, "lang": lang, "device": device, "rc": rc,
                           "wall_s": round(wall, 2), "chunks": len(m), "frames": frames, "generate_ms": gen,
                           "vocos_ms": voc, "vram_peak_delta_mib": vram,
                           "cuda_backend_used": "using preferred GPU backend: CUDA" in log,
                           "nan_in_log": bool(re.search(r"\bnan\b|NaN", log))}
                    if frames:
                        audio_s = frames * FRAME_S
                        row["gen_ms_per_frame"] = round(gen / frames, 2)
                        row["rtf_gen_vocos"] = round((gen + voc) / 1000 / audio_s, 3)
                        row["rtf_wall"] = round(wall / audio_s, 3)
                    if rc:
                        row["err"] = log[-800:]
                    pair[device] = wav if rc == 0 and wav.exists() else None
                    res["runs"].append(row)
                    print(f"run {row}", flush=True)
                    save(res)
                if pair.get("gpu") and pair.get("cpu"):
                    c = compare(pair["gpu"], pair["cpu"])
                    c.update(model=key, prec=q, case=case, lang=lang, text=text)
                    res.setdefault("parity", []).append(c)
                    print(f"parity {key}/{q}/{case}: {c}", flush=True)
                    save(res)


def transcribe(res):
    import numpy as np
    import torch
    from scipy.signal import resample_poly
    from transformers import pipeline
    cap = 0
    if torch.cuda.is_available():
        maj, mnr = torch.cuda.get_device_capability(0)
        cap = maj * 10 + mnr
    dev = "cuda:0" if cap >= 70 else "cpu"  # Kaggle torch dropped sm_60 (P100)
    torch.set_num_threads(os.cpu_count() or 4)
    pipe = pipeline("automatic-speech-recognition", model=ml.WHISPER, device=dev,
                    torch_dtype=torch.float16 if dev != "cpu" else torch.float32)
    res["whisper_device"] = dev
    d = OUT / "wav"
    for c in res.get("parity", []):
        hyps = {}
        for device in ("gpu", "cpu"):
            p = d / f"{c['model']}-{c['prec']}-{c['case']}-{device}.wav"
            x, sr = read_wav(p)
            x = resample_poly(x, 2, 3).astype(np.float32) if sr == 24000 else x.astype(np.float32)
            hyp = pipe({"raw": x, "sampling_rate": 16000}, generate_kwargs={
                "language": ml.WHISPER_LANG.get(c["lang"], c["lang"]), "task": "transcribe"})["text"].strip()
            hyps[device] = hyp
            c[f"asr_{device}"] = hyp
            c[f"cer_{device}"] = round(ml.cer(c["text"], hyp, c["lang"]), 3)
        c["cer_gpu_vs_cpu_asr"] = round(ml.cer(hyps["cpu"], hyps["gpu"], c["lang"]), 3)
        print(f"asr {c['model']}/{c['prec']}/{c['case']}: CER gpu {c['cer_gpu']} cpu {c['cer_cpu']} | "
              f"{hyps['gpu']!r} | {hyps['cpu']!r}", flush=True)
        save(res)
    del pipe
    if dev != "cpu":
        torch.cuda.empty_cache()


def stage_diff(bindir, files, res, keys=tuple(MODELS)):
    """Blueprint refs (fork, CPU torch) for one sentence per model, then crispasr-diff pokka on GPU and CPU."""
    forkdir = mj.fork()
    res["stage_diff"] = {"ref": {}, "diff": {}}
    refs = {}
    for key, variant in (("mini", "mini"), ("flagship", "flagship")):
        if key not in keys:
            continue
        rd = OUT / "refdump" / key
        rd.mkdir(parents=True, exist_ok=True)
        ref = rd / "ref.gguf"
        env = {"POKKA_TEXT": REF_TEXT, "POKKA_VOICE": REF_VOICE, "POKKA_VARIETY": "", "POKKA_FORK": str(forkdir),
               "POKKA_VARIANT": variant, "POKKA_SEED": str(SEED), "POKKA_TEMP": "0.25", "POKKA_CROSSCHECK": "0",
               "POKKA_WAV": str(rd / "ref.wav"), "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": ""}
        if os.environ.get("POKKA_VOCOS_STREAM_TOL"):  # the dumper's own vocoder self-check; recorded in its log
            env["POKKA_VOCOS_STREAM_TOL"] = os.environ["POKKA_VOCOS_STREAM_TOL"]
        rc, dt, txt = sh([sys.executable, ROOT / "tools" / "dump_reference.py", "--backend", "pokka", "--model-dir",
                          mj.HF_REPO, "--output", ref], rd / "dump.log", env={**env, "POKKA_REVISION": mj.HF_REVISION})
        line = next((ln for ln in txt.splitlines() if ln.startswith("pokka ref:")), "")
        vocos = next((ln.strip() for ln in txt.splitlines() if "vocos streaming" in ln), "")
        res["stage_diff"]["ref"][key] = {"rc": rc, "seconds": round(dt), "summary": line or txt[-600:],
                                         "vocos_self_check": vocos}
        save(res)
        if rc == 0 and ref.exists():
            refs[key] = ref
    for (key, q), f in files.items():
        if key not in refs:
            continue
        for device in ("gpu", "cpu"):
            log = OUT / "diff" / f"{key}-{q}-{device}.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            rc, dt, txt = sh([bindir / "crispasr-diff", "pokka", f, refs[key]], log,
                             env={"CRISPASR_DIFF_USE_GPU": "1" if device == "gpu" else "0",
                                  "CUDA_VISIBLE_DEVICES": "0"}, timeout=7200)
            summ = next((ln.strip() for ln in txt.splitlines() if "pokka summary" in ln), f"rc={rc}")
            free = next((ln.strip() for ln in txt.splitlines() if "free-running " in ln), "")
            fails = [ln.split()[1] for ln in txt.splitlines() if ln.startswith("[FAIL]") and len(ln.split()) > 1]
            res["stage_diff"]["diff"][f"{key}/{q}/{device}"] = {"rc": rc, "summary": summ, "free_running": free,
                                                                "failed_stages": fails, "seconds": round(dt)}
            print(f"diff {key}/{q}/{device}: {summ} | {free} | fails {fails[:10]}", flush=True)
            save(res)


def summary(res):
    L = ["# Pokka GPU job", "", f"- crispasr {res.get('crispasr_commit')} | gpu {res.get('gpu')} | "
         f"cpu {res.get('cpu')} x{res.get('nproc')} | build {res.get('build_seconds')} s | "
         f"whisper on {res.get('whisper_device')}", ""]
    L += ["## Speed (bench sentence + per-language rows)", "",
          "| model | prec | case | device | frames | gen ms/frame | vocos ms | RTF gen+vocos | wall s | RTF wall | "
          "VRAM peak delta MiB | rc |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res.get("runs", []):
        L.append(f"| {r['model']} | {r['prec']} | {r['case']} | {r['device']} | {r['frames']} | "
                 f"{r.get('gen_ms_per_frame')} | {r['vocos_ms']} | {r.get('rtf_gen_vocos')} | {r['wall_s']} | "
                 f"{r.get('rtf_wall')} | {r.get('vram_peak_delta_mib')} | {r['rc']} |")
    L += ["", "## GPU vs CPU parity (same seed)", "",
          "| model | prec | case | samples gpu/cpu | max abs diff | corr | bit-identical | CER gpu | CER cpu | "
          "CER gpu-asr vs cpu-asr |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in res.get("parity", []):
        L.append(f"| {c['model']} | {c['prec']} | {c['case']} | {c['samples_gpu']}/{c['samples_cpu']} | "
                 f"{c.get('max_abs_diff')} | {c.get('corr')} | {c['bit_identical']} | {c.get('cer_gpu')} | "
                 f"{c.get('cer_cpu')} | {c.get('cer_gpu_vs_cpu_asr')} |")
    sd = res.get("stage_diff")
    if sd:
        L += ["", "## crispasr-diff pokka (teacher-forced stages, ref " + REF_STEM + ")", ""]
        for k, v in sd.get("ref", {}).items():
            L.append(f"- ref {k}: rc={v['rc']} {v['summary'][:300]} | {v.get('vocos_self_check', '')}")
        for k, v in sd.get("diff", {}).items():
            L.append(f"- {k}: {v['summary']} | {v['free_running']} | fails {v['failed_stages'][:12]}")
    if res.get("error"):
        L += ["", f"ERROR: {res['error']}"]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-stage-diff", action="store_true")
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--stage-diff-only", action="store_true", help="build, download, stage diff; no synthesis/ASR")
    ap.add_argument("--models", default=",".join(MODELS), help="subset of " + ",".join(MODELS))
    args = ap.parse_args()
    keys = tuple(k for k in args.models.split(",") if k)
    assert keys and all(k in MODELS for k in keys), keys
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    cpu = ""
    if os.path.exists("/proc/cpuinfo"):
        m = re.search(r"model name\s*:\s*(.+)", open("/proc/cpuinfo").read())
        cpu = m.group(1) if m else ""
    res = {"script": "pokka_gpu_job", "cpu": cpu, "nproc": os.cpu_count(), "gpu": gpu_info(), "seed": SEED,
           "crispasr_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                             text=True).stdout.strip()}
    save(res)
    try:
        bindir = build(res)
        files = download(res, keys)
        if not args.stage_diff_only:
            synth(bindir, files, [x for x in args.langs.split(",") if x], res)
            try:
                transcribe(res)
            except Exception as e:  # keep the timing/parity results even if the ASR stack fails
                res["whisper_error"] = repr(e)[:800]
                print(f"whisper failed: {e!r}", flush=True)
        save(res)
        if not args.skip_stage_diff:
            try:
                stage_diff(bindir, files, res, keys)
            except (Exception, SystemExit) as e:
                res.setdefault("stage_diff", {})["error"] = repr(e)[:800]
                print(f"stage diff failed: {e!r}", flush=True)
    except (Exception, SystemExit) as e:
        res["error"] = repr(e)[-2000:]
        raise
    finally:
        save(res)
        summary(res)


if __name__ == "__main__":
    main()
