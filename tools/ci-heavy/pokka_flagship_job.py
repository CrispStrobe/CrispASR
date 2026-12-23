#!/usr/bin/env python3
"""Pokka (421M flagship) port validation + Pokka Mini/flagship CPU speed bench, one heavy CPU job.

  1. build crispasr / crispasr-diff / crispasr-quantize (Release, native CPU)
  2. snapshot bgub/pokka at the pinned revision (pokka-pytorch, pokka-vocos, voices, frontend; LFS sha256-checked)
  3. convert the flagship to F32 + F16 GGUF, quantize Q8_0 + Q4_K (crispasr-quantize per-arch policy)
  4. blueprint references (tools/dump_reference.py --backend pokka, POKKA_VARIANT=flagship, the pocket-tts fork's
     FlowLMModel + Pokka Vocos + Mimi encoder) for three preset-voice sentences and one cloned voice (samples/jfk.wav)
  5. crispasr-diff pokka: every quant x every reference
  6. TTS -> ASR roundtrips (crispasr pokka-tts -> crispasr parakeet-tdt-0.6b-v2 Q8_0) per quant, preset + cloned voice
  7. speed: Mini (cstr/pokka-mini-GGUF) and flagship, per quant, arms legacy vs cached step graph
     (CRISPASR_POKKA_STEP_GRAPH), interleaved, REPS rounds, separate processes; outputs of the arms must agree
  8. --publish-private: upload the flagship F16 / Q8_0 / Q4_K to a PRIVATE cstr/pokka-GGUF (made public only after
     the results are reviewed)

  python tools/ci-heavy/pokka_flagship_job.py [--publish-private] [--reps 3] [--threads 4]
Env: HEAVY_OUT, HEAVY_SCRATCH, HF_TOKEN (write, for --publish-private). Output: $HEAVY_OUT/result.json + summary.md.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pokka_mini_job as mj  # noqa: E402  (snapshot pins, fork(), wer())
from rumble2_validate import run, sha256  # noqa: E402

ROOT = mj.ROOT
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "pokka-flagship-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "pokka-flagship-scratch"))
PATTERNS = ["pokka-pytorch/*", "pokka-vocos/*", "pokka-q8/config.json", "pokka-q8/voices/*",
            "pokka-q8/voices/presets/*", "pokka-q8/tokenizer-v5.json", "frontend/*", "frontend/assets/*",
            "voices/ATTRIBUTION.md", "LICENSE"]
MINI_REPO = "cstr/pokka-mini-GGUF"
PRIVATE_REPO = "cstr/pokka-GGUF"
ASR_REPO, ASR_FILE = "cstr/parakeet-tdt-0.6b-v2-GGUF", "parakeet-tdt-0.6b-v2-q8_0.gguf"
QUANTS = ["f32", "f16", "q8_0", "q4_k"]
# (stem, text, voice, variety, clone wav)
REFS = [
    ("fox-en-us-f", "The quick brown fox jumps over the lazy dog.", "en-us-f", "", ""),
    ("readme-en-gb-m", "In 2026, lightweight speech models can finally run locally at real-time speed.", "en-gb-m",
     "en-GB", ""),
    ("heteronym-en-us-m", "Dr. Chen read the report at 3:45 PM and will read it again tomorrow.", "en-us-m", "en-US",
     ""),
    ("clone-jfk", "My fellow citizens, the quick brown fox jumps over the lazy dog.", "en-us-f", "", "samples/jfk.wav"),
]
ROUNDTRIP = [
    ("The quick brown fox jumps over the lazy dog.", "en", ""),
    ("In 2026, lightweight speech models can finally run locally at real-time speed.", "en-GB", ""),
    ("Please call Stella. Ask her to bring these things with her from the store.", "en", ""),
    ("My fellow citizens, the quick brown fox jumps over the lazy dog.", "en", "samples/jfk.wav"),
]
BENCH_TEXT = ("The old lighthouse keeper climbed the spiral stairs every evening, lit the great lamp, and watched "
              "the ships pass safely through the narrow channel below.")
ARMS = {"legacy": {"CRISPASR_POKKA_STEP_GRAPH": "0"}, "step_graph": {"CRISPASR_POKKA_STEP_GRAPH": "1"}}
CHUNK = re.compile(r"pokka-tts: prefix (\d+), (\d+) frames \(eos at (-?\d+)\), generate (\d+) ms, vocos (\d+) ms")


def save(res):
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def sh(cmd, log, env=None, timeout=7200):
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                           env={**os.environ, **(env or {})})
    return p.returncode, time.time() - t0, Path(log).read_text(errors="replace")


def build(res):
    bd = SCR / "build"
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DCRISPASR_BUILD_TESTS=OFF",
             "-DCRISPASR_BUILD_SERVER=OFF"]
    rc, _, txt = sh(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", *flags], OUT / "cmake.log")
    if rc:
        raise SystemExit("cmake failed:\n" + txt[-3000:])
    rc, dt, txt = sh(["cmake", "--build", bd, "--target", "crispasr", "crispasr-diff", "crispasr-quantize", "-j",
                      str(os.cpu_count() or 4)], OUT / "build.log", timeout=10800)
    if rc:
        raise SystemExit("build failed:\n" + txt[-4000:])
    res["build_seconds"] = round(dt)
    print(f"build ok ({dt:.0f} s)", flush=True)
    return bd / "bin"


def snapshot(res) -> Path:
    from huggingface_hub import HfApi, snapshot_download
    root = Path(snapshot_download(mj.HF_REPO, revision=mj.HF_REVISION, allow_patterns=PATTERNS,
                                  local_dir=str(SCR / "bgub-pokka")))
    info = HfApi().model_info(mj.HF_REPO, revision=mj.HF_REVISION, files_metadata=True)
    checked = {}
    for s in info.siblings:
        lfs = getattr(s, "lfs", None)
        p = root / s.rfilename
        if lfs is None or not p.is_file():
            continue
        want = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
        if sha256(p) != want:
            raise SystemExit(f"checkpoint sha256 mismatch {s.rfilename}")
        checked[s.rfilename] = want
    if not any(k.endswith("pokka-pytorch/model.safetensors") for k in checked):
        raise SystemExit("snapshot lacks pokka-pytorch/model.safetensors")
    res["snapshot"] = {"revision": mj.HF_REVISION, "lfs_sha256_verified": sorted(checked)}
    return root


def convert(root, bindir, res):
    gdir = SCR / "gguf"
    gdir.mkdir(parents=True, exist_ok=True)
    conv = ROOT / "models" / "convert-pokka-to-gguf.py"
    env = {"OMP_NUM_THREADS": "1", "TMPDIR": str(SCR)}
    res["gguf"] = {}
    files = {}
    for dt in ("f32", "f16"):
        out = gdir / f"pokka-{dt}.gguf"
        run([sys.executable, conv, "--model-dir", root, "--variant", "flagship", "--dtype", dt, "--output", out],
            log=OUT / f"convert-{dt}.log", env=env)
        files[dt] = out
    for q in ("q8_0", "q4_k"):
        out = gdir / f"pokka-{q}.gguf"
        run([bindir / "crispasr-quantize", files["f32"], out, q], log=OUT / f"quantize-{q}.log")
        files[q] = out
    for k, f in files.items():
        res["gguf"][k] = {"file": f.name, "bytes": f.stat().st_size, "sha256": sha256(f)}
    save(res)
    return files


def refdump(root, forkdir, res):
    res["refs"] = {}
    refs = {}
    for stem, text, voice, variety, clone in REFS:
        d = OUT / "refdump" / stem
        d.mkdir(parents=True, exist_ok=True)
        ref = d / "ref.gguf"
        env = {"POKKA_TEXT": text, "POKKA_VOICE": voice, "POKKA_VARIETY": variety, "POKKA_WAV": str(d / "ref.wav"),
               "POKKA_FORK": str(forkdir), "POKKA_VARIANT": "flagship", "POKKA_SEED": "470", "POKKA_TEMP": "0.25",
               "POKKA_CROSSCHECK": "0", "PYTHONUNBUFFERED": "1"}
        if clone:
            env["POKKA_VOICE_WAV"] = str(ROOT / clone)
        p = run([sys.executable, ROOT / "tools" / "dump_reference.py", "--backend", "pokka", "--model-dir", root,
                 "--output", ref], log=d / "dump.log", env=env, check=False)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("pokka ref:")), "")
        res["refs"][stem] = {"rc": p.returncode, "summary": line or p.stdout[-600:]}
        if p.returncode == 0:
            refs[stem] = ref
            res["refs"][stem]["sha256"] = sha256(ref)
        save(res)
    return refs


def diffs(bindir, files, refs, res):
    res["diff"] = {}
    for q, f in files.items():
        for stem, ref in refs.items():
            log = OUT / "diff" / f"{q}-{stem}.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            rc, dt, txt = sh([bindir / "crispasr-diff", "pokka", f, ref], log, timeout=7200)
            summ = next((ln for ln in txt.splitlines() if "pokka summary" in ln), f"rc={rc}")
            free = next((ln.strip() for ln in txt.splitlines() if "free-running " in ln), "")
            fails = [ln.split()[1] for ln in txt.splitlines() if ln.startswith("[FAIL]")]
            res["diff"][f"{q}/{stem}"] = {"summary": summ.strip(), "free_running": free, "failed_stages": fails,
                                          "seconds": round(dt)}
            print(f"diff {q}/{stem}: {summ.strip()} | {free}", flush=True)
            save(res)


def transcribe(bindir, asr, wav):
    p = subprocess.run([str(bindir / "crispasr"), "--backend", "parakeet", "-m", str(asr), "-f", str(wav), "-np", "-t",
                        str(os.cpu_count() or 4)], capture_output=True, text=True, timeout=1800)
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    return lines[-1].strip() if lines else ""


def tts(bindir, model, text, lang, clone, out, threads, env=None):
    cmd = [bindir / "crispasr", "--backend", "pokka-tts", "-m", model, "-l", lang, "--tts", text, "--tts-output", out,
           "-t", str(threads)]
    cmd += ["--voice", ROOT / clone, "--i-have-rights"] if clone else ["--speaker-identity", "synthetic"]
    t0 = time.time()
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=7200,
                       env={**os.environ, "CRISPASR_POKKA_DEBUG": "1", **(env or {})})
    return p.returncode, time.time() - t0, p.stdout + p.stderr


def roundtrips(bindir, files, asr, threads, res):
    res["roundtrip"] = {}
    d = OUT / "roundtrip"
    d.mkdir(parents=True, exist_ok=True)
    for q in ("f16", "q8_0", "q4_k"):
        for i, (text, lang, clone) in enumerate(ROUNDTRIP):
            wav = d / f"{q}-{i}.wav"
            rc, dt, log = tts(bindir, files[q], text, lang, clone, wav, threads)
            hyp = transcribe(bindir, asr, wav) if rc == 0 else f"TTS rc={rc}: {log[-300:]}"
            res["roundtrip"][f"{q}/{i}"] = {"text": text, "lang": lang, "clone": bool(clone), "asr": hyp,
                                            "wer": round(mj.wer(text, hyp), 3)}
            print(f"roundtrip {q}/{i}: {hyp!r}", flush=True)
            save(res)


def wav_samples(p):
    import numpy as np
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int32)


def bench(bindir, models, threads, reps, res):
    res["bench"] = {"threads": threads, "text": BENCH_TEXT, "runs": []}
    d = OUT / "bench"
    d.mkdir(parents=True, exist_ok=True)
    first = {}
    for rep in range(reps):
        for name, model in models.items():
            for arm, aenv in ARMS.items():
                wav = d / f"{name}-{arm}-{rep}.wav"
                rc, wall, log = tts(bindir, model, BENCH_TEXT, "en", "", wav, threads, env=aenv)
                m = [tuple(int(x) for x in g) for g in CHUNK.findall(log)]
                row = {"model": name, "arm": arm, "rep": rep, "rc": rc, "wall_s": round(wall, 2),
                       "frames": sum(x[1] for x in m), "generate_ms": sum(x[3] for x in m),
                       "vocos_ms": sum(x[4] for x in m)}
                if rc == 0:
                    s = wav_samples(wav)
                    key = name
                    if key not in first:
                        first[key] = s
                    elif len(first[key]) != len(s):
                        row["mismatch"] = f"length {len(s)} vs {len(first[key])}"
                    else:
                        row["max_abs_diff_vs_first"] = int(abs(s - first[key]).max())
                    wav.unlink()
                res["bench"]["runs"].append(row)
                print(f"bench {row}", flush=True)
                save(res)
    agg = {}
    for r in res["bench"]["runs"]:
        if r["rc"] == 0 and r["frames"]:
            agg.setdefault((r["model"], r["arm"]), []).append(r)
    res["bench"]["median"] = {}
    for (name, arm), rows in agg.items():
        gen = statistics.median(r["generate_ms"] / r["frames"] for r in rows)
        voc = statistics.median(r["vocos_ms"] for r in rows)
        frames = rows[0]["frames"]
        audio_s = frames * 0.08
        res["bench"]["median"][f"{name}/{arm}"] = {
            "ms_per_frame": round(gen, 2), "vocos_ms": round(voc), "frames": frames,
            "rtf_generate_plus_vocos": round((gen * frames + voc) / 1000 / audio_s, 3),
            "wall_s": round(statistics.median(r["wall_s"] for r in rows), 2)}
    save(res)


def publish_private(files, res):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(PRIVATE_REPO, private=True, exist_ok=True)
    if not api.model_info(PRIVATE_REPO).private:
        raise SystemExit(f"{PRIVATE_REPO} exists and is public: refusing to publish unreviewed files")
    res["published_private"] = {}
    for q in ("f16", "q8_0", "q4_k"):
        api.upload_file(path_or_fileobj=str(files[q]), path_in_repo=files[q].name, repo_id=PRIVATE_REPO,
                        commit_message=f"{files[q].name} (pending review)")
        res["published_private"][q] = files[q].name
        save(res)
    meta = {s.rfilename: s.lfs.sha256 for s in api.model_info(PRIVATE_REPO, files_metadata=True).siblings if s.lfs}
    for q in ("f16", "q8_0", "q4_k"):
        if meta.get(files[q].name) != res["gguf"][q]["sha256"]:
            raise SystemExit(f"{PRIVATE_REPO}/{files[q].name}: remote sha256 mismatch")
    res["published_private_sha256_ok"] = True
    save(res)


def summary(res):
    lines = ["# Pokka flagship job", "", f"- crispasr {res.get('crispasr_commit')}, cpu {res.get('cpu')}"]
    for k, v in res.get("gguf", {}).items():
        lines.append(f"- gguf {k}: {v['bytes'] / 2**20:.0f} MiB sha256 {v['sha256']}")
    for k, v in res.get("refs", {}).items():
        lines.append(f"- ref {k}: rc={v['rc']} {v['summary'][:300]}")
    for k, v in res.get("diff", {}).items():
        lines.append(f"- diff {k}: {v['summary']} | {v['free_running']} | fails {v['failed_stages'][:8]}")
    for k, v in res.get("roundtrip", {}).items():
        lines.append(f"- roundtrip {k}: {v['asr']!r} (WER {v['wer']})")
    for k, v in res.get("bench", {}).get("median", {}).items():
        lines.append(f"- bench {k}: {v}")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish-private", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    cpu = ""
    if os.path.exists("/proc/cpuinfo"):
        m = re.search(r"model name\s*:\s*(.+)", open("/proc/cpuinfo").read())
        cpu = m.group(1) if m else ""
    res = {"script": "pokka_flagship_job", "cpu": cpu, "nproc": os.cpu_count(),
           "crispasr_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                             text=True).stdout.strip()}
    save(res)
    try:
        bindir = build(res)
        save(res)
        root = snapshot(res)
        save(res)
        files = convert(root, bindir, res)
        forkdir = mj.fork()
        refs = refdump(root, forkdir, res)
        diffs(bindir, files, refs, res)
        from huggingface_hub import hf_hub_download
        asr = Path(hf_hub_download(ASR_REPO, ASR_FILE, local_dir=str(SCR / "asr")))
        roundtrips(bindir, files, asr, args.threads, res)
        models = {f"mini-{q}": Path(hf_hub_download(MINI_REPO, f"pokka-mini-{q}.gguf", local_dir=str(SCR / "mini")))
                  for q in ("f16", "q8_0", "q4_k")}
        models.update({f"flagship-{q}": files[q] for q in ("f16", "q8_0", "q4_k")})
        bench(bindir, models, args.threads, args.reps, res)
        if args.publish_private:
            publish_private(files, res)
    finally:
        save(res)
        summary(res)


if __name__ == "__main__":
    main()
