#!/usr/bin/env python3
"""Pokka multilingual validation (Mini + 421M flagship) and v2 GGUF staging, one heavy CPU job.

  1. build crispasr (+ crispasr-quantize)
  2. snapshot bgub/pokka (weights, Vocos, voices, frontend, and the upstream q8 bundles for the control arm)
  3. convert Mini + flagship with the multilingual frontend (F32 -> F16, Q8_0, Q4_K) and require every model
     tensor to be byte-identical to the published v1 file it replaces (only frontend.* blobs may change)
  4. per language: crispasr pokka-tts (default preset voice of that language) and, as the control arm, the
     upstream engine (pokka-tts 1.0.5, PokkaTTS.generate on the official q8 bundle); both transcribed by
     whisper-large-v3-turbo with the language forced; CER on casefolded, punctuation-free text
  5. --stage: upload the v2 files as Hugging Face pull requests on cstr/pokka-mini-GGUF and cstr/pokka-GGUF
     (merged only after review)

  python tools/ci-heavy/pokka_multilingual_job.py [--stage]
Env: HEAVY_OUT, HEAVY_SCRATCH, HF_TOKEN. Output: $HEAVY_OUT/result.json + summary.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pokka_mini_job as mj  # noqa: E402
from rumble2_validate import run, sha256  # noqa: E402

ROOT = mj.ROOT
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "pokka-ml-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "pokka-ml-scratch"))
PATTERNS = ["pokka-mini-pytorch/*", "pokka-pytorch/*", "pokka-vocos/*", "pokka-mini-q8/*", "pokka-mini-q8/voices/*",
            "pokka-mini-q8/voices/presets/*", "pokka-mini-q8/assets/*", "pokka-q8/*", "pokka-q8/voices/*",
            "pokka-q8/voices/presets/*", "pokka-q8/assets/*", "frontend/*", "frontend/assets/*",
            "voices/ATTRIBUTION.md", "LICENSE"]
MODELS = {"mini": ("cstr/pokka-mini-GGUF", "pokka-mini", "mini"), "flagship": ("cstr/pokka-GGUF", "pokka", "pokka")}
WHISPER = "openai/whisper-large-v3-turbo"
# one everyday sentence per language (no digits: number handling is covered by the token-parity corpora)
SENT = {
    "en": "The weather is lovely today, so we are going for a walk in the park.",
    "de": "Das Wetter ist heute schön, deshalb gehen wir im Park spazieren.",
    "fr": "Il fait beau aujourd'hui, alors nous allons nous promener dans le parc.",
    "es": "Hoy hace buen tiempo, así que vamos a dar un paseo por el parque.",
    "pt": "O tempo está ótimo hoje, então vamos passear no parque.",
    "it": "Oggi il tempo è bello, quindi andiamo a fare una passeggiata nel parco.",
    "nl": "Het weer is vandaag mooi, dus we gaan wandelen in het park.",
    "pl": "Dzisiaj jest piękna pogoda, więc idziemy na spacer do parku.",
    "cs": "Dnes je krásné počasí, takže jdeme na procházku do parku.",
    "ru": "Сегодня прекрасная погода, поэтому мы идём гулять в парк.",
    "uk": "Сьогодні чудова погода, тому ми йдемо гуляти в парк.",
    "tr": "Bugün hava çok güzel, bu yüzden parkta yürüyüşe çıkıyoruz.",
    "id": "Cuaca hari ini sangat cerah, jadi kami berjalan-jalan di taman.",
    "vi": "Hôm nay thời tiết rất đẹp, vì vậy chúng tôi đi dạo trong công viên.",
    "ar": "الطقس جميل اليوم، لذلك سنذهب في نزهة في الحديقة.",
    "fa": "امروز هوا خیلی خوب است، پس به پارک می‌رویم.",
    "ur": "آج موسم بہت اچھا ہے، اس لیے ہم پارک میں سیر کرنے جا رہے ہیں۔",
    "hi": "आज मौसम बहुत अच्छा है, इसलिए हम पार्क में टहलने जा रहे हैं।",
    "bn": "আজ আবহাওয়া খুব সুন্দর, তাই আমরা পার্কে হাঁটতে যাচ্ছি।",
    "th": "วันนี้อากาศดีมาก เราจึงไปเดินเล่นในสวนสาธารณะ",
    "zh": "今天天气很好，所以我们去公园散步。",
    "yue": "今日天氣好好，所以我哋去公園散步。",
    "ko": "오늘 날씨가 아주 좋아서 우리는 공원에 산책하러 갑니다.",
    "sv": "Vädret är fint idag, så vi går på promenad i parken.",
    "ja": "今日はいい天気なので、公園へ散歩に行きます。",
}
WHISPER_LANG = {"yue": "cantonese", "fa": "persian"}
# second sentence per language for --sweep (more text per seed)
SENT2 = {
    "hi": "मेरे भाई ने कल शाम को बाज़ार से ताज़ी सब्ज़ियाँ और फल खरीदे।",
    "bn": "আমার ভাই গতকাল সন্ধ্যায় বাজার থেকে তাজা সবজি আর ফল কিনেছে।",
    "en": "My brother bought fresh vegetables and fruit at the market yesterday evening.",
    "de": "Mein Bruder hat gestern Abend frisches Gemüse und Obst auf dem Markt gekauft.",
    "ja": "兄は昨日の夕方、市場で新鮮な野菜と果物を買いました。",
}


def save(res):
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def sh(cmd, log, env=None, timeout=7200):
    with open(log, "w") as f:
        p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                           env={**os.environ, **(env or {})})
    return p.returncode, Path(log).read_text(errors="replace")


def build():
    bd = SCR / "build"
    rc, txt = sh(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON",
                  "-DCRISPASR_BUILD_TESTS=OFF", "-DCRISPASR_BUILD_SERVER=OFF"], OUT / "cmake.log")
    if rc:
        raise SystemExit("cmake failed:\n" + txt[-3000:])
    rc, txt = sh(["cmake", "--build", bd, "--target", "crispasr", "crispasr-quantize", "-j", str(os.cpu_count() or 4)],
                 OUT / "build.log", timeout=10800)
    if rc:
        raise SystemExit("build failed:\n" + txt[-4000:])
    return bd / "bin"


def snapshot():
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(mj.HF_REPO, revision=mj.HF_REVISION, allow_patterns=PATTERNS,
                                  local_dir=str(SCR / "bgub-pokka")))


# Derived at conversion time with torch (convert-pokka-to-gguf.py compute_t_const): last-bit differences across
# CPUs / torch builds are expected, so it is compared numerically; every checkpoint tensor must be byte-identical.
DERIVED = {"flow_lm.flow_net.t_const"}


def compare_model_tensors(old_path, new_path):
    """-> list of problems (empty = identical except tolerated derived-tensor rounding)."""
    import gguf
    import numpy as np
    ro, rn = gguf.GGUFReader(str(old_path)), gguf.GGUFReader(str(new_path))
    old = {t.name: t for t in ro.tensors if not t.name.startswith("frontend.")}
    new = {t.name: t for t in rn.tensors if not t.name.startswith("frontend.")}
    bad = [f"missing {k}" for k in sorted(set(old) ^ set(new))]
    for k in sorted(set(old) & set(new)):
        a, b = old[k], new[k]
        if a.tensor_type != b.tensor_type or list(a.shape) != list(b.shape):
            bad.append(f"{k}: type/shape {a.tensor_type.name}{list(a.shape)} != {b.tensor_type.name}{list(b.shape)}")
        elif k in DERIVED:
            d = float(np.max(np.abs(np.asarray(a.data, np.float64) - np.asarray(b.data, np.float64))))
            if d > 1e-6:
                bad.append(f"{k}: max|d| {d:.3e} > 1e-6")
        elif hashlib.sha256(bytes(a.data)).digest() != hashlib.sha256(bytes(b.data)).digest():
            bad.append(f"{k}: bytes differ")
    return bad


def convert(root, bindir, res):
    from huggingface_hub import hf_hub_download
    conv = ROOT / "models" / "convert-pokka-to-gguf.py"
    gdir = SCR / "gguf"
    gdir.mkdir(parents=True, exist_ok=True)
    files = {}
    res["convert"] = {}
    for key, (repo, stem, _) in MODELS.items():
        variant = "mini" if key == "mini" else "flagship"
        f32 = gdir / f"{stem}-f32.gguf"
        run([sys.executable, conv, "--model-dir", root, "--variant", variant, "--dtype", "f32", "--output", f32],
            log=OUT / f"convert-{key}-f32.log", env={"TMPDIR": str(SCR)})
        f16 = gdir / f"{stem}-f16.gguf"
        run([sys.executable, conv, "--model-dir", root, "--variant", variant, "--dtype", "f16", "--output", f16],
            log=OUT / f"convert-{key}-f16.log", env={"TMPDIR": str(SCR)})
        out = {"f16": f16}
        for q in ("q8_0", "q4_k"):
            out[q] = gdir / f"{stem}-{q}.gguf"
            run([bindir / "crispasr-quantize", f32, out[q], q], log=OUT / f"quantize-{key}-{q}.log")
        f32.unlink()
        for q, f in out.items():
            old = Path(hf_hub_download(repo, f.name, local_dir=str(SCR / "v1" / key)))
            problems = compare_model_tensors(old, f)
            same = not problems
            res["convert"][f"{key}/{q}"] = {"file": f.name, "bytes": f.stat().st_size, "sha256": sha256(f),
                                            "model_tensors_identical_to_v1": same, "problems": problems[:20]}
            old.unlink()
            print(f"convert {key}/{q}: model tensors identical to v1: {same} {problems[:8]}", flush=True)
            if not same:
                raise SystemExit(f"{f.name}: model tensors differ from the published v1 file")
            save(res)
        files[key] = out
    return files


def norm_text(s, lang):
    s = unicodedata.normalize("NFKC", s).casefold()
    if lang in ("zh", "yue"):
        try:
            from opencc import OpenCC
            s = OpenCC("t2s").convert(s)
        except Exception:
            pass
    s = "".join(c for c in s if not unicodedata.category(c).startswith(("P", "S")))
    return re.sub(r"\s+", "" if lang in ("zh", "yue", "th") else " ", s).strip()


def cer(ref, hyp, lang):
    a, b = norm_text(ref, lang), norm_text(hyp, lang)
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)] / max(1, len(a))


def voice_langs(root, bundle):
    reg = json.loads((root / bundle / "voices" / "voices.json").read_text())
    return sorted(reg.get("default_by_lang", {}))


def write_wav(path, x, sr=24000):
    import numpy as np
    pcm = (np.clip(np.asarray(x, dtype=np.float32), -1, 1) * 32767).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def synth_all(root, bindir, files, res):
    """crispasr arm (Q8_0) + upstream control arm per (model, language) -> wav paths."""
    import pokka
    d = OUT / "wav"
    d.mkdir(parents=True, exist_ok=True)
    jobs = []
    for key, (_, stem, bundle_variant) in MODELS.items():
        bundle = "pokka-mini-q8" if key == "mini" else "pokka-q8"
        langs = [lang for lang in voice_langs(root, bundle) if lang in SENT]
        tts = pokka.PokkaTTS.from_pretrained(str(root), variant=bundle_variant, backend="cpu")
        for lang in langs:
            ours = d / f"{key}-{lang}-crispasr.wav"
            t0 = time.time()
            p = subprocess.run([str(bindir / "crispasr"), "--backend", "pokka-tts", "-m", str(files[key]["q8_0"]),
                                "-l", lang, "--tts", SENT[lang], "--tts-output", str(ours), "-t",
                                str(os.cpu_count() or 4), "--speaker-identity", "synthetic"],
                               capture_output=True, text=True, timeout=1800)
            row = {"model": key, "lang": lang, "crispasr_rc": p.returncode, "crispasr_s": round(time.time() - t0, 1)}
            if p.returncode:
                row["crispasr_err"] = (p.stdout + p.stderr)[-500:]
            ref = d / f"{key}-{lang}-upstream.wav"
            try:
                wav, _ = tts.generate(SENT[lang], lang, temp=0.25)
                write_wav(ref, wav)
            except Exception as e:
                row["upstream_err"] = str(e)[:300]
            jobs.append(row)
            print(f"synth {row}", flush=True)
            res["synth"] = jobs
            save(res)
        del tts
    return jobs


def transcribe(jobs, res):
    import numpy as np
    import torch
    from scipy.signal import resample_poly
    from transformers import pipeline
    torch.set_num_threads(os.cpu_count() or 4)
    pipe = pipeline("automatic-speech-recognition", model=WHISPER, device="cpu", torch_dtype=torch.float32)
    d = OUT / "wav"
    for row in jobs:
        for arm in ("crispasr", "upstream"):
            p = d / f"{row['model']}-{row['lang']}-{arm}.wav"
            if not p.exists():
                continue
            with wave.open(str(p)) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            x = resample_poly(x, 2, 3).astype(np.float32)
            hyp = pipe({"raw": x, "sampling_rate": 16000},
                       generate_kwargs={"language": WHISPER_LANG.get(row["lang"], row["lang"]),
                                        "task": "transcribe"})["text"].strip()
            row[f"{arm}_asr"] = hyp
            row[f"{arm}_cer"] = round(cer(SENT[row["lang"]], hyp, row["lang"]), 3)
            row[f"{arm}_seconds"] = round(len(x) / 16000, 2)
        print(f"asr {row['model']}/{row['lang']}: crispasr CER {row.get('crispasr_cer')} "
              f"upstream CER {row.get('upstream_cer')} | {row.get('crispasr_asr')!r}", flush=True)
        save(res)


def stage(files, res):
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    res["staged"] = {}
    for key, (repo, _, _) in MODELS.items():
        ops = [CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f)) for f in files[key].values()]
        ci = api.create_commit(repo_id=repo, operations=ops, create_pr=True,
                               commit_message="v2: multilingual text frontend (model tensors unchanged)",
                               commit_description="frontend.fr_ipa / ru_stress / zh_phrases / readings.{zh,yue} "
                                                  "added; every model tensor byte-identical to v1.")
        res["staged"][repo] = getattr(ci, "pr_url", None) or str(ci)
        save(res)
        print(f"staged {repo}: {res['staged'][repo]}", flush=True)


def sweep(bindir, spec, seeds, revision, res):
    """Seed sweep: crispasr Q8_0 / F16 (v2 GGUFs from `revision`) vs the upstream engine, mean CER per arm."""
    import statistics

    import numpy as np
    import pokka
    import torch
    from huggingface_hub import hf_hub_download
    from scipy.signal import resample_poly
    from transformers import pipeline
    torch.set_num_threads(os.cpu_count() or 4)
    root = snapshot()
    env = dict(os.environ)
    if any(lang == "ja" for _, lang in (x.split(":") for x in spec.split(","))):
        # Japanese: the Open JTalk dictionary companion, built from the installed pyopenjtalk-plus 0.4.1.post11
        # (every file sha256-pinned by tools/make_pokka_ja_dict.py)
        dict_gguf = SCR / "pokka-ja-dict.gguf"
        run([sys.executable, ROOT / "tools" / "make_pokka_ja_dict.py", "--from-installed", "--output", dict_gguf],
            log=OUT / "make_pokka_ja_dict.log")
        env["CRISPASR_POKKA_JA_DICT"] = str(dict_gguf)
        sudachi_gguf = SCR / "pokka-ja-sudachi.gguf"  # upstream's Sudachi passes (sudachipy 0.7.0 + core 20261015)
        run([sys.executable, ROOT / "tools" / "make_pokka_ja_dict.py", "--kind", "sudachi", "--output", sudachi_gguf],
            log=OUT / "make_pokka_ja_sudachi.log")
        env["CRISPASR_POKKA_JA_SUDACHI"] = str(sudachi_gguf)
    d = OUT / "sweep"
    d.mkdir(parents=True, exist_ok=True)
    pairs = [x.split(":") for x in spec.split(",")]
    rows = []
    for key in sorted({k for k, _ in pairs}):
        repo, stem, variant = MODELS[key]
        ggufs = {q: Path(hf_hub_download(repo, f"{stem}-{q}.gguf", revision=revision, local_dir=str(SCR / "v2" / key)))
                 for q in ("q8_0", "f16")}
        tts = pokka.PokkaTTS.from_pretrained(str(root), variant=variant, backend="cpu")
        for _, lang in [p for p in pairs if p[0] == key]:
            for si, text in enumerate([SENT[lang], SENT2.get(lang)]):
                if not text:
                    continue
                for seed in range(470, 470 + seeds):
                    for arm in ("q8_0", "f16", "upstream"):
                        wav = d / f"{key}-{lang}-{si}-{seed}-{arm}.wav"
                        if arm == "upstream":
                            x, _ = tts.generate(text, lang, temp=0.25, seed=seed)
                            write_wav(wav, x)
                        else:
                            subprocess.run([str(bindir / "crispasr"), "--backend", "pokka-tts", "-m", str(ggufs[arm]),
                                            "-l", lang, "--tts", text, "--tts-output", str(wav), "--seed", str(seed),
                                            "-t", str(os.cpu_count() or 4), "--speaker-identity", "synthetic"],
                                           capture_output=True, text=True, timeout=1800, env=env)
                        rows.append({"model": key, "lang": lang, "sentence": si, "seed": seed, "arm": arm,
                                     "wav": str(wav), "text": text})
        del tts
    pipe = pipeline("automatic-speech-recognition", model=WHISPER, device="cpu", torch_dtype=torch.float32)
    for r in rows:
        p = Path(r.pop("wav"))
        if not p.exists():
            r["cer"] = None
            continue
        with wave.open(str(p)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        x = resample_poly(x, 2, 3).astype(np.float32)
        hyp = pipe({"raw": x, "sampling_rate": 16000},
                   generate_kwargs={"language": WHISPER_LANG.get(r["lang"], r["lang"]), "task": "transcribe"})["text"]
        r["asr"] = hyp.strip()
        r["cer"] = round(cer(r["text"], hyp, r["lang"]), 3)
    res["sweep"] = {"revision": revision, "seeds": seeds, "rows": rows, "mean_cer": {}}
    for key, lang in pairs:
        for arm in ("q8_0", "f16", "upstream"):
            v = [r["cer"] for r in rows if (r["model"], r["lang"], r["arm"]) == (key, lang, arm) and r["cer"] is not None]
            res["sweep"]["mean_cer"][f"{key}/{lang}/{arm}"] = {"mean": round(statistics.mean(v), 3) if v else None,
                                                             "median": round(statistics.median(v), 3) if v else None,
                                                             "n": len(v)}
    save(res)


def summary(res):
    lines = ["# Pokka multilingual job", "", f"- crispasr {res.get('crispasr_commit')}"]
    for k, v in res.get("convert", {}).items():
        lines.append(f"- {k}: {v['file']} {v['bytes'] / 2**20:.0f} MiB tensors==v1 {v['model_tensors_identical_to_v1']}")
    for r in res.get("synth", []):
        lines.append(f"- {r['model']}/{r['lang']}: crispasr CER {r.get('crispasr_cer')} | upstream CER "
                     f"{r.get('upstream_cer')} | {r.get('crispasr_asr', r.get('crispasr_err', ''))!r}")
    for k, v in res.get("sweep", {}).get("mean_cer", {}).items():
        lines.append(f"- sweep {k}: {v}")
    for k, v in res.get("staged", {}).items():
        lines.append(f"- staged {k}: {v}")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--sweep", default="", help="e.g. mini:hi,flagship:hi,flagship:bn (seed sweep only)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--revision", default="refs/pr/1", help="HF revision holding the v2 GGUFs for --sweep")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    res = {"script": "pokka_multilingual_job",
           "crispasr_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                             text=True).stdout.strip()}
    save(res)
    try:
        bindir = build()
        if args.sweep:
            sweep(bindir, args.sweep, args.seeds, args.revision, res)
            return
        root = snapshot()
        files = convert(root, bindir, res)
        jobs = synth_all(root, bindir, files, res)
        transcribe(jobs, res)
        if args.stage:
            stage(files, res)
    finally:
        save(res)
        summary(res)


if __name__ == "__main__":
    main()
