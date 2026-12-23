#!/usr/bin/env python3
"""#743 speech output (TTS) for LFM3-Audio-2B / LFM3-Omni-2B: codec GGUF, blueprint references, runtime diff.

Steps (each artifact is uploaded the moment it exists):

  1. Snapshot LiquidAI/LFM3-Audio-2B (pinned; model + audio_tokenizer, both checked against the HF LFS
     sha256) and LFM3-Omni-2B's audio_tokenizer/ only. Codec identity: LFS sha256, file bytes and the
     JSON header of the two codec checkpoints; config.json compared field by field.
  2. models/convert-liquid-codec-to-gguf.py from each snapshot -> lfm3-liquid-codec-f16.gguf (the two
     GGUFs must be byte-identical). With --publish: uploaded to cstr/lfm3-audio-2b-GGUF and
     cstr/lfm3-omni-2b-GGUF with a README section (idempotent marker block), anonymous readback + sha256.
  3. Blueprint references: tools/dump_reference.py --backend lfm3-tts (the card's TTS recipe, greedy speech
     codes, penalty 1.1 / window 4096, reveal orders recorded, codec stages) for each SENTENCES row ->
     lfm3-tts/<stem>/ref.gguf in cstr/crispasr-regression-fixtures (anonymous readback + sha256), plus the
     blueprint WAV (24 kHz).
  4. ASR of the blueprint WAVs (whisper-large-v3-turbo via transformers): does the blueprint itself speak?
  5. Build crispasr + crispasr-diff from this checkout; fetch the published lfm3-audio-2b F16 + Q8_0 GGUFs
     (converted before the maskgit_schedule / audio_eos_code keys existed: the runtime must default them).
  6. crispasr-diff lfm3-tts <model> <ref> <codec> on F16 and Q8_0 (pass 1 generation with forced reveal
     orders, pass 2 codec from the reference codes); the WAVs of both passes are kept.
  7. Our own synthesis with the card's sampling settings (crispasr-diff lfm3-tts-synth: temperature 1.0,
     top_k 128, penalty 1.1 / 4096, seeds 1 and 2) on F16 and Q8_0, plus the greedy pass-1 audio; every
     WAV is transcribed by whisper and by crispasr --backend lfm3-audio (Q8_0). Nothing is gated on the
     sampled outputs beyond being reported.

  python tools/ci-heavy/lfm3_tts_job.py [--publish] [--skip-runtime]
Env: HEAVY_OUT, HEAVY_SCRATCH, HF_TOKEN (write access to cstr/ for --publish).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rumble2_validate import run, sha256  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
AUDIO = ("LiquidAI/LFM3-Audio-2B", "58b8831d765fdb2e68e67595b0ff638616c7f8ce")  # == reference_backends/lfm3_tts.py
OMNI = ("LiquidAI/LFM3-Omni-2B", "481be81f08f3a8f6bec402b3f413a8f07fa9f660")    # == reference_backends/lfm3_omni.py
CODEC_DESTS = {"cstr/lfm3-audio-2b-GGUF": AUDIO[0], "cstr/lfm3-omni-2b-GGUF": OMNI[0]}
CODEC_NAME = "lfm3-liquid-codec-f16.gguf"
FIXTURES = "cstr/crispasr-regression-fixtures"
MODEL_GGUFS = {"f16": ("cstr/lfm3-audio-2b-GGUF", "lfm3-audio-2b-f16.gguf"),
               "q8_0": ("cstr/lfm3-audio-2b-GGUF", "lfm3-audio-2b-q8_0.gguf")}
# (stem, text, system-prompt language, voice, ISO code for ASR)
SENTENCES = [
    ("fox-en-female", "The quick brown fox jumps over the lazy dog.", "American English", "female", "en"),
    ("morgen-de-male", "Guten Morgen, wie geht es Ihnen heute?", "German", "male", "de"),
]
MAX_NEW_TOKENS = 256  # the card's TTS call
SYNTH_SEEDS = [1, 2]
WHISPER = "openai/whisper-large-v3-turbo"
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "lfm3-tts-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "lfm3-tts-scratch"))
ROW = re.compile(r"^\[(PASS|FAIL|SKIP)\]\s+(\S+)\s*(.*)$", re.M)
README_BEGIN, README_END = "<!-- lfm3-liquid-codec:begin -->", "<!-- lfm3-liquid-codec:end -->"


def norm_words(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    return "".join(c if not unicodedata.category(c).startswith("P") else " " for c in s).split()


def wer(ref, hyp):
    a, b = norm_words(ref), norm_words(hyp)
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)] / max(1, len(a))


def save(res):
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def readback(repo, name, expected, repo_type="model"):
    import hashlib

    import requests
    from huggingface_hub import hf_hub_url
    s = requests.Session()
    s.trust_env = False
    r = s.get(hf_hub_url(repo, name, repo_type=repo_type), stream=True, timeout=600)
    if r.status_code != 200:
        raise SystemExit(f"anonymous readback {repo}/{name}: HTTP {r.status_code}")
    h = hashlib.sha256()
    for b in r.iter_content(1 << 20):
        h.update(b)
    if h.hexdigest() != expected:
        raise SystemExit(f"anonymous readback {repo}/{name}: sha {h.hexdigest()} != {expected}")
    return True


def ref_meta(path):
    import gguf
    rd = gguf.GGUFReader(str(path))
    out = {}
    for f in rd.fields.values():
        if f.name.startswith("crispasr.ref.") and f.types and f.types[0] == gguf.GGUFValueType.STRING:
            out[f.name[len("crispasr.ref."):]] = bytes(f.parts[f.data[0]]).decode("utf-8")
    return out


def codec_section(src_repo):
    return f"""{README_BEGIN}
## Speech output: LiquidCodec companion (`{CODEC_NAME}`)

`{CODEC_NAME}` is the model's LiquidCodec audio tokenizer (`audio_tokenizer/` of
[{src_repo}](https://huggingface.co/{src_repo})) converted to GGUF for CrispASR's speech output
(text-to-speech): the language model's 12 speech codes per 80 ms frame are decoded into 24 kHz audio
by this file. It must sit **next to the model GGUF** (or be given with `CRISPASR_LFM3_CODEC=<path>`);
`-m auto` downloads it with the model. Speech recognition does not need it.

- Converted with `models/convert-liquid-codec-to-gguf.py` (F16 matrices; norms, biases, convolution
  kernels and the synthesis window in F32). It is published at F16 only, for every model quant.
- LFM3-Audio-2B and LFM3-Omni-2B ship byte-identical codec checkpoints, so this file is the same in
  `cstr/lfm3-audio-2b-GGUF` and `cstr/lfm3-omni-2b-GGUF`.
- CrispASR's speech output for LFM3 is in development; check the CrispASR release notes before relying
  on it. Licence: the LFM Open License v1.0 below applies to this file as to the other weights.
{README_END}
"""


def update_readme(api, repo, src_repo, work):
    from huggingface_hub import hf_hub_download
    p = Path(hf_hub_download(repo, "README.md", local_dir=work / repo.replace("/", "_"), force_download=True))
    text = p.read_text()
    sec = codec_section(src_repo)
    if README_BEGIN in text:
        text = re.sub(re.escape(README_BEGIN) + r".*?" + re.escape(README_END) + r"\n?", sec, text, flags=re.S)
    elif "\n## License and attribution" in text:
        text = text.replace("\n## License and attribution", "\n" + sec + "\n## License and attribution", 1)
    else:
        text = text.rstrip("\n") + "\n\n" + sec
    out = work / (repo.replace("/", "_") + "-README.md")
    out.write_text(text)
    return out


def main():
    publish = "--publish" in sys.argv[1:]
    skip_runtime = "--skip-runtime" in sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    (OUT / "wav").mkdir(exist_ok=True)
    res = {"audio": AUDIO, "omni": OMNI, "codec": {}, "refs": {}, "runtime": {}, "failures": []}
    fails = res["failures"]

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    api = HfApi(token=os.environ.get("HF_TOKEN"))

    # ---- 1. snapshots + codec identity ----
    a_dir = Path(snapshot_download(AUDIO[0], revision=AUDIO[1], local_dir=SCR / "hf" / "audio",
                                   allow_patterns=["model.safetensors", "audio_tokenizer/*", "*.json", "*.jinja",
                                                   "*.py", "LICENSE"]))
    o_dir = Path(snapshot_download(OMNI[0], revision=OMNI[1], local_dir=SCR / "hf" / "omni",
                                   allow_patterns=["audio_tokenizer/*", "config.json", "*liquid_codec.py",
                                                   "configuration_lfm3.py", "modeling_lfm3.py", "lfm3_conv.py"]))
    lfs = {}
    for repo, rev in (AUDIO, OMNI):
        lfs[repo] = {s.rfilename: (s.lfs.sha256 if s.lfs else None)
                     for s in api.model_info(repo, revision=rev, files_metadata=True).siblings}
    checks = {}
    for name, d, repo in (("audio_model", a_dir / "model.safetensors", AUDIO[0]),
                          ("audio_codec", a_dir / "audio_tokenizer" / "model.safetensors", AUDIO[0]),
                          ("omni_codec", o_dir / "audio_tokenizer" / "model.safetensors", OMNI[0])):
        key = "model.safetensors" if name == "audio_model" else "audio_tokenizer/model.safetensors"
        got = sha256(d)
        checks[name] = {"sha256": got, "lfs": lfs[repo][key], "ok": got == lfs[repo][key], "bytes": d.stat().st_size}
        if got != lfs[repo][key]:
            raise SystemExit(f"{name}: sha256 {got} != HF LFS {lfs[repo][key]}")
    ca = json.loads((a_dir / "audio_tokenizer" / "config.json").read_text())
    co = json.loads((o_dir / "audio_tokenizer" / "config.json").read_text())
    cfg_diff = {k: (ca.get(k), co.get(k)) for k in sorted(set(ca) | set(co)) if ca.get(k) != co.get(k)}
    hf_defaults = {"chunk_size_feed_forward", "id2label", "is_encoder_decoder", "label2id", "output_attentions",
                   "output_hidden_states", "problem_type", "return_dict"}
    res["codec"]["identity"] = {
        "files": checks,
        "weights_byte_identical": checks["audio_codec"]["sha256"] == checks["omni_codec"]["sha256"],
        "config_differences": {k: v for k, v in cfg_diff.items()},
        "config_semantically_identical": set(cfg_diff) <= hf_defaults,
    }
    print(f"codec identity: {res['codec']['identity']['weights_byte_identical']} weights, config diff keys "
          f"{sorted(cfg_diff)}", flush=True)
    if not res["codec"]["identity"]["weights_byte_identical"]:
        fails.append("Audio and Omni codec checkpoints differ")
    save(res)

    # ---- 2. codec GGUF ----
    ggufs = {}
    for tag, d in (("audio", a_dir), ("omni", o_dir)):
        out = SCR / f"codec-{tag}" / CODEC_NAME
        out.parent.mkdir(parents=True, exist_ok=True)
        run([sys.executable, "-I", ROOT / "models/convert-liquid-codec-to-gguf.py", "--input", d, "--self-test"],
            OUT / f"codec-selftest-{tag}.log")
        run([sys.executable, "-I", ROOT / "models/convert-liquid-codec-to-gguf.py", "--input", d, "--output", out],
            OUT / f"codec-convert-{tag}.log", env={"OMP_NUM_THREADS": "1", "TMPDIR": str(SCR)})
        ggufs[tag] = out
    codec_sha = sha256(ggufs["audio"])
    res["codec"]["gguf"] = {"name": CODEC_NAME, "bytes": ggufs["audio"].stat().st_size, "sha256": codec_sha,
                            "omni_sha256": sha256(ggufs["omni"])}
    res["codec"]["gguf"]["audio_omni_identical"] = codec_sha == res["codec"]["gguf"]["omni_sha256"]
    if not res["codec"]["gguf"]["audio_omni_identical"]:
        fails.append("codec GGUFs from the Audio and Omni snapshots differ")
    codec = ggufs["audio"]
    save(res)
    if publish:
        for dest, src_repo in CODEC_DESTS.items():
            readme = update_readme(api, dest, src_repo, SCR / "readme")
            api.upload_file(path_or_fileobj=str(codec), path_in_repo=CODEC_NAME, repo_id=dest,
                            commit_message=f"LiquidCodec companion GGUF for speech output (#743), from "
                                           f"{src_repo} audio_tokenizer/")
            api.upload_file(path_or_fileobj=str(readme), path_in_repo="README.md", repo_id=dest,
                            commit_message="README: the LiquidCodec companion file for speech output (#743)")
            readback(dest, CODEC_NAME, codec_sha)
            card = (api.model_info(dest, expand=["cardData"]).card_data or {})
            get = card.get if hasattr(card, "get") else (lambda k: getattr(card, k, None))
            sha = api.model_info(dest).sha
            res["codec"].setdefault("published", {})[dest] = {"commit": sha, "readback_sha256_ok": True,
                                                             "card_license": get("license"),
                                                             "card_license_name": get("license_name")}
            print(f"published {dest}/{CODEC_NAME} @ {sha} (readback ok)", flush=True)
        save(res)

    # ---- 3. blueprint references ----
    refs = {}
    for stem, text, lang, voice, iso in SENTENCES:
        rd = OUT / "refdump" / stem
        rd.mkdir(parents=True, exist_ok=True)
        ref, wav = rd / "ref.gguf", OUT / "wav" / f"{stem}-blueprint.wav"
        run([sys.executable, ROOT / "tools/dump_reference.py", "--backend", "lfm3-tts", "--model-dir", a_dir,
             "--max-new-tokens", str(MAX_NEW_TOKENS), "--output", ref], OUT / f"refdump-{stem}.log",
            env={"LFM3_TTS_TEXT": text, "LFM3_TTS_LANGUAGE": lang, "LFM3_TTS_VOICE": voice,
                 "LFM3_TTS_WAV": str(wav), "LFM3_TTS_SEED": "0"})
        meta = ref_meta(ref)
        r = {"text": text, "language": lang, "voice": voice, "sha256": sha256(ref), "bytes": ref.stat().st_size,
             "meta": {k: meta.get(k) for k in ("system_prompt", "prompt_text", "prompt_matches_contract", "n_frames",
                                               "n_sampled_frames", "reached_audio_eos", "stop_reason",
                                               "post_audio_text", "n_audio_samples", "self_checks",
                                               "transformers_version", "torch_version", "model_commit")},
             "wav": wav.name}
        refs[stem] = (ref, wav, iso, text)
        res["refs"][stem] = r
        if publish:
            path = f"lfm3-tts/{stem}/ref.gguf"
            ci = api.upload_file(path_or_fileobj=str(ref), path_in_repo=path, repo_id=FIXTURES, repo_type="dataset",
                                 commit_message=f"lfm3-tts blueprint reference {stem} (#743 TTS)")
            readback(FIXTURES, path, r["sha256"], repo_type="dataset")
            r["fixture"] = {"path": path, "commit": getattr(ci, "oid", None), "readback_sha256_ok": True}
            print(f"published {FIXTURES}/{path} (readback ok)", flush=True)
        save(res)
    # the self-hosted standalone codec dump reproduces the codec stages (first sentence)
    stem0 = SENTENCES[0][0]
    cref = OUT / "refdump" / stem0 / "codec-only.gguf"
    run([sys.executable, ROOT / "tools/reference_backends/lfm3_tts.py", "codec", "--model-dir", a_dir, "--codes",
         refs[stem0][0], "--output", cref], OUT / "codec-only.log")
    import gguf
    import numpy as np
    full = {t.name: np.asarray(t.data) for t in gguf.GGUFReader(str(refs[stem0][0])).tensors}
    solo = {t.name: np.asarray(t.data) for t in gguf.GGUFReader(str(cref)).tensors}
    res["codec_only_bit_exact"] = all(np.array_equal(full[k], solo[k]) for k in solo if k.startswith("codec_"))
    if not res["codec_only_bit_exact"]:
        fails.append("standalone codec dump differs from the full dump")
    del full, solo
    save(res)

    # ---- 4. whisper on the blueprint ----
    import torch
    from scipy.signal import resample_poly
    from transformers import pipeline
    torch.set_num_threads(os.cpu_count() or 4)
    asr = pipeline("automatic-speech-recognition", model=WHISPER, device="cpu", torch_dtype=torch.float32)

    def read_wav(p):
        import wave
        with wave.open(str(p), "rb") as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        return x, sr

    def whisper(p, iso):
        x, sr = read_wav(p)
        if sr == 24000:
            x = resample_poly(x, 2, 3).astype(np.float32)
        elif sr != 16000:
            raise SystemExit(f"{p}: unexpected rate {sr}")
        o = asr({"raw": x, "sampling_rate": 16000}, generate_kwargs={"language": iso, "task": "transcribe"})
        return o["text"].strip(), len(x) / 16000

    def to16k(p):
        import wave
        x, sr = read_wav(p)
        y = resample_poly(x, 2, 3) if sr == 24000 else x
        q = p.with_name(p.stem + "-16k.wav")
        with wave.open(str(q), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.clip(y, -1, 1) * 32767).round().astype("<i2").tobytes())
        return q

    for stem, (ref, wav, iso, text) in refs.items():
        hyp, dur = whisper(wav, iso)
        res["refs"][stem]["whisper"] = {"text": hyp, "wer": round(wer(text, hyp), 3), "seconds": round(dur, 2)}
        print(f"blueprint {stem}: whisper {hyp!r} (WER {wer(text, hyp):.2f})", flush=True)
        if wer(text, hyp) > 0.34:
            fails.append(f"blueprint {stem} is not intelligible to whisper: {hyp!r}")
    save(res)
    if skip_runtime:
        return 1 if fails else 0
    if a_dir.joinpath("model.safetensors").exists():
        a_dir.joinpath("model.safetensors").unlink()  # 4 GB; not needed any more

    # ---- 5. build + model GGUFs ----
    bd = SCR / "build"
    run(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF",
         "-DCRISPASR_BUILD_SERVER=OFF", "-DCRISPASR_BUILD_TESTS=OFF"], OUT / "cmake.log")
    run(["cmake", "--build", bd, "-j", str(os.cpu_count() or 4), "--target", "crispasr", "crispasr-diff"],
        OUT / "build.log")
    binp = lambda n: next(p for p in (bd / "bin" / n, bd / n) if p.exists())  # noqa: E731
    models = {}
    for q, (repo, name) in MODEL_GGUFS.items():
        p = Path(hf_hub_download(repo, name, local_dir=SCR / "models"))
        info = {s.rfilename: s for s in api.model_info(repo, files_metadata=True).siblings}[name]
        got = sha256(p)
        if info.lfs and got != info.lfs.sha256:
            raise SystemExit(f"{name}: sha256 {got} != HF LFS {info.lfs.sha256}")
        shutil.copy(codec, p.parent / CODEC_NAME)  # the runtime's default lookup: next to the model
        models[q] = p
        res["runtime"].setdefault("models", {})[q] = {"name": name, "sha256": got}
    save(res)

    # ---- 6. crispasr-diff lfm3-tts ----
    wavs = []  # (label, path, iso, text)
    for stem, (ref, wav, iso, text) in refs.items():
        wavs.append((f"{stem}/blueprint", wav, iso, text))
        for q, mp in models.items():
            pre = OUT / "wav" / f"{stem}-{q}-diff"
            d = run([binp("crispasr-diff"), "lfm3-tts", mp, ref, codec], OUT / f"diff-{stem}-{q}.log",
                    env={"CRISPASR_LFM3_TTS_DIFF_WAV": str(pre)}, check=False)
            rows = [{"status": s, "stage": st, "detail": dt.strip()} for s, st, dt in ROW.findall(d.stdout)]
            m = re.search(r"lfm3-tts summary: (\d+) pass, (\d+) fail, (\d+) skip", d.stdout)
            res["runtime"].setdefault("diff", {}).setdefault(stem, {})[q] = {
                "rc": d.returncode, "summary": m.group(0) if m else None, "rows": rows,
                "detail_lines": [ln for ln in d.stdout.splitlines() if ln.strip().startswith(("|mine|", "worst"))]}
            for suf in ("gen", "codec"):
                p = Path(f"{pre}-{suf}.wav")
                if p.exists():
                    wavs.append((f"{stem}/{q}/diff-{suf}", p, iso, text))
            save(res)

    # ---- 7. sampled synthesis ----
    for stem, (ref, wav, iso, text) in refs.items():
        lang, voice = res["refs"][stem]["language"], res["refs"][stem]["voice"]
        for q, mp in models.items():
            for seed in SYNTH_SEEDS:
                p = OUT / "wav" / f"{stem}-{q}-synth-seed{seed}.wav"
                s = run([binp("crispasr-diff"), "lfm3-tts-synth", mp, codec, p, text, lang, voice, str(seed)],
                        OUT / f"synth-{stem}-{q}-{seed}.log", check=False)
                if s.returncode == 0 and p.exists():
                    wavs.append((f"{stem}/{q}/synth-seed{seed}", p, iso, text))
                else:
                    res["runtime"].setdefault("synth_failures", []).append(f"{stem}/{q}/seed{seed} rc={s.returncode}")

    asr_rows = []
    for label, p, iso, text in wavs:
        hyp, dur = whisper(p, iso)
        p16 = to16k(p)
        of = SCR / "asr" / label.replace("/", "_")
        of.parent.mkdir(parents=True, exist_ok=True)
        c = run([binp("crispasr"), "--backend", "lfm3-audio", "-m", models["q8_0"], "-f", p16, "-l", iso,
                 "-t", str(os.cpu_count() or 4), "-otxt", "-of", of], OUT / f"asr-{label.replace('/', '_')}.log",
                check=False)
        txt = of.with_suffix(".txt")
        ours = txt.read_text(errors="replace").strip() if txt.exists() else f"(rc {c.returncode})"
        asr_rows.append({"wav": label, "file": p.name, "seconds": round(dur, 2), "whisper": hyp,
                         "whisper_wer": round(wer(text, hyp), 3), "lfm3_asr_q8_0": ours,
                         "lfm3_asr_wer": round(wer(text, ours), 3)})
        print(f"ASR {label}: whisper {hyp!r} | lfm3-audio {ours!r}", flush=True)
        save({**res, "asr": asr_rows})
    res["asr"] = asr_rows
    save(res)

    # ---- summary ----
    L = ["## #743 TTS tools run", "", f"codec: weights byte-identical {res['codec']['identity']['weights_byte_identical']}; "
         f"GGUF {CODEC_NAME} {res['codec']['gguf']['bytes'] / 1e6:.1f} MB sha256 {codec_sha} (Audio == Omni GGUF: "
         f"{res['codec']['gguf']['audio_omni_identical']})", ""]
    for stem, r in res["refs"].items():
        L.append(f"- ref {stem}: sha256 {r['sha256']}, frames {r['meta']['n_frames']} (+EOS "
                 f"{r['meta']['reached_audio_eos']}), stop {r['meta']['stop_reason']}, whisper "
                 f"{r.get('whisper', {}).get('text')!r}")
    for stem, by_q in res["runtime"].get("diff", {}).items():
        for q, d in by_q.items():
            L += ["", f"### diff {stem} {q}: {d['summary']} (rc {d['rc']})"]
            L += [f"- [{x['status']}] {x['stage']} {x['detail']}" for x in d["rows"]]
    L += ["", "| wav | s | whisper | WER | lfm3-audio Q8_0 ASR | WER |", "|---|---|---|---|---|---|"]
    L += [f"| {a['wav']} | {a['seconds']} | {a['whisper']} | {a['whisper_wer']} | {a['lfm3_asr_q8_0']} | "
          f"{a['lfm3_asr_wer']} |" for a in asr_rows]
    L += ["", f"failures: {fails or 'none'}"]
    with open(OUT / "summary.md", "a") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
