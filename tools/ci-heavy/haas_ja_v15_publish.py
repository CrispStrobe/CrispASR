#!/usr/bin/env python3
"""#744 third-intelligence/Haas-ja-v1.5: convert -> quantize -> NeMo stage diff per mode -> gated publish.

Haas-ja-v1.5 keeps v1.0's FastConformer encoder, KDA prediction network and
tokenizer, and adds a learned `intended` mode vector (added to the prediction
network input every step; `verbatim` = zero) and a speaker condition (focus mode,
not converted yet). Pipeline:

  * build crispasr, crispasr-diff, crispasr-quantize;
  * download the pinned .nemo and check it against its HF LFS sha256;
  * models/convert-haas-to-gguf.py -> F16; crispasr-quantize -> Q8_0, Q4_K;
  * the NeMo references made by tools/ci-heavy/haas_ja_v15_refdump.py (haas_asr's
    own model + haas_asr.transcribe, fp32) from the fixtures dataset at a pinned
    commit: haas-ja-v1.5/<clip>/ref-{verbatim,intended}.gguf;
  * per mode (CRISPASR_HAAS_MODE): crispasr-diff haas on F16 and Q8_0 (mel, every
    encoder block, encoder output and projection, prediction start step, joint at
    t=0, the mode guard and the full greedy token ids), and the CLI transcript for
    every quant, compared byte-for-byte with the NeMo text (the harness cannot see
    detokenisation such as dropping the space before punctuation);
  * v1.0 Q8_0 (cstr/Haas-ja-v1.0-GGUF) on the same clip, for comparison.

Gate (both modes): every F16 and Q8_0 diff row passes (token ids identical
included) and their CLI transcripts are byte-identical to the NeMo text; Q4_K
needs punctuation-insensitive CER 0 (whitespace and 、。，．！？・ / ASCII
punctuation stripped) and strict CER <= 0.03 (NFKC, whitespace ignored,
punctuation kept). Only then, with --publish, the files go to
cstr/Haas-ja-v1.5-GGUF with a model card, are read back anonymously and
hash-checked, and the card's licence is verified.

  python tools/ci-heavy/haas_ja_v15_publish.py              # gate only
  python tools/ci-heavy/haas_ja_v15_publish.py --publish    # HF_TOKEN with write access to cstr/
"""
from __future__ import annotations

import json
import os
import re
import string
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rumble2_validate import run, sha256  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = "third-intelligence/Haas-ja-v1.5"
REVISION = "47249ad0723ee1c8863f5c992325f7e83c69c6d0"
NEMO_FILE = "Haas-ja-v1.5.nemo"
NEMO_SHA256 = "1c1f202b7d832883c6e12e4866ef90cf3d4c1e30a46ce4f0a4616b5b7c81289d"  # HF LFS oid
DEST = "cstr/Haas-ja-v1.5-GGUF"
STEM = "haas-ja-v1.5"
FIXTURES = "cstr/crispasr-regression-fixtures"
REF_REVISION = "829b210aec470bc69f233b58ed48822a839f0a1b"  # dataset commit holding both refs (run 51056181211)
CLIPS = [  # stem, audio (fixtures MODEL repo @ tests/regression/manifest.json fixtures.revision)
    ("reazon_baseball_14s", "70853acda3351e3456f7ed53bd5845a221a6de69",
     "parakeet-tdt-0.6b-ja/reazon_baseball_14s/audio.wav"),
]
MODES = ["verbatim", "intended"]
QUANTS = ["f16", "q8_0", "q4_k"]
DIFF_QUANTS = ["f16", "q8_0"]
V10 = ("cstr/Haas-ja-v1.0-GGUF", "607fa1450398d589643fbb0e8bb1d0424af68d11", "haas-ja-v1.0-q8_0.gguf")
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "haas15-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "haas15-scratch"))
ROW = re.compile(r"^\[(PASS|FAIL|ERR |SKIP)\]\s+(\S+)\s*(.*)$", re.M)


def strict_chars(s):
    """NFKC, whitespace removed, punctuation kept: a punctuation or kanji change counts."""
    return [c for c in unicodedata.normalize("NFKC", s) if not c.isspace()]


PUNCT = set("、。，．！？・") | set(string.punctuation)
Q4_STRICT_CER_MAX = 0.03


def loose_chars(s):
    """strict_chars without punctuation: what Q4_K's near-tie flips may change."""
    return [c for c in strict_chars(s) if c not in PUNCT]


def strict_cer(hyp, ref, chars=strict_chars):
    a, b = chars(hyp), chars(ref)
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[len(b)] / max(1, len(b))


def ref_meta(path):
    import gguf
    import numpy as np
    rd = gguf.GGUFReader(str(path))

    def s(k):
        f = rd.fields.get(f"crispasr.reference.{k}")
        return bytes(f.parts[f.data[0]]).decode("utf-8") if f else ""

    ids = next((np.asarray(t.data).astype(int).tolist() for t in rd.tensors if t.name == "token_ids"), [])
    return {"transcript": s("transcript"), "mode": s("mode"), "haas_asr_version": s("haas_asr_version"),
            "nemo_version": s("nemo_version"), "torch_version": s("torch_version"), "n_token_ids": len(ids)}


def cli_text(binp, gguf_path, wav, log, mode):
    env = {"CRISPASR_HAAS_MODE": mode} if mode else {}
    p = run([binp("crispasr"), "--backend", "haas", "-m", gguf_path, "-f", wav, "-nt", "-np"], log,
            env=env, check=False, merge=False)
    lines = [line.strip() for line in p.stdout.splitlines() if line.strip()]
    return "".join(lines), lines, p.returncode


def readback(name, expected):
    import hashlib

    import requests
    from huggingface_hub import hf_hub_url
    s = requests.Session()
    s.trust_env = False
    r = s.get(hf_hub_url(DEST, name), stream=True, timeout=300)
    if r.status_code != 200:
        raise SystemExit(f"anonymous readback {name}: HTTP {r.status_code}")
    h = hashlib.sha256()
    for b in r.iter_content(1 << 20):
        h.update(b)
    if h.hexdigest() != expected:
        raise SystemExit(f"anonymous readback {name}: sha mismatch")


def main():
    publish = "--publish" in sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    res = {"repo": REPO, "revision": REVISION, "ref_revision": REF_REVISION, "clips": {}, "quants": {}}

    bd = SCR / "build"
    run(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF"],
        OUT / "cmake.log")
    run(["cmake", "--build", bd, "-j", str(os.cpu_count() or 4), "--target", "crispasr", "crispasr-diff",
         "crispasr-quantize"], OUT / "build.log")
    binp = lambda n: next(p for p in (bd / "bin" / n, bd / n) if p.exists())  # noqa: E731

    from huggingface_hub import HfApi, hf_hub_download
    nemo = Path(hf_hub_download(REPO, NEMO_FILE, revision=REVISION, local_dir=SCR / "hf"))
    got = sha256(nemo)
    res["nemo_sha256"] = got
    if got != NEMO_SHA256:
        raise SystemExit(f"{NEMO_FILE} sha256 {got} != HF LFS sha256 {NEMO_SHA256}")

    gg = {"f16": SCR / f"{STEM}-f16.gguf"}
    conv = run([sys.executable, ROOT / "models/convert-haas-to-gguf.py", "--nemo", nemo, "--output", gg["f16"]],
               OUT / "convert.log", env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    res["converter_skipped"] = re.findall(r"^\s+skip (\S+)", conv.stdout, re.M)
    nemo.unlink()  # 1.3 GB; the F16 is the source from here on
    for q in QUANTS[1:]:
        gg[q] = SCR / f"{STEM}-{q}.gguf"
        run([binp("crispasr-quantize"), gg["f16"], gg[q], q], OUT / f"quantize-{q}.log")
    for q, p in gg.items():
        res["quants"][q] = {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}
    v10 = Path(hf_hub_download(V10[0], V10[2], revision=V10[1], local_dir=SCR / "v10"))

    failures = []
    for stem, wav_rev, wav_path in CLIPS:
        wav = Path(hf_hub_download(FIXTURES, wav_path, revision=wav_rev, local_dir=SCR / "fixtures"))
        c = res["clips"].setdefault(stem, {"audio": wav_path, "audio_sha256": sha256(wav), "modes": {}})
        for mode in MODES:
            ref = Path(hf_hub_download(FIXTURES, f"haas-ja-v1.5/{stem}/ref-{mode}.gguf", repo_type="dataset",
                                       revision=REF_REVISION, local_dir=SCR / "refs"))
            meta = ref_meta(ref)
            m = c["modes"].setdefault(mode, {"reference": meta, "ref_sha256": sha256(ref)})
            ref_txt = meta["transcript"]
            if meta["mode"] != mode or not ref_txt:
                failures.append(f"{stem}/{mode}: reference archive mode {meta['mode']!r} / empty transcript")
            for q in QUANTS:
                r = m.setdefault(q, {})
                if q in DIFF_QUANTS:
                    d = run([binp("crispasr-diff"), "haas", gg[q], ref, wav], OUT / f"diff-{stem}-{mode}-{q}.log",
                            env={"CRISPASR_DIFF_NO_GPU": "1", "CRISPASR_HAAS_MODE": mode}, check=False)
                    rows = ROW.findall(d.stdout)
                    r["diff_rc"] = d.returncode
                    r["diff"] = [{"status": s.strip(), "stage": st, "detail": dt.strip()} for s, st, dt in rows]
                    bad = [st for s, st, _ in rows if s.strip() not in ("PASS", "SKIP")]
                    stages = {st for _, st, _ in rows}
                    if q in DIFF_QUANTS:
                        missing = [x for x in ("mel_spectrogram", "encoder_output", "pre_encode_output",
                                               "encoder_layer_23", "encoder_output_projected", "decoder_sos",
                                               "joint_sos_t0", "haas_mode", "token_ids") if x not in stages]
                        if d.returncode != 0 or bad or missing:
                            failures.append(f"{stem}/{mode}/{q} diff: rc={d.returncode} not-pass={bad} "
                                            f"missing={missing}")
                hyp, lines, rc = cli_text(binp, gg[q], wav, OUT / f"cli-{stem}-{mode}-{q}.log", mode)
                r.update(cli_text=hyp, cli_lines=lines, cli_rc=rc, byte_exact=(hyp == ref_txt),
                         strict_cer=strict_cer(hyp, ref_txt) if ref_txt else None,
                         punct_insensitive_cer=strict_cer(hyp, ref_txt, loose_chars) if ref_txt else None)
                if q == "q4_k":
                    ok = (rc == 0 and r["punct_insensitive_cer"] == 0.0
                          and r["strict_cer"] is not None and r["strict_cer"] <= Q4_STRICT_CER_MAX)
                    why = (f"punctuation-insensitive CER {r['punct_insensitive_cer']}, strict CER "
                           f"{r['strict_cer']} (max {Q4_STRICT_CER_MAX})")
                else:
                    ok = rc == 0 and r["byte_exact"]
                    why = f"not byte-identical to NeMo (strict CER {r['strict_cer']})"
                if not ok:
                    failures.append(f"{stem}/{mode}/{q}: CLI rc={rc}, {why}")
        hyp, lines, rc = cli_text(binp, v10, wav, OUT / f"cli-{stem}-v1.0-q8_0.log", None)
        c["v1.0_q8_0"] = {"cli_text": hyp, "cli_rc": rc,
                          "strict_cer_vs_v15_verbatim_ref": strict_cer(hyp, c["modes"]["verbatim"]["reference"]
                                                                      ["transcript"])}
    res["failures"] = failures
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    lines = [f"## {REPO} (#744) @ {REVISION[:12]}, references @ {REF_REVISION[:12]}", ""]
    for stem, c in res["clips"].items():
        lines += [f"### {stem}", "", "| mode | quant | CLI text | byte-exact vs NeMo | strict CER | punct-insensitive CER |",
                  "|---|---|---|---|---|---|"]
        for mode in MODES:
            m = c["modes"][mode]
            lines.append(f"| {mode} | NeMo ref | {m['reference']['transcript']} | | | |")
            for q in QUANTS:
                r = m[q]
                lines.append(f"| {mode} | {q} | {r['cli_text']} | {r['byte_exact']} | {r['strict_cer']} | "
                             f"{r['punct_insensitive_cer']} |")
        v = c["v1.0_q8_0"]
        lines += [f"| v1.0 | q8_0 | {v['cli_text']} | | {round(v['strict_cer_vs_v15_verbatim_ref'], 4)} vs v1.5 ref | |",
                  ""]
        for mode in MODES:
            for q in DIFF_QUANTS:
                lines.append(f"diff {mode}/{q} (rc {c['modes'][mode][q]['diff_rc']}):")
                lines += [f"- [{row['status']}] {row['stage']} {row['detail']}" for row in c["modes"][mode][q]["diff"]]
                lines.append("")
    lines += ["| file | MB | sha256 |", "|---|---|---|"]
    lines += [f"| {v['name']} | {v['bytes'] / 1e6:.0f} | {v['sha256']} |" for v in res["quants"].values()]
    lines += ["", f"converter skipped (speaker condition): {len(res['converter_skipped'])} tensors",
              f"failures: {failures or 'none'}"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if failures:
        return 1

    table = "\n".join(f"| `{v['name']}` | {v['bytes'] / 1e6:.0f} MB | `{v['sha256']}` |"
                      for v in res["quants"].values())
    clip_name = CLIPS[0][0]
    clip = res["clips"][clip_name]
    ex = clip["modes"]["verbatim"]["reference"]["transcript"]
    q4 = {mode: clip["modes"][mode]["q4_k"] for mode in MODES}
    q4_same = len({r["cli_text"] for r in q4.values()}) == 1
    q4_lines = "\n".join(
        f"  - {mode}: `{r['cli_text']}` ({'byte-identical' if r['byte_exact'] else 'differs'}; strict CER "
        f"{r['strict_cer']:.4f}, punctuation-insensitive CER {r['punct_insensitive_cer']:.4f})"
        for mode, r in q4.items())
    modes_same = all(len({clip["modes"][mode][q]["cli_text"] for mode in MODES}) == 1 for q in QUANTS)
    modes_note = ("The two modes give the same text on this clip at every precision, so it shows parity of the "
                  "`intended` path, not its effect (the clip has no fillers or restarts to drop)."
                  if modes_same else "The two modes give different text on this clip.")
    q4_note = ("Q4_K matches the original model exactly." if all(r["byte_exact"] for r in q4.values()) else
               "Q4_K differs from the original model only in punctuation"
               + (" (the same text in both modes)" if q4_same else "") + ":")
    readme = f"""---
license: apache-2.0
language: [ja]
base_model: {REPO}
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
tags: [gguf, asr, japanese, tdt, fastconformer, kda, crispasr]
---
# Haas-ja-v1.5 GGUF

GGUF conversions of [{REPO}](https://huggingface.co/{REPO}) (revision `{REVISION}`) by
[Third Intelligence](https://huggingface.co/third-intelligence), Apache-2.0, for
[CrispASR](https://github.com/CrispStrobe/CrispASR) (`--backend haas`). All credit for the model
goes to its authors; see the original model card for its intended use, evaluation and limitations.

| file | size | sha256 |
|---|---|---|
{table}

Converted with `models/convert-haas-to-gguf.py` from `{NEMO_FILE}` (sha256 `{NEMO_SHA256}`);
Q8_0 / Q4_K with `crispasr-quantize`.

## Usage

```bash
crispasr --backend haas -m {STEM}-q8_0.gguf -f japanese.wav
# output style: verbatim (default; fillers and restarts kept) or intended
CRISPASR_HAAS_MODE=intended crispasr --backend haas -m {STEM}-q8_0.gguf -f japanese.wav
```

## Validation

Checked against the original model run through Third Intelligence's own
[Haas-ASR](https://github.com/third-intelligence/Haas-ASR) code (`haas_asr.load_model` +
`haas_asr.transcribe`, NeMo, fp32) in both modes (`verbatim`, `intended`) on one 14 s Japanese clip
(`{clip_name}`). This is a single-clip parity check, not an accuracy benchmark.

- F16 and Q8_0: every compared stage matches (mel, all 24 encoder blocks, prediction network start
  step with the mode vector, joint), the greedy token ids are identical, and the CrispASR transcripts
  are byte-identical to the original model's: `{ex}`
- {q4_note}
{q4_lines}

{modes_note}

## Not yet supported

- **Focus mode** (speaker condition: ReDimNet2-B6 voiceprint + FiLM on encoder block 0) is not in
  these files; transcription runs unconditioned, as the original does without an enrollment.
- **Streaming** (the model's buffered "unified" mode) is not implemented; CrispASR decodes offline
  (full context), with its usual long-audio chunking.

Third Intelligence publish their own GGUFs at
[third-intelligence/Haas-ja-v1.5-GGUF](https://huggingface.co/third-intelligence/Haas-ja-v1.5-GGUF);
those target their `haas-gguf` runtime and use a different tensor layout, so they do not load in
CrispASR, and these files do not load in `haas-gguf`.
"""
    if not publish:
        return 0
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN missing; gate passed but nothing published")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(DEST, exist_ok=True)
    gd = SCR / "publish"
    gd.mkdir(exist_ok=True)
    for p in gg.values():
        os.replace(p, gd / p.name)
    (gd / "README.md").write_text(readme)
    api.upload_folder(repo_id=DEST, folder_path=str(gd), allow_patterns=["*.gguf", "README.md"],
                      commit_message="Haas-ja-v1.5 GGUFs (CrispASR #744)")
    for v in res["quants"].values():
        readback(v["name"], v["sha256"])
    info = HfApi().model_info(DEST, expand=["cardData", "sha"])
    card = info.card_data or {}
    lic = card.get("license") if hasattr(card, "get") else getattr(card, "license", None)
    if lic != "apache-2.0":
        raise SystemExit(f"model card licence did not land: {lic!r}")
    msg = (f"\nPublished to {DEST} @ {info.sha}; all files read back anonymously and hash-checked; "
           f"card licence {lic}.\n")
    (OUT / "summary.md").write_text((OUT / "summary.md").read_text() + msg)
    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
