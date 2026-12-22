#!/usr/bin/env python3
"""#743 LiquidAI/LFM3-Omni-2B: convert -> quantize -> crispasr-diff vs the Omni blueprint -> gated publish.

LFM3-Omni-2B's speech -> text path is LFM3-Audio's (same modules, different
weights; docs/lfm3-audio/PLAN.md "LFM3-Omni-2B"), so it runs on the
`lfm3-audio` backend. The vision tower is not converted. Pipeline:

  * build crispasr, crispasr-diff, crispasr-quantize;
  * snapshot the pinned checkpoint, check model.safetensors against its HF LFS sha256;
  * models/convert-lfm3-audio-to-gguf.py -> F16 (must report lfm3_omni and skip
    exactly the vision tensors); crispasr-quantize -> Q8_0, Q4_K (lfm3audio rules);
  * references: lfm3-omni/<stem>/ref.gguf, made by tools/ci-heavy/lfm3_omni_refdump.py
    (Omni's own model + processor, fp32, eager, the card's ASR recipe), read from
    $LFM3_OMNI_REFS_DIR (the same Kaggle session) or else from the fixtures dataset
    at $LFM3_OMNI_REF_REVISION;
  * per clip (jfk en, ko-369 ko, FLEURS de_de/1581 de): crispasr-diff lfm3-audio on
    F16 (gate) and Q4_K (reported), and the CLI transcript for every quant.

Gate: every F16 diff row passes, with prompt_token_ids and generated_token_ids
exact and every contracted stage present; the F16 and Q8_0 CLI transcripts equal
the reference text (whitespace-normalised); Q4_K must equal it after
punctuation and case are stripped (strict equality is reported). Only then,
with --publish, the files go to cstr/lfm3-omni-2b-GGUF with a model card and
Liquid's LICENSE, are read back anonymously and hash-checked, and the card's
licence is verified.

  python tools/ci-heavy/lfm3_omni_publish.py              # gate only
  python tools/ci-heavy/lfm3_omni_publish.py --publish    # HF_TOKEN with write access to cstr/
"""
from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rumble2_validate import run, sha256  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = "LiquidAI/LFM3-Omni-2B"
REVISION = "481be81f08f3a8f6bec402b3f413a8f07fa9f660"  # == tools/reference_backends/lfm3_omni.py
DEST = "cstr/lfm3-omni-2b-GGUF"
STEM = "lfm3-omni-2b"
FIXTURES = "cstr/crispasr-regression-fixtures"
FLEURS = ("0e0c4dfb541647af315f73c94c24c65394ccdabf", "fleurs-validation/de_de/1581.wav")
CLIPS = [("jfk", "en"), ("ko-369", "ko"), ("fleurs-de_de-1581", "de")]
QUANTS = ["f16", "q8_0", "q4_k"]
DIFF_QUANTS = ["f16", "q4_k"]  # f16 gates; q4_k is reported
N_ENC, N_LLM = 17, 24
REQUIRED_STAGES = (["mel", "enc_downsample", "enc_out", "proj_out", "llm_input_embeds", "llm_out_norm",
                    "llm_logits_last", "prompt_token_ids", "generated_token_ids"]
                   + [f"enc_layer_{i}" for i in range(N_ENC)] + [f"llm_layer_{i}" for i in range(N_LLM)])
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "lfm3-omni-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "lfm3-omni-scratch"))
ROW = re.compile(r"^\[(PASS|FAIL|ERR |SKIP)\]\s+(\S+)\s*(.*)$", re.M)


def norm_ws(s):
    return " ".join(s.split())


def loose(s):
    """Case- and punctuation-insensitive form: what Q4_K's near-tie flips may change."""
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join("".join(c if not unicodedata.category(c).startswith("P") else " " for c in s).split())


def ref_meta(path):
    import gguf
    rd = gguf.GGUFReader(str(path))

    def s(k):
        f = rd.fields.get(f"crispasr.ref.{k}")
        return bytes(f.parts[f.data[0]]).decode("utf-8") if f else ""

    return {k: s(k) for k in ("generated_text", "system_prompt", "model_commit", "prompt_text", "stop_reason",
                              "n_prompt_tokens", "n_generated_tokens", "generate_kwargs", "suppress_token_ids",
                              "transformers_version", "torch_version")}


def cli_text(binp, gguf_path, wav, lang, log, tag):
    of = SCR / "txt" / tag
    of.parent.mkdir(parents=True, exist_ok=True)
    txt = of.with_suffix(".txt")
    if txt.exists():
        txt.unlink()
    p = run([binp("crispasr"), "--backend", "lfm3-audio", "-m", gguf_path, "-f", wav, "-l", lang,
             "-t", str(os.cpu_count() or 4), "-otxt", "-of", of], log, check=False, merge=True)
    return (txt.read_text(errors="replace") if txt.exists() else ""), p.returncode


def gguf_kv(path, key):
    import gguf
    rd = gguf.GGUFReader(str(path))
    f = rd.fields.get(key)
    if f is None:
        return None
    v = f.parts[f.data[0]]
    return bytes(v).decode("utf-8") if f.types and f.types[0] == gguf.GGUFValueType.STRING else int(v[0])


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


def reference(stem):
    from huggingface_hub import hf_hub_download
    local = os.environ.get("LFM3_OMNI_REFS_DIR")
    if local:
        p = Path(local) / stem / "ref.gguf"
        if not p.exists():
            raise SystemExit(f"missing local reference {p}")
        return p, "local:" + str(p)
    rev = os.environ.get("LFM3_OMNI_REF_REVISION")
    if not rev:
        raise SystemExit("set LFM3_OMNI_REFS_DIR or LFM3_OMNI_REF_REVISION")
    return Path(hf_hub_download(FIXTURES, f"lfm3-omni/{stem}/ref.gguf", repo_type="dataset", revision=rev,
                                local_dir=SCR / "refs")), f"{FIXTURES}@{rev}"


def main():
    publish = "--publish" in sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    res = {"repo": REPO, "revision": REVISION, "clips": {}, "quants": {}}

    bd = SCR / "build"
    run(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF",
         "-DCRISPASR_BUILD_SERVER=OFF", "-DCRISPASR_BUILD_TESTS=OFF"], OUT / "cmake.log")
    run(["cmake", "--build", bd, "-j", str(os.cpu_count() or 4), "--target", "crispasr", "crispasr-diff",
         "crispasr-quantize"], OUT / "build.log")
    binp = lambda n: next(p for p in (bd / "bin" / n, bd / n) if p.exists())  # noqa: E731

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    src = Path(snapshot_download(REPO, revision=REVISION, local_dir=SCR / "hf" / "omni",
                                 allow_patterns=["model.safetensors", "*.json", "*.jinja", "*.py", "LICENSE"]))
    lfs = {s.rfilename: s for s in HfApi().model_info(REPO, revision=REVISION, files_metadata=True).siblings}
    want = lfs["model.safetensors"].lfs.sha256
    got = sha256(src / "model.safetensors")
    res["safetensors_sha256"] = got
    if got != want:
        raise SystemExit(f"model.safetensors sha256 {got} != HF LFS {want}")
    res["license_sha256"] = sha256(src / "LICENSE")

    gg = {"f16": SCR / f"{STEM}-f16.gguf"}
    conv = run([sys.executable, "-I", ROOT / "models/convert-lfm3-audio-to-gguf.py", "--input", src, "--output",
                gg["f16"]], OUT / "convert.log",
               env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TMPDIR": str(SCR)})
    m = re.search(r"LFM3-Omni: (\d+) vision tensors not written", conv.stdout)
    res["converter_vision_skipped"] = int(m.group(1)) if m else None
    src_type = gguf_kv(gg["f16"], "lfm3audio.source_model_type")
    res["gguf_source_model_type"] = src_type
    if res["converter_vision_skipped"] != 138 or src_type != "lfm3_omni":
        raise SystemExit(f"converter: vision skipped {res['converter_vision_skipped']} (want 138), "
                         f"source_model_type {src_type!r}")
    (src / "model.safetensors").unlink()  # 4.3 GB; the F16 is the source from here on
    for q in QUANTS[1:]:
        gg[q] = SCR / f"{STEM}-{q}.gguf"
        run([binp("crispasr-quantize"), gg["f16"], gg[q], q], OUT / f"quantize-{q}.log")
    for q, p in gg.items():
        res["quants"][q] = {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}

    wavs = {"jfk": ROOT / "samples/jfk.wav", "ko-369": ROOT / "samples/ko-369.wav",
            "fleurs-de_de-1581": Path(hf_hub_download(FIXTURES, FLEURS[1], revision=FLEURS[0],
                                                      local_dir=SCR / "fixtures"))}
    failures = []
    for stem, lang in CLIPS:
        wav = wavs[stem]
        ref, ref_src = reference(stem)
        meta = ref_meta(ref)
        c = res["clips"].setdefault(stem, {"lang": lang, "audio_sha256": sha256(wav), "ref": ref_src,
                                           "ref_sha256": sha256(ref), "reference": meta})
        ref_txt = meta["generated_text"]
        if not ref_txt or meta["generate_kwargs"] != "generation_mode=text":
            failures.append(f"{stem}: reference empty or not the card recipe ({meta['generate_kwargs']!r})")
        for q in QUANTS:
            r = c.setdefault(q, {})
            if q in DIFF_QUANTS:
                d = run([binp("crispasr-diff"), "lfm3-audio", gg[q], ref, wav], OUT / f"diff-{stem}-{q}.log",
                        env={"CRISPASR_DIFF_NO_GPU": "1"}, check=False)
                rows = ROW.findall(d.stdout)
                r["diff_rc"] = d.returncode
                r["diff"] = [{"status": s.strip(), "stage": st, "detail": dt.strip()} for s, st, dt in rows]
                status = {st: s.strip() for s, st, _ in rows}
                r["prompt_ids_exact"] = status.get("prompt_token_ids") == "PASS"
                r["generated_ids_exact"] = status.get("generated_token_ids") == "PASS"
                if q == "f16":
                    bad = [st for st, s in status.items() if s not in ("PASS",)]
                    missing = [x for x in REQUIRED_STAGES if x not in status]
                    if d.returncode != 0 or bad or missing:
                        failures.append(f"{stem}/f16 diff: rc={d.returncode} not-pass={bad} missing={missing}")
            hyp, rc = cli_text(binp, gg[q], wav, lang, OUT / f"cli-{stem}-{q}.log", f"{stem}-{q}")
            r.update(cli_text=hyp, cli_rc=rc, exact=(norm_ws(hyp) == norm_ws(ref_txt)),
                     loose_exact=(loose(hyp) == loose(ref_txt)))
            ok = rc == 0 and (r["loose_exact"] if q == "q4_k" else r["exact"])
            if not ok:
                failures.append(f"{stem}/{q}: CLI rc={rc} text {hyp!r} vs reference {ref_txt!r}")
    res["failures"] = failures
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    lines = [f"## {REPO} (#743) @ {REVISION[:12]} on the lfm3-audio backend", ""]
    for stem, c in res["clips"].items():
        lines += [f"### {stem} ({c['lang']}; reference {c['ref']}, sha256 {c['ref_sha256'][:16]})", "",
                  f"system prompt `{c['reference']['system_prompt']}`, T_prompt {c['reference']['n_prompt_tokens']}, "
                  f"n_gen {c['reference']['n_generated_tokens']}, stop {c['reference']['stop_reason']}", "",
                  "| quant | CLI text | equal to reference | equal ignoring punctuation/case | prompt ids | generated ids |",
                  "|---|---|---|---|---|---|", f"| blueprint | {c['reference']['generated_text']} | | | | |"]
        for q in QUANTS:
            r = c[q]
            lines.append(f"| {q} | {norm_ws(r['cli_text'])} | {r['exact']} | {r['loose_exact']} | "
                         f"{r.get('prompt_ids_exact', '')} | {r.get('generated_ids_exact', '')} |")
        for q in DIFF_QUANTS:
            lines.append(f"\ndiff {q} (rc {c[q]['diff_rc']}):")
            lines += [f"- [{row['status']}] {row['stage']} {row['detail']}" for row in c[q]["diff"]]
        lines.append("")
    lines += ["| file | MB | sha256 |", "|---|---|---|"]
    lines += [f"| {v['name']} | {v['bytes'] / 1e6:.0f} | {v['sha256']} |" for v in res["quants"].values()]
    lines += ["", f"converter: {res['converter_vision_skipped']} vision tensors skipped; "
                  f"source_model_type {res['gguf_source_model_type']}", f"failures: {failures or 'none'}"]
    with open(OUT / "summary.md", "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if failures:
        return 1

    q4_diff = [c["q4_k"] for c in res["clips"].values()]
    q4_strict = all(c["q4_k"]["exact"] for c in res["clips"].values())
    q4_note = ("Q4_K transcripts are identical to the original model's on all three clips."
               if q4_strict else "Q4_K transcripts differ from the original model's only in punctuation or case "
                                 "on: " + ", ".join(s for s, c in res["clips"].items() if not c["q4_k"]["exact"]) + ".")
    gb = lambda q: res["quants"][q]["bytes"] / 1e9  # noqa: E731
    table = "\n".join(f"| `{v['name']}` | {v['bytes'] / 1e9:.2f} GB | `{v['sha256']}` |"
                      for v in res["quants"].values())
    examples = "\n".join(f"- `{s}` ({c['lang']}): {c['reference']['generated_text']}" for s, c in res["clips"].items())
    readme = f"""---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: {REPO}
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
language:
  - ar
  - da
  - de
  - el
  - en
  - fi
  - fr
  - he
  - it
  - ja
  - ko
  - nl
  - pl
  - pt
  - es
  - sv
  - tr
  - zh
tags:
  - gguf
  - ggml
  - crispasr
  - speech-recognition
---

# LFM3-Omni-2B — GGUF for CrispASR (speech recognition)

GGUF conversions of [{REPO}](https://huggingface.co/{REPO}) (revision `{REVISION[:8]}`) for the
[CrispASR](https://github.com/CrispStrobe/CrispASR) `lfm3-audio` backend. All credit for the model
goes to Liquid AI; see the original model card for its intended use, evaluation and limitations.

**Only speech → text is supported.** The files contain the speech encoder, audio projector and
LFM3 language model (plus the speech-output depth decoder tensors, unused). The vision tower is not
included, so image and video input do not work, and speech output (TTS, speech-to-speech) is not
implemented. These files are made for CrispASR's runtime and are not interchangeable with Liquid's
own llama.cpp GGUFs.

| File | Size | sha256 |
|---|---:|---|
{table}

Q4_K is the default: backbone Q4_K, token embedding / output head Q6_K, encoder Q8_0. In every file
the norms, biases, convolution kernels, the conv downsampler, the per-head attention gates and the
audio projector stay at F16/F32.

## Usage

```sh
crispasr --backend lfm3-audio -m {STEM}-q4_k.gguf -f audio.wav -l de   # "Perform ASR in German."
crispasr --backend lfm3-audio -m {STEM}-q4_k.gguf -f audio.wav -l en   # "Perform ASR in English."
```

Pass `-l`: the Omni model card documents only the `Perform ASR in <language>.` prompt. Without `-l`
CrispASR sends `Perform ASR.`, which Liquid documents for LFM3-Audio-2B, not for LFM3-Omni-2B.
CrispASR detects the Omni file from its metadata and uses Omni's own prompt layout (the audio is
wrapped in `<|vision_start|>` / `<|vision_end|>` and the answer opens with an empty
`<think></think>`).

## Validation

Checked with `crispasr-diff` against the original model run through Liquid's own `transformers`
code (`Lfm3OmniForConditionalGeneration` + `Lfm3OmniProcessor`, float32, the model card's ASR call
`generate(max_new_tokens=1024, generation_mode="text")`) on three clips: `jfk.wav` (English),
`ko-369.wav` (Korean) and one FLEURS German clip. This is a parity check, not an accuracy benchmark.

- F16: every compared stage passes (mel, all 17 encoder layers, projector, all 24 backbone layers,
  final logits), the prompt token ids and the greedy token ids are identical.
- F16 and Q8_0 transcripts are identical to the original model's.
- {q4_note}

Reference transcripts:
{examples}

## License and attribution

The weights are © Liquid AI, Inc. and licensed under the **LFM Open License v1.0** (included as
`LICENSE`): free for non-commercial and research use; commercial use is licensed only to legal
entities with annual revenue below US$10 million (qualified non-profits are exempt for
non-commercial use). These files are modified (format-converted, vision tower removed, quantized)
versions of the original weights.
"""
    (OUT / "README.md").write_text(readme)
    del q4_diff, gb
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
    (gd / "LICENSE").write_bytes((src / "LICENSE").read_bytes())
    api.upload_folder(repo_id=DEST, folder_path=str(gd), allow_patterns=["*.gguf", "README.md", "LICENSE"],
                      commit_message=f"LFM3-Omni-2B GGUFs for CrispASR (#743), from {REPO}@{REVISION[:8]}")
    for v in res["quants"].values():
        readback(v["name"], v["sha256"])
    readback("LICENSE", res["license_sha256"])
    info = HfApi().model_info(DEST, expand=["cardData", "sha"])
    card = info.card_data or {}
    get = (lambda k: card.get(k)) if hasattr(card, "get") else (lambda k: getattr(card, k, None))  # noqa: E731
    if (get("license"), get("license_name"), get("license_link"), get("base_model")) != \
            ("other", "lfm1.0", "LICENSE", REPO):
        raise SystemExit(f"model card metadata did not land: {[get(k) for k in ('license', 'license_name', 'license_link', 'base_model')]}")
    res["published"] = {"repo": DEST, "commit": info.sha}
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    msg = (f"\nPublished to {DEST} @ {info.sha}; all files + LICENSE read back anonymously and hash-checked; "
           f"card license other / lfm1.0 / LICENSE, base_model {REPO}.\n")
    with open(OUT / "summary.md", "a") as f:
        f.write(msg)
    print(msg, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
