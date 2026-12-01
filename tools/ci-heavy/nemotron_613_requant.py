#!/usr/bin/env python3
"""#613: nemotron-3.5-asr-streaming Q4_K leaks Thai tokens into Mandarin.

The published Q4_K / Q8_0 were made before crispasr-quantize kept joint.*,
decoder.embed.* and prompt_kernel.* at source precision for arch "nemotron".
This requantizes the F16 with the fixed tool and compares, through the real
CLI, on FLEURS test cmn_hans_cn and en_us (first N files by name, as in the
report): F16, the published Q4_K / Q8_0, the new Q4_K / Q8_0, and a control
Q4_K with CRISPASR_NEMOTRON_QUANT_ALL=1 (the old recipe) that must reproduce
the failure. Gates, then (--publish) replace the published Q4_K in both repos.

  gh workflow run heavy-cpu.yml --ref main -f script=tools/ci-heavy/nemotron_613_requant.py \\
     -f args=--publish -f pip="huggingface_hub soundfile requests" -f timeout_minutes=240
"""
import csv
import hashlib
import io
import json
import os
import sys
import tarfile
import urllib.request
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_controls_common as C  # noqa: E402

REPO_A = ("cstr/nemotron-3.5-asr-streaming-GGUF", "f300f4f36b388c5f22f810c4e8503359fb9c1ce7")
REPO_B = ("cstr/nemotron-3.5-asr-streaming-0.6b-GGUF", "f6f18e48c30035807b6ca0cdb965654fa02dbf69")
STEM = "nemotron-3.5-asr-streaming-0.6b"
FLEURS_REV = "70bb2e84b9"
N = int(os.environ.get("N_UTTS", "20"))
NT = str(os.cpu_count() or 4)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def thai(t):
    return sum(1 for c in t if "฀" <= c <= "๿")


def fleurs(lang, n):
    import soundfile as sf
    from huggingface_hub import hf_hub_url
    tsv = urllib.request.urlopen(hf_hub_url("google/fleurs", f"data/{lang}/test.tsv", repo_type="dataset",
                                            revision=FLEURS_REV)).read().decode()
    ref = {}
    for r in csv.reader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r:
            ref.setdefault(r[1], r[2])
    want = set(sorted(ref)[:n])
    d = C.SCRATCH / "fleurs" / lang
    d.mkdir(parents=True, exist_ok=True)
    url = hf_hub_url("google/fleurs", f"data/{lang}/audio/test.tar.gz", repo_type="dataset", revision=FLEURS_REV)
    with urllib.request.urlopen(url) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tf:
        for m in tf:
            name = m.name.rsplit("/", 1)[-1]
            if name in want:
                x, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")
                assert sr == 16000 and x.ndim == 1
                with wave.open(str(d / name), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(np.clip(np.round(x * 32767), -32768, 32767).astype("<i2").tobytes())
    files = sorted(d.glob("*.wav"))
    assert len(files) == n, (lang, len(files))
    return [(f, ref[f.name]) for f in files]


def main():
    publish = "--publish" in sys.argv[1:]
    bin_ = C.build_crispasr()
    C.run(["cmake", "--build", C.SCRATCH / "build", "-j", NT, "--target", "crispasr-quantize"], C.OUT / "build-q.log")
    quant = C.SCRATCH / "build" / "bin" / "crispasr-quantize"
    m = {"f16": C.hf(REPO_A[0], f"{STEM}-f16.gguf", REPO_A[1]),
         "q4_k_published": C.hf(REPO_A[0], f"{STEM}-q4_k.gguf", REPO_A[1]),
         "q8_0_published": C.hf(REPO_B[0], f"{STEM}-q8_0.gguf", REPO_B[1])}
    new = C.SCRATCH / "new"
    new.mkdir(exist_ok=True)
    for q in ("q4_k", "q8_0"):
        out = new / f"{STEM}-{q}.gguf"
        C.run([quant, m["f16"], out, q], C.OUT / f"quant-{q}.log")
        m[f"{q}_new"] = out
    ctl = C.SCRATCH / "control-q4_k.gguf"
    C.run([quant, m["f16"], ctl, "q4_k"], C.OUT / "quant-control.log",
          env={**os.environ, "CRISPASR_NEMOTRON_QUANT_ALL": "1"})
    m["q4_k_control_old_recipe"] = ctl

    data = {"zh": fleurs("cmn_hans_cn", N), "en": fleurs("en_us", N)}
    res, rows = {}, []
    for name, path in m.items():
        for lang, utts in data.items():
            errs, th, hyps = [], 0, []
            for f, ref in utts:
                r = C.cli(bin_, ["-m", path, "--backend", "nemotron", "-l", lang, "-f", f, "-np", "-t", NT],
                          C.OUT / f"cli-{name}-{lang}-{f.stem}.log")
                hyps.append(r["text"])
                errs.append(C.cer(ref, r["text"]) if lang == "zh" else C.wer(ref, r["text"]))
                th += thai(r["text"])
            res[(name, lang)] = dict(err=round(float(np.mean(errs)), 4), thai=th,
                                     utts_with_thai=sum(1 for h in hyps if thai(h)))
            rows.append(dict(model=name, lang=lang, **res[(name, lang)], hyps=hyps))
    (C.OUT / "nemotron_613.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    files = {k: dict(bytes=Path(v).stat().st_size, sha256=sha(v)) for k, v in m.items()}
    f16, q4n, q8n, ctlr = (res[(k, "zh")] for k in ("f16", "q4_k_new", "q8_0_new", "q4_k_control_old_recipe"))
    gates = {
        "q4_k_new zh CER within 0.05 of F16": q4n["err"] <= f16["err"] + 0.05,
        "q8_0_new zh CER within 0.02 of F16": q8n["err"] <= f16["err"] + 0.02,
        # F16 itself leaks a few Thai chars (2/20 utts on the first run), so the
        # quantized files are held to F16's level, not to zero.
        "new q4_k / q8_0 leak no more Thai than F16": q4n["thai"] <= f16["thai"] and q8n["thai"] <= f16["thai"],
        "en WER new q4_k within 0.03 of F16": res[("q4_k_new", "en")]["err"] <= res[("f16", "en")]["err"] + 0.03,
        "control (old recipe) reproduces the failure": ctlr["err"] > f16["err"] + 0.2 or ctlr["thai"] > 0,
    }
    lines = [f"## #613 nemotron requant (FLEURS test, first {N} per language, CPU)", "",
             "| model | zh CER | zh Thai chars (utts) | en WER | MB |", "|---|---|---|---|---|"]
    for k in m:
        z, e = res[(k, "zh")], res[(k, "en")]
        lines.append(f"| {k} | {z['err']} | {z['thai']} ({z['utts_with_thai']}) | {e['err']} | "
                     f"{files[k]['bytes'] / 1e6:.0f} |")
    lines += ["", "| gate | pass |", "|---|---|"] + [f"| {g} | {'yes' if v else '**NO**'} |" for g, v in gates.items()]
    lines += ["", "new files:"] + [f"- {Path(m[k]).name}: {files[k]['sha256']}" for k in ("q4_k_new", "q8_0_new")]
    C.summary(lines)
    if not all(gates.values()):
        raise SystemExit("gate failed; nothing published")
    if not publish:
        return
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    msg = "Requantize with joint/decoder.embed/prompt_kernel at source precision (CrispASR #613)"
    # Only Q4_K is replaced: the published Q8_0 already matches F16 (#613 run 46641748961).
    for repo, keys in ((REPO_A[0], ("q4_k_new",)), (REPO_B[0], ("q4_k_new",))):
        for k in keys:
            api.upload_file(path_or_fileobj=str(m[k]), path_in_repo=Path(m[k]).name, repo_id=repo,
                            commit_message=msg)
    import requests
    from huggingface_hub import hf_hub_url
    for repo, keys in ((REPO_A[0], ("q4_k_new",)), (REPO_B[0], ("q4_k_new",))):
        for k in keys:
            s = requests.Session()
            s.trust_env = False
            h = hashlib.sha256()
            for b in s.get(hf_hub_url(repo, Path(m[k]).name), stream=True, timeout=120).iter_content(1 << 20):
                h.update(b)
            if h.hexdigest() != files[k]["sha256"]:
                raise SystemExit(f"readback mismatch {repo} {k}")
    C.summary(["", "Published the new q4_k to both repos; anonymous readback matches."])


if __name__ == "__main__":
    main()
