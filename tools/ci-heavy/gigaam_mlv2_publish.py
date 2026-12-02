#!/usr/bin/env python3
"""Convert, gate and publish the GigaAM-Multilingual-v2 GGUFs (PR #621).

ai-sage/GigaAM-Multilingual-v2 (revision rnnt, heads e2e / raw) becomes an F16
and a Q8_0 GGUF per head with models/convert-gigaam-v4-to-gguf.py. Each file
runs through the real CLI with a language hint (-l) and with "auto" on JFK,
GigaAM's Russian example.wav and FLEURS de / kk / ro test clips, and is
compared with the checkpoint's own decode under the same hint
(tools/reference_backends/gigaam.py, GIGAAM_LANGUAGE). Gate: F16 CER <= 0.02
and Q8_0 CER <= 0.10 vs PyTorch on every case. WER vs the FLEURS transcripts
is reported only. Only with --publish and every gate passing are the files
uploaded to cstr/gigaam-multilingual-v2-GGUF, then read back anonymously and
hash-checked.

  python tools/ci-heavy/gigaam_mlv2_publish.py --publish     # HF_TOKEN with write access to cstr/
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_controls_common as C  # noqa: E402
from gigaam_v4_publish import read_wav, sha  # noqa: E402
from nemotron_613_requant import fleurs  # noqa: E402

SRC = "ai-sage/GigaAM-Multilingual-v2"
REV = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"  # branch rnnt
DEST = "cstr/gigaam-multilingual-v2-GGUF"
STEM = "gigaam-multilingual-v2"
GATE = {"f16": 0.02, "q8_0": 0.10}
FLEURS = {"de_de": "de", "kk_kz": "kk", "ro_ro": "ro"}
N_FLEURS = int(os.environ.get("N_FLEURS", "2"))
NT = str(os.cpu_count() or 4)


def cases():
    """(name, wav, hint, gold) — every clip with its language and with auto."""
    import urllib.request
    from gigaam_v4_publish import EXAMPLE
    ru = C.SCRATCH / "gigaam-example.wav"
    urllib.request.urlretrieve(EXAMPLE[0], ru)
    if sha(ru) != EXAMPLE[1]:
        raise SystemExit("example.wav sha256 mismatch")
    clips = [("jfk", C.ROOT / "samples" / "jfk.wav", "en", None), ("ru_example", ru, "ru", None)]
    for fl, code in FLEURS.items():
        clips += [(f"{fl}-{Path(f).stem}", Path(f), code, gold) for f, gold in fleurs(fl, N_FLEURS)]
    return [(n, w, h, g) for n, w, code, g in clips for h in (code, "auto")]


def reference(snap, head, hint, audio):
    sys.path.insert(0, str(C.ROOT / "tools"))
    from reference_backends import gigaam as ref
    os.environ.update(GIGAAM_HEAD=head, GIGAAM_LANGUAGE=hint)
    os.environ.pop("GIGAAM_REVISION", None)
    return ref.dump(model_dir=snap, audio=audio, stages={"generated_text"}, max_new_tokens=0)["generated_text"]


def main():
    publish = "--publish" in sys.argv[1:]
    from huggingface_hub import snapshot_download
    from gigaam_v4_publish import readback
    import gigaam_v4_publish
    gigaam_v4_publish.DEST = DEST  # readback() reads the module's DEST
    bin_ = C.build_crispasr()
    todo = cases()
    audio = {str(w): read_wav(w) for _, w, _, _ in todo}
    snap = Path(snapshot_download(SRC, revision=REV, cache_dir=str(C.SCRATCH / "hf")))
    gg = C.SCRATCH / "gguf"
    gg.mkdir(exist_ok=True)
    rows, files, ok = [], [], True
    for head in ("e2e", "raw"):
        refs = {(n, h): reference(snap, head, h, audio[str(w)]) for n, w, h, _ in todo}
        for q in ("f16", "q8_0"):
            name = f"{STEM}-{head}-rnnt-{q}.gguf"
            out = gg / name
            cmd = [sys.executable, C.ROOT / "models" / "convert-gigaam-v4-to-gguf.py", "--model", snap,
                   "--head", head, "--output", out] + (["--quant", "q8_0"] if q == "q8_0" else [])
            C.run(cmd, C.OUT / f"convert-{name}.log")
            for n, w, h, gold in todo:
                r = C.cli(bin_, ["-m", out, "-f", w, "-l", h, "-np", "-t", NT], C.OUT / f"cli-{name}-{n}-{h}.log")
                c = C.cer(refs[(n, h)], r["text"])
                passed = r["rc"] == 0 and bool(r["text"]) and c <= GATE[q]
                ok &= passed
                rows.append(dict(file=name, clip=n, hint=h, rc=r["rc"], cer=c, passed=passed, ref=refs[(n, h)],
                                 hyp=r["text"], wer_gold=C.wer(gold, r["text"]) if gold and head == "raw" else None))
            files.append(dict(name=name, bytes=out.stat().st_size, sha256=sha(out)))
    (C.OUT / "gigaam_mlv2.json").write_text(json.dumps(dict(revision=REV, rows=rows, files=files, ok=ok),
                                                       ensure_ascii=False, indent=1))
    lines = ["## GigaAM-Multilingual-v2 GGUFs vs PyTorch", "",
             "| GGUF | clip | hint | CER vs PyTorch | WER vs FLEURS (raw) | pass |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['file']} | {r['clip']} | {r['hint']} | {r['cer']} | "
              f"{'' if r['wer_gold'] is None else r['wer_gold']} | {'yes' if r['passed'] else '**NO**'} |"
              for r in rows]
    lines += ["", "| file | MB | sha256 |", "|---|---|---|"]
    lines += [f"| {f['name']} | {f['bytes'] / 1e6:.0f} | {f['sha256']} |" for f in files]
    C.summary(lines)
    if not ok:
        raise SystemExit("gate failed; nothing published")
    if not publish:
        return
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN missing; gates passed but nothing published")
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(DEST, exist_ok=True)
    table = "\n".join(f"| `{f['name']}` | {f['bytes'] / 1e6:.0f} MB | `{f['sha256']}` |" for f in files)
    readme = f"""---
license: mit
base_model: {SRC}
tags: [gguf, asr, multilingual, crispasr]
---
# GigaAM-Multilingual-v2 GGUF

GGUF conversions of [{SRC}](https://huggingface.co/{SRC}) (MIT, revision `rnnt` = `{REV}`) for
[CrispASR](https://github.com/CrispStrobe/CrispASR) (`--backend gigaam`). 21 languages:
ru, en, kk, ky, uz, be, fr, es, ba, ka, hy, ro, tk, az, tg, de, it, nl, pl, pt, tt.
One head per file: `e2e` is punctuated and cased, `raw` is lowercase without punctuation.

| file | size | sha256 |
|---|---|---|
{table}

Converted with `models/convert-gigaam-v4-to-gguf.py` (`--head e2e|raw`, `--quant q8_0`).
Every file was checked against the checkpoint's own PyTorch decode, with the same language hint,
on English, Russian, German, Kazakh and Romanian clips, each with an explicit hint and with `auto`
(F16 CER <= 0.02, Q8_0 CER <= 0.10).

```bash
crispasr -m {STEM}-e2e-rnnt-q8_0.gguf -f audio.wav            # -l auto
crispasr -m {STEM}-e2e-rnnt-q8_0.gguf -f audio.wav -l kk      # or a mixture: -l ru-en
```
"""
    (gg / "README.md").write_text(readme)
    api.upload_folder(repo_id=DEST, folder_path=str(gg), allow_patterns=["*.gguf", "README.md"],
                      commit_message="GigaAM-Multilingual-v2 GGUFs (CrispASR PR #621)")
    for f in files:
        readback(f["name"], f["sha256"])
    C.summary(["", f"Published to {DEST}; all {len(files)} files read back anonymously with matching sha256."])


if __name__ == "__main__":
    main()
