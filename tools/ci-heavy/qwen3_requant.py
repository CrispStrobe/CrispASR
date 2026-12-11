#!/usr/bin/env python3
"""Re-quantize a published Qwen3-ASR-family Q4_K with the new default recipe and gate it (#445).

The new crispasr-quantize default for qwen3asr keeps LLM attn_v + ffn_down at
Q6_K and audio.conv_out / proj1 / proj2 at F16 (the r2t2_quant_ab.py winner).
For MODEL (argv[1], a key of MODELS) this:

  1. downloads the repo's anchor file (F16, or Q8_0 where no F16 is published)
     and its current Q4_K at the repo revision, sha256-recorded;
  2. quantizes the anchor to Q4_K with the default recipe, and once more with
     CRISPASR_QWEN3ASR_PLAIN_Q4=1 plus the equivalent --tensor-type rules; the
     two files must be byte-identical (the default IS the tested recipe);
  3. transcribes the r2t2_bench clip set (FLEURS test, 10 languages x N,
     jfk.wav, ~3-minute long-form) with anchor, old Q4_K and new Q4_K through
     the CLI, language auto-detected;
  4. gates the new Q4_K against the anchor: no empty output, mean short-clip
     error <= anchor + 0.02, every language the anchor handles (error < 0.5) <= anchor + 0.10, long-form <=
     anchor + 0.05. Only then the file and a result summary go to
     $HEAVY_OUT/gguf for an upload from a machine with a write token.

  gh workflow run heavy-cpu.yml -f script=tools/ci-heavy/qwen3_requant.py -f args=confucius4-r2t2 \
     -f pip="numpy soundfile huggingface_hub" -f timeout_minutes=300

Pass --export-anyway after the model key to export the new file even when the
gate fails (the run still fails), for a maintainer decision to publish it.

Pass --imatrix to also collect an importance matrix on the anchor from the
10-language Common Voice set (CALIB_REPO/CALIB_DIR, no overlap with the FLEURS
gate clips), quantize once more with it, and gate that file instead; it and the
matrix are exported.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2t2_bench as B  # noqa: E402
import sweep_controls_common as C  # noqa: E402
from nemotron_613_requant import sha  # noqa: E402

MODELS = {  # key -> (repo, anchor file, published Q4_K file)
    "qwen3-0.6b": ("cstr/qwen3-asr-0.6b-GGUF", "qwen3-asr-0.6b.gguf", "qwen3-asr-0.6b-q4_k.gguf"),
    "qwen3-1.7b": ("cstr/qwen3-asr-1.7b-GGUF", "qwen3-asr-1.7b-f16.gguf", "qwen3-asr-1.7b-q4_k.gguf"),
    "confucius4-r2t2": ("cstr/confucius4-r2t2-GGUF", "confucius4-r2t2-f16.gguf", "confucius4-r2t2-q4_k.gguf"),
    "rumble-2-flash": ("cstr/rumble-2-flash-GGUF", "rumble-2-flash-f16.gguf", "rumble-2-flash-q4_k.gguf"),
    "oruk-fourier-2b": ("cstr/oruk-fourier-2b-GGUF", "oruk-fourier-2b-f16.gguf", "oruk-fourier-2b-q4_k.gguf"),
    "qwen3-ja-anime": ("cstr/qwen3-asr-1.7b-ja-anime-GGUF", "qwen3-asr-1.7b-ja-anime-q8_0.gguf",
                       "qwen3-asr-1.7b-ja-anime-q4_k.gguf"),
    "musci-asr": ("cstr/musci-asr-qwen-1019-GGUF", "musci-asr-qwen-1019-f16.gguf", "musci-asr-qwen-1019-q4_k.gguf"),
    "mega-asr": ("cstr/mega-asr-GGUF", "mega-asr-1.7b-f16.gguf", "mega-asr-1.7b-q4_k.gguf"),
}
CALIB_REPO, CALIB_DIR = "cstr/crispasr-imatrix-calib", "ml10"
EQUIVALENT_RULES = ["--tensor-type", r"^blk\.\d+\.(attn_v|ffn_down)\.weight$=q6_k",
                    "--tensor-type", r"^audio\.(conv_out|proj1|proj2)\.weight$=f16"]


def main():
    key = sys.argv[1]
    export_anyway = "--export-anyway" in sys.argv[2:]  # maintainer override: publish a gate-failed file
    use_imatrix = "--imatrix" in sys.argv[2:]
    repo, anchor_fn, q4_fn = MODELS[key]
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.SCRATCH.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import HfApi
    rev = HfApi().model_info(repo).sha
    res = {"model": key, "repo": repo, "revision": rev, "files": {}, "cases": {}}

    cbin = C.build_crispasr()
    C.run(["cmake", "--build", C.SCRATCH / "build", "-j", B.NT, "--target", "crispasr-quantize"],
          C.OUT / "build-quantize.log", timeout=3600)
    qbin = C.SCRATCH / "build" / "bin" / "crispasr-quantize"

    anchor = C.hf(repo, anchor_fn, rev)
    old = C.hf(repo, q4_fn, rev)
    new = C.SCRATCH / q4_fn
    ctrl = C.SCRATCH / ("plain-rules-" + q4_fn)
    C.run([qbin, anchor, new, "q4_k"], C.OUT / "quantize-default.log", timeout=3600)
    C.run([qbin, anchor, ctrl, "q4_k"] + EQUIVALENT_RULES, C.OUT / "quantize-control.log",
          env={**os.environ, "CRISPASR_QWEN3ASR_PLAIN_Q4": "1"}, timeout=3600)
    files = {"anchor": anchor, "old_q4_k": old, "new_q4_k": new}
    for k, p in files.items():
        res["files"][k] = {"name": p.name, "bytes": p.stat().st_size, "sha256": sha(p)}
    res["default_equals_tested_recipe"] = sha(ctrl) == res["files"]["new_q4_k"]["sha256"]
    ctrl.unlink()
    cand = "new_q4_k"
    if use_imatrix:
        from huggingface_hub import snapshot_download
        crev = HfApi().dataset_info(CALIB_REPO).sha
        cdir = Path(snapshot_download(CALIB_REPO, repo_type="dataset", revision=crev,
                                      allow_patterns=[f"{CALIB_DIR}/*/*.mp3"], local_dir=C.SCRATCH / "calib"))
        clips = sorted((cdir / CALIB_DIR).glob("*/*.mp3"))
        imx = C.SCRATCH / f"{key}-{CALIB_DIR}.imatrix.gguf"
        t0 = time.time()
        for f in clips:
            subprocess.run([str(x) for x in [cbin, "--backend", "qwen3", "-m", anchor, "-f", f, "-nt", "-t", B.NT]],
                           capture_output=True, text=True, timeout=3600,
                           env={**os.environ, "CRISPASR_IMATRIX_OUT": str(imx)})
        res["imatrix"] = {"repo": CALIB_REPO, "revision": crev, "clips": len(clips),
                          "seconds": round(time.time() - t0), "sha256": sha(imx)}
        files["imatrix_q4_k"] = C.SCRATCH / q4_fn.replace("q4_k", "q4_k-imatrix")
        C.run([qbin, anchor, files["imatrix_q4_k"], "q4_k", "--imatrix", imx], C.OUT / "quantize-imatrix.log",
              timeout=3600)
        res["files"]["imatrix_q4_k"] = {"name": files["imatrix_q4_k"].name,
                                        "bytes": files["imatrix_q4_k"].stat().st_size,
                                        "sha256": sha(files["imatrix_q4_k"])}
        cand = "imatrix_q4_k"
    res["candidate"] = cand

    cases = B.clips()
    for name, path, lang, gold, by_char in cases:
        c = res["cases"][name] = {"lang": lang, "audio_seconds": round(B.secs(path), 2), "gold": gold,
                                  "by_char": by_char}
        for k, p in files.items():
            t0 = time.time()
            r = subprocess.run([str(x) for x in [cbin, "--backend", "qwen3", "-m", p, "-f", path, "-nt", "-t", B.NT]],
                               capture_output=True, text=True, timeout=3600)
            (C.OUT / f"cli-{name}-{k}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
            text = " ".join(ln.strip() for ln in r.stdout.splitlines() if ln.strip())
            c[k] = {"rc": r.returncode, "text": text, "seconds": round(time.time() - t0, 2),
                    "vs_gold": B.score(gold, text, by_char), "retried": "retrying with it forced" in r.stderr}
        print(name, {k: c[k]["vs_gold"] for k in files}, flush=True)

    short = [c for c in res["cases"].values() if c["lang"] != "en_long"]
    mean = lambda xs: round(sum(xs) / len(xs), 4)  # noqa: E731
    groups = {}
    for c in short:
        groups.setdefault(c["lang"], []).append(c)
    failures = []
    if not res["default_equals_tested_recipe"]:
        failures.append("default recipe differs from the tested --tensor-type recipe")
    empties = [n for n, c in res["cases"].items() if c[cand]["rc"] != 0 or not c[cand]["text"]]
    if empties:
        failures.append(f"{cand} empty/failed on {empties}")
    a, n = mean([c["anchor"]["vs_gold"] for c in short]), mean([c[cand]["vs_gold"] for c in short])
    if n > a + 0.02:
        failures.append(f"mean short-clip error {n} > anchor {a} + 0.02")
    for lang, cs in groups.items():
        la, ln = mean([c["anchor"]["vs_gold"] for c in cs]), mean([c[cand]["vs_gold"] for c in cs])
        # only languages the model handles (anchor error < 0.5): English-only or
        # Japanese-only fine-tunes produce noise elsewhere, and noise drifts.
        if la < 0.5 and ln > la + 0.10:
            failures.append(f"{lang}: {ln} > anchor {la} + 0.10")
    lg = res["cases"]["long-en"]
    if lg[cand]["vs_gold"] > lg["anchor"]["vs_gold"] + 0.05:
        failures.append(f"long-form {lg[cand]['vs_gold']} > anchor {lg['anchor']['vs_gold']} + 0.05")
    res["failures"] = failures
    C.save(res)

    lines = [f"## {key}: Q4_K re-quantized with the qwen3asr default recipe ({repo} @ {rev[:12]})", "",
             f"Default recipe == tested --tensor-type recipe (byte-identical): {res['default_equals_tested_recipe']}",
             "", "| file | MB | sha256 |", "|---|---|---|"]
    lines += [f"| {k}: {v['name']} | {v['bytes'] / 1e6:.0f} | {v['sha256']} |" for k, v in res["files"].items()]
    lines += ["", "| language | clips | " + " | ".join(files) + " |", "|---|---|" + "---|" * len(files)]
    for lang, cs in groups.items():
        lines.append(f"| {lang} | {len(cs)} | " + " | ".join(str(mean([c[k]['vs_gold'] for c in cs]))
                                                          for k in files) + " |")
    lines.append(f"| **all short** | {len(short)} | " + " | ".join(str(mean([c[k]['vs_gold'] for c in short]))
                                                                 for k in files) + " |")
    lines.append("| long-form | 1 | " + " | ".join(str(lg[k]["vs_gold"]) for k in files) + " |")
    for k in files:
        e = sum(1 for c in res["cases"].values() if not c[k]["text"])
        rt = sum(1 for c in res["cases"].values() if c[k]["retried"])
        lines.append(f"\n{k}: {e} empty outputs, {rt} empty-output retries, "
                     f"{sum(c[k]['seconds'] for c in short):.0f} s on short clips")
    lines += ["", f"gate ({cand} vs anchor) failures: {failures or 'none'}"]
    C.summary(lines)
    print("\n".join(lines))
    if failures and not export_anyway:
        return 1
    ed = C.OUT / "gguf"
    ed.mkdir(exist_ok=True)
    shutil.copy2(files[cand], ed / files[cand].name)
    if use_imatrix:
        shutil.copy2(imx, ed / imx.name)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
