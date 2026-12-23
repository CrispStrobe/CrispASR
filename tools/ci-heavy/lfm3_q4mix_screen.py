#!/usr/bin/env python3
"""#743 follow-up: screen 4/5-bit mixes for LFM3-Omni-2B and LFM3-Audio-2B against the blueprint.

Run 1 of the Omni pipeline showed that the LFM3-Audio Q4_K mix (backbone Q4_K, tied
embedding/head Q6_K, encoder Q8_0) changes one Korean particle on ko-369 for Omni
(docs/lfm3-audio/PLAN.md). This script quantizes candidate mixes from the published,
sha256-checked F16 GGUFs of both models and, per clip (jfk en, ko-369 ko, FLEURS
de_de/1581 de):

  * crispasr-diff lfm3-audio against the pinned blueprint reference with
    CRISPASR_LFM3_AUDIO_DIFF_RANK_PROBE=1: per-stage rows, prompt/generated ids, and a
    teacher-forced logit-rank probe (where every reference token ranks in our
    next-token distribution and its margin to the best other token);
  * the CLI transcript (crispasr --backend lfm3-audio -l <lang>), compared with the
    reference transcript (whitespace-normalised, exact).

A candidate passes when its CLI transcript equals the reference on all three clips for
BOTH models. The candidates are the lfm3audio quantizer rules plus --tensor-type
overrides (first match wins), so nothing here changes the quantizer. Nothing is
uploaded; results go to $HEAVY_OUT (result.json, summary.md, logs).

  python tools/ci-heavy/lfm3_q4mix_screen.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rumble2_validate import run, sha256  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = "cstr/crispasr-regression-fixtures"
FLEURS = ("0e0c4dfb541647af315f73c94c24c65394ccdabf", "fleurs-validation/de_de/1581.wav")
CLIPS = [("jfk", "en"), ("ko-369", "ko"), ("fleurs-de_de-1581", "de")]
# model -> (GGUF repo, F16 file, F16 sha256 (HF LFS), reference prefix, {stem: (dataset commit, sha256)})
MODELS = {
    "omni": ("cstr/lfm3-omni-2b-GGUF", "lfm3-omni-2b-f16.gguf",
             "569f39c5be2c71bd33a98decd7bc5eeebf45877ff69396abf0b6435cf8c67687", "lfm3-omni", {
                 "jfk": ("195ca216ea90da8b62a9ae19a0622f819d6afb68",
                         "f496c7310c12437e69e239ce892ce2e150834abeffcb8c1968a68be4066c775c"),
                 "ko-369": ("50311e9a6025bb71b5c6e3d283f3552fee733a67",
                            "61341f227d73a49dcb4dd4c0ab27e8b716b76a84de78299b5fe93e029256d46c"),
                 "fleurs-de_de-1581": ("3bfe2928b66b5af59d22996a9e54b4888e8e0060",
                                       "334685788ded9dd954d256d371991331a030d18ac21c3df3739fb640592385ba")}),
    "audio": ("cstr/lfm3-audio-2b-GGUF", "lfm3-audio-2b-f16.gguf",
              "d07a33d09cf9eaee3928926411382a6c625fb63be1bcedd33f2649759e145f06", "lfm3-audio", {
                  "jfk": ("b4b9b71a5abe9c6b7af386d507192e0ababb61c0",
                          "fffcc8691b64853a0e39a20493c47743a549de8284de199591d8621bed6e8b09"),
                  "ko-369": ("aab5c76d915a1a5edfa4de2214c5835737b33c6d",
                             "c8418194e52452822d10823c4760193669678e9aee0bb238a72af7518d07252b"),
                  "fleurs-de_de-1581": ("821c36d174f62116e4d0c4c4904ee26aa0e7ea5e",
                                        "d08ab17591233b9c8da288030bf0b1a974cba0d844867ec43d039ba9dd1233a3")}),
}
# Backbone projections of LFM3 layers (llm.blk.<i>.{attn.{q,k,v,o},conv.{in,out}_proj,ffn.w{1,2,3}}).
# attn.gate, norms and conv kernels never match these patterns (they stay as the lfm3audio rules keep them).
PROJ = r"(attn\.[qkvo]|conv\.(in|out)_proj|ffn\.w[123])"
# name -> (base type, --tensor-type overrides). Every base keeps the lfm3audio rules
# (tok_embd Q6_K, enc.blk Q8_0, norms/biases/conv kernels/enc.ds/proj/attn.gate at F16/F32).
CANDIDATES = {
    "q4_k": ("q4_k", []),  # the published LFM3-Audio mix (baseline)
    "q4_k-edge2": ("q4_k", [rf"^llm\.blk\.(0|1|22|23)\.{PROJ}\.weight$=q6_k"]),
    "q4_k-vw2": ("q4_k", [r"^llm\.blk\.\d+\.(attn\.v|ffn\.w2)\.weight$=q6_k"]),
    "q4_k-vow2": ("q4_k", [r"^llm\.blk\.\d+\.(attn\.[vo]|ffn\.w2)\.weight$=q6_k"]),
    "q5_k": ("q5_k", []),
    "q5_k-vw2": ("q5_k", [r"^llm\.blk\.\d+\.(attn\.v|ffn\.w2)\.weight$=q6_k"]),
    # round 2: the tied embedding is also the output head, so it computes the logits at the near-tie directly
    "q4_k-head8": ("q4_k", [r"^llm\.tok_embd\.weight$=q8_0"]),
    "q5_k-head8": ("q5_k", [r"^llm\.tok_embd\.weight$=q8_0"]),
    "q6_k-w13q5": ("q6_k", [r"^llm\.blk\.\d+\.ffn\.w[13]\.weight$=q5_k"]),
    "q6_k": ("q6_k", []),  # upper bound (above the 1.6 GB target)
}
ONLY = [c for c in os.environ.get("LFM3_Q4MIX_CANDIDATES", "").split(",") if c]
# Round 1 injected the reference mel into crispasr-diff; the CLI computes its own, and on Omni ko-369
# q5_k was exact under the reference mel (margin +0.12) but flipped in the CLI. With
# LFM3_Q4MIX_OWN_MEL=1 the diff (and its rank probe) runs on the model's own mel, as the CLI does.
DIFF_ENV = {"CRISPASR_LFM3_AUDIO_DIFF_OWN_MEL": "1"} if os.environ.get("LFM3_Q4MIX_OWN_MEL") == "1" else {}
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "lfm3-q4mix-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "lfm3-q4mix-scratch"))
ROW = re.compile(r"^\[(PASS|FAIL|ERR |SKIP)\]\s+(\S+)\s*(.*)$", re.M)
RANK = re.compile(r"^\[RANK\] step (\d+)\s+ref=(\d+)\s+rank=(\d+)\s+ref_logit=(\S+)\s+best_other=(\d+)\s+logit=(\S+)"
                  r" margin=(\S+)", re.M)
RANK_SUM = re.compile(r"^\[RANK\] summary steps=(\d+) flips=(\d+) min_margin=(\S+) at step (-?\d+)\s+"
                      r"ref_step0_gap=(\S+)\s+forced=(\S+)", re.M)
LOGITS = re.compile(r"\] llm_logits_last\s+shape=\S+\s+cos_min=([0-9.]+)")


def norm_ws(s):
    return " ".join(s.split())


def ref_meta(path):
    import gguf
    rd = gguf.GGUFReader(str(path))

    def s(k):
        f = rd.fields.get(f"crispasr.ref.{k}")
        return bytes(f.parts[f.data[0]]).decode("utf-8") if f else ""

    return {k: s(k) for k in ("generated_text", "system_prompt", "generate_kwargs", "n_generated_tokens")}


def type_summary(path):
    import gguf
    rd = gguf.GGUFReader(str(path))
    groups = {}
    for t in rd.tensors:
        g = re.sub(r"\.\d+\.", ".*.", t.name)
        d = groups.setdefault(g, {})
        d[t.tensor_type.name] = d.get(t.tensor_type.name, 0) + 1
    return groups


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    bd = SCR / "build"
    run(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF",
         "-DCRISPASR_BUILD_SERVER=OFF", "-DCRISPASR_BUILD_TESTS=OFF"], OUT / "cmake.log")
    run(["cmake", "--build", bd, "-j", str(os.cpu_count() or 4), "--target", "crispasr", "crispasr-diff",
         "crispasr-quantize"], OUT / "build.log")
    binp = lambda n: next(p for p in (bd / "bin" / n, bd / n) if p.exists())  # noqa: E731

    from huggingface_hub import hf_hub_download
    wavs = {"jfk": ROOT / "samples/jfk.wav", "ko-369": ROOT / "samples/ko-369.wav",
            "fleurs-de_de-1581": Path(hf_hub_download(FIXTURES, FLEURS[1], revision=FLEURS[0],
                                                      local_dir=SCR / "fixtures"))}
    cands = {k: v for k, v in CANDIDATES.items() if not ONLY or k in ONLY}
    res = {"candidates": {k: {"base": b, "overrides": o} for k, (b, o) in cands.items()}, "diff_env": DIFF_ENV,
           "models": {}}
    threads = str(os.cpu_count() or 4)

    def save():
        (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    def evaluate(model, qname, gguf_path, refs, cli=True):
        per = {}
        for stem, lang in CLIPS:
            ref, meta = refs[stem]
            d = run([binp("crispasr-diff"), "lfm3-audio", gguf_path, ref, wavs[stem]],
                    OUT / f"diff-{model}-{qname}-{stem}.log",
                    env={"CRISPASR_DIFF_NO_GPU": "1", "CRISPASR_LFM3_AUDIO_DIFF_RANK_PROBE": "1", **DIFF_ENV},
                    check=False)
            status = {st: s.strip() for s, st, _ in ROW.findall(d.stdout)}
            r = {"diff_rc": d.returncode,
                 "n_pass": sum(1 for s in status.values() if s == "PASS"),
                 "n_fail": sum(1 for s in status.values() if s != "PASS"),
                 "prompt_ids_exact": status.get("prompt_token_ids") == "PASS",
                 "generated_ids_exact": status.get("generated_token_ids") == "PASS",
                 "generated_row": next((dt.strip() for s, st, dt in ROW.findall(d.stdout)
                                        if st == "generated_token_ids"), ""),
                 "rank_steps": [dict(zip(("step", "ref", "rank", "ref_logit", "best_other", "other_logit",
                                          "margin"), (int(a), int(b), int(c), float(e), int(f), float(g),
                                                      float(h))))
                                for a, b, c, e, f, g, h in RANK.findall(d.stdout)]}
            m = LOGITS.search(d.stdout)
            r["logits_last_cos"] = float(m.group(1)) if m else None
            m = RANK_SUM.search(d.stdout)
            if m:
                r["rank_summary"] = {"steps": int(m.group(1)), "flips": int(m.group(2)),
                                     "min_margin": float(m.group(3)), "min_margin_step": int(m.group(4)),
                                     "ref_step0_gap": float(m.group(5)), "forced": m.group(6)}
            if cli:
                of = SCR / "txt" / f"{model}-{qname}-{stem}"
                of.parent.mkdir(parents=True, exist_ok=True)
                txt = of.with_suffix(".txt")
                if txt.exists():
                    txt.unlink()
                p = run([binp("crispasr"), "--backend", "lfm3-audio", "-m", gguf_path, "-f", wavs[stem], "-l", lang,
                         "-t", threads, "-otxt", "-of", of], OUT / f"cli-{model}-{qname}-{stem}.log", check=False)
                hyp = txt.read_text(errors="replace") if txt.exists() else ""
                r.update(cli_rc=p.returncode, cli_text=norm_ws(hyp),
                         exact=p.returncode == 0 and norm_ws(hyp) == norm_ws(meta["generated_text"]))
            per[stem] = r
        return per

    for model, (repo, f16name, f16sha, prefix, pins) in MODELS.items():
        mres = res["models"].setdefault(model, {"repo": repo, "f16": f16name, "clips": {}, "quants": {}})
        refs = {}
        for stem, lang in CLIPS:
            rev, want = pins[stem]
            p = Path(hf_hub_download(FIXTURES, f"{prefix}/{stem}/ref.gguf", repo_type="dataset", revision=rev,
                                     local_dir=SCR / "refs" / model / stem))
            got = sha256(p)
            if got != want:
                raise SystemExit(f"{model} reference {stem} @ {rev}: sha256 {got} != pinned {want}")
            meta = ref_meta(p)
            refs[stem] = (p, meta)
            mres["clips"][stem] = {"lang": lang, "ref": f"{FIXTURES}@{rev[:12]}", "ref_sha256": got,
                                   "audio_sha256": sha256(wavs[stem]), "reference_text": meta["generated_text"],
                                   "system_prompt": meta["system_prompt"],
                                   "generate_kwargs": meta["generate_kwargs"]}
        f16 = Path(hf_hub_download(repo, f16name, local_dir=SCR / "gguf" / model))
        got = sha256(f16)
        if got != f16sha:
            raise SystemExit(f"{repo}/{f16name}: sha256 {got} != published {f16sha}")
        mres["f16_sha256"] = got
        mres["quants"]["f16"] = {"bytes": f16.stat().st_size, "clips": evaluate(model, "f16", f16, refs, cli=False)}
        save()
        for qname, (base, overrides) in cands.items():
            q = SCR / "gguf" / model / f"{model}-{qname}.gguf"
            argv = [binp("crispasr-quantize"), f16, q, base]
            for o in overrides:
                argv += ["--tensor-type", o]
            run(argv, OUT / f"quantize-{model}-{qname}.log")
            qr = mres["quants"].setdefault(qname, {})
            qr.update(bytes=q.stat().st_size, sha256=sha256(q), types=type_summary(q))
            qr["clips"] = evaluate(model, qname, q, refs)
            qr["all_exact"] = all(c.get("exact") for c in qr["clips"].values())
            save()
            q.unlink()
        f16.unlink()

    passing = [q for q in cands if all(res["models"][m]["quants"][q]["all_exact"] for m in MODELS)]
    passing.sort(key=lambda q: max(res["models"][m]["quants"][q]["bytes"] for m in MODELS))
    res["passing_smallest_first"] = passing
    save()

    lines = ["## LFM3 4/5-bit mix screen (#743 follow-up)", "", f"crispasr-diff env: {DIFF_ENV or 'reference mel injected'}", ""]
    for q, (b, o) in cands.items():
        lines.append(f"- `{q}`: base {b}" + (f", overrides {o}" if o else ""))
    for model, mres in res["models"].items():
        lines += ["", f"### {model} ({mres['repo']}, F16 sha256 {mres['f16_sha256'][:16]})", ""]
        for stem, c in mres["clips"].items():
            lines.append(f"- {stem} ({c['lang']}) reference: {c['reference_text']}")
        lines += ["", "| quant | MB | " + " | ".join(f"{s} exact / ids / logits cos / flips / min margin (step)"
                                                     for s, _ in CLIPS) + " |",
                  "|---|---:|" + "---|" * len(CLIPS)]
        for qname, qr in mres["quants"].items():
            cells = []
            for stem, _ in CLIPS:
                c = qr["clips"][stem]
                rs = c.get("rank_summary", {})
                cells.append(f"{c.get('exact', '-')} / {c['generated_ids_exact']} / {c['logits_last_cos']} / "
                             f"{rs.get('flips')} / {rs.get('min_margin')} ({rs.get('min_margin_step')})")
            lines.append(f"| {qname} | {qr['bytes'] / 1e6:.0f} | " + " | ".join(cells) + " |")
        for qname, qr in mres["quants"].items():
            for stem, _ in CLIPS:
                c = qr["clips"][stem]
                if c.get("exact") is False:
                    lines.append(f"\n{model}/{qname}/{stem} CLI: {c['cli_text']}  ({c['generated_row']})")
        ko = {q: qr["clips"]["ko-369"]["rank_steps"][:4] for q, qr in mres["quants"].items()}
        lines += ["", f"{model} ko-369 teacher-forced steps 0-3 (ref id, rank, margin to best other):"]
        for q, steps in ko.items():
            lines.append(f"- {q}: " + "; ".join(f"s{s['step']} {s['ref']} r{s['rank']} {s['margin']:+.3f}"
                                                 f" (other {s['best_other']})" for s in steps))
    lines += ["", f"passing on all clips of both models (smallest first): {passing or 'none'}"]
    with open(OUT / "summary.md", "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
