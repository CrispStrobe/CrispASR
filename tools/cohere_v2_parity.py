#!/usr/bin/env python3
"""Parity / accuracy check for Cohere Transcribe 2 / Nano GGUFs (cohere_v2).

Runs `crispasr-cli` on the parity set that ships with the checkpoints
(`parity/samples.json` + `parity/audio/`: two FLEURS test clips per language,
expected transcripts from Cohere's transformers and NeMo implementations, in
verbatim and clean mode) and reports, per GGUF:

  exact      transcript identical to the transformers output (or, as a second
             count, to NeMo's: the two differ where transformers applies dither)
  CER        character error rate against the transformers output
  WER/CER    against the FLEURS ground truth, after a simple normalisation
             (NFKC, lowercase, punctuation removed; CER for zh/ja). Indicative
             only: no number normalisation, 28 clips, not comparable to the
             datasheet's FLEURS figures. Known reference artefacts in this set: the
             ko references contain English glosses and different spacing, and in
             pt_br-1829 the speaker reads the sentence twice while the reference
             has it once (the model's output matches Cohere's).

Word timestamps (--timestamps boundary|ctc|both): the CLI's -ojf words are compared
with the parity set's `words` (word boundary head, 10 ms) and `ctc_words` (CTC head
alone, 80 ms; CRISPASR_COHERE_V2_TIMESTAMPS=ctc), verbatim mode only: identical
(text and both times), within one 10 ms frame, and the largest difference.
Cohere's transformers outputs apply dither, so a few ±10 ms differences are expected
(the parity set's own `differences` lists them against NeMo).

Optional extra clips (--extra FILE.json, repeatable) use the same format as
the disfluent-speech clip from the Cohere guide:
    {"wav": "...", "language": "en",
     "expected": {"verbatim": "...", "clean": "..."}}
("wav" defaults to the JSON path with a .wav suffix).
When checking the bundled manifest, name the extra file disfluency_test_000083.json
and set its "id" to "DISFLUENCY_TEST_000083" to match the pinned run and transcript keys.

The F16 reference build is not perfect against transformers either: on Nano it
matches 51/56 clip/mode pairs, the rest being single punctuation near-ties (see
tools/reference_backends/cohere_v2_torch.py). Gate quantised builds against
the F16 numbers, e.g. --min-exact 0.85.

Usage:
    python tools/cohere_v2_parity.py --bin build/bin/crispasr-cli \\
        --parity-dir coscribe-0.5B/parity -m nano-f16.gguf -m nano-q4_k.gguf \\
        [--extra disfluency_test_000083.json] [--modes verbatim,clean] [--json out.json]

Parity manifest (--manifest tools/cohere_v2_parity_manifest.json): the contract per GGUF
(keyed by its sha256) and per backend, measured against the pinned parity set (its
samples.json sha256). A backend entry holds the gates (exact counts, CER, identical word
times) and the sha256 of every clip/mode transcript, so any changed output fails, not only
a worse count. Rules:
  - an unknown GGUF hash, a different samples.json, or different run settings: FAIL
    (never measure against the wrong reference);
  - a GGUF in the manifest whose file is not under --gguf-dir: UNAVAILABLE, reported, and
    a failure only with --strict (or CRISPASR_PARITY_STRICT=1);
  - a present GGUF with no entry for this backend: NO CONTRACT, a failure with --strict;
  - --record --reason "..." (re)writes the backend entries from this run and appends a
    changelog line: a deliberate output change is recorded with its justification.
    python tools/cohere_v2_parity.py --bin build/bin/crispasr-cli --parity-dir .../parity \\
        --extra disfluency_test_000083.json --timestamps both \\
        --manifest tools/cohere_v2_parity_manifest.json --gguf-dir ~/models [--backend metal]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unicodedata

NO_SPACE_LANGS = {"zh", "ja"}


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def normalise(text, lang):
    t = unicodedata.normalize("NFKC", text).lower()
    t = "".join(" " if unicodedata.category(c).startswith("P") else c for c in t)
    t = " ".join(t.split())
    if lang in NO_SPACE_LANGS:
        t = t.replace(" ", "")
    return t


def error_rate(hyp, ref, lang, unit):
    if unit == "char":
        h, r = list(hyp), list(ref)
    else:
        h, r = hyp.split(), ref.split()
    return levenshtein(h, r), max(1, len(r))


def transcribe(args, model, wav, lang, mode, ts_mode=None):
    """Returns (text, words or None, seconds). With ts_mode, words come from the -ojf output."""
    cmd = [args.bin, "-m", model, "-f", wav, "-l", lang, "--transcript-mode", mode, "-nt", "-np",
           "-t", str(args.threads)]
    if args.no_gpu:
        cmd.append("-ng")
    env = dict(os.environ)
    tmp = None
    if ts_mode:
        tmp = tempfile.mkdtemp(prefix="cv2parity-")
        cmd += ["-ojf", "-of", os.path.join(tmp, "out")]
        env["CRISPASR_COHERE_V2_TIMESTAMPS"] = ts_mode
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, env=env)
    dt = time.time() - t0
    if p.returncode != 0:
        sys.stderr.write(f"FAILED ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-2000:]}\n")
        return None, None, dt
    text = " ".join(line.strip() for line in p.stdout.splitlines() if line.strip())
    words = None
    if tmp:
        js = json.load(open(os.path.join(tmp, "out.json"), encoding="utf-8"))
        words = [(w["text"], w["t0"] / 100, w["t1"] / 100) for seg in js["transcription"] for w in seg.get("words", [])]
        os.remove(os.path.join(tmp, "out.json"))
        os.rmdir(tmp)
    return text, words, dt


def compare_words(got, ref):
    ref = [tuple(x) for x in ref]
    same = near = 0
    worst = 0.0
    for g, r in zip(got, ref):
        if g[0] != r[0]:
            continue
        d = max(abs(g[1] - r[1]), abs(g[2] - r[2]))
        worst = max(worst, d)
        same += d < 0.005
        near += d < 0.015
    return same, near, len(ref), worst, len(got) == len(ref)


def load_cases(args):
    cases = []
    par = json.load(open(os.path.join(args.parity_dir, "samples.json"), encoding="utf-8"))
    for s in par["samples"]:
        if args.only and not any(x in s["sample_id"] for x in args.only.split(",")):
            continue
        cases.append({
            "id": s["sample_id"],
            "lang": s["language"],
            "wav": os.path.join(args.parity_dir, s["audio"]),
            "duration": s["duration_s"],
            "ground_truth": s["reference"],
            "words": {"boundary": s["outputs"]["verbatim"]["words"], "ctc": s["outputs"]["verbatim"]["ctc_words"]},
            "expected": {m: o["transcript"] for m, o in s["outputs"].items()},
            "nemo": {m: o["nemo_transcript"] for m, o in s["outputs"].items()},
        })
    for path in args.extra or []:
        e = json.load(open(path, encoding="utf-8"))
        cases.append({
            "id": e.get("id", os.path.basename(path)),
            "lang": e.get("language", "en"),
            "wav": e.get("wav") or os.path.splitext(path)[0] + ".wav",
            "duration": e.get("duration_in_s", 0.0),
            "ground_truth": None,
            "words": {},
            "expected": e["expected"],
            "nemo": {},
        })
    return cases


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def text_hash(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def detect_backend(args):
    if args.backend != "auto":
        return args.backend
    if args.no_gpu:
        return "cpu"
    return "metal" if sys.platform == "darwin" else "gpu"


MANIFEST_SCHEMA = 1
GATE_KEYS = ("min_exact", "min_exact_either", "max_cer", "min_words_boundary", "min_words_ctc")


def validate_manifest(m):
    """Returns a list of problems (empty when the manifest is consistent)."""
    errs = []
    if m.get("schema_version") != MANIFEST_SCHEMA:
        errs.append(f"schema_version {m.get('schema_version')} != {MANIFEST_SCHEMA}")
    for k in ("references", "run", "targets", "changelog"):
        if k not in m:
            errs.append(f"missing '{k}'")
    if errs:
        return errs
    for name, r in m["references"].items():
        if len(r.get("samples_sha256", "")) != 64:
            errs.append(f"references.{name}.samples_sha256 is not a sha256")
    ids, shas = set(), set()
    for t in m["targets"]:
        tid = t.get("id")
        if tid in ids:
            errs.append(f"duplicate target id {tid}")
        ids.add(tid)
        if len(t.get("gguf_sha256", "")) != 64 or t["gguf_sha256"] in shas:
            errs.append(f"{tid}: missing or duplicate gguf_sha256")
        shas.add(t.get("gguf_sha256"))
        if t.get("reference") not in m["references"]:
            errs.append(f"{tid}: unknown reference {t.get('reference')}")
        for be, e in t.get("backends", {}).items():
            if e.get("status") not in ("validated", "unvalidated"):
                errs.append(f"{tid}/{be}: status must be validated|unvalidated")
            missing = [g for g in GATE_KEYS if g not in e.get("gates", {})]
            if missing:
                errs.append(f"{tid}/{be}: gates missing {missing}")
            if e.get("status") == "validated" and not e.get("outputs"):
                errs.append(f"{tid}/{be}: validated without pinned outputs")
    return errs


def measured_of(rows):
    ok = [r for r in rows if not r.get("error")]
    out = {
        "total": len(rows),
        "errors": len(rows) - len(ok),
        "exact": sum(r["exact"] for r in ok),
        "exact_either": sum(r["exact"] or r["exact_nemo"] for r in ok),
        "cer": sum(r["cer_edits"] for r in ok) / max(1, sum(r["cer_len"] for r in ok)),
        "outputs": {f"{r['id']}|{r['mode']}": text_hash(r["got"]) for r in ok},
    }
    for tm in ("boundary", "ctc"):
        ws = [r["timestamps"][tm] for r in ok if tm in r.get("timestamps", {})]
        out[f"words_{tm}"] = [sum(w[0] for w in ws), sum(w[2] for w in ws)]
    return out


def check_contract(entry, meas):
    """Returns the list of gate / output failures of `meas` against a backend entry."""
    g, bad = entry["gates"], []
    if meas["errors"]:
        bad.append(f"{meas['errors']} failed runs")
    if meas["exact"] < g["min_exact"]:
        bad.append(f"exact {meas['exact']} < {g['min_exact']}")
    if meas["exact_either"] < g["min_exact_either"]:
        bad.append(f"exact (transformers or NeMo) {meas['exact_either']} < {g['min_exact_either']}")
    if meas["cer"] > g["max_cer"] + 1e-12:
        bad.append(f"CER {meas['cer']:.4%} > {g['max_cer']:.4%}")
    for tm in ("boundary", "ctc"):
        if meas[f"words_{tm}"][0] < g[f"min_words_{tm}"]:
            bad.append(f"identical word times ({tm}) {meas[f'words_{tm}'][0]} < {g[f'min_words_{tm}']}")
    pinned = entry.get("outputs", {})
    changed = sorted(k for k in pinned if meas["outputs"].get(k) != pinned[k])
    if changed:
        bad.append(f"{len(changed)} transcripts differ from the pinned outputs: " + ", ".join(changed[:8])
                   + (" ..." if len(changed) > 8 else ""))
    return bad


def entry_from(meas, status="validated"):
    return {
        "status": status,
        "measured_on": datetime.date.today().isoformat(),
        "gates": {
            "min_exact": meas["exact"],
            "min_exact_either": meas["exact_either"],
            "max_cer": round(meas["cer"] + 5e-7, 6),
            "min_words_boundary": meas["words_boundary"][0],
            "min_words_ctc": meas["words_ctc"][0],
        },
        "measured": {k: meas[k] for k in ("total", "exact", "exact_either", "words_boundary", "words_ctc")}
        | {"cer": round(meas["cer"], 6)},
        "outputs": dict(sorted(meas["outputs"].items())),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, help="crispasr-cli binary")
    ap.add_argument("--parity-dir", required=True, help="the checkpoint's parity/ directory")
    ap.add_argument("-m", "--model", action="append", default=[], help="GGUF (repeatable)")
    ap.add_argument("--extra", action="append", help="extra clip JSON (repeatable)")
    ap.add_argument("--modes", default="verbatim,clean")
    ap.add_argument("--only", default="", help="comma-separated sample-id substrings")
    ap.add_argument("--timestamps", choices=["none", "boundary", "ctc", "both"], default="boundary",
                    help="also check word timestamps (verbatim mode)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--min-exact", type=float, default=0.0, help="fail if exact-match rate is below this")
    ap.add_argument("--json", help="write the full per-case report here")
    ap.add_argument("--manifest", help="parity manifest JSON (see the docstring)")
    ap.add_argument("--gguf-dir", action="append", default=[],
                    help="with --manifest and no -m: run every manifest GGUF found here (repeatable)")
    ap.add_argument("--backend", default="auto", help="manifest backend key (auto: cpu with --no-gpu, else metal/gpu)")
    ap.add_argument("--record", action="store_true", help="write this run's results into the manifest")
    ap.add_argument("--reason", default="", help="changelog justification, required with --record")
    ap.add_argument("--strict", action="store_true", default=os.environ.get("CRISPASR_PARITY_STRICT") == "1",
                    help="UNAVAILABLE and NO CONTRACT count as failures")
    ap.add_argument("--validate-manifest", action="store_true", help="only check the manifest's own consistency")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every mismatch")
    args = ap.parse_args()

    manifest, backend, unavailable = None, detect_backend(args), []
    if args.manifest:
        manifest = json.load(open(args.manifest, encoding="utf-8"))
        errs = validate_manifest(manifest)
        if errs:
            sys.exit("manifest invalid:\n  " + "\n  ".join(errs))
        if args.validate_manifest:
            print(f"manifest OK: {len(manifest['targets'])} targets")
            return
        if args.record and not args.reason:
            sys.exit("--record needs --reason")
        want = sha256_file(os.path.join(args.parity_dir, "samples.json"))
        ref = next((n for n, r in manifest["references"].items() if r["samples_sha256"] == want), None)
        if ref is None:
            sys.exit(f"FAIL: {args.parity_dir}/samples.json (sha256 {want[:16]}...) is no pinned reference")
        run = {"modes": args.modes, "timestamps": args.timestamps,
               "extras": sorted(os.path.basename(e) for e in (args.extra or []))}
        if run != manifest["run"] and not (args.record and not manifest["changelog"]):
            sys.exit(f"FAIL: run settings {run} differ from the manifest's {manifest['run']}")
        manifest["run"] = run
        if not args.model:
            for t in (t for t in manifest["targets"] if t["reference"] == ref):
                hits = [os.path.join(d, t["file"]) for d in args.gguf_dir if os.path.exists(os.path.join(d, t["file"]))]
                if hits:
                    args.model.append(hits[0])
                else:
                    unavailable.append(t["id"])
    elif args.validate_manifest:
        sys.exit("--validate-manifest needs --manifest")
    if not args.model and not unavailable:
        sys.exit("no models (-m, or --manifest with --gguf-dir)")

    cases = load_cases(args)
    modes = [m for m in args.modes.split(",") if m]
    report = {"models": {}}
    failed = False
    for model in args.model:
        rows = []
        for c in cases:
            for mode in modes:
                if mode not in c["expected"]:
                    continue
                ts_modes = [] if args.timestamps == "none" or mode != "verbatim" or not c["words"] else (
                    ["boundary", "ctc"] if args.timestamps == "both" else [args.timestamps])
                got, words, dt = transcribe(args, model, c["wav"], c["lang"], mode, ts_modes[0] if ts_modes else None)
                wres = {}
                for i, tm in enumerate(ts_modes):
                    w = words if i == 0 else transcribe(args, model, c["wav"], c["lang"], mode, tm)[1]
                    if w is not None:
                        wres[tm] = compare_words(w, c["words"][tm])
                        if args.verbose and wres[tm][0] < wres[tm][2]:
                            print(f"  [{c['id']} {tm} timestamps] {wres[tm][0]}/{wres[tm][2]} identical, "
                                  f"max diff {wres[tm][3]:.2f} s, same word count: {wres[tm][4]}")
                want = c["expected"][mode]
                row = {"id": c["id"], "lang": c["lang"], "mode": mode, "got": got, "expected": want, "seconds": dt,
                       "audio_s": c["duration"], "timestamps": wres}
                if got is None:
                    row["error"] = True
                    rows.append(row)
                    continue
                row["exact"] = got == want
                row["exact_nemo"] = got == c["nemo"].get(mode)
                row["cer_edits"], row["cer_len"] = error_rate(got, want, c["lang"], "char")
                if c["ground_truth"] is not None and mode == "verbatim":
                    unit = "char" if c["lang"] in NO_SPACE_LANGS else "word"
                    e, n = error_rate(normalise(got, c["lang"]), normalise(c["ground_truth"], c["lang"]), c["lang"],
                                      unit)
                    row["gt_unit"], row["gt_edits"], row["gt_len"] = unit, e, n
                rows.append(row)
                if args.verbose and not row["exact"]:
                    print(f"  [{c['id']} {mode}]\n    got: {got}\n    exp: {want}")
        ok = [r for r in rows if not r.get("error")]
        n_exact = sum(r["exact"] for r in ok)
        n_either = sum(r["exact"] or r["exact_nemo"] for r in ok)
        cer = sum(r["cer_edits"] for r in ok) / max(1, sum(r["cer_len"] for r in ok))
        gt = [r for r in ok if "gt_edits" in r]
        by_lang = {}
        for r in gt:
            e, n = by_lang.get(r["lang"], (0, 0))
            by_lang[r["lang"]] = (e + r["gt_edits"], n + r["gt_len"])
        audio = sum(r["audio_s"] for r in ok)
        wall = sum(r["seconds"] for r in ok)
        rate = n_exact / max(1, len(rows))
        print(f"\n== {os.path.basename(model)}")
        print(f"   exact vs transformers {n_exact}/{len(rows)} ({rate:.1%}), vs transformers or NeMo {n_either}/{len(rows)},"
              f" CER vs transformers {cer:.3%}, errors {len(rows) - len(ok)}")
        print("   vs FLEURS ground truth (normalised; WER, CER for zh/ja): "
              + "  ".join(f"{lg} {e / n:.1%}" for lg, (e, n) in sorted(by_lang.items())))
        if gt:
            words = [r for r in gt if r["gt_unit"] == "word"]
            if words:
                print(f"   mean WER over spaced languages {sum(r['gt_edits'] for r in words) / sum(r['gt_len'] for r in words):.2%}")
        for tm in ("boundary", "ctc"):
            ws = [r["timestamps"][tm] for r in ok if tm in r.get("timestamps", {})]
            if ws:
                n_same, n_near, n_all = sum(w[0] for w in ws), sum(w[1] for w in ws), sum(w[2] for w in ws)
                print(f"   word times ({tm}): {n_same}/{n_all} identical, {n_near}/{n_all} within 10 ms, "
                      f"max diff {max(w[3] for w in ws):.2f} s, word count matches in {sum(w[4] for w in ws)}/{len(ws)} clips")
        print(f"   wall {wall:.1f} s for {audio:.1f} s audio (incl. model load per call)")
        for r in ok:
            if r["id"].lower().startswith("disfluency"):
                print(f"   {r['id']} {r['mode']}: {'OK' if r['exact'] else 'DIFF'}  {r['got']}")
        report["models"][model] = {"rows": rows, "exact": n_exact, "total": len(rows), "cer": cer}
        if rate < args.min_exact or len(ok) < len(rows):
            failed = True
        if manifest is not None:
            meas = measured_of(rows)
            sha = sha256_file(model)
            target = next((t for t in manifest["targets"] if t["gguf_sha256"] == sha), None)
            if target is not None and target["reference"] != ref:
                print(f"   manifest: FAIL, {target['id']} belongs to reference {target['reference']}, not {ref}")
                failed = True
                continue
            if args.record:
                if target is None:
                    target = {"id": os.path.splitext(os.path.basename(model))[0], "file": os.path.basename(model),
                              "gguf_sha256": sha, "reference": ref, "backends": {}}
                    manifest["targets"].append(target)
                target["backends"][backend] = entry_from(meas)
                print(f"   manifest: recorded {target['id']} / {backend}")
            elif target is None:
                print(f"   manifest: FAIL, sha256 {sha[:16]}... is not in the manifest")
                failed = True
            elif backend not in target["backends"]:
                print(f"   manifest: NO CONTRACT for {target['id']} on {backend}")
                failed |= args.strict
            else:
                bad = check_contract(target["backends"][backend], meas)
                status = target["backends"][backend]["status"]
                print(f"   manifest: {target['id']} / {backend} ({status}): "
                      + ("PASS" if not bad else "FAIL\n     " + "\n     ".join(bad)))
                failed |= bool(bad)
    for tid in unavailable:
        print(f"== {tid}: UNAVAILABLE (GGUF not under --gguf-dir)")
        failed |= args.strict
    if manifest is not None and args.record:
        manifest["targets"].sort(key=lambda t: t["id"])
        manifest["changelog"].append({"date": datetime.date.today().isoformat(), "backend": backend,
                                      "targets": [os.path.basename(m) for m in args.model], "reason": args.reason})
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1, ensure_ascii=False)
            f.write("\n")
    if args.json:
        json.dump(report, open(args.json, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
