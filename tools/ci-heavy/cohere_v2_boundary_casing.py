#!/usr/bin/env python3
"""#746: Cohere Transcribe 2 capitalizes the first word after a mid-sentence chunk cut.

A/B of CRISPASR_COHERE_V2_BOUNDARY_FIX (OFF = 0, ON = 1) on clips built from the
checkpoint's own German parity clips (CohereLabs/cohere-transcribe-2.0, tests/):
a ~1 s pause is spliced into a word gap in the middle of a sentence and the
internal chunk cut is forced into it, either with CRISPASR_COHERE_V2_CHUNK_SECONDS
(chosen by a Python port of cohere_v2.cpp chunks()) or, for the long clips, by the
default 35 s window alone. Per case and arm, one CLI process with -ojf:

  - OFF must show the bug (the word after the cut capitalized) where the word is
    not a noun; ON must lowercase it and keep nouns capitalized;
  - word count, every word time and every other word must be identical between
    OFF and ON (only the boundary word may change, and only in letter case);
  - a cut at a sentence end must give identical output.

Then the checkpoint's parity set (all clips single-chunk, so the repair cannot run)
through tools/cohere_v2_parity.py with both arms: per-clip transcripts and word
times must be identical. Also builds and runs the hermetic unit test.

  python tools/ci-heavy/cohere_v2_boundary_casing.py [--models 2b-q5_k,nano-q5_k] [--skip-parity]

Output: $HEAVY_OUT/boundary_casing.json + summary.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "heavy-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "heavy-scratch")) / "cohere-v2-746"
OUT.mkdir(parents=True, exist_ok=True)
SCR.mkdir(parents=True, exist_ok=True)

SR = 16000
CKPT = "CohereLabs/cohere-transcribe-2.0"
MODELS = {
    "2b-q5_k": ("cstr/cohere-transcribe-2.0-GGUF", "cohere-transcribe-2-q5_k.gguf"),
    "2b-q4_k": ("cstr/cohere-transcribe-2.0-GGUF", "cohere-transcribe-2-q4_k.gguf"),
    "nano-q5_k": ("cstr/cohere-transcribe-2.0-nano-GGUF", "cohere-transcribe-2-nano-q5_k.gguf"),
    "nano-q4_k": ("cstr/cohere-transcribe-2.0-nano-GGUF", "cohere-transcribe-2-nano-q4_k.gguf"),
}
# decode settings: the reporter's (auto language, clean, beam 5) and the plain default
CONFIGS = {"de-verbatim-greedy": ("de", "verbatim", 1), "auto-clean-beam5": ("auto", "clean", 5)}
BOUNDARY = re.compile(r"boundary ([\d.]+) s: '(.*)' \| '(.*)' -> '(.*)' \(overlap ([\d.]+)-([\d.]+) s, (\d+) ms")
KEPT = re.compile(r"boundary ([\d.]+) s: (sentence end|no capital), kept")


def sh(cmd, log, env=None, timeout=7200):
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    return r.returncode, time.time() - t0, Path(log).read_text(errors="replace")


def read_wav(p):
    with wave.open(str(p)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0


def write_wav(p, x):
    q = np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(q.tobytes())
    return q.astype(np.float64) / 32768.0  # what the CLI will read


def sim_chunks(s, max_clip_s, search_s=5):
    """Port of chunks() in src/cohere_v2.cpp (CohereAsrFeatureExtractor._split_audio_chunks_energy)."""
    n, chunk, win = len(s), max(1, max_clip_s * SR), 1600
    context = min(chunk // 2, max(1, search_s * SR))
    if n <= chunk:
        return [(0, n)]
    out, idx = [], 0
    while idx < n:
        if chunk >= n - idx:
            out.append((idx, n))
            break
        lo, hi = max(idx, idx + chunk - context), min(idx + chunk, n)
        split = idx + chunk
        if hi > lo:
            if hi - lo <= win:
                split = lo + (hi - lo) // 2
            else:
                best, split, i = math.inf, lo, 0
                while i < hi - lo - win:
                    seg = s[lo + i:lo + i + win]
                    e = math.sqrt(float(np.dot(seg, seg)) / win)
                    if e < best:
                        best, split = e, lo + i
                    i += win
        split = max(idx + 1, min(split, n))
        out.append((idx, split))
        idx = split
    return out


def pause(sec, rng):
    # a quiet room, not digital silence: ~ -80 dBFS noise
    return rng.normal(0.0, 1e-4, int(sec * SR))


def gap_time(words, before_word, occurrence=1):
    """Midpoint of the gap before the `occurrence`-th word equal to before_word (verbatim word times)."""
    k = 0
    for i, (w, t0, _t1) in enumerate(words):
        if w == before_word:
            k += 1
            if k == occurrence:
                return 0.5 * (words[i - 1][2] + t0)
    raise KeyError(before_word)


def build_cases(par_dir):
    samples = {s["sample_id"]: s for s in json.load(open(par_dir / "samples.json", encoding="utf-8"))["samples"]}
    a_id, b_id = "de_de-1756__row_000453", "de_de-1919__row_000298"
    A, B = read_wav(par_dir / samples[a_id]["audio"]), read_wav(par_dir / samples[b_id]["audio"])
    wa, wb = samples[a_id]["outputs"]["verbatim"]["words"], samples[b_id]["outputs"]["verbatim"]["words"]
    rng = np.random.default_rng(746)

    def splice(x, t, sec=1.0):
        i = int(t * SR)
        return np.concatenate([x[:i], pause(sec, rng), x[i:]]), t

    def word_ends(words, t, sec=1.0):
        """Candidate clip ends (0.3 s after a word) in the spliced timeline, longest first."""
        return sorted((w[2] + (sec if w[1] > t else 0.0) + 0.3 for w in words if w[1] > t), reverse=True)

    cases = []

    def add(name, audio, pause_t, expect, note, forced=True, pause_s=1.0, ends=()):
        path = SCR / f"{name}.wav"
        q = write_wav(path, audio)
        n_sec = 0
        if forced:  # smallest window that cuts inside the pause and gives two chunks; trim the tail if needed
            for end in [None, *ends]:
                x = q if end is None else q[:int(end * SR)]
                for n in range(3, 35):
                    sp = sim_chunks(x, n)
                    cuts = [b / SR for _, b in sp[:-1]]
                    if len(sp) == 2 and pause_t <= cuts[0] <= pause_t + pause_s:
                        n_sec = n
                        break
                if n_sec:
                    if end is not None:
                        q = write_wav(path, x)
                        note += f" (clip ends at {end:.2f} s)"
                    break
            if not n_sec:  # else: any window that puts one cut inside the pause
                for n in range(3, 35):
                    cuts = [b / SR for _, b in sim_chunks(q, n)[:-1]]
                    if any(pause_t <= c <= pause_t + pause_s for c in cuts):
                        n_sec = n
                        break
            assert n_sec, f"{name}: no chunk length cuts inside the pause"
        spans = sim_chunks(q, n_sec or 35)
        cases.append({"name": name, "wav": str(path), "duration": len(q) / SR, "chunk_seconds": n_sec,
                      "cuts": [b / SR for _, b in spans[:-1]], "pause": [pause_t, pause_t + pause_s] if pause_t else None,
                      "expect": expect, "note": note, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    x, t = splice(A, gap_time(wa, "dass"))
    add("dass-forced", x, t, "dass", "1756: '... Erklaerung an, | dass die US-Truppen ...' (conjunction: lowercase)",
        ends=word_ends(wa, t))
    x, t = splice(B, gap_time(wb, "sowie"))
    add("sowie-forced", x, t, "sowie", "1919: '... Nyaragongo | sowie fuer einige ...' (conjunction: lowercase)",
        ends=word_ends(wb, t))
    x, t = splice(B, gap_time(wb, "Besteigung"))
    add("Besteigung-noun", x, t, "Besteigung", "1919: '... fuer die | Besteigung des Vulkans ...' (noun: keep)",
        ends=word_ends(wb, t))
    x, t = splice(B, gap_time(wb, "Berg-Gorilla-Trekking-Touren"))
    add("Berg-noun", x, t, "UPPER", "1919: '... der billigsten | Berg-Gorilla-...' (noun: keep)",
        ends=word_ends(wb, t))
    # The issue's setting: default 35 s window, the cut lands in a mid-sentence pause by itself.
    y, t = splice(A, gap_time(wa, "dass"))
    add("issue-default-35s", np.concatenate([B, y]), len(B) / SR + t, "dass",
        "1919 + 1756 with a pause before 'dass'; default window, no CHUNK_SECONDS", forced=False)
    # No inserted pause: whatever the default cut finds in natural speech (report only).
    add("natural-default-35s", np.concatenate([B, A]), 0.0, None, "1919 + 1756 as recorded; default window",
        forced=False)
    # A cut at a sentence end: the repair must not run and the output must be identical.
    add("sentence-end-default-35s", np.concatenate([A, B, A]), 0.0, "KEEP",
        "1756 + 1919 + 1756; the default cut falls into the silence after '... in Afrika.'", forced=False)
    return cases


def run_cli(cli, model, case, cfg, arm, threads):
    lang, mode, beam = CONFIGS[cfg]
    tag = f"{Path(model).stem}-{case['name']}-{cfg}-{arm}"
    stem = SCR / "json" / tag
    stem.parent.mkdir(exist_ok=True)
    env = dict(os.environ, CRISPASR_COHERE_V2_BOUNDARY_FIX="1" if arm == "on" else "0", CRISPASR_COHERE_V2_DEBUG="1",
               CRISPASR_COHERE_V2_BENCH="1")
    if case["chunk_seconds"]:
        env["CRISPASR_COHERE_V2_CHUNK_SECONDS"] = str(case["chunk_seconds"])
    cmd = [cli, "-m", model, "-f", case["wav"], "-l", lang, "--transcript-mode", mode, "-t", str(threads), "-ng",
           "-ojf", "-of", stem]
    if beam > 1:
        cmd += ["-bs", str(beam)]
    rc, wall, log = sh(cmd, OUT / "runs" / f"{tag}.log", env=env)
    res = {"rc": rc, "wall_s": round(wall, 2), "text": "", "words": []}
    js = stem.with_suffix(".json")
    if rc == 0 and js.exists():
        d = json.loads(js.read_text(encoding="utf-8"))
        res["text"] = " ".join(seg["text"].strip() for seg in d["transcription"]).strip()
        res["words"] = [[w["text"], w["t0"], w["t1"]] for seg in d["transcription"] for w in seg.get("words", [])]
    res["repairs"] = [{"cut": float(m[0]), "prev": m[1], "old": m[2], "new": m[3], "overlap": [float(m[4]), float(m[5])],
                       "ms": int(m[6])} for m in BOUNDARY.findall(log)]
    res["kept"] = [{"cut": float(m[0]), "why": m[1]} for m in KEPT.findall(log)]
    return res


def strip_word(w):
    return w.strip(".,;:!?„“\"'()")


def check_case(case, off, on):
    """Compare the two arms; returns (verdict dict, failures list)."""
    fails = []
    v = {"off_text": off["text"], "on_text": on["text"], "repairs": on["repairs"], "kept": on["kept"]}
    if off["rc"] or on["rc"] or not off["words"] or not on["words"]:
        return v, [f"rc off={off['rc']} on={on['rc']} words off={len(off['words'])} on={len(on['words'])}"]
    if len(off["words"]) != len(on["words"]):
        return v, [f"word count differs: {len(off['words'])} vs {len(on['words'])}"]
    changed = []
    for i, (a, b) in enumerate(zip(off["words"], on["words"])):
        if a[1:] != b[1:]:
            fails.append(f"word {i} time differs: {a} vs {b}")
        if a[0] != b[0]:
            changed.append(i)
            if a[0].lower() != b[0].lower() or len(a[0]) != len(b[0]):
                fails.append(f"word {i} changed beyond case: {a[0]!r} -> {b[0]!r}")
    v["changed_words"] = [[off["words"][i][0], on["words"][i][0], off["words"][i][1] / 100] for i in changed]
    # text: identical after applying the same word substitutions
    t = off["text"]
    for i in changed:
        t = re.sub(r"(?<!\S)" + re.escape(off["words"][i][0]) + r"(?!\S)", on["words"][i][0], t, count=1)
    if t != on["text"]:
        fails.append("text differs beyond the repaired words")
    # the word right after the cut of interest
    cut = None
    if case["pause"]:
        p0, p1 = case["pause"]
        cands = [c for c in case["cuts"] if p0 - 0.05 <= c <= p1 + 0.05]
        cut = cands[0] if cands else None
        if cut is None:
            fails.append(f"no cut inside the pause {case['pause']} (cuts {case['cuts']})")
    elif case["cuts"]:
        cut = case["cuts"][0]
    v["cut"] = cut
    if cut is not None:
        idx = next((i for i, w in enumerate(off["words"]) if w[1] / 100 >= cut - 0.05), None)
        if idx is not None:
            v["boundary_word"] = {"off": off["words"][idx][0], "on": on["words"][idx][0], "t0": off["words"][idx][1] / 100,
                                  "t1": off["words"][idx][2] / 100, "prev": off["words"][idx - 1][0] if idx else ""}
    exp = case["expect"]
    bw = v.get("boundary_word")
    if exp in (None,):
        pass
    elif exp == "KEEP":
        if changed or on["repairs"]:
            fails.append("a sentence-end cut was changed")
    elif bw is None:
        fails.append("no word after the cut")
    elif exp == "UPPER":
        if not strip_word(bw["on"])[:1].isupper():
            fails.append(f"noun lost its capital: {bw['on']!r}")
    elif re.search(r"[.?!\u2026]['\"\u201c\u201d)\]]*$", bw["prev"]):
        # The chunk before the cut ends with a period the model added there: that boundary is a sentence end for
        # the repair (which may only change case), so the capital is consistent and must stay.
        v["prev_ends_sentence"] = True
        if bw["on"] != bw["off"]:
            fails.append(f"changed after a sentence-final previous chunk: {bw['off']!r} -> {bw['on']!r}")
    else:
        if strip_word(bw["on"]) != exp:
            fails.append(f"ON boundary word {bw['on']!r}, expected {exp!r}")
        v["bug_reproduced_off"] = strip_word(bw["off"])[:1].isupper()
    return v, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="2b-q5_k,nano-q5_k")
    ap.add_argument("--parity-models", default="nano-q5_k,2b-q5_k")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()
    threads = os.cpu_count() or 4
    info = {"cpu": "", "threads": threads}
    if os.path.exists("/proc/cpuinfo"):
        m = re.search(r"model name\s*:\s*(.+)", open("/proc/cpuinfo").read())
        info["cpu"] = m.group(1) if m else ""
    info["head"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                  text=True).stdout.strip()
    print("boundary_casing:", info, flush=True)
    (OUT / "runs").mkdir(exist_ok=True)

    # ---- build (CLI + the hermetic unit test) ----
    bd = SCR / "build"
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DCRISPASR_BUILD_SERVER=OFF"]
    rc, _, txt = sh(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", *flags, "-DCRISPASR_BUILD_TESTS=ON"],
                    OUT / "cmake.log")
    unit = {"built": False}
    targets = ["crispasr", "test-boundary-casing"]
    if rc != 0:
        print("boundary_casing: configure with tests failed, retrying without", flush=True)
        rc, _, txt = sh(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", *flags, "-DCRISPASR_BUILD_TESTS=OFF"],
                        OUT / "cmake.log")
        targets = ["crispasr"]
    assert rc == 0, txt[-2000:]
    rc, dt, txt = sh(["cmake", "--build", bd, "--target", *targets, "-j", str(threads)], OUT / "build.log",
                     timeout=10800)
    assert rc == 0, txt[-3000:]
    print(f"boundary_casing: build {dt:.0f} s ({', '.join(targets)})", flush=True)
    cli = bd / "bin" / "crispasr"
    ut = next((p for p in (bd / "bin" / "test-boundary-casing", bd / "tests" / "test-boundary-casing") if p.exists()),
              None)
    if ut:
        rc, _, txt = sh([ut, "[boundary-casing]"], OUT / "unit-test.log")
        unit = {"built": True, "rc": rc, "tail": txt.strip().splitlines()[-1] if txt.strip() else ""}
    print("boundary_casing: unit test", unit, flush=True)

    # ---- models + clips ----
    from huggingface_hub import hf_hub_download, snapshot_download
    par = Path(snapshot_download(CKPT, allow_patterns=["tests/*"], local_dir=SCR / "ckpt")) / "tests"
    want = sorted(set(args.models.split(",")) | (set() if args.skip_parity else set(args.parity_models.split(","))))
    models = {}
    for k in want:
        repo, fn = MODELS[k]
        models[k] = Path(hf_hub_download(repo, fn, local_dir=SCR / "m"))
        print(f"boundary_casing: {k} {models[k]} {models[k].stat().st_size / 2**20:.0f} MiB", flush=True)
    cases = build_cases(par)
    for c in cases:
        print(f"boundary_casing: case {c['name']}: {c['duration']:.2f} s, chunk_seconds={c['chunk_seconds']}, "
              f"cuts={['%.2f' % x for x in c['cuts']]}, pause={c['pause']}", flush=True)

    # ---- boundary A/B ----
    res = {"info": info, "unit_test": unit, "cases": cases, "runs": {}, "failures": []}

    def dump():
        (OUT / "boundary_casing.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    for mk in args.models.split(","):
        for cfg in CONFIGS:
            for case in cases:
                off = run_cli(cli, models[mk], case, cfg, "off", threads)
                on = run_cli(cli, models[mk], case, cfg, "on", threads)
                v, fails = check_case(case, off, on)
                v.update(off_wall_s=off["wall_s"], on_wall_s=on["wall_s"])
                key = f"{mk}/{cfg}/{case['name']}"
                res["runs"][key] = {"verdict": v, "failures": fails, "off": off, "on": on}
                res["failures"] += [f"{key}: {f}" for f in fails]
                bw = v.get("boundary_word", {})
                print(f"{key:58s} {'FAIL' if fails else 'ok  '} {bw.get('prev', '')!r} | {bw.get('off', '')!r} -> "
                      f"{bw.get('on', '')!r}  repairs={[(r['old'], r['new'], r['ms']) for r in on['repairs']]} "
                      f"wall off {off['wall_s']:.1f} s on {on['wall_s']:.1f} s {fails}", flush=True)
                dump()

    # ---- parity set, both arms (single-chunk clips: must be identical) ----
    if not args.skip_parity:
        res["parity"] = {}
        for mk in args.parity_models.split(","):
            outs = {}
            for arm in ("off", "on"):
                env = dict(os.environ, CRISPASR_COHERE_V2_BOUNDARY_FIX="1" if arm == "on" else "0")
                jp = OUT / f"parity-{mk}-{arm}.json"
                rc, dt, txt = sh([sys.executable, ROOT / "tools" / "cohere_v2_parity.py", "--bin", cli, "--parity-dir",
                                  par, "-m", models[mk], "--modes", "verbatim,clean", "--timestamps", "boundary",
                                  "--threads", str(threads), "--no-gpu", "--json", jp],
                                 OUT / f"parity-{mk}-{arm}.log", env=env, timeout=14400)
                summ = [ln for ln in txt.splitlines() if ln.strip().startswith(("exact vs", "word times", "=="))]
                outs[arm] = {"rc": rc, "wall_s": round(dt), "summary": summ,
                             "rows": json.loads(jp.read_text()) if jp.exists() else None}
                print(f"parity {mk} {arm}: rc={rc} {summ}", flush=True)
            rows = {a: o["rows"] for a, o in outs.items()}
            same, diff = 0, []
            if rows["off"] and rows["on"]:
                ro = {(r["id"], r["mode"]): r for r in next(iter(rows["off"]["models"].values()))["rows"]}
                rn = {(r["id"], r["mode"]): r for r in next(iter(rows["on"]["models"].values()))["rows"]}
                for k in ro:
                    a, b = ro[k], rn.get(k, {})
                    if a.get("got") == b.get("got") and a.get("timestamps") == b.get("timestamps"):
                        same += 1
                    else:
                        diff.append(k)
            res["parity"][mk] = {"identical": same, "different": diff,
                                 "off": {k: v for k, v in outs["off"].items() if k != "rows"},
                                 "on": {k: v for k, v in outs["on"].items() if k != "rows"}}
            if diff or not same:
                res["failures"].append(f"parity {mk}: {len(diff)} clip/mode outputs differ, {same} identical")
            print(f"parity {mk}: {same} identical, differing {diff}", flush=True)
            dump()

    # ---- summary ----
    lines = [f"## #746 boundary casing A/B (CPU {info['cpu']}, {threads} threads; CrispASR {info['head'][:12]})", "",
             f"unit test: {unit}", "",
             "| model / config / case | cut s | prev word | OFF | ON | repairs (ms) | words/times identical | verdict |",
             "|---|---|---|---|---|---|---|---|"]
    for key, r in res["runs"].items():
        v = r["verdict"]
        bw = v.get("boundary_word", {})
        reps = ", ".join(f"{x['old']}->{x['new']} ({x['ms']})" for x in v.get("repairs", [])) or "-"
        lines.append(f"| {key} | {v.get('cut') or 0:.2f} | {bw.get('prev', '')} | {bw.get('off', '')} | "
                     f"{bw.get('on', '')} | {reps} | {'no' if any('time' in f for f in r['failures']) else 'yes'} | "
                     f"{'FAIL: ' + '; '.join(r['failures']) if r['failures'] else 'ok'} |")
    if "parity" in res:
        lines += ["", "| parity model | identical OFF/ON | differing | OFF summary | ON summary |", "|---|---|---|---|---|"]
        for mk, p in res["parity"].items():
            lines.append(f"| {mk} | {p['identical']} | {len(p['different'])} | {' / '.join(p['off']['summary'])} | "
                         f"{' / '.join(p['on']['summary'])} |")
    lines += ["", "failures: " + ("; ".join(res["failures"]) if res["failures"] else "none")]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    dump()
    print("\n".join(lines), flush=True)
    sys.exit(1 if res["failures"] else 0)


if __name__ == "__main__":
    main()
