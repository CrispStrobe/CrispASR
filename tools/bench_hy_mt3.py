#!/usr/bin/env python3
"""Hy-MT3 translation speed on this machine's GPU (PLAN XLB03).

DRAFTS  growing prefixes of WMT19 sentences in one session, as a live translator
        sends them, with CRISPASR_CHAT_REUSE_OUTPUT off and on in ABBA order:
        seconds and the outputs that differ. Decides whether reuse can be the default.
BATCH   WMT19 en->de one by one and N at once: seconds and chrF.

From the repository root, with a shared library built (Metal is on by default on
Apple Silicon):

  cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target crispasr-lib
  python3 -m venv /tmp/hy && /tmp/hy/bin/pip install -q sacrebleu huggingface_hub numpy
  /tmp/hy/bin/python tools/bench_hy_mt3.py

Close other programs first; `--quick` is a one-minute trial, `--cpu` keeps the
model off the GPU.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODELS = {"1.8B": "tencent/Hy-MT3-1.8B-GGUF", "7B": "tencent/Hy-MT3-7B-GGUF"}


def prompt(text):  # the instruction examples/cli/crispasr_translate_llm.h sends
    return ("Translate the following text into German. Note that you should only output the translated result "
            "without any additional explanation:\n\n" + text)


GREEDY = dict(temperature=0.0, repeat_penalty=1.0, max_tokens=512)


def drafts(chat, src):
    """Every sentence as a live translator sees it: three words more each time."""
    t0, out = time.time(), []
    for s in src:
        words = s.split()
        for k in list(range(3, len(words), 3)) + [len(words)]:
            out.append(chat.generate([{"role": "user", "content": prompt(" ".join(words[:k]))}], **GREEDY))
    return time.time() - t0, out


def find_lib():
    for pattern in ("build*/src/libcrispasr.dylib", "build*/src/libcrispasr.so", "build*/**/crispasr.dll"):
        hits = sorted(REPO.glob(pattern), key=lambda p: p.stat().st_mtime)
        if hits:
            return hits[-1]
    sys.exit("no libcrispasr found under build*/; build the crispasr-lib target or pass --lib")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="1.8B,7B", help="names or GGUF paths, comma-separated (default: %(default)s)")
    ap.add_argument("--sentences", type=int, default=60, help="for BATCH (default: %(default)s)")
    ap.add_argument("--drafts", type=int, default=8, help="sentences for DRAFTS (default: %(default)s)")
    ap.add_argument("--at-once", default="2,4,8,16", help="batch widths (default: %(default)s)")
    ap.add_argument("--lib", help="libcrispasr to use (default: the newest under build*/)")
    ap.add_argument("--out", default="hy-mt3-bench.json", help="results file (default: %(default)s)")
    ap.add_argument("--cpu", action="store_true", help="no GPU layers")
    ap.add_argument("--quick", action="store_true", help="1.8B, 6 sentences, 4 at once")
    a = ap.parse_args()
    if a.quick:
        a.models, a.sentences, a.drafts, a.at_once = a.models.split(",")[0], 6, 2, "4"
    os.environ["CRISPASR_LIB_PATH"] = str(Path(a.lib).resolve() if a.lib else find_lib())

    import sacrebleu

    sys.path.insert(0, str(REPO / "python"))
    from crispasr import ChatSession

    src = Path(sacrebleu.get_source_file("wmt19", "en-de")).read_text(encoding="utf-8").splitlines()
    ref = Path(sacrebleu.get_reference_files("wmt19", "en-de")[0]).read_text(encoding="utf-8").splitlines()
    long_src = [s for s in src if len(s.split()) >= 12][: a.drafts]
    src, ref = src[: a.sentences], ref[: a.sentences]
    layers = 0 if a.cpu else 999
    results = []

    def record(**row):
        results.append(row)
        print("RESULT", json.dumps(row), flush=True)
        Path(a.out).write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")

    record(test="setup", machine=platform.machine(), system=platform.platform(), gpu_layers=layers)
    for name in a.models.split(","):
        if name in MODELS:
            from huggingface_hub import HfApi, hf_hub_download

            file = [f for f in HfApi().list_repo_files(MODELS[name]) if f.lower().endswith("q4_k_m.gguf")][0]
            path = hf_hub_download(MODELS[name], file)
        else:
            path, name = name, Path(name).stem
        with ChatSession(path, n_ctx=4096, n_gpu_layers=layers) as chat:
            drafts(chat, long_src[:1])  # warm-up
            runs = {"0": [], "1": []}
            for reuse in "0110":
                os.environ["CRISPASR_CHAT_REUSE_OUTPUT"] = reuse
                chat.reset()
                runs[reuse].append(drafts(chat, long_src))
            os.environ["CRISPASR_CHAT_REUSE_OUTPUT"] = "0"
        off, on = runs["0"][0][1], runs["1"][0][1]
        record(test="drafts", model=name, drafts=len(off), seconds_off=[round(t, 2) for t, _ in runs["0"]],
               seconds_on=[round(t, 2) for t, _ in runs["1"]], different=sum(x != y for x, y in zip(off, on)),
               off_repeats_itself=off == runs["0"][1][1])
        base, msgs = None, [{"role": "user", "content": prompt(s)} for s in src]
        for n in [0] + [int(x) for x in a.at_once.split(",")]:
            with ChatSession(path, n_ctx=max(4096, 640 * n), n_gpu_layers=layers) as chat:
                chat.generate(msgs[:1], **GREEDY)  # warm-up
                t0 = time.time()
                hyp = chat.generate_many(msgs, n, **GREEDY) if n else [chat.generate([m], **GREEDY) for m in msgs]
                sec = time.time() - t0
            base = base or hyp
            record(test="batch", model=name, at_once=n or "one by one", sentences=len(src), seconds=round(sec, 2),
                   chrf=round(sacrebleu.corpus_chrf([h or "" for h in hyp], [ref]).score, 2),
                   different=sum(x != y for x, y in zip(hyp, base)), empty=sum(not h for h in hyp))
    print("written to", a.out)


if __name__ == "__main__":
    main()
