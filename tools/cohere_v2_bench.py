#!/usr/bin/env python3
"""Speed / memory benchmark for Cohere Transcribe 2 GGUFs (cohere_v2).

Runs `crispasr-cli` --repeat times per GGUF on one clip with
CRISPASR_COHERE_V2_BENCH=1 and reports, per GGUF, the best run's stage times
(mel, encoder, decode incl. per-token, word timestamps), the real-time factor
of the whole transcription (excluding model load) and the peak RSS of the
process (/usr/bin/time, includes the mmap'd weights that were touched).

Best-of-N because a shared machine's load moves single runs by 2-4x; report
the machine and its load with the numbers.

--torch MODEL_DIR also times tools/reference_backends/cohere_v2_torch.py
(fp32 PyTorch eager, greedy, same clip) as a stand-in for the transformers
implementation, which this script does not run.

Usage:
    python tools/cohere_v2_bench.py --bin build/bin/crispasr --audio clip.wav -l de \\
        -m nano-f16.gguf -m nano-q4_k.gguf [--repeat 3] [--threads 4] [--torch MODEL_DIR]
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile

# GNU time takes -f; BSD/macOS time has no -f and reports the peak RSS in bytes with -l.
if not os.path.exists("/usr/bin/time"):
    TIME = []
elif sys.platform == "darwin":
    TIME = ["/usr/bin/time", "-l"]
else:
    TIME = ["/usr/bin/time", "-f", "PEAK_RSS_KB %M"]


def peak_rss_mb(stderr):
    m = re.search(r"PEAK_RSS_KB (\d+)", stderr)
    if m:
        return int(m.group(1)) / 1024
    m = re.search(r"(\d+)\s+maximum resident set size", stderr)
    return int(m.group(1)) / (1024 * 1024) if m else float("nan")
BENCH = re.compile(r"bench ([\d.]+) s audio: mel (\d+) ms, encoder (\d+) ms, decode (\d+) ms \((\d+) tokens, ([\d.]+) "
                   r"ms/token\), timestamps (\d+) ms")


def run_cli(args, model, ts):
    cmd = TIME + [args.bin, "-m", model, "-f", args.audio, "-l", args.language, "-nt", "-np", "-t",
                  str(args.threads)]
    if not args.gpu:
        cmd.append("-ng")
    tmp = tempfile.mkdtemp(prefix="cv2bench-")
    if ts:  # word timestamps are computed when word-level output is requested
        cmd += ["-ojf", "-of", os.path.join(tmp, "out")]
    env = dict(os.environ, CRISPASR_COHERE_V2_BENCH="1")
    for kv in args.env or []:
        k, _, v = kv.partition("=")
        env[k] = v
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    chunks = [tuple(float(x) for x in m.groups()) for m in BENCH.finditer(p.stderr)]
    rss = peak_rss_mb(p.stderr)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    if p.returncode != 0 or not chunks:
        sys.stderr.write(p.stderr[-1500:])
        return None
    tot = [sum(c[i] for c in chunks) for i in range(7)]
    return {"audio_s": tot[0], "mel": tot[1], "enc": tot[2], "dec": tot[3], "tokens": int(tot[4]),
            "ts": tot[6], "rss_mb": rss}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("-l", "--language", default="en")
    ap.add_argument("-m", "--model", action="append", default=[])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--env", action="append", help="KEY=VALUE for the crispasr runs (repeatable), e.g. "
                    "CRISPASR_COHERE_V2_GRAPH_CACHE=1")
    ap.add_argument("--gpu", action="store_true", help="let crispasr use its GPU backend (default: -ng)")
    ap.add_argument("--no-timestamps", action="store_true", help="skip the word timestamp heads")
    ap.add_argument("--torch", help="checkpoint dir: also time the fp32 PyTorch reference")
    args = ap.parse_args()

    load = os.getloadavg()
    print(f"# {os.uname().nodename}, {os.cpu_count()} CPUs, load {load[0]:.1f}/{load[1]:.1f}/{load[2]:.1f}, "
          f"{args.threads} threads, {'GPU' if args.gpu else 'CPU only'}, best of {args.repeat}"
          + (f", env {' '.join(args.env)}" if args.env else ""))
    print(f"{'model':42s} {'audio':>6s} {'mel':>5s} {'enc':>6s} {'dec':>6s} {'ms/tok':>6s} {'ts':>5s} "
          f"{'total':>6s} {'RTF':>6s} {'xRT':>6s} {'RSS MB':>7s}")
    for model in args.model:
        runs = [r for r in (run_cli(args, model, not args.no_timestamps) for _ in range(args.repeat)) if r]
        if not runs:
            print(f"{os.path.basename(model):42s} FAILED")
            continue
        best = min(runs, key=lambda r: r["mel"] + r["enc"] + r["dec"] + r["ts"])
        total = best["mel"] + best["enc"] + best["dec"] + best["ts"]
        rtf = total / 1000 / best["audio_s"]
        print(f"{os.path.basename(model):42s} {best['audio_s']:6.1f} {best['mel']:5.0f} {best['enc']:6.0f} "
              f"{best['dec']:6.0f} {best['dec'] / (best['tokens'] + 1):6.1f} {best['ts']:5.0f} {total:6.0f} "
              f"{rtf:6.3f} {1 / rtf:6.1f} {max(r['rss_mb'] for r in runs):7.0f}")
    if args.torch:
        # fp32 PyTorch reference: mel + encoder + greedy decode (no timestamps), same thread count
        code = f"""
import json, os, sys, time, torch, soundfile as sf
sys.path.insert(0, {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference_backends')!r})
import cohere_v2_torch as R, torch.nn.functional as F
torch.set_grad_enabled(False); torch.set_num_threads({args.threads})
md = {args.torch!r}
cfg = json.load(open(md + '/config.json')); proc = json.load(open(md + '/processor_config.json'))
W = R.Weights(md + '/model.safetensors')
a, _ = sf.read({args.audio!r}, dtype='float32')
from cohere_v2 import build_prompt
tok = json.load(open(md + '/tokenizer.json')); t2i = {{p: i for p, i in tok['model']['vocab'].items()}}
t2i.update({{x['content']: x['id'] for x in tok['added_tokens']}})
prompt = build_prompt(proc, t2i, {args.language!r}, 'verbatim')
best = None
for _ in range({args.repeat}):
    t0 = time.time(); mel = R.log_mel(a, W, proc['feature_extractor'])
    t1 = time.time(); enc = R.encoder(R.pre_encode(mel, W, F.silu), W, cfg['encoder_config'])
    t2 = time.time(); ids = R.greedy(R.Decoder(W, cfg['decoder_config'], enc), prompt, 3, 512)
    t3 = time.time(); r = (t1 - t0, t2 - t1, t3 - t2, len(ids))
    best = r if best is None or sum(r[:3]) < sum(best[:3]) else best
print('TORCH', len(a) / 16000, *best)
"""
        p = subprocess.run(TIME + [sys.executable, "-c", code], capture_output=True, text=True)
        m = re.search(r"TORCH ([\d.]+) ([\d.e-]+) ([\d.e-]+) ([\d.e-]+) (\d+)", p.stdout)
        rss = peak_rss_mb(p.stderr)
        if not m:
            sys.stderr.write(p.stdout[-800:] + p.stderr[-1500:])
        else:
            dur, mel, enc, dec, n = float(m[1]), float(m[2]) * 1e3, float(m[3]) * 1e3, float(m[4]) * 1e3, int(m[5])
            total = mel + enc + dec
            print(f"{'torch fp32 reference (no timestamps)':42s} {dur:6.1f} {mel:5.0f} {enc:6.0f} {dec:6.0f} "
                  f"{dec / (n + 1):6.1f} {'-':>5s} {total:6.0f} {total / 1000 / dur:6.3f} {dur * 1000 / total:6.1f} "
                  f"{rss:7.0f}")


if __name__ == "__main__":
    main()
