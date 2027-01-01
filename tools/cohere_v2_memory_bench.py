"""Replay JFK in one CPU context per arm. See docs/architecture.md, cohere_v2."""
import argparse
import array
import csv
import hashlib
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import wave


# The exact mel window (#677) moved scores by 0.0041 and word times by 0.02 s.
MAX_SCORE_CHANGE = 0.02
MAX_TIME_CHANGE = 0.0401  # four 10 ms frames


def audio(path):
    with wave.open("samples/jfk.wav", "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (16000, 1, 2, 176000):
            raise ValueError("expected the 11 s 16 kHz mono PCM16 JFK fixture")
        pcm = array.array("h", wav.readframes(wav.getnframes()))
    if sys.byteorder != "little":
        raise ValueError("benchmark expects a little-endian Linux host")
    path.write_bytes(array.array("f", (sample / 32768 for sample in pcm)).tobytes() * 24)


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def calls(data):
    """Per call: (text, token ids, words), then token scores and word times."""
    for line in data.decode().splitlines():
        text, n_tokens, n_words, *rest = shlex.split(line)
        tokens, words = rest[:2 * int(n_tokens)], rest[2 * int(n_tokens):]
        require(len(tokens) == 2 * int(n_tokens) and len(words) == 3 * int(n_words), "malformed output line")
        yield ((text, tokens[::2], words[::3]), [float.fromhex(x) for x in tokens[1::2]],
               [float.fromhex(x) for i, x in enumerate(words) if i % 3])


def compare_to_base(base, head):
    """Text, tokens and words must not change. Scores and times may move a little, for a PR that changes the
    numerics on purpose; the result says whether they did."""
    if base == head:
        return "Base and head outputs matched exactly."
    base, head = list(calls(base)), list(calls(head))
    require([c[0] for c in base] == [c[0] for c in head], "head changed text, tokens or words")
    score, time = (max((abs(x - y) for b, h in zip(base, head) for x, y in zip(b[k], h[k])), default=0.0)
                   for k in (1, 2))
    require(score <= MAX_SCORE_CHANGE, f"head changed a token score by {score:.4f}")
    require(time <= MAX_TIME_CHANGE, f"head moved a word time by {time:.3f} s")
    return (f"Base and head text, tokens and words matched. NOT bit-identical: token scores moved by up to "
            f"{score:.4f}, word times by up to {time:.3f} s. Expected only if the PR changes the numerics.")


def measure(args, name, settings):
    binary = "cohere-v2-memory-base" if name == "base" else "cohere-v2-memory-bench"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CRISPASR_COHERE_V2_")}
    env.update({"CRISPASR_COHERE_V2_" + k: str(v) for k, v in settings.items()})
    env["OMP_NUM_THREADS"] = "4"
    output = args.out / (name + ".txt")
    report = args.out / (name + ".csv")
    with report.open("w") as stream:
        subprocess.run([args.bin / binary, args.model, args.out / "jfk.f32le", output],
                       env=env, check=True, stdout=stream)
    with report.open() as stream:
        rows = list(csv.DictReader(stream))
    require([int(r["seconds"]) for r in rows] == [6, 44, 264] + [6] * 20, "missing calls")
    expected = [4, 24] if settings.get("CHUNK_SECONDS") == 15 else [2, 8]
    require([int(r["chunks"]) for r in rows[1:3]] == expected, "unexpected chunk count")
    require(all(int(r["window"]) == settings.get("CHUNK_SECONDS", 35)
                and int(r["batch_limit"]) == settings.get("BATCH", 8) for r in rows), "wrong runtime options")
    require(all(0 < int(r["rss_kib"]) <= int(r["call_peak_kib"]) and int(r["load_peak_kib"]) > 0
                for r in rows), "missing RSS")
    if name != "base":
        require(all(int(r["cross_kv"]) == int(r["batch"]) == 0 for r in rows), "stale decoder buffers")
    else:
        print("Baseline batch bytes after returning to short audio:", rows[-1]["batch"], flush=True)
    retained = [sum(int(r[k]) for k in ("scheduler", "self_kv", "cross_kv", "batch")) for r in rows]
    require(len(set(retained[3:])) == 1, "tracked bytes changed on identical repeated input")
    if settings.get("TRIM"):
        require(not any(retained), "trim left scheduler or K/V storage")
    data = output.read_bytes()
    require(len(data.splitlines()) == len(rows), "incomplete output file")
    short = rows[3:]
    rss = [int(r["rss_kib"]) / 1024 for r in short]
    summary = (f"| {name} | {float(rows[1]['ms']):.0f} | {float(rows[2]['ms']):.0f} | "
               f"{statistics.median(float(r['ms']) for r in short):.0f} | {retained[-1] / 2**20:.2f} | "
               f"{min(rss):.1f}–{max(rss):.1f} | {rss[-1]:.1f} | {int(rows[0]['load_peak_kib']) / 1024:.1f} | "
               f"{int(rows[1]['call_peak_kib']) / 1024:.1f} | {int(rows[2]['call_peak_kib']) / 1024:.1f} |")
    print(summary, hashlib.sha256(data).hexdigest(), flush=True)
    return data, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bin", type=Path, default=Path("build/bin"))
    parser.add_argument("--out", type=Path, default=Path("memory-results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    audio(args.out / "jfk.f32le")
    summaries = [
        "### Cohere v2 CPU memory replay",
        "",
        "One 6 s warm-up, 44 s and 264 s of repeated JFK, then 20 identical 6 s calls. "
        "Retained MiB counts the primary scheduler and decoder K/V after freeing the result. "
        "RSS in MiB includes weights. Each call gets its own Linux high-water mark. "
        "Head uses early abort ON; early-abort-off uses the same build with it OFF. "
        "Both serial runs use trim and batch size 1. These are CPU results.",
        "",
        "| Arm | 44 s ms | 264 s ms | Median 6 s ms | Final retained | Short RSS range | Final RSS | "
        "Load peak | 44 s peak | 264 s peak |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, settings in [("base", {}), ("head", {"EARLY_ABORT": 1}),
                           ("early-abort-off", {"EARLY_ABORT": 0}), ("trim", {"TRIM": 1}),
                           ("35s-serial", {"BATCH": 1, "TRIM": 1}),
                           ("15s-serial", {"CHUNK_SECONDS": 15, "BATCH": 1, "TRIM": 1})]:
        data, summary = measure(args, name, settings)
        summaries.append(summary)
        if name == "base":
            base = data
        elif name == "head":
            head, verdict = data, compare_to_base(base, data)
        elif name == "early-abort-off":
            # Same build: early stopping must preserve every exported value, including exact floats.
            require(data == head, "early abort ON/OFF changed text, token IDs, scores, words or timestamps")
        elif name == "trim":
            # Same build, so memory handling alone: no tolerance.
            require(data == head, "trim changed text, tokens, scores or timestamps")
    summaries.extend(["", f"{verdict} Early abort ON/OFF outputs matched byte for byte, "
                      "including text, token IDs, scores, words and timestamps. Head and trim outputs matched exactly. "
                      "Serial runs are measured separately. The 15 s limit changes chunk boundaries."])
    markdown = "\n".join(summaries) + "\n"
    (args.out / "summary.md").write_text(markdown)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
            stream.write(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
