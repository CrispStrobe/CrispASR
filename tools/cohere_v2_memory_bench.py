"""Replay JFK in one CPU context per arm. See docs/architecture.md, cohere_v2."""
import argparse
import array
import csv
import hashlib
import os
from pathlib import Path
import statistics
import subprocess
import sys
import wave


def audio(path):
    with wave.open("samples/jfk.wav", "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (16000, 1, 2, 176000):
            raise ValueError("expected the 11 s 16 kHz mono PCM16 JFK fixture")
        pcm = array.array("h", wav.readframes(wav.getnframes()))
    if sys.byteorder != "little":
        raise ValueError("benchmark expects a little-endian Linux host")
    path.write_bytes(array.array("f", (sample / 32768 for sample in pcm * 4)).tobytes())


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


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
    require([int(r["seconds"]) for r in rows] == [6, 44, 6, 6, 6, 6, 6], "missing calls")
    require(all(int(r["window"]) == settings.get("CHUNK_SECONDS", 35)
                and int(r["batch_limit"]) == settings.get("BATCH", 8) for r in rows), "wrong runtime options")
    require(all(0 < int(r["rss_kib"]) <= int(r["peak_kib"]) for r in rows), "missing RSS")
    if name != "base":
        require(all(int(r["cross_kv"]) == int(r["batch"]) == 0 for r in rows), "stale decoder buffers")
    else:
        print("Baseline batch bytes after returning to short audio:", rows[-1]["batch"], flush=True)
    retained = [sum(int(r[k]) for k in ("scheduler", "self_kv", "cross_kv", "batch")) for r in rows]
    require(len(set(retained[2:])) == 1, "tracked bytes changed on identical repeated input")
    if settings.get("TRIM"):
        require(not any(retained), "trim left scheduler or K/V storage")
    data = output.read_bytes()
    require(len(data.splitlines()) == len(rows), "incomplete output file")
    summary = (f"| {name} | {float(rows[1]['ms']):.0f} | "
               f"{statistics.median(float(r['ms']) for r in rows[2:]):.0f} | "
               f"{retained[1] / 2**20:.2f} | {retained[-1] / 2**20:.2f} | "
               f"{int(rows[-1]['rss_kib']) / 1024:.1f} | {max(int(r['peak_kib']) for r in rows) / 1024:.1f} |")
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
        "One 6 s warm-up, 44 s of repeated JFK, then five identical 6 s calls. "
        "Retained MiB counts the primary scheduler and decoder K/V after freeing the result. "
        "RSS covers the whole process including weights. These are CPU results.",
        "",
        "| Arm | 44 s ms | Median 6 s ms | Retained after 44 s MiB | Retained after 6 s MiB | Final RSS MiB | Peak RSS MiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, settings in [("base", {}), ("head", {}), ("trim", {"TRIM": 1}),
                           ("15s-serial", {"CHUNK_SECONDS": 15, "BATCH": 1, "TRIM": 1})]:
        data, summary = measure(args, name, settings)
        summaries.append(summary)
        if name == "base":
            reference = data
        elif name in ("head", "trim"):
            require(data == reference, f"{name} changed text, tokens, scores or timestamps")
    summaries.extend(["", "Base, head and trim outputs matched exactly. "
                      "The 15 s serial run changes boundaries and is measured separately."])
    markdown = "\n".join(summaries) + "\n"
    (args.out / "summary.md").write_text(markdown)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
            stream.write(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
