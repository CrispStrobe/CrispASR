"""Paired CPU timing and correctness checks for TinyASR on Linux.

The encoder path starts from frozen Rust activations. File transcription
uses the upstream shared library both directly and via the CrispASR adapter.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import threading
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stats(values):
    require(values and all(math.isfinite(x) and x > 0 for x in values), "invalid timing")
    median = statistics.median(values)
    return dict(
        n=len(values),
        median=median,
        minimum=min(values),
        maximum=max(values),
        mad=statistics.median(abs(x - median) for x in values),
    )


def machine():
    available = sorted(os.sched_getaffinity(0))
    topology = {}
    for cpu in available:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        if (root / "core_id").exists() and (root / "physical_package_id").exists():
            location = tuple((root / key).read_text().strip() for key in ("physical_package_id", "core_id"))
            topology.setdefault(location, cpu)
    require(len(available) >= 2, "two available CPUs required")
    selected = list(topology.values())[:2] if len(topology) >= 2 else available[:2]
    cpuinfo = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    fields = {
        k.strip(): v.strip() for k, v in (line.split(":", 1) for line in cpuinfo.splitlines() if ":" in line)
    }
    return dict(
        available=available,
        affinity=selected,
        distinct_cores_reported=len(topology) >= 2,
        model=fields.get("model name"),
        flags=fields.get("flags", fields.get("Features", "")).split(),
    )


def load():
    root = Path("/sys/fs/cgroup")
    return dict(
        loadavg=os.getloadavg(),
        **{
            key: (root / key).read_text().strip()
            for key in ("cpu.max", "cpu.stat", "memory.current", "memory.max", "memory.peak")
            if (root / key).is_file()
        },
    )


@contextmanager
def pinned(affinity):
    previous = os.sched_getaffinity(0)
    os.sched_setaffinity(0, affinity)
    try:
        require(os.sched_getaffinity(0) == set(affinity), "could not set CPU affinity")
        yield
    finally:
        os.sched_setaffinity(0, previous)


def run(command, affinity, env=None, allowed_exit_codes=(0,)):
    """Measure peak RSS of this child only. A timeout invalidates the run."""
    before = load()
    start = time.monotonic()
    with pinned(affinity), tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        with subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env) as process:
            timeout = threading.Timer(420, process.kill)
            timeout.start()
            try:
                _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)
            finally:
                timeout.cancel()
                timeout.join()
        wall_ms = (time.monotonic() - start) * 1000
        after = load()
        stdout.seek(0)
        stderr.seek(0)
        output = stdout.read().decode()
        diagnostics = stderr.read().decode(errors="replace")
    if process.returncode not in allowed_exit_codes:
        raise RuntimeError(f"probe exited {process.returncode}\n{output[-1200:]}\n{diagnostics[-1600:]}")
    return output, dict(
        exit_code=process.returncode,
        peak_rss_kib=usage.ru_maxrss,
        process_ms=wall_ms,
        cpu_ms=(usage.ru_utime + usage.ru_stime) * 1000,
        before=before,
        after=after,
    )


def metrics(fields):
    result = {k: float(v) for k, v in (f.split("=", 1) for f in fields)}
    require(len(result) == len(fields) and all(math.isfinite(x) for x in result.values()), "invalid metrics")
    return result


def parse_stages(output, counts):
    stages = {}
    for line in output.splitlines():
        p = line.split()
        if "cos_min=" in line:
            name = p[0]
            require(name not in stages and counts.get(name) == int(p[1]), f"unexpected stage or size {name}")
            row = metrics(p[2:])
            require(
                {"cos_min", "cos_mean", "rms", "max_abs", "norm_ratio"} <= row.keys(), "missing stage metrics"
            )
            stages[name] = dict(elements=int(p[1]), **row)
    require(list(stages) == list(counts), "incomplete graph comparison")
    return stages


def parse_graph(output, counts):
    stages = parse_stages(output, counts)
    setup, compute = {}, []
    for line in output.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "timing":
            fields = metrics(p[1:])
            if "run" in fields:
                require(fields["run"] == len(compute), "invalid compute sequence")
                compute.append(fields["compute_ms"])
            else:
                require(not setup, "duplicate setup")
                setup = fields
    require(len(compute) == 4 and min(compute) > 0, "expected one cold and three hot executions")
    require(
        all(setup[k] > 0 for k in ("load_ms", "build_ms", "nodes", "graph_bytes")), "missing build evidence"
    )
    return dict(
        **setup,
        cold_ms=compute[0],
        hot_ms=compute[1:],
        hot_median_ms=statistics.median(compute[1:]),
        stages=stages,
        below_gate=[k for k, v in stages.items() if v["cos_min"] < 0.999],
    )


def compare_graphs(executable, model, reference, counts, affinity, checkpoint):
    runs = []
    for pair in range(-1, 4):
        order = ["ssm", "taps"] if pair in (1, 3) else ["taps", "ssm"]
        for variant in order:
            cmd = [
                executable,
                model,
                reference,
                "--benchmark",
                f"--depthwise={variant}",
                "--allocator=arena",
                "--attention=materialized",
            ]
            stdout, process = run(cmd, affinity)
            result = parse_graph(stdout, counts)
            runs.append(dict(pair=pair, variant=variant, process=process, **result))
            checkpoint(runs)
    summary = {}
    for arm in ("taps", "ssm"):
        trials = [r for r in runs if r["variant"] == arm and r["pair"] >= 0]
        require(len(trials) == 4, "incomplete pairs")
        measurements = {
            k: stats([r[k] for r in trials])
            for k in ("load_ms", "build_ms", "cold_ms", "hot_median_ms", "graph_bytes", "nodes")
        }
        measurements["peak_rss_kib"] = stats([r["process"]["peak_rss_kib"] for r in trials])
        measurements["min_cosine"] = min(v["cos_min"] for r in trials for v in r["stages"].values())
        summary[arm] = measurements
    passed = all(not trial["below_gate"] for trial in runs)
    if passed:
        pairs = [{r["variant"]: r["hot_median_ms"] for r in runs if r["pair"] == i} for i in range(4)]
        ratios = [p["taps"] / p["ssm"] for p in pairs]
        summary.update(paired_taps_over_ssm=ratios, paired_ratio=stats(ratios))
    return dict(quality_pass=passed, summary=summary, runs=runs)


def normalize(chunks, samples):
    segments = []
    limit = (samples + 159) // 160
    for chunk in chunks:
        text, words = "", []
        for word in json.loads(chunk):
            part = word["text"]
            if not part:
                continue
            if text and not text.endswith("\n") and not word.get("join", False):
                text += " "
            text += part
            if part.strip(" \r\n\t"):
                require(0 <= word["start"] <= word["end"] and math.isfinite(word["end"]), "bad word time")
                times = [min(limit, math.floor(word[key] * 100 + 0.5)) for key in ("start", "end")]
                words.append(dict(text=part, start_cs=times[0], end_cs=times[1]))
        if text:
            segments.append(dict(text=text, words=words))
    return segments


def parse_files(output, expected, samples):
    report = json.loads(output)
    require(
        report["n_samples"] == samples and report["threads"] == 2 and report["beam"] == 4,
        "unexpected file run",
    )
    order = [
        (pair, arm)
        for pair in range(-1, 8)
        for arm in (("adapter", "direct") if pair in (1, 3, 5, 7) else ("direct", "adapter"))
    ]
    require([(r["pair"], r["arm"]) for r in report["runs"]] == order, "missing or unbalanced file pairs")
    baseline = None
    for run_result in report["runs"]:
        out = run_result.pop("output")
        segments = normalize(out, samples) if run_result["arm"] == "direct" else out
        text = " ".join(s["text"] for s in segments)
        count = sum(len(s["words"]) for s in segments)
        require(
            text and text == expected["transcript"] and count == expected["words"],
            f"transcript or word count changed in {run_result}: {text!r}, {count} words",
        )
        if baseline is None:
            baseline = segments
        require(
            baseline == segments, f"word text or centisecond timestamps changed in {run_result}: {segments!r}"
        )
    report["segments"] = baseline
    pairs = [{r["arm"]: r["ms"] for r in report["runs"] if r["pair"] == i} for i in range(8)]
    for arm in ("direct", "adapter"):
        times = stats([row[arm] for row in pairs])
        report[arm] = dict(ms=times, rtfx=samples / 16 / times["median"])
    ratios = [p["direct"] / p["adapter"] for p in pairs]
    report.update(paired_direct_over_adapter=ratios, paired_ratio=stats(ratios))
    return report


def compare_files(executable, library, model, vad, audio, language, expected, samples, affinity):
    env = dict(
        os.environ, CRISPASR_TINYASR_LIBRARY=str(library.resolve()), CRISPASR_TINYASR_VAD=str(vad.resolve())
    )
    env.pop("CRISPASR_TINYASR_PARAGRAPHS", None)
    stdout, process = run([executable, model, vad, audio, language], affinity, env)
    return dict(process=process, **parse_files(stdout, expected, samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("graph", "file"))
    parser.add_argument("pack", choices=("en-ru-uk", "ko"))
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="frozen packed Rust reference for graph timing")
    parser.add_argument("--library", type=Path, help="upstream shared library for file timing")
    parser.add_argument("--vad", type=Path)
    parser.add_argument("--audio", type=Path)
    args = parser.parse_args()
    english = args.pack == "en-ru-uk"
    root = Path(__file__).resolve().parents[3]
    inventory = "cpu-encoder-20270101.json" if english else "cpu-zapformer-encoder-20270101.json"
    frozen = json.loads((root / "tools/tinyasr-ggml" / inventory).read_text())
    model = frozen["model"]
    report = dict(
        phase=args.phase,
        pack=args.pack,
        machine=machine(),
        probe_sha256=digest(args.probe),
        model_sha256=digest(args.model),
        samples=frozen["n_samples"],
    )
    affinity = report["machine"]["affinity"]

    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n")

    if args.phase == "graph":
        require(args.reference is not None, "graph benchmark requires --reference")
        require(report["model_sha256"] == model["converted_sha256"], "expected pinned converted model")
        trace = frozen["references"]["packed"]
        report["reference_sha256"] = digest(args.reference)
        require(report["reference_sha256"] == trace["sha256"], "expected exact frozen reference")
        counts = {k: v["elements"] for k, v in trace["stages"].items()}

        def progress(runs):
            report["runs"] = runs
            save()

        report.update(compare_graphs(args.probe, args.model, args.reference, counts, affinity, progress))
    else:
        require(
            args.library and args.audio and args.vad, "file benchmark requires --library, --audio and --vad"
        )
        require(report["model_sha256"] == model["tzf_sha256"], "expected pinned uncompressed model")
        report.update(
            audio_sha256=digest(args.audio), library_sha256=digest(args.library), vad_sha256=digest(args.vad)
        )
        require(
            report["vad_sha256"] == "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
            "expected pinned VAD",
        )
        require(report["audio_sha256"] == frozen["audio_sha256"], "expected pinned sample")
        fixture = json.loads((root / "docs/validation/tinyasr-cpu-20261231.json").read_text())["fixtures"][
            args.pack
        ]
        report.update(
            compare_files(
                args.probe,
                args.library,
                args.model,
                args.vad,
                args.audio,
                fixture["language"],
                fixture,
                frozen["n_samples"],
                affinity,
            )
        )
    save()


if __name__ == "__main__":
    main()
