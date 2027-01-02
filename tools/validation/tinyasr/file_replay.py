"""Compare native TinyASR window decoding through the pinned Rust file formatter."""

import argparse
import json
import math
from pathlib import Path
import re
import struct
import time
import unicodedata
import wave

import numpy as np

from tools.dump_reference import write_gguf_archive
from tools.reference_backends.tinyasr import REVISION, read_trace
from tools.reference_backends.tinyasr_search import search_fixture
from .bench import digest, machine, run, stats


VAD_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
FIXTURES = {
    "en": ("en-ru-uk", "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"),
    "ko": ("ko", "9e6438f0a18a1d723653a93fe04f588e702866e8a573ce2bbf43033012ee90da"),
}
FRAME_SAMPLES = 640
GAP_SAMPLES = 51200


def fixture_pcm(path, language, copies):
    if digest(path) != FIXTURES[language][1]:
        raise ValueError(f"unexpected {language} fixture checksum")
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError("expected mono 16 kHz PCM16 fixture")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype("<f4") / 32768
    if copies == 1:
        return pcm
    blocks = [pcm]
    for _ in range(copies - 1):
        blocks.extend((np.zeros(GAP_SAMPLES, dtype="<f4"), pcm))
    return np.concatenate(blocks)


def write_window_wav(path, pcm):
    integer = pcm * 32768
    if (not np.isfinite(integer).all() or np.any(integer < -32768) or np.any(integer > 32767)
            or np.any(integer != np.trunc(integer))):
        raise ValueError("window PCM would lose information when converted to PCM16")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(integer.astype("<i2").tobytes())


def read_window(directory, original):
    start, opened, end, reused, n_samples, map_count, lang_id, beam = map(
        int, (directory / "window.tsv").read_text().split())
    pcm = np.fromfile(directory / "pcm.f32", dtype="<f4")
    mapping = np.fromfile(directory / "map.i64", dtype="<i8")
    frames = int((directory / "frames").read_text())
    max_frame = (original.size + FRAME_SAMPLES - 1) // FRAME_SAMPLES
    if not (0 <= start <= opened <= end <= max_frame and reused in (0, 1)
            and pcm.size == n_samples and mapping.size == map_count and all(np.diff(mapping) > 0)
            and np.all((mapping >= start) & (mapping < end)) and lang_id == 0 and beam == 4 and frames >= 0):
        raise ValueError(f"invalid capture for {directory.name}")
    mapped_samples = map_count * FRAME_SAMPLES
    padded = np.pad(original, (0, max_frame * FRAME_SAMPLES - original.size)).reshape(-1, FRAME_SAMPLES)
    if (pcm.size != mapped_samples + (0 if reused else 12800)
            or not np.array_equal(pcm[:mapped_samples], padded[mapping].ravel())
            or np.any(pcm[mapped_samples:])):
        raise ValueError(f"PCM/map mismatch for {directory.name}")
    return pcm, frames, dict(
        start_frame=start, opened_frame=opened, end_frame=end, reused_eou=bool(reused),
        samples=n_samples, map_count=map_count, encoder_frames=frames,
        pcm_sha256=digest(directory / "pcm.f32"), map_sha256=digest(directory / "map.i64"),
    )


def token_rows(text, prefix, frames):
    result = []
    for line in text.splitlines():
        if line.startswith(prefix + " "):
            fields = line.split()
            if len(fields) == 2 and prefix == "W":
                continue  # Rust TDT1 footer count.
            kind, token, frame, score = fields
            token, frame, score = int(token), int(frame), float(score)
            if kind != prefix or token <= 0 or frame < 0 or frame >= frames or not math.isfinite(score):
                raise ValueError("invalid recorded token")
            if result and result[-1][1] > frame:
                raise ValueError("unordered recorded tokens")
            result.append((token, frame, score))
    return result


def write_tokens(path, tokens):
    path.write_text("".join(f"{token}\t{frame}\t{score:.9g}\n" for token, frame, score in tokens))


def timed_words(path):
    def as_float(bits):
        return struct.unpack("<f", struct.pack("<I", int(bits)))[0]

    rows = []
    for line in path.read_text().splitlines():
        piece, start, end, join, text = line.split("\t")
        t0, t1 = as_float(start), as_float(end)
        if not (math.isfinite(t0) and math.isfinite(t1) and 0 <= t0 <= t1 and join in ("0", "1")):
            raise ValueError("invalid timed word")
        rows.append((int(piece), t0, t1, join == "1", bytes.fromhex(text).decode("utf-8")))
    return rows


def transcript(words):
    return "".join(("" if i == 0 or join else " ") + text
                   for i, (_, _, _, join, text) in enumerate(words))


def lexical_words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold())


def edit_count(expected, actual):
    row = list(range(len(actual) + 1))
    for i, token in enumerate(expected, 1):
        next_row = [i]
        for j, candidate in enumerate(actual, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (token != candidate)))
        row = next_row
    return row[-1]


def text_scores(reference, hypothesis):
    expected, actual = lexical_words(reference), lexical_words(hypothesis)
    characters = "".join(expected)
    return dict(word_edits=edit_count(expected, actual), words=len(expected),
                character_edits=edit_count(characters, "".join(actual)), characters=len(characters))


def time_scores(expected, actual, audio_seconds):
    text_equal = [word[3:] for word in actual] == [word[3:] for word in expected]
    pieces_equal = [word[0] for word in actual] == [word[0] for word in expected]
    if any(t1 > audio_seconds + 1e-5 for _, _, t1, _, _ in actual):
        raise ValueError("timed word exceeds recording")
    return dict(
        raw_unit_text_equal=text_equal,
        piece_assignment_equal=pieces_equal,
        exact_timed_units=expected == actual,
        max_start_drift_ms=max((abs(a[1]-b[1])*1000 for a,b in zip(expected,actual)), default=0) if text_equal else None,
        max_end_drift_ms=max((abs(a[2]-b[2])*1000 for a,b in zip(expected,actual)), default=0) if text_equal else None,
        expected_units=len(expected), actual_units=len(actual),
    )


def file_events(path):
    return [line for line in path.read_text().splitlines() if not line.startswith("R\t")]


def paired_file_replay(args, common, capture, root, cores, upstream, kinds, duration):
    results = {}
    for kind in kinds:
        rows = []
        for pair in range(-1, args.benchmark_pairs):
            order = ("native", "rust") if pair % 2 else ("rust", "native")
            for arm in order:
                work = root / f"timing-{kind}-{pair}-{arm}"
                work.mkdir()
                started = time.monotonic()
                resources = []
                if arm == "native":
                    tokens = work / "tokens"
                    tokens.mkdir()
                    for window in sorted(capture.glob("window-*")):
                        frames = int((window / "frames").read_text())
                        decoded = []
                        if frames > 0:
                            encoded = work / (window.name + ".gguf")
                            _, encoder = run(
                                [args.encoder_probe, args.gguf_model, window/"reference.gguf", "--wav",
                                 window/"pcm.wav", "--export-output", encoded, "--output-only"], cores,
                            )
                            text, decoder = run(
                                [args.tdt_probe, "--decode", args.gguf_model, encoded, window/"search.tsv", kind], cores,
                            )
                            decoded = token_rows(text, "native_token", frames)
                            resources.extend((encoder, decoder))
                        write_tokens(tokens / (window.name + ".tsv"), decoded)
                    command = [*common, work/"file", "replay", capture, tokens]
                else:
                    command = [*common, work/"file", "plain"]
                _, formatter = run(command, cores)
                resources.append(formatter)
                elapsed_ms = (time.monotonic() - started) * 1000
                if timed_words(work/"file/words.tsv") != upstream:
                    raise ValueError(f"{kind} {arm} paired run changed the timed words")
                if pair >= 0:
                    rows.append(dict(pair=pair, arm=arm, wall_ms=elapsed_ms, rtfx=duration * 1000 / elapsed_ms,
                                     peak_child_rss_kib=max(item["peak_rss_kib"] for item in resources)))
        results[kind] = dict(
            runs=rows,
            arms={
                arm: {key: stats([row[key] for row in rows if row["arm"] == arm])
                      for key in ("wall_ms", "rtfx", "peak_child_rss_kib")}
                for arm in ("native", "rust")
            },
        )
    return results


def evaluate(args):
    chosen = machine()
    cores = chosen["affinity"]
    root = args.output.resolve()
    root.mkdir()
    report = {"completed": False, "language": args.language, "copies": args.copies, "machine": chosen, "windows": [],
              "arms": {}, "reference_kind": "retained provider transcript", "window_gap_samples": GAP_SAMPLES}
    receipt = root / "result.json"

    def save():
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def invoke(label, command, allowed_exit_codes=(0,)):
        result, resource = run(command, cores, allowed_exit_codes=allowed_exit_codes)
        (root / (label + ".log")).write_text(result)
        return result, resource

    audio = fixture_pcm(args.audio, args.language, args.copies)
    audio_path = root / "input.f32"
    audio.tofile(audio_path)
    fixture = search_fixture(args.language)
    if digest(args.pack) != fixture["pack_sha256"] or digest(args.vad) != VAD_SHA256:
        raise ValueError("expected the pinned TinyASR pack and VAD")
    common = [args.rust_probe, args.pack, args.vad, audio_path, args.language, str(len(cores))]
    report.update(input_sha256=digest(audio_path), duration_seconds=audio.size / 16000,
                  pack_sha256=fixture["pack_sha256"], vad_sha256=VAD_SHA256)
    capture = root / "capture"
    gold_path = Path(__file__).resolve().parents[3] / "docs/validation/tinyasr-cpu-20261231.json"
    baseline_text = json.loads(gold_path.read_text())["fixtures"][FIXTURES[args.language][0]]["transcript"]
    reference = " ".join([baseline_text] * args.copies)
    try:
        _, report["rust_plain"] = invoke("plain", [*common, root / "plain", "plain"])
        _, report["rust_capture"] = invoke("capture", [*common, capture, "capture"])
        upstream = timed_words(capture / "words.tsv")
        if upstream != timed_words(root / "plain/words.tsv") or not upstream:
            raise ValueError("capturing changed the upstream file output")
        if args.copies > 1 and len({word[0] for word in upstream}) <= 1:
            raise ValueError("the multi-copy recording did not yield multiple pieces")
        report.update(rust_transcript=transcript(upstream), rust_text_scores=text_scores(reference, transcript(upstream)))

        kinds = ["f32", "q8_0"] if args.language == "en" else ["f32"]
        for kind in ["control", *kinds]:
            (root / ("tokens-" + kind)).mkdir()
        for directory in sorted(capture.glob("window-*")):
            pcm, frames, entry = read_window(directory, audio)
            window = directory.name
            entry.update(name=window, arms={})
            report["windows"].append(entry)
            if frames == 0:
                for kind in ["control", *kinds]:
                    write_tokens(root / ("tokens-" + kind) / (window + ".tsv"), [])
                continue
            trace = directory / "search.tsv"
            original = token_rows(trace.read_text(), "W", frames)
            write_tokens(root / "tokens-control" / (window + ".tsv"), original)
            reference_gguf = directory / "reference.gguf"
            write_gguf_archive(
                read_trace(directory, pcm, {"mel_spectrogram", "encoder_input", "encoder_layers",
                                            "encoder_output", "language_id"}),
                dict(tinyasr_language=args.language, tinyasr_source_sha256=fixture["pack_sha256"],
                     tinyasr_revision=REVISION), reference_gguf,
            )
            wav = directory / "pcm.wav"
            write_window_wav(wav, pcm)
            encoded = directory / "native.gguf"
            log, entry["encoder"] = invoke(
                window + "-encoder", [args.encoder_probe, args.gguf_model, reference_gguf, "--wav",
                                       wav, "--export-output", encoded, "--benchmark"],
            )
            rows = {line.split()[0]: float(re.search(r"cos_min=(\S+)", line)[1])
                    for line in log.splitlines() if "cos_min=" in line}
            if "encoder_input" not in rows or "encoder_output" not in rows or not all(map(math.isfinite, rows.values())):
                raise ValueError("missing encoder comparison")
            entry["encoder_cosine"] = rows
            for kind in kinds:
                log, diagnostic = invoke(
                    window + "-" + kind, [args.tdt_probe, "--search", args.gguf_model, encoded, trace, kind],
                    allowed_exit_codes=(0, 2),
                )
                native = token_rows(log, "native_token", frames)
                if not any(line.startswith("native_search ") for line in log.splitlines()):
                    raise ValueError("missing native search result")
                write_tokens(root / ("tokens-" + kind) / (window + ".tsv"), native)
                entry["arms"][kind] = dict(
                    measurements=diagnostic, reference_tokens=len(original), native_tokens=len(native),
                    same_ids=[t[0] for t in native] == [t[0] for t in original],
                    same_ids_and_frames=[t[:2] for t in native] == [t[:2] for t in original],
                    first_transition=next((line for line in log.splitlines() if line.startswith("first_transition_difference ")), None),
                )
            save()

        for kind in ["control", *kinds]:
            replay = root / ("replay-" + kind)
            arm = report["arms"][kind] = {}
            try:
                _, arm["measurements"] = invoke(
                    "replay-" + kind, [*common, replay, "replay", capture, root / ("tokens-" + kind)],
                )
                if file_events(replay / "events.tsv") != file_events(capture / "events.tsv"):
                    raise ValueError("VAD or EOU events changed during file replay")
                replay_words = timed_words(replay / "words.tsv")
                arm.update(time_scores(upstream, replay_words, report["duration_seconds"]),
                           transcript=transcript(replay_words), text_scores=text_scores(reference, transcript(replay_words)))
                arm["status"] = "COMPARED"
                if kind == "control" and not arm["exact_timed_units"]:
                    raise ValueError("original Rust token replay changed the timed words")
            except (ValueError, RuntimeError) as error:
                arm.update(status="FAILED", error=str(error))
                if kind == "control":
                    raise
            finally:
                save()
        if args.benchmark_pairs:
            window_quality = all(
                window["encoder_frames"] == 0 or min(window["encoder_cosine"].values()) >= 0.999
                for window in report["windows"]
            )
            eligible = [kind for kind in kinds if window_quality and report["arms"][kind].get("exact_timed_units")]
            report["benchmark_scope"] = (
                "Cold staged file replay using frozen windows, native encoder/decoder subprocesses, "
                "and the Rust VAD/EOU and formatter. Peak RSS is the largest child of each serial run."
            )
            report["benchmark_ineligible"] = [kind for kind in kinds if kind not in eligible]
            report["paired_benchmark"] = paired_file_replay(
                args, common, capture, root, cores, upstream, eligible, report["duration_seconds"]
            )
        report["completed"] = True
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "pack", "vad", "gguf-model", "rust-probe", "encoder-probe", "tdt-probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--language", choices=FIXTURES, required=True)
    parser.add_argument("--copies", choices=(1, 2), type=int, default=1)
    parser.add_argument("--benchmark-pairs", choices=(0, 1, 2, 3), type=int, default=0,
                        help="warmup plus paired runs after exact timed-unit and encoder gates")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
