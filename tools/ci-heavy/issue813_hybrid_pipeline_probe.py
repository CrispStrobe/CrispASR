#!/usr/bin/env python3
"""Joined real-weight F32 CPU Hybrid diagnostic from native PCM and units.

Reference uses the pinned Python V2 functions, actual trained weights and
Original CPU acoustic captures (BF16-rounded hidden). It explicitly replaces
CUDA-only Dense autocast with F32 computation. No V2 CUDA or accuracy claim.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_nemotron_aligner as bench
from issue813_dense_weights_probe import compare, padded
from issue813_hybrid_math_probe import selected
from nemotron_fa_ultra.acoustic import acoustic_timeline
from nemotron_fa_ultra.ctc import viterbi_ctc
from nemotron_fa_ultra.end_head import EndHead
from nemotron_fa_ultra.head import LargeLocalHead
from nemotron_fa_ultra.hybrid import Dense, Fusion, dense_row, initialize, live_q, path, refine


def source(args, report, audio):
    with np.load(args.reference / "stage_arrays.npz", allow_pickle=False) as arrays:
        logp = selected(report, arrays, "functional.encode", "output.0")
        hidden = selected(report, arrays, "functional.encode", "output.1")[:len(logp)]
    tok = report["tokenization"]
    ids, cuts, first, blank = (tok[k] for k in ("ids", "word_spans", "first_content", "blank"))
    chosen = np.unique(np.r_[ids, blank])
    lp = np.ascontiguousarray(logp[:, chosen], dtype=np.float32)
    mapped = np.searchsorted(chosen, ids).astype(np.int64)
    b = int(np.searchsorted(chosen, blank))
    s0, e0 = viterbi_ctc(lp, mapped, b)
    q = live_q("f32-CPU-diagnostic", audio, (ids, cuts, first), torch.from_numpy(lp), mapped, b,
               torch.from_numpy(hidden).to(torch.bfloat16), acoustic_timeline(audio))
    dck = torch.load(args.model / "dense_boundary.pt", map_location="cpu", weights_only=True)
    fck = torch.load(args.model / "adaptive_fusion.pt", map_location="cpu", weights_only=True)
    dense = Dense("word", dck["width"]).eval()
    dense.load_state_dict(dck["state_dict"], strict=True)
    x, h, context, mask = padded(dense_row(q, s0, e0, dck))
    x, h, context, mask = (torch.from_numpy(a)[None] for a in (x, h, context, mask))
    # Explicitly no CUDA autocast. Float32 weights and BF16-rounded inputs.
    with torch.inference_mode():
        l, k = dense(x, h, mask)
        c = dense.word_scores(k, context)
    ticks = (len(audio) + 159) // 160
    d = l[0, :ticks].numpy(), c[0, :, :, :ticks].numpy()
    state = load_file(str(args.model / "start_local_head.safetensors"), device="cpu")
    normalizer = state.pop("normalizer.mean"), state.pop("normalizer.std")
    start = LargeLocalHead(dropout=.1).eval()
    start.load_state_dict(state, strict=True)
    state = load_file(str(args.model / "end_local_head.safetensors"), device="cpu")
    end = EndHead(state["mean"], state["std"]).eval()
    end.load_state_dict(state, strict=True)
    heads = SimpleNamespace(head=start, normalizer=normalizer, end_head=end, head_batch_size=7, device="cpu")
    models = []
    for endpoint, name in enumerate(("start", "end")):
        m = Fusion(endpoint, True, False).eval()
        m.load_state_dict(fck[name], strict=True)
        models.append((m, fck[name + "_cfg"]))
    q, scores = initialize(q, d, s0, e0, heads, "cpu")
    s, e = path(q, lp, scores)
    final, st = refine(q, s, e, heads, models, "cpu", return_refined=True)
    return np.stack((s0, e0), 1), np.stack((s, e), 1), final / 1000., st / 1000.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "reference", "audio", "gguf", "hybrid-gguf", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    bench.verify_model(args.model)
    wheel = args.model / "companion/dist/nemotron_fa_ultra-0.7.0-py3-none-any.whl"
    wheel_hash = bench.verified_installed_package(wheel)
    report = bench.checked_json(args.reference / "reference.json")
    audio_hash = bench.sha256(args.audio)
    if (report["requested_mode"] != "original" or report["device"] != "cpu" or "error" in report
            or report["duration"] > 30 or report["audio_sha256"] != audio_hash
            or report["revision"] != bench.REVISION or report["wheel_sha256"] != wheel_hash):
        raise ValueError("use matching pinned Original CPU reference")
    audio, rate = sf.read(args.audio, dtype="float32")
    if audio.ndim != 1 or rate != 16000 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("invalid PCM fixture")
    units = report["units"]
    initial, final_path, expected, refined = source(args, report, audio)
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        pcm, text, alignment = temp / "audio.f32", temp / "units.hex", temp / "alignment.txt"
        np.ascontiguousarray(audio, dtype="<f4").tofile(pcm)
        text.write_text("".join(u.encode("utf-8").hex() + "\n" for u in units), encoding="ascii")
        subprocess.run([str(args.probe.resolve()), str(args.gguf.resolve()), str(args.hybrid_gguf.resolve()),
                        str(pcm), str(text), str(alignment)], check=True)
        lines = alignment.read_text(encoding="ascii").splitlines()
    frames, blank, n_tokens, n_words, changed, unicode_version = lines[0].split()
    frames, blank, n_tokens, n_words, changed = map(int, (frames, blank, n_tokens, n_words, changed))
    if n_words != len(units) or n_tokens <= 0 or len(lines) != 1 + n_tokens + n_words or changed not in (0, 1):
        raise ValueError("invalid joined diagnostic result")
    native_path = np.asarray([list(map(int, row.split())) for row in lines[1:1 + n_tokens]])
    cuts, first, intervals, starts, coarse, flags, original = [], [], [], [], [], [], []
    for row in lines[1 + n_tokens:]:
        a, b, i, start, end, ctc_start, ctc_end, refined_start, flag, word, cleaned = row.split()
        cuts.append([int(a), int(b)])
        first.append(int(i))
        intervals.append([float(start), float(end)])
        starts.append(float(refined_start))
        coarse.append([float(ctc_start), float(ctc_end)])
        if flag not in ("0", "1") or not bytes.fromhex(cleaned).decode("utf-8"):
            raise ValueError("invalid repair flag or cleaned unit")
        flags.append(flag == "1")
        original.append(bytes.fromhex(word).decode("utf-8"))
    tok = report["tokenization"]
    encoded_shapes = [o["shape"] for event in report["events"] if event["name"] == "functional.encode"
                      for o in event["outputs"] if o["output"] == "output.0"]
    if len(encoded_shapes) != 1:
        raise ValueError("missing upstream CTC shape")
    exact = {"ctc_frames": frames == encoded_shapes[0][0], "original_text": original == units, "blank_and_ids": blank == tok["blank"] and
             native_path[:, 0].tolist() == tok["ids"], "word_cuts": cuts == tok["word_spans"] and
             first == tok["first_content"], "initial_path": np.array_equal(native_path[:, 3:5], initial) and
             np.array_equal(initial, report["coarse_token_path"]),
             "boundary_path": np.array_equal(native_path[:, 1:3], final_path),
             "path_changed": bool(changed) == (not np.array_equal(initial, final_path))}
    exact = {k: bool(v) for k, v in exact.items()}
    native = np.asarray(intervals, dtype=np.float64)
    physical = bool(np.isfinite(native).all() and (native[:, 0] >= 0).all() and
                    (native[:, 1] > native[:, 0]).all() and (native[:, 1] <= len(audio) / 16000).all() and
                    (native[:-1, 1] <= native[1:, 0]).all())
    expected_coarse = final_path[np.asarray(first), 0] * .04, final_path[[b - 1 for _, b in cuts], 1] * .04
    expected_flags = (np.abs(expected[:, 0] - refined) > 1e-9) | (np.abs(expected[:, 1] - expected_coarse[1]) > 1e-9)
    exact["repaired_flags"] = bool(np.array_equal(flags, expected_flags))
    stats = {"final_seconds": compare(native, expected, .002, 0), "refined_start_seconds": compare(starts, refined, .002, 0),
             "coarse_seconds": compare(coarse, np.stack(expected_coarse, 1), 1e-12, 0)}
    for name in ("final_seconds", "refined_start_seconds"):
        stats[name]["mae_limit"] = .0005
        stats[name]["passes"] &= stats[name]["mae"] <= .0005
    bench.write_json(args.output, {"schema": 1, "revision": bench.REVISION, "wheel_sha256": wheel_hash,
        "audio_sha256": audio_hash, "scope": "native F32 CPU hybrid diagnostic from PCM and explicit units versus pinned Python F32 diagnostic on Original CPU acoustic capture, not CUDA BF16 or ground-truth accuracy",
        "original_gguf_sha256": bench.sha256(args.gguf), "hybrid_gguf_sha256": bench.sha256(args.hybrid_gguf),
        "ctc_frames": frames, "native_unicode": unicode_version, "path_changed": bool(changed), "words": n_words,
        "exact": exact, "physical_intervals": physical, "measurements": stats,
        "expected_units": units, "expected_final_intervals_seconds": expected.tolist()})
    print(exact, physical, stats)
    if not physical or not all(exact.values()) or not all(v["passes"] for v in stats.values()):
        raise SystemExit("joined hybrid F32 diagnostic parity gate failed")


if __name__ == "__main__":
    main()
