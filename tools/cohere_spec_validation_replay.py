#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validation-only Cohere head replay using the actual C++ cursor/commit logic.

This is not native model execution, latency measurement or a release gate.
The frozen teacher IDs stand in for the causal verifier; rows after the
first rejected guess are never consumed. Never open the reserved test arrays.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cohere_spec_draft as draft

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src/core/spec_decode.h"
WIDTHS = (1, 2, 3, 4, 6, 8, 16, 32)
SOURCE = r'''
#include "core/spec_decode.h"
#include <iostream>
#include <string>
using core_spec_decode::Tokens;
int main() {
    size_t n, m;
    if (!(std::cin >> n >> m) || !n || n > 100000 || m > 100000) return 2;
    Tokens gold(n), draft(m);
    for (auto* seq : {&gold, &draft})
        for (auto& id : *seq) if (!(std::cin >> id) || id < 0) return 2;
    std::string extra;
    if (std::cin >> extra) return 2;
    constexpr int32_t eos = -1;
    for (size_t k : {1, 2, 3, 4, 6, 8, 16, 32}) {
        core_spec_decode::Stats s;
        Tokens out;
        auto verify = [&](const Tokens& ids, size_t past, Tokens& result) {
            // Correct predictions up to the first rejection only are observable.
            for (size_t j = 0; j < ids.size(); ++j) {
                const size_t pos = past + j + 1;
                result.push_back(pos < n ? gold[pos] : eos);
            }
            return true;
        };
        if (!core_spec_decode::run(gold.front(), eos, 0, n + 1, k, draft, verify, out, s) ||
            !s.eos || out != gold || s.passes + s.accepted != n ||
            s.accepted + s.corrections > s.proposed || s.proposed > s.passes * (k - 1)) return 3;
        std::cout << k << ' ' << n << ' ' << s.passes << ' ' << s.proposed << ' '
                  << s.accepted << ' ' << s.corrections << '\n';
    }
}
'''


def build_helper(directory, cxx):
    source = directory / "replay.cpp"
    exe = directory / "replay"
    source.write_text(SOURCE, encoding="utf-8")
    subprocess.run([cxx, "-std=c++17", "-O2", "-I", str(ROOT / "src"),
                    str(source), "-o", str(exe)], check=True, timeout=120)
    return exe


def replay(exe, gold, predictions):
    payload = " ".join(str(x) for x in (len(gold), len(predictions), *gold, *predictions)) + "\n"
    result = subprocess.run([str(exe)], input=payload, text=True, capture_output=True,
                            timeout=30, check=True)
    rows = {}
    for line in result.stdout.splitlines():
        k, n, passes, proposed, accepted, corrections = map(int, line.split())
        draft.require(k in WIDTHS and k not in rows and n == len(gold) and
                      0 < passes <= n and 0 <= accepted <= proposed <= passes * (k - 1) and
                      accepted + passes == n and 0 <= corrections <= passes and
                      accepted + corrections <= proposed, "invalid verifier replay accounting")
        rows[k] = dict(tokens=n, passes=passes, proposed=proposed, accepted=accepted, corrections=corrections)
    draft.require(tuple(rows) == WIDTHS, "incomplete width replay")
    return rows


def compute(manifest, training_dir, cxx):
    dataset = draft.manifest_dataset(manifest, validate_arrays=False)
    dataset, c, weights, pins = draft.verified_checkpoint(dataset, training_dir)
    samples = [s for s in dataset.samples if s.split == "val"]
    draft.require(samples, "no validation samples")
    totals = {k: dict(tokens=0, passes=0, proposed=0, accepted=0, corrections=0,
                      clips_with_acceptance=0) for k in WIDTHS}
    blank, forbidden = 0, 0
    header_sha = draft.digest_file(HEADER)
    source_sha = draft.digest_file(Path(__file__))
    with tempfile.TemporaryDirectory() as work:
        exe = build_helper(Path(work), cxx)
        helper_sha = draft.digest_file(exe)
        for sample in samples:
            x, y = draft.read_sample(dataset, sample)
            ids = draft.ctc_collapse(draft.reference(c, weights, x).argmax(-1), c.vocab_size)
            if dataset.forbidden_ids.intersection(ids):
                forbidden += 1
                ids = []
            blank += int(not ids)
            rows = replay(exe, y.tolist(), ids)
            for k, row in rows.items():
                for field, value in row.items():
                    totals[k][field] += value
                totals[k]["clips_with_acceptance"] += row["accepted"] > 0
        draft.require(draft.digest_file(exe) == helper_sha, "changed replay executable")
    # Sum counts, never average per-clip ratios. In the hypothetical linear
    # cost P*fixed + (P+Q)*row, a strict win requires fixed/row > (Q-A)/A.
    for row in totals.values():
        accepted, proposed = row["accepted"], row["proposed"]
        row.update(verified_rows=row["passes"] + proposed,
                   saved_forward_fraction=accepted / row["tokens"],
                   proposal_acceptance=accepted / proposed if proposed else None,
                   hypothetical_fixed_to_row_break_even=(proposed - accepted) / accepted if accepted else None)
    paths = {"training_report_sha256": Path(training_dir) / "training-report.json",
             "head_sha256": Path(training_dir) / "head.gguf", "weights_sha256": Path(training_dir) / "weights.npz"}
    draft.require(all(draft.digest_file(p) == pins[name] for name, p in paths.items()) and
                  draft.digest_file(dataset.path) == dataset.sha256 and draft.digest_file(HEADER) == header_sha and
                  draft.digest_file(Path(__file__)) == source_sha, "replay input changed")
    return dict(schema_version=1, split="val", timing_sample=False, production_qualified=False,
                scope="oracle replay of frozen teacher IDs using real C++ cursor; hypothetical cost only",
                language=dataset.language, manifest_sha256=dataset.sha256, teacher_sha256=dataset.teacher_sha256,
                tokenizer_sha256=dataset.tokenizer_sha256, **pins, samples=len(samples),
                blank_drafts=blank, forbidden_drafts=forbidden, benchmark_source_sha256=source_sha,
                cursor_header_sha256=header_sha, helper_sha256=helper_sha,
                compiler=subprocess.check_output([cxx, "--version"], text=True, timeout=10).splitlines()[0],
                numpy_version=draft.np.__version__, widths=[dict(width=k, **totals[k]) for k in WIDTHS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--cxx", default="c++")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refuse to overwrite replay report")
    cxx = shutil.which(args.cxx)
    if not cxx:
        parser.error("C++ compiler not available")
    try:
        report = compute(args.manifest, args.training_dir, cxx)
        # Exclusive create, after a fully verified in-memory result.
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False, sort_keys=True)
            stream.write("\n")
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Validation replay failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
