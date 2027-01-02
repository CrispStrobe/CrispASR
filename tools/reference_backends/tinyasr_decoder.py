"""Capture the pinned TinyASR English decoder with teacher-forced histories."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from gguf import GGUFReader, GGMLQuantizationType
import numpy as np

from ..dump_reference import write_gguf_archive
from .tinyasr import REVISION, copy_pinned_source


FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/tinyasr-en-decoder-layout.json"
ROW_IDS = (0, 136, 272)
CASE_NAMES = ("start", "blank", "emit1", "emit2", "suffix_a", "suffix_b")
WIDTH = 512
LSTM_GATES = "let r = self.hh.apply(h, 1);\n        g.iter_mut().zip(&r).for_each(|(a, b)| *a += b);"
CONV_RESULT = "let mut y = self.decoder_y(ctx);"
DECODER_PROJ = "self.joiner.dec.apply(&y, 1)"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def replace_once(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f"missing or ambiguous pinned Rust anchor: {anchor}")
    return code.replace(anchor, replacement, 1)


def expand_decoder_weights(code):
    return replace_once(code, "Ok((dims, data))", """let data = if k.starts_with("decoder.") || k.starts_with("joiner.") {
            Data::F32(data.f32(&dims))
        } else { data };
        Ok((dims, data))""")


def prepare_decoder_source(source, work, precision):
    if precision not in ("packed", "f32"):
        raise ValueError("decoder precision must be packed or f32")
    copy_pinned_source(source, work)
    model = work / "src/model.rs"
    code = model.read_text(encoding="utf-8")
    code = replace_once(code, LSTM_GATES,
                        LSTM_GATES + "\n        decoder_trace_record(DecoderTraceSlot::Gates, &g);")
    code = replace_once(code, CONV_RESULT,
                        CONV_RESULT + "\n        decoder_trace_record(DecoderTraceSlot::Conv, &y);")
    code = replace_once(code, DECODER_PROJ,
                        "decoder_trace_record(DecoderTraceSlot::Mixed, &y);\n        " + DECODER_PROJ)
    if precision == "f32":
        code = expand_decoder_weights(code)
    overlay = Path(__file__).with_name("tinyasr_decoder_trace.rs")
    model.write_text(code + "\n" + overlay.read_text(encoding="utf-8"), encoding="utf-8")
    main = work / "src/lib.rs"
    with main.open("a", encoding="utf-8") as file:
        file.write('''
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected an English TZF pack")?;
    model::trace_decoder(std::path::Path::new(&path))
}
''')
    return main


def frozen_rows(path, fixture):
    if sha256(path) != fixture["v2_packed_encoder_reference_sha256"]:
        raise ValueError("expected the exact packed English v2 encoder reference")
    reader = GGUFReader(path)
    for key, expected in (
        ("tinyasr_revision", REVISION), ("tinyasr_source_sha256", fixture["pack_sha256"]),
        ("tinyasr_language", "en"), ("tinyasr_frontend", "packed"), ("tinyasr_layer0", "packed"),
    ):
        field = reader.get_field("crispasr.ref." + key)
        if field is None or field.contents() != expected:
            raise ValueError(f"unexpected encoder metadata: {key}")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    encoded = tensors.get("encoder_output")
    language = tensors.get("language_id")
    if (encoded is None or tuple(encoded.shape) != (WIDTH, 273)
            or encoded.tensor_type != GGMLQuantizationType.F32
            or language is None or language.data.tolist() != [0]):
        raise ValueError("invalid frozen encoder layout or language slot")
    rows = np.ascontiguousarray(encoded.data[list(ROW_IDS)], dtype="<f4")
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite frozen encoder row")
    return rows


def case_plan(fixture):
    if fixture["rust_revision"] != REVISION:
        raise ValueError("decoder layout fixture revision does not match the trace source")
    start, *emitted = fixture["forced_predictor_contexts"]
    blank = dict(start, emitted_token_ids=[fixture["decoder"]["blank_id"]])
    return dict(zip(CASE_NAMES, (start, blank, *emitted), strict=True))


def read_capture(work, name, rows, width, max_width=None):
    path = work / (name + ".bin")
    size = path.stat().st_size
    payload = size - 8
    if payload <= 0 or payload % (4 * rows):
        raise ValueError(f"invalid capture size: {name}")
    inferred_width = payload // (4 * rows)
    if (width is not None and inferred_width != width) or (max_width is not None and inferred_width > max_width):
        raise ValueError(f"invalid capture width: {name}")
    with path.open("rb") as file:
        count = int.from_bytes(file.read(8), "little")
        if count != rows:
            raise ValueError(f"invalid capture row count: {name}")
        value = np.fromfile(file, dtype="<f4").reshape(rows, inferred_width)
    if not np.isfinite(value).all():
        raise ValueError(f"nonfinite capture: {name}")
    return value


def read_decoder_trace(work, fixture):
    rows = len(ROW_IDS)
    trace = {}

    def add(name, row_count, width):
        trace[name] = read_capture(work, name, row_count, width)
        return trace[name]

    ids = read_capture(work, "decoder_allowed_ids", 1, None,
                       fixture["language"]["candidate_end_exclusive"])[0]
    if (ids[0] != 0 or np.any(np.diff(ids) <= 0) or not np.all(ids == np.floor(ids))
            or ids[-1] >= fixture["language"]["candidate_end_exclusive"]):
        raise ValueError("invalid ordered English allowed-ID map")
    trace["decoder_allowed_ids"] = ids
    trace["decoder_encoder_row_ids"] = np.asarray(ROW_IDS, dtype=np.float32)
    add("decoder_encoder_input", rows, WIDTH)
    add("decoder_encoder_proj", rows, WIDTH)

    stages = {
        "context": (1, 2), "grouped_conv": (1, WIDTH), "lstm_gates": (1, 4 * WIDTH),
        "lstm_h": (1, WIDTH), "lstm_c": (1, WIDTH), "mixed_predictor": (1, WIDTH),
        "decoder_proj": (1, WIDTH), "joiner_hidden": (rows, WIDTH),
        "token_logits": (rows, len(ids)), "duration_logits": (rows, 5),
    }
    for name, plan in case_plan(fixture).items():
        for stage, shape in stages.items():
            value = add(f"decoder_{name}_{stage}", *shape)
            if stage == "context" and value.tolist() != [plan["last_context"]]:
                raise ValueError(f"unexpected context for {name}")
    for stage in stages:
        if not np.array_equal(trace[f"decoder_start_{stage}"], trace[f"decoder_blank_{stage}"]):
            raise ValueError(f"forced blank changed {stage}")
    if not np.array_equal(trace["decoder_suffix_a_grouped_conv"], trace["decoder_suffix_b_grouped_conv"]):
        raise ValueError("equal two-token suffixes produced different grouped convolution outputs")
    if np.array_equal(trace["decoder_suffix_a_lstm_h"], trace["decoder_suffix_b_lstm_h"]):
        raise ValueError("the different prefixes did not distinguish recurrent state")
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="pinned uncompressed en-ru-uk.tzf")
    parser.add_argument("--encoder-reference", type=Path, required=True, help="packed English v2 GGUF reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("packed", "f32"), default="packed")
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    model = args.model.resolve(strict=True)
    reference = args.encoder_reference.resolve(strict=True)
    output = args.output.resolve()
    if output in (model, reference) or sha256(model) != fixture["pack_sha256"]:
        raise ValueError("expected the exact English TinyASR TZF and a separate output path")
    rows = frozen_rows(reference, fixture)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tinyasr-decoder-", dir=output.parent) as tmp:
        work = Path(tmp)
        source = prepare_decoder_source(args.source, work, args.precision)
        binary = work / ("trace.exe" if os.name == "nt" else "trace")
        subprocess.run([os.environ.get("RUSTC", "rustc"), "--edition=2024", "--cfg", 'feature="std"', "-O",
                        *shlex.split(os.environ.get("RUSTFLAGS", "")), str(source), "-o", str(binary)], check=True)
        rows.tofile(work / "frozen_encoder.f32")
        plans = case_plan(fixture)
        histories = (" ".join(map(str, plan["emitted_token_ids"])) for plan in plans.values())
        (work / "forced_histories.txt").write_text("\n".join(histories) + "\n", encoding="ascii")
        subprocess.run([str(binary), str(model)], check=True, cwd=work)
        trace = read_decoder_trace(work, fixture)
        if not np.array_equal(trace["decoder_encoder_input"], rows) or sha256(model) != fixture["pack_sha256"]:
            raise ValueError("decoder inputs changed during capture")
        archive = work / "result.gguf"
        write_gguf_archive(trace, {
            "backend": "tinyasr_decoder",
            "tinyasr_revision": REVISION,
            "tinyasr_source_sha256": fixture["pack_sha256"],
            "tinyasr_language": "en",
            "tinyasr_decoder_precision": args.precision,
            "tinyasr_encoder_reference_sha256": fixture["v2_packed_encoder_reference_sha256"],
            "tinyasr_decoder_fixture_sha256": sha256(FIXTURE),
        }, archive)
        archive.replace(output)


if __name__ == "__main__":
    main()
