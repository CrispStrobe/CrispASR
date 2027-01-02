"""Dump deterministic Greek MMS tensors for the crispasr-diff comparison harness."""

import argparse
import json
from pathlib import Path
import unicodedata

from gguf import GGUFWriter
import numpy as np


def vits(root, text):
    import onnx
    import onnxruntime as ort

    config = json.loads((root / "config.json").read_text())
    vocab = config["phoneme_id_map"]
    ids = [0]
    for ch in text:
        if ch in vocab:
            ids.extend([vocab[ch], 0])
    if len(ids) == 1:
        raise ValueError("No matching graphemes")
    graph = onnx.load(root / "model.onnx")
    names = {
        "enc_output": "/enc_p/encoder/Mul_2_output_0",
        "enc_proj": "/enc_p/proj/Conv_output_0",
        "durations": "/Ceil_output_0",
        "z_dec": "/Mul_7_output_0",
        "audio": "y",
    }
    for output in list(names.values())[:-1]:
        graph.graph.output.append(onnx.helper.make_tensor_value_info(output, onnx.TensorProto.FLOAT, None))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sess = ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
    feeds = {"x": np.array([ids], np.int64), "x_length": np.array([len(ids)], np.int64)}
    for key in ("noise_scale", "length_scale", "noise_scale_w"):
        feeds[key] = np.array([1 if key == "length_scale" else 0], np.float32)
    data = dict(zip(names, sess.run(list(names.values()), feeds)))
    for stage in ("enc_output", "enc_proj", "z_dec"):
        data[stage] = data[stage][0].T  # Piper dumps time-major activations.
    return data


def nano(root, text):
    from sanotts import nano as front, nano_dsp as dsp

    vocab = json.loads((root / "vocab.json").read_text())["vocab"]
    ids = np.array([121, *(vocab[c] + 1 for c in text if c in vocab), 122])
    if len(ids) == 2:
        raise ValueError("No matching graphemes")
    meta = front.parse_meta_header(root / "nano_q8_meta.h")
    weights = front.NanoWeights((root / "front_q8.bin").read_bytes(), None, meta)
    d = front.duration_forward(weights, ids)
    plan = front.acoustic_plan(weights, ids, d)
    mel = front.acoustic_frames(weights, plan, 0, int(d.sum()))
    decoder = dsp.DspWeights.load_npz(root / "dsp_decoder.npz")
    h = dsp.controls(decoder, mel, True, True)
    return dict(durations=d, token_x=plan.token_x.T, mel=mel.T, controls=h, audio=dsp.render_controls(decoder, h, seed=7))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voice", choices=["nano", "vits"])
    parser.add_argument("root", type=Path)
    parser.add_argument("output")
    parser.add_argument("--text", default="Ἐν ἀρχῇ ἦν ὁ λόγος")
    args = parser.parse_args()
    text = unicodedata.normalize("NFC", args.text.lower())
    data = (nano if args.voice == "nano" else vits)(args.root, text)
    writer = GGUFWriter(args.output, arch="piper")
    for name, a in data.items():
        print(name, a.shape)
        writer.add_tensor(name, np.ascontiguousarray(a, dtype=np.float32).reshape(-1))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
