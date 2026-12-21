#!/usr/bin/env python3
"""
Convert KittenTTS Nano 0.8 (`KittenML/kitten-tts-nano-0.8-fp32`, Apache-2.0)
`kitten_tts_nano_v0_8.onnx` into a CrispASR `kokoro` GGUF file (F16/F32).

Zero PyTorch, zero `onnx` pip package, and zero `gguf` pip package required:
parses ONNX protobuf initializers & MatMul/LSTM nodes directly in pure Python
+ NumPy, transposes ONNX MatMul weights, permutes ONNX LSTM gates
(`iofc` -> PyTorch `ifgo`), maps all `kmodel.*` tensors to CrispASR's `kokoro`
GGUF schema, and stamps Apache-2.0 provenance metadata.

Pinned upstream source:
  - Repo:    KittenML/kitten-tts-nano-0.8-fp32 (Apache-2.0)
  - Commit:  e73cfb095bd949c786ccdcf3b8ab04eb36c47442

Usage:
    python models/convert-kittentts-to-gguf.py \
        --input /path/to/kitten-tts-nano-0.8/kitten_tts_nano_v0_8.onnx \
        --output kitten-tts-nano-0.8-f16.gguf \
        --outtype f16
"""

from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

PINNED_REPO = "KittenML/kitten-tts-nano-0.8-fp32"
PINNED_COMMIT = "e73cfb095bd949c786ccdcf3b8ab04eb36c47442"
PINNED_LICENSE = "Apache-2.0"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

# Canonical 178-symbol Kokoro / StyleTTS2 IPA vocabulary (matches convert-kokoro-to-gguf.py).
_STYLETTS2_PAD = "$"
_STYLETTS2_PUNCT = ';:,.!?¡¿—…"«»“” '
_STYLETTS2_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_STYLETTS2_IPA = (
    "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽ"
    "ʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘’̃"
)
STYLETTS2_DEFAULT_VOCAB = [_STYLETTS2_PAD] + list(_STYLETTS2_PUNCT) + list(_STYLETTS2_LETTERS) + list(_STYLETTS2_IPA)

# Explicit ONNX node path -> Kokoro GGUF tensor target mappings for transposed MatMul & LSTM ops.
MATMUL_NODE_MAP = {
    "/bert/encoder/embedding_hidden_mapping_in/MatMul": "bert.embd_proj.weight",
    "/bert/encoder/albert_layer_groups.0/albert_layers.0/attention/query/MatMul": "bert.attn_q.weight",
    "/bert/encoder/albert_layer_groups.0/albert_layers.0/attention/key/MatMul": "bert.attn_k.weight",
    "/bert/encoder/albert_layer_groups.0/albert_layers.0/attention/value/MatMul": "bert.attn_v.weight",
    "/bert/encoder/albert_layer_groups.0/albert_layers.0/attention/dense/MatMul": "bert.attn_o.weight",
    "/bert/encoder/albert_layer_groups.0/albert_layers.0/ffn/MatMul": "bert.ffn_up.weight",
    "/bert/encoder/albert_layer_groups.0/albert_layers.0/ffn_output/MatMul": "bert.ffn_down.weight",
    "/bert_encoder/MatMul": "bert_proj.weight",
    "/duration_proj/linear_layer/MatMul": "pred.dur_proj.weight",
    "/decoder/generator/m_source/l_linear/MatMul": "dec.gen.m_source.weight",
}

LSTM_NODE_MAP = {
    "/text_encoder/lstms.0/LSTM": "pred.dur_enc.0.lstm",
    "/text_encoder/lstms.2/LSTM": "pred.dur_enc.1.lstm",
    "/text_encoder/lstms.4/LSTM": "pred.dur_enc.2.lstm",
    "/lstm/LSTM": "pred.lstm",
    "/shared/LSTM": "pred.shared",
    "/text_encoder/lstm/LSTM": "text_enc.lstm",
}


# ─── Minimal zero-dep ONNX protobuf parser ───────────────────────────────────

def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _iter_fields(buf: bytes, start: int, end: int):
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
            yield fn, wt, v
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            yield fn, wt, (pos, pos + ln)
            pos += ln
        elif wt == 5:
            yield fn, wt, buf[pos : pos + 4]
            pos += 4
        elif wt == 1:
            yield fn, wt, buf[pos : pos + 8]
            pos += 8
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt} at offset {pos}")


def _parse_tensor_proto(buf: bytes, start: int, end: int) -> Tuple[str, np.ndarray | None]:
    dims: List[int] = []
    dtype = 0
    name = ""
    raw_span = None
    float_chunks: List[bytes] = []
    for fn, wt, val in _iter_fields(buf, start, end):
        if fn == 1 and wt == 0:
            dims.append(int(val))
        elif fn == 1 and wt == 2:
            p = val[0]
            while p < val[1]:
                d, p = _read_varint(buf, p)
                dims.append(int(d))
        elif fn == 2 and wt == 0:
            dtype = int(val)
        elif fn == 4 and wt == 5:
            float_chunks.append(val)
        elif fn == 4 and wt == 2:
            float_chunks.append(buf[val[0] : val[1]])
        elif fn == 8 and wt == 2:
            name = buf[val[0] : val[1]].decode("utf-8", "replace")
        elif fn == 9 and wt == 2:
            raw_span = val
    if dtype != 1:  # Only extract FLOAT (1) model weights
        return name, None
    shape = tuple(dims)
    if raw_span is not None:
        arr = np.frombuffer(buf, dtype="<f4", count=int(np.prod(shape)) if shape else 1, offset=raw_span[0]).reshape(shape).copy()
        return name, arr
    if float_chunks:
        blob = b"".join(float_chunks)
        arr = np.frombuffer(blob, dtype="<f4").reshape(shape).copy()
        return name, arr
    return name, None


def load_onnx_graph(path: Path) -> Tuple[Dict[str, np.ndarray], List[Tuple[str, str, List[str]]]]:
    """Return (float32 initializers dict, list of (op_type, node_name, input_names))."""
    data = path.read_bytes()
    g_span = None
    for fn, wt, val in _iter_fields(data, 0, len(data)):
        if fn == 7 and wt == 2:
            g_span = val
            break
    if g_span is None:
        raise ValueError(f"No GraphProto found in {path}")

    inits: Dict[str, np.ndarray] = {}
    nodes: List[Tuple[str, str, List[str]]] = []
    for fn, wt, val in _iter_fields(data, g_span[0], g_span[1]):
        if fn == 5 and wt == 2:
            name, arr = _parse_tensor_proto(data, val[0], val[1])
            if name and arr is not None:
                inits[name] = arr
        elif fn == 1 and wt == 2:
            op = ""
            nname = ""
            ins: List[str] = []
            for nfn, nwt, nval in _iter_fields(data, val[0], val[1]):
                if nfn == 1 and nwt == 2:
                    ins.append(data[nval[0] : nval[1]].decode("utf-8", "replace"))
                elif nfn == 3 and nwt == 2:
                    nname = data[nval[0] : nval[1]].decode("utf-8", "replace")
                elif nfn == 4 and nwt == 2:
                    op = data[nval[0] : nval[1]].decode("utf-8", "replace")
            nodes.append((op, nname, ins))
    return inits, nodes


# ─── Tensor remapping (matches convert-kokoro-to-gguf.py) ────────────────────

def permute_onnx_lstm_iofc_to_ifgo(arr: np.ndarray) -> np.ndarray:
    """Reorder ONNX LSTM gate axis 0 from [i, o, f, c] -> PyTorch [i, f, c, o]."""
    if arr.shape[0] % 4 != 0:
        raise ValueError(f"LSTM gate dim must be divisible by 4, got {arr.shape}")
    h = arr.shape[0] // 4
    i_g = arr[0 * h : 1 * h]
    o_g = arr[1 * h : 2 * h]
    f_g = arr[2 * h : 3 * h]
    c_g = arr[3 * h : 4 * h]
    return np.concatenate([i_g, f_g, c_g, o_g], axis=0)


def map_kmodel_name(name: str) -> str | None:
    """Map `kmodel.<component>.*` ONNX initializer names to Kokoro GGUF tensor names."""
    if not name.startswith("kmodel."):
        return None
    rest = name[len("kmodel.") :]
    if rest.startswith("bert."):
        n = rest[len("bert.") :]
        n = n.replace("embeddings.word_embeddings.", "bert.embd.tok.")
        n = n.replace("embeddings.position_embeddings.", "bert.embd.pos.")
        n = n.replace("embeddings.token_type_embeddings.", "bert.embd.tt.")
        n = n.replace("embeddings.LayerNorm.", "bert.embd.ln.")
        n = n.replace("encoder.embedding_hidden_mapping_in.", "bert.embd_proj.")
        n = n.replace("encoder.albert_layer_groups.0.albert_layers.0.attention.query.", "bert.attn_q.")
        n = n.replace("encoder.albert_layer_groups.0.albert_layers.0.attention.key.", "bert.attn_k.")
        n = n.replace("encoder.albert_layer_groups.0.albert_layers.0.attention.value.", "bert.attn_v.")
        n = n.replace("encoder.albert_layer_groups.0.albert_layers.0.attention.dense.", "bert.attn_o.")
        n = n.replace("encoder.albert_layer_groups.0.albert_layers.0.attention.LayerNorm.", "bert.attn_ln.")
        n = n.replace("encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.", "bert.ffn_ln.")
        n = n.replace("encoder.albert_layer_groups.0.albert_layers.0.ffn_output.", "bert.ffn_down.")
        n = n.replace("encoder.albert_layer_groups.0.albert_layers.0.ffn.", "bert.ffn_up.")
        n = n.replace("pooler.", "bert.pooler.")
        return n
    if rest.startswith("bert_encoder."):
        return "bert_proj." + rest[len("bert_encoder.") :]
    if rest.startswith("predictor."):
        n = rest[len("predictor.") :]
        def _de(m):
            idx = int(m.group(1))
            r = m.group(2)
            if idx % 2 == 0:
                return f"pred.dur_enc.{idx // 2}.lstm.{r}"
            return f"pred.dur_enc.{idx // 2}.adaln.{r.replace('fc.', '')}"
        n = re.sub(r"^text_encoder\.lstms\.(\d+)\.(.+)$", _de, n)
        if n.startswith("lstm."):
            n = "pred." + n
        elif n.startswith("shared."):
            n = "pred." + n
        n = n.replace("duration_proj.linear_layer.", "pred.dur_proj.")
        n = re.sub(r"^F0\.(\d+)\.", r"pred.F0.\1.", n)
        n = re.sub(r"^N\.(\d+)\.", r"pred.N.\1.", n)
        n = n.replace("F0_proj.", "pred.F0_proj.")
        n = n.replace("N_proj.", "pred.N_proj.")
        n = n.replace(".norm1.fc.", ".adain1.")
        n = n.replace(".norm2.fc.", ".adain2.")
        return n
    if rest.startswith("decoder."):
        n = rest[len("decoder.") :]
        if n.startswith("encode."):
            n = "dec." + n
        n = re.sub(r"^decode\.(\d+)\.", r"dec.decode.\1.", n)
        n = n.replace("asr_res.0.", "dec.asr_res.")
        n = n.replace("F0_conv.", "dec.F0_conv.")
        n = n.replace("N_conv.", "dec.N_conv.")
        if n.startswith("generator."):
            sub = n[len("generator.") :]
            sub = sub.replace("m_source.l_linear.", "m_source.")
            sub = re.sub(r"^(noise_res|resblocks)\.(\d+)\.(adain[12])\.(\d+)\.fc\.", r"\1.\2.\3.\4.", sub)
            n = "dec.gen." + sub
        n = n.replace(".norm1.fc.", ".adain1.")
        n = n.replace(".norm2.fc.", ".adain2.")
        return n
    if rest.startswith("text_encoder."):
        n = rest[len("text_encoder.") :]
        n = n.replace("embedding.", "text_enc.embd.")
        n = re.sub(r"^cnn\.(\d+)\.0\.", r"text_enc.cnn.\1.conv.", n)
        n = re.sub(r"^cnn\.(\d+)\.1\.", r"text_enc.cnn.\1.ln.", n)
        n = re.sub(r"^lstm\.", "text_enc.lstm.", n)
        return n
    return None


def extract_kokoro_tensors(inits: Dict[str, np.ndarray], nodes: List[Tuple[str, str, List[str]]]) -> Dict[str, np.ndarray]:
    """Extract & rename all Kokoro weights from ONNX initializers + MatMul/LSTM nodes."""
    out: Dict[str, np.ndarray] = {}

    for name, arr in inits.items():
        mapped = map_kmodel_name(name)
        if mapped is not None:
            out[mapped] = arr

    for op, node_name, ins in nodes:
        if op == "MatMul" and node_name in MATMUL_NODE_MAP:
            target = MATMUL_NODE_MAP[node_name]
            for inp in ins:
                if inp in inits and inits[inp].ndim == 2:
                    # ONNX MatMul uses [in, out]; PyTorch/GGUF Linear uses [out, in].
                    out[target] = np.ascontiguousarray(inits[inp].T)
                    break
        elif op == "LSTM" and node_name in LSTM_NODE_MAP:
            prefix = LSTM_NODE_MAP[node_name]
            # ONNX LSTM inputs: X (0), W (1: [dir, 4H, I]), R (2: [dir, 4H, H]), B (3: [dir, 8H])
            w_arr = inits.get(ins[1]) if len(ins) > 1 else None
            r_arr = inits.get(ins[2]) if len(ins) > 2 else None
            b_arr = inits.get(ins[3]) if len(ins) > 3 else None
            if w_arr is None or r_arr is None or b_arr is None:
                continue
            n_dir = w_arr.shape[0]
            h4 = w_arr.shape[1]
            for d_idx in range(n_dir):
                suf = "_l0" if d_idx == 0 else "_l0_reverse"
                out[f"{prefix}.weight_ih{suf}"] = np.ascontiguousarray(permute_onnx_lstm_iofc_to_ifgo(w_arr[d_idx]))
                out[f"{prefix}.weight_hh{suf}"] = np.ascontiguousarray(permute_onnx_lstm_iofc_to_ifgo(r_arr[d_idx]))
                out[f"{prefix}.bias_ih{suf}"] = np.ascontiguousarray(permute_onnx_lstm_iofc_to_ifgo(b_arr[d_idx, :h4]))
                out[f"{prefix}.bias_hh{suf}"] = np.ascontiguousarray(permute_onnx_lstm_iofc_to_ifgo(b_arr[d_idx, h4 : 2 * h4]))
    return out


# ─── Self-contained GGUF v3 writer ───────────────────────────────────────────

def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_val(vt: int, val: object) -> bytes:
    if vt == GGUF_TYPE_STRING:
        return _pack_str(str(val))
    if vt == GGUF_TYPE_UINT32:
        return struct.pack("<I", int(val))
    if vt == GGUF_TYPE_ARRAY:
        et, elems = val  # type: ignore[misc]
        out = bytearray(struct.pack("<IQ", et, len(elems)))
        for e in elems:
            out.extend(_pack_kv_val(et, e))
        return bytes(out)
    raise ValueError(f"Unsupported GGUF kv type {vt}")


def write_kokoro_gguf(out_path: Path, tensors: Dict[str, np.ndarray], outtype: str = "f16") -> int:
    hidden_dim = int(tensors["bert_proj.weight"].shape[0])
    style_dim = int(tensors["pred.dur_enc.0.adaln.weight"].shape[1])
    max_dur = int(tensors["pred.dur_proj.weight"].shape[0])
    n_layer = sum(1 for i in range(8) if f"pred.dur_enc.{i}.lstm.weight_ih_l0" in tensors)
    text_enc_k = int(tensors["text_enc.cnn.0.conv.weight"].shape[2])
    plbert_vocab, plbert_emb = [int(x) for x in tensors["bert.embd.tok.weight"].shape]
    plbert_hidden = int(tensors["bert.embd_proj.weight"].shape[0])
    plbert_ff = int(tensors["bert.ffn_up.weight"].shape[0])
    plbert_max_pos = int(tensors["bert.embd.pos.weight"].shape[0])

    init_ch = int(tensors["dec.gen.ups.0.weight"].shape[0])
    ups_ks = [int(tensors[f"dec.gen.ups.{i}.weight"].shape[2]) for i in range(8) if f"dec.gen.ups.{i}.weight" in tensors]
    ups_rates = [k // 2 for k in ups_ks]
    n_ups = len(ups_ks)
    n_res_total = sum(1 for i in range(32) if f"dec.gen.resblocks.{i}.convs1.0.weight" in tensors)
    n_res_per_stage = max(1, n_res_total // max(1, n_ups))
    res_ks = [int(tensors[f"dec.gen.resblocks.{i}.convs1.0.weight"].shape[2]) for i in range(n_res_per_stage)]
    res_dils = [1, 3, 5] * n_res_per_stage
    n_fft = int(tensors["dec.gen.conv_post.weight"].shape[0]) - 2

    kvs: List[Tuple[str, int, object]] = [
        ("general.architecture", GGUF_TYPE_STRING, "kokoro"),
        ("general.name", GGUF_TYPE_STRING, "kitten-tts-nano-0.8"),
        ("general.license", GGUF_TYPE_STRING, PINNED_LICENSE),
        ("general.source.repository", GGUF_TYPE_STRING, PINNED_REPO),
        ("general.source.commit", GGUF_TYPE_STRING, PINNED_COMMIT),
        ("kokoro.dim_in", GGUF_TYPE_UINT32, 64),
        ("kokoro.hidden_dim", GGUF_TYPE_UINT32, hidden_dim),
        ("kokoro.style_dim", GGUF_TYPE_UINT32, style_dim),
        ("kokoro.max_conv_dim", GGUF_TYPE_UINT32, hidden_dim),
        ("kokoro.max_dur", GGUF_TYPE_UINT32, max_dur),
        ("kokoro.n_token", GGUF_TYPE_UINT32, plbert_vocab),
        ("kokoro.n_mels", GGUF_TYPE_UINT32, 80),
        ("kokoro.n_layer", GGUF_TYPE_UINT32, n_layer),
        ("kokoro.text_encoder_kernel_size", GGUF_TYPE_UINT32, text_enc_k),
        ("kokoro.sample_rate", GGUF_TYPE_UINT32, 24000),
        ("kokoro.istft.init_channel", GGUF_TYPE_UINT32, init_ch),
        ("kokoro.istft.n_fft", GGUF_TYPE_UINT32, n_fft),
        ("kokoro.istft.hop_size", GGUF_TYPE_UINT32, 5),
        ("kokoro.istft.upsample_rates", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, ups_rates)),
        ("kokoro.istft.upsample_kernel_sizes", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, ups_ks)),
        ("kokoro.istft.resblock_kernel_sizes", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, res_ks)),
        ("kokoro.istft.resblock_n_dilations", GGUF_TYPE_UINT32, 3),
        ("kokoro.istft.resblock_dilation_sizes", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, res_dils)),
        ("kokoro.plbert.embedding_size", GGUF_TYPE_UINT32, plbert_emb),
        ("kokoro.plbert.hidden_size", GGUF_TYPE_UINT32, plbert_hidden),
        ("kokoro.plbert.num_hidden_layers", GGUF_TYPE_UINT32, 12),
        ("kokoro.plbert.num_attention_heads", GGUF_TYPE_UINT32, 12),
        ("kokoro.plbert.intermediate_size", GGUF_TYPE_UINT32, plbert_ff),
        ("kokoro.plbert.max_position_embeddings", GGUF_TYPE_UINT32, plbert_max_pos),
        ("kokoro.plbert.vocab_size", GGUF_TYPE_UINT32, plbert_vocab),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, STYLETTS2_DEFAULT_VOCAB)),
        ("kokoro.vocab_size", GGUF_TYPE_UINT32, len(STYLETTS2_DEFAULT_VOCAB)),
    ]

    prepared: List[Tuple[str, np.ndarray, int]] = []
    for name in sorted(tensors.keys()):
        arr = tensors[name]
        if outtype == "f16" and arr.ndim > 1:
            data = np.ascontiguousarray(arr, dtype="<f2")
            qtype = GGML_TYPE_F16
        else:
            data = np.ascontiguousarray(arr, dtype="<f4")
            qtype = GGML_TYPE_F32
        prepared.append((name, data, qtype))

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, len(prepared), len(kvs)))
    for k, vt, v in kvs:
        header.extend(_pack_str(k))
        header.extend(struct.pack("<I", vt))
        header.extend(_pack_kv_val(vt, v))

    offset = 0
    for name, data, qtype in prepared:
        header.extend(_pack_str(name))
        dims_ggml = list(reversed(data.shape))
        header.extend(struct.pack("<I", len(dims_ggml)))
        for d in dims_ggml:
            header.extend(struct.pack("<Q", int(d)))
        header.extend(struct.pack("<IQ", qtype, offset))
        rem = data.nbytes % GGUF_DEFAULT_ALIGNMENT
        offset += data.nbytes + (0 if rem == 0 else (GGUF_DEFAULT_ALIGNMENT - rem))

    pad = (GGUF_DEFAULT_ALIGNMENT - (len(header) % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
    header.extend(b"\x00" * pad)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        for _name, data, _qtype in prepared:
            raw = data.tobytes()
            f.write(raw)
            rem = len(raw) % GGUF_DEFAULT_ALIGNMENT
            if rem:
                f.write(b"\x00" * (GGUF_DEFAULT_ALIGNMENT - rem))
    return len(prepared)


def convert_onnx_to_gguf(onnx_path: Path, out_path: Path, outtype: str = "f16") -> int:
    inits, nodes = load_onnx_graph(onnx_path)
    tensors = extract_kokoro_tensors(inits, nodes)
    return write_kokoro_gguf(out_path, tensors, outtype=outtype)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert KittenTTS Nano ONNX to CrispASR kokoro GGUF.")
    ap.add_argument("--input", required=True, type=Path, help="Path to kitten_tts_nano_v0_8.onnx")
    ap.add_argument("--output", required=True, type=Path, help="Output GGUF file path")
    ap.add_argument("--outtype", choices=["f16", "f32"], default="f16")
    args = ap.parse_args(argv)

    n = convert_onnx_to_gguf(args.input, args.output, args.outtype)
    print(f"Wrote {args.output} ({n} tensors, outtype={args.outtype}, license={PINNED_LICENSE})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
