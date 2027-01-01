"""Trace a full-context segment through the upstream TinyASR packed CPU model.

Set TINYASR_SOURCE to the pinned Rust checkout and TINYASR_LANGUAGE to the
pack code. Pass the uncompressed .tzf as --model-dir. No VAD segmentation,
streaming cache or text formatting is applied. The reference is the packed
model's own execution, including activation quantization in its integer GEMMs.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np


REVISION = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
_SOURCE_SHA256 = "f8fc3c2083f908afe3d3cf6bacf91655052c6c25eb1fb680d62bbf28ed8ee030"
DEFAULT_STAGES = [
    "raw_audio", "mel_spectrogram", "conv0", "conv1", "conv2", "convnext",
    "projection", "embed", "language_id", "encoder_input", "encoder_layers",
    "encoder_output", "generated_text",
]

# Each insertion is immediately after a complete upstream statement. Capture
# before give() returns an allocation to the pool or the next op mutates it.
_HOOKS = {
    "model.rs": [
        ("let feats = Fbank::new().frames(audio, 0, t);", 'capture("mel_spectrogram", &feats, t);'),
        ("let (x0, t, f) = conv3(feats, t, 80, 1, &self.c0, 1, 1, 1, 0);", 'capture("conv0", &x0, t);'),
        ("let (x1, t, f) = conv3(&x0, t, f, 8, &self.c1, 2, 2, 0, 0);", 'capture("conv1", &x1, t);'),
        ("let (rows, tc) = emb.convs(feats, t, 3);", 'capture("conv2", &rows[3*FW*C3..(3+tc)*FW*C3], tc);'),
        ("let x = emb.convnext(&rows, tc + 6);", 'capture("convnext", &x, tc);'),
        ("let mut y = self.out.apply(x, t);", 'capture("projection", &y, t);'),
        ("let lv = &self.lang_vec[lang];", 'capture("embed", &e, tc);'),
        ("let mut cur = x;", 'capture("encoder_input", &cur, t);'),
        ("give(orig);\n        give(w);", "capture_layer(x, t);"),
    ],
    "zapformer.rs": [
        ("let (x0, t0, f0) = conv3_swash::<1>(feats, t, 80, &self.c0, 1, 1, 1, 0);", 'capture("conv0", &x0, t0);'),
        ("let (x1, t1, f1) = conv3_swash::<16>(&x0, t0, f0, &self.c1, 2, 2, 0, 0);", 'capture("conv1", &x1, t1);'),
        ("let (rows, tc, _) = conv3_swash::<64>(&x1, t1, f1, &self.c2, 1, 2, 0, 3);",
         'capture("conv2", &rows[3*FW*C3..(3+tc)*FW*C3], tc);'),
        ("let mut out = self.out.apply(&z, tc);",
         'capture("convnext", &z, tc); crate::capture("projection", &out, tc);'),
        ("let d0 = self.d0;\n        e.chunks_exact_mut(d0).for_each(|r| add(r, lang_vec));",
         'capture("encoder_input", &e, tc);'),
        ("let (mut e, tc) = self.embed.forward(feats, t);", 'capture("embed", &e, tc);'),
        ("layer.forward(&mut src, t, dim, &basis_p, chunk_s, left_chunks);", "capture_layer(&src, t);"),
    ],
}


# The first downsampled Zapformer matrix is projected and scaled before
# entering the layer. Zipformer's first layer directly receives encoder_input.
# Residual checkpoints below observe the sum, not the isolated module output.
_LAYER0_HOOKS = {
    "model.rs": [
        ("let y = self.in_proj.apply(x, t);", 'first("qkp", &y, t);'),
        ("let p = self.pos.apply(pe, np);", 'first("pe", pe, np); crate::first("pos", &p, np);'),
        ("let w = self.attn.apply(x, t, key, left, masked, pe);",
         'first("input", &orig, t); crate::first("attention", &w, self.attn.heads);'),
        ("self.ff1.add_to(x, t);", 'first("ff1", x, t);'),
        ("self.nonlin.add_to(x, t, &w, tk, nl);", 'first("nonlin", x, t);'),
        ("self.sa1.add_to(x, t, &w, tk, v1);", 'first("sa1", x, t);'),
        ("self.conv1.add_to(x, t, c1);", 'first("conv1", x, t);'),
        ("self.ff2.add_to(x, t);", 'first("ff2", x, t);'),
        ("xo, &self.bypass_mid));", 'first("mid", x, t);'),
        ("self.sa2.add_to(x, t, &w, tk, v2);", 'first("sa2", x, t);'),
        ("self.conv2.add_to(x, t, c2);", 'first("conv2", x, t);'),
        ("self.ff3.add_to(x, t);", 'first("ff3", x, t);'),
    ],
    "zapformer.rs": [
        ("let basis = angular_freq_basis(t);", 'first("pe", &basis, 2*t-1);'),
        ("let src_orig = copy(src);", 'first("input", src, t);'),
        ("add(src, &f1);", 'first("ff1", src, t);'),
        ("self.in_norm.apply(&mut xq, dim);", 'first("qkp_input", &xq, t);'),
        ("let qkp = self.qkp_in_proj.apply(&xq, t);", 'first("qkp", &qkp, t);'),
        ("let rwb = gemm(&self.rel_w, h * pd, basis_p, None);", 'first("pos_t", &rwb, h*pd);'),
        ("let vg = self.vg_in_proj.apply(x_vg, t);", 'first("vg", &vg, t);'),
        ("let oh = gemm_attn_wv(&scores, t, t, &v_all, vd, vdim, hi * vd);",
         'first(&format!("head_{hi}"), &scores, t);'),
        ("add(src, &sa);", 'first("sa1", src, t);'),
        ("add(src, &cv);", 'first("conv1", src, t);'),
        ("add(src, &f2);", 'first("ff2", src, t);'),
        ("self.norm.apply(src, dim);", 'first("norm", src, t);'),
    ],
}


def _expanded_prefixes(frontend: str, layer0: str, encoder: str) -> list[str]:
    """The encoder-wide control keeps the packed frontend and language input fixed."""
    if encoder == "f32" and (frontend != "packed" or layer0 != "packed"):
        raise ValueError("TINYASR_REFERENCE_ENCODER=f32 requires default frontend and layer0 controls")
    prefixes = []
    for mode, option, prefix in [
        (frontend, "FRONTEND", "encoder_embed."),
        (layer0, "LAYER0", "encoder.encoders.0.layers.0."),
        (encoder, "ENCODER", "encoder."),
    ]:
        if mode == "f32":
            prefixes.append(prefix)
        elif mode != "packed":
            raise ValueError(f"TINYASR_REFERENCE_{option} must be packed or f32")
    return prefixes


def copy_pinned_source(source: Path, work: Path) -> None:
    """Hash and compile exactly the same bytes, even for an exported source tree."""
    digest = hashlib.sha256()
    for path in sorted((source / "src").rglob("*.rs")):
        relative = path.relative_to(source)
        data = path.read_bytes()
        digest.update(relative.as_posix().encode() + b"\0" + data + b"\0")
        target = work / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if digest.hexdigest() != _SOURCE_SHA256:
        raise ValueError(f"TINYASR_SOURCE must contain the unmodified src/ tree at {REVISION}")


def prepare_source(source: Path, work: Path, frontend: str = "packed", *,
                   layer0: bool = False, layer0_precision: str = "packed",
                   encoder: str = "packed") -> Path:
    copy_pinned_source(source, work)
    for name, hooks in _HOOKS.items():
        path = work / "src" / name
        code = path.read_text(encoding="utf-8")
        if layer0:
            hooks = hooks + _LAYER0_HOOKS[name]
        for after, hook in hooks:
            if code.count(after) != 1:
                raise ValueError(f"{name}: ambiguous or missing hook for {hook}")
            code = code.replace(after, f"{after}\n        crate::{hook}")
        path.write_text(code, encoding="utf-8")
    conditions = [f'k.starts_with("{p}")' for p in _expanded_prefixes(frontend, layer0_precision, encoder)]
    if conditions:
        path = work / "src/model.rs"
        code = path.read_text(encoding="utf-8")
        anchor = "Ok((dims, data))"
        if code.count(anchor) != 1:
            raise ValueError("ambiguous or missing dequantization hook")
        hook = """let data = if %s {
            Data::F32(data.f32(&dims))
        } else { data };
        """ % " || ".join(conditions)
        path.write_text(code.replace(anchor, hook + anchor), encoding="utf-8")
    main = work / "src/lib.rs"
    with main.open("ab") as out:
        out.write(b"\n" + Path(__file__).with_name("tinyasr_trace.rs").read_bytes())
    return main


def read_trace(work: Path, audio: np.ndarray, stages: set[str]) -> dict:
    traces = {}
    for path in work.glob("*.bin"):
        name = path.stem
        with path.open("rb") as f:
            rows = int.from_bytes(f.read(8), "little")
            data = np.fromfile(f, dtype="<f4")
        if not rows or not data.size or data.size % rows or not np.isfinite(data).all():
            raise ValueError(f"invalid capture {name}")
        x = data.reshape(rows, -1)
        if name in {"conv0", "conv1", "conv2"}:
            # Rust (time, freq, channel) -> ggml ne=(freq, time, channel).
            freq = {"conv0": 80, "conv1": 39, "conv2": 19}[name]
            x = x.reshape(rows, freq, -1).transpose(2, 0, 1).copy()
        elif name == "convnext":
            x = x.reshape(rows, 19, 128)
        elif name == "language_id":
            x = x.reshape(1)
        traces[name] = x
    if "l0_pos_t" in traces:
        # Zapformer computes each head separately. Preserve head order even
        # when the runtime schedules the heads on different threads.
        traces["l0_pos"] = traces.pop("l0_pos_t").T.copy()
        heads = sum(name.startswith("l0_head_") for name in traces)
        if not heads or any(f"l0_head_{i}" not in traces for i in range(heads)):
            raise ValueError("missing Zapformer attention head")
        traces["l0_attention"] = np.stack([traces.pop(f"l0_head_{i}") for i in range(heads)])
    elif "l0_attention" in traces:
        t = traces["l0_input"].shape[0]
        scores = traces["l0_attention"]
        traces["l0_attention"] = scores.reshape(scores.shape[0], t, t)
    traces["raw_audio"] = audio.copy()
    names = set(stages)
    if "layer0" in names:
        names.remove("layer0")
        names.update({"encoder_input", "encoder_layer_0", "language_id", "generated_text",
                      "l0_input", "l0_qkp", "l0_pe",
                      "l0_pos", "l0_attention", "l0_ff1", "l0_sa1"})
        names.update(k for k in traces if k.startswith("l0_"))
    if "encoder_layers" in names:
        names.remove("encoder_layers")
        names.add("encoder_layer_0")
        names.update(k for k in traces if k.startswith("encoder_layer_"))
    if "generated_text" in names:
        traces["generated_text"] = (work / "transcript.txt").read_text(encoding="utf-8")
    missing = names - traces.keys()
    if missing:
        raise ValueError(f"missing TinyASR stages: {sorted(missing)}")
    return {k: traces[k] for k in sorted(names)}


def dump(model_dir: Path, audio: np.ndarray, stages: set[str], **_kwargs) -> dict:
    source = Path(os.environ["TINYASR_SOURCE"])
    lang = os.environ["TINYASR_LANGUAGE"]
    frontend = os.environ.get("TINYASR_REFERENCE_FRONTEND", "packed")
    precision = os.environ.get("TINYASR_REFERENCE_LAYER0", "packed")
    encoder = os.environ.get("TINYASR_REFERENCE_ENCODER", "packed")
    layer0 = "layer0" in stages or any(k.startswith("l0_") for k in stages)
    with tempfile.TemporaryDirectory(prefix="tinyasr-") as directory:
        work = Path(directory).resolve()
        main = prepare_source(source, work, frontend, layer0=layer0, layer0_precision=precision, encoder=encoder)
        binary = work / ("trace.exe" if os.name == "nt" else "trace")
        subprocess.run([os.environ.get("RUSTC", "rustc"), "--edition=2024", "--cfg", 'feature="std"', "-O",
                        *shlex.split(os.environ.get("RUSTFLAGS", "")), str(main), "-o", str(binary)], check=True)
        audio.astype("<f4").tofile(work / "pcm.f32")
        args = [str(binary), str(model_dir.resolve()), lang]
        if stages.isdisjoint({"generated_text", "layer0"}):
            args.append("--encoder-only")
        subprocess.run(args, cwd=work, check=True)
        result = read_trace(work, audio, stages)
    digest = hashlib.sha256()
    with model_dir.open("rb") as pack:
        for chunk in iter(lambda: pack.read(1024 * 1024), b""):
            digest.update(chunk)
    result["tinyasr_source_sha256"] = digest.hexdigest()
    result["tinyasr_frontend"] = frontend
    if encoder == "f32":
        result["tinyasr_encoder"] = encoder
    if layer0 or precision != "packed":
        result["tinyasr_layer0"] = "f32" if encoder == "f32" else precision
    result["tinyasr_revision"] = REVISION
    result["tinyasr_language"] = lang
    return result
