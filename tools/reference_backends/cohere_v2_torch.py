"""Independent PyTorch reference for Cohere Transcribe 2 (`cohere_asr_v2`).

Written from the checkpoint (config.json, processor_config.json, tensor names
and shapes) without the upstream Transformers code, so it can be run on the
real weights without executing third-party code. It is validated against the
`parity/samples.json` transcripts that ship with the checkpoint, and is the
stage-dump source for the C++ port.

Validated (Nano, 28 clips x 2 modes, fp32, no dither) before the valid-length
fix below: 51/56 transcripts identical to the checkpoint's transformers outputs,
the rest single punctuation near-ties. With the feature extractor's valid length
(n // hop frames, see log_mel) the C++ port matches 55/56, and the last one
matches Cohere's NeMo output (Cohere's two implementations differ there). Teacher-forced on 6 languages: mean
-0.031 nats/token, argmax != reference on 2/234 tokens. Variants ruled out by
likelihood: subsampling ReLU, x64 / /64 residual stream, decoder embedding
scale, interleaved RoPE, attention scale 1 or 1/d, BN eps 1e-3, reflect pad.

Not covered yet: the auxiliary CTC head (`aux_ctc.heads.8`) reads the FINAL
encoder output (not layer 8) with blank = 8834, but its 14965 classes are a
separate vocabulary that isn't in the checkpoint repo; the word boundary head
depends on that alignment. Both need the upstream processor code.

Usage:
    python tools/reference_backends/cohere_v2_torch.py MODEL_DIR [--samples N] [--variant NAME]
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


class Weights:
    def __init__(self, path):
        self.f = safe_open(path, framework="pt")
        self.meta = self.f.metadata() or {}

    def __call__(self, k):
        return self.f.get_tensor(k).float()

    def has(self, k):
        return k in self.f.keys()


def rms_norm(x, w, eps):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_cos_sin(T, dim, theta, offset=0):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    pos = torch.arange(offset, offset + T, dtype=torch.float64)
    f = torch.outer(pos, inv)
    emb = torch.cat([f, f], -1)
    return emb.cos().float(), emb.sin().float()


def apply_rope(x, cos, sin):  # x: [H, T, D], NEOX / rotate_half convention
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos + rot * sin


# ---------------------------------------------------------------------------
# Front end (same as Cohere Transcribe 03-2026 / NeMo FilterbankFeatures)
# ---------------------------------------------------------------------------


def slaney_fb(sr, n_fft, n_mels):  # [n_mels, n_freqs], as transformers.audio_utils.mel_filter_bank
    step = np.log(6.4) / 27
    mels = np.linspace(0.0, 15 + np.log(sr / 2 / 1000) / step, n_mels + 2)
    hz = np.where(mels >= 15, 1000 * np.exp(step * (mels - 15)), mels * 200 / 3)
    f, d = np.linspace(0, sr / 2, n_fft // 2 + 1), np.diff(hz)
    up, down = (f - hz[:-2, None]) / d[:-1, None], (hz[2:, None] - f) / d[1:, None]
    return torch.from_numpy((np.maximum(0, np.minimum(up, down)) * (2 / (hz[2:] - hz[:-2]))[:, None]).astype(np.float32))


def log_mel(audio, W, fe):
    x = torch.from_numpy(audio.astype(np.float32))
    n = x.shape[0]
    x = torch.cat([x[:1], x[1:] - fe["preemphasis"] * x[:-1]])
    n_fft, hop, wl = fe["n_fft"], fe["hop_length"], fe["win_length"]
    # Computed, as transformers does: the checkpoint's window and filterbank are rounded to bf16.
    win = torch.hann_window(wl, periodic=False)
    pad = (n_fft - wl) // 2
    window = F.pad(win, (pad, n_fft - wl - pad))
    spec = torch.stft(x, n_fft, hop_length=hop, win_length=n_fft, window=window, center=True,
                      pad_mode="constant", return_complex=True)
    power = spec.abs().pow(2)  # [n_freqs, T]
    fb = slaney_fb(fe.get("sampling_rate", 16000), n_fft, fe.get("feature_size", 128))
    mel = torch.log(fb @ power + 2.0 ** -24)
    # n // hop + 1 STFT frames, of which the feature extractor treats n // hop as valid
    # (attention mask, normalization statistics); the masked last frame acts as padding.
    T = n // hop
    mel = mel[:, :T]
    mean = mel.mean(1, keepdim=True)
    std = mel.std(1, keepdim=True) + 1e-5
    return (mel - mean) / std  # [n_mels, T]


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


def pre_encode(mel, W, act):
    x = mel.t()[None, None]  # [1, 1, T, F]
    p = "encoder.pre_encode.conv"
    x = act(F.conv2d(x, W(f"{p}.0.weight"), W(f"{p}.0.bias"), stride=2, padding=1))
    x = F.conv2d(x, W(f"{p}.2.weight"), W(f"{p}.2.bias"), stride=2, padding=1, groups=x.shape[1])
    x = act(F.conv2d(x, W(f"{p}.3.weight"), W(f"{p}.3.bias")))
    x = F.conv2d(x, W(f"{p}.5.weight"), W(f"{p}.5.bias"), stride=2, padding=1, groups=x.shape[1])
    x = act(F.conv2d(x, W(f"{p}.6.weight"), W(f"{p}.6.bias")))
    b, c, t, f = x.shape
    x = x.transpose(1, 2).reshape(t, c * f)
    return F.linear(x, W("encoder.pre_encode.out.weight"), W("encoder.pre_encode.out.bias"))


def swiglu(x, W, p, bias):
    g = F.linear(x, W(f"{p}.gate_proj.weight"), W(f"{p}.gate_proj.bias") if bias else None)
    u = F.linear(x, W(f"{p}.up_proj.weight"), W(f"{p}.up_proj.bias") if bias else None)
    return F.linear(F.silu(g) * u, W(f"{p}.down_proj.weight"), W(f"{p}.down_proj.bias") if bias else None)


def encoder(x, W, ec, hooks=None, bn_eps=1e-5, cap=None):
    """cap(name, tensor), if given, receives layer-0 sub-stages L0_ff1/L0_attn/L0_conv/L0_ff2."""
    cap = cap or (lambda name, t: None)
    eps, H = ec["rms_norm_eps"], ec["num_attention_heads"]
    T, d = x.shape
    hd = d // H
    cos, sin = rope_cos_sin(T, hd, ec["rope_parameters"]["rope_theta"])
    rs = ec["feed_forward_residual_scale"]
    k = ec["conv_kernel_size"]
    for i in range(ec["num_hidden_layers"]):
        p = f"encoder.layers.{i}"
        x = x + rs * swiglu(rms_norm(x, W(f"{p}.norm_feed_forward1.weight"), eps), W, f"{p}.feed_forward1", True)
        if i == 0:
            cap("L0_ff1", x)

        h = rms_norm(x, W(f"{p}.norm_self_att.weight"), eps)
        q = F.linear(h, W(f"{p}.self_attn.linear_q.weight")).view(T, H, hd).transpose(0, 1)
        kk = F.linear(h, W(f"{p}.self_attn.linear_k.weight")).view(T, H, hd).transpose(0, 1)
        v = F.linear(h, W(f"{p}.self_attn.linear_v.weight")).view(T, H, hd).transpose(0, 1)
        q = rms_norm(q, W(f"{p}.self_attn.q_norm.weight"), eps)
        kk = rms_norm(kk, W(f"{p}.self_attn.k_norm.weight"), eps)
        q, kk = apply_rope(q, cos, sin), apply_rope(kk, cos, sin)
        a = F.scaled_dot_product_attention(q[None], kk[None], v[None])[0]
        a = a.transpose(0, 1).reshape(T, d)
        x = x + F.linear(a, W(f"{p}.self_attn.linear_out.weight"), W(f"{p}.self_attn.linear_out.bias"))
        if i == 0:
            cap("L0_attn", x)

        h = rms_norm(x, W(f"{p}.norm_conv.weight"), eps).t()[None]  # [1, d, T]
        h = F.conv1d(h, W(f"{p}.conv.pointwise_conv1.weight"), W(f"{p}.conv.pointwise_conv1.bias"))
        h = F.glu(h, dim=1)
        h = F.conv1d(h, W(f"{p}.conv.depthwise_conv.weight"), W(f"{p}.conv.depthwise_conv.bias"),
                     padding=(k - 1) // 2, groups=d)
        h = F.batch_norm(h, W(f"{p}.conv.batch_norm.running_mean"), W(f"{p}.conv.batch_norm.running_var"),
                         W(f"{p}.conv.batch_norm.weight"), W(f"{p}.conv.batch_norm.bias"), False, 0.0, bn_eps)
        h = F.silu(h)
        h = F.conv1d(h, W(f"{p}.conv.pointwise_conv2.weight"), W(f"{p}.conv.pointwise_conv2.bias"))
        x = x + h[0].t()
        if i == 0:
            cap("L0_conv", x)

        x = x + rs * swiglu(rms_norm(x, W(f"{p}.norm_feed_forward2.weight"), eps), W, f"{p}.feed_forward2", True)
        if i == 0:
            cap("L0_ff2", x)
        if hooks is not None:
            hooks[i] = x
    return rms_norm(x, W("encoder.final_norm.weight"), eps)


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------


class Decoder:
    def __init__(self, W, dc, mem, emb_scale=1.0):
        self.W, self.dc, self.emb_scale = W, dc, emb_scale
        self.dp = "transf_decoder._decoder"
        self.H, self.KV, self.hd = dc["num_attention_heads"], dc["num_key_value_heads"], dc["head_dim"]
        self.eps = dc["rms_norm_eps"]
        mem = F.linear(mem, W(f"{self.dp}.encoder_bridge.weight"))
        self.bridged = mem
        self.cross = []
        for i in range(dc["num_hidden_layers"]):
            p = f"{self.dp}.layers.{i}.cross_attention"
            k = F.linear(mem, W(f"{p}.k_proj.weight")).view(-1, self.H, self.hd).transpose(0, 1)
            v = F.linear(mem, W(f"{p}.v_proj.weight")).view(-1, self.H, self.hd).transpose(0, 1)
            self.cross.append((rms_norm(k, W(f"{p}.k_norm.weight"), self.eps), v))
        self.kv = [None] * dc["num_hidden_layers"]
        self.pos = 0
        self.emb = W(f"{self.dp}.embedding.token_embedding.weight")

    def step(self, ids):
        W, H, KV, hd, eps = self.W, self.H, self.KV, self.hd, self.eps
        T = len(ids)
        x = self.emb[torch.tensor(ids)] * self.emb_scale
        cos, sin = rope_cos_sin(T, hd, self.dc["rope_parameters"]["rope_theta"], self.pos)
        for i in range(self.dc["num_hidden_layers"]):
            p = f"{self.dp}.layers.{i}"
            h = rms_norm(x, W(f"{p}.self_norm.weight"), eps)
            sa = f"{p}.self_attention"
            q = F.linear(h, W(f"{sa}.q_proj.weight")).view(T, H, hd).transpose(0, 1)
            k = F.linear(h, W(f"{sa}.k_proj.weight")).view(T, KV, hd).transpose(0, 1)
            v = F.linear(h, W(f"{sa}.v_proj.weight")).view(T, KV, hd).transpose(0, 1)
            q = apply_rope(rms_norm(q, W(f"{sa}.q_norm.weight"), eps), cos, sin)
            k = apply_rope(rms_norm(k, W(f"{sa}.k_norm.weight"), eps), cos, sin)
            if self.kv[i] is not None:
                k = torch.cat([self.kv[i][0], k], 1)
                v = torch.cat([self.kv[i][1], v], 1)
            self.kv[i] = (k, v)
            kr, vr = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
            L = kr.shape[1]
            mask = torch.ones(T, L, dtype=torch.bool).tril(L - T)
            a = F.scaled_dot_product_attention(q[None], kr[None], vr[None], attn_mask=mask)[0]
            x = x + F.linear(a.transpose(0, 1).reshape(T, H * hd), W(f"{sa}.o_proj.weight"))

            h = rms_norm(x, W(f"{p}.cross_norm.weight"), eps)
            ca = f"{p}.cross_attention"
            q = F.linear(h, W(f"{ca}.q_proj.weight")).view(T, H, hd).transpose(0, 1)
            q = rms_norm(q, W(f"{ca}.q_norm.weight"), eps)
            ck, cv = self.cross[i]
            a = F.scaled_dot_product_attention(q[None], ck[None], cv[None])[0]
            x = x + F.linear(a.transpose(0, 1).reshape(T, H * hd), W(f"{ca}.o_proj.weight"))

            x = x + swiglu(rms_norm(x, W(f"{p}.ffn_norm.weight"), eps), W, f"{p}.ffn", False)
        self.pos += T
        x = rms_norm(x, W(f"{self.dp}.final_norm.weight"), eps)
        return x[-1] @ self.emb.t()


def greedy(dec, prompt, eos, max_len, logits_out=None):
    out = []
    logits = dec.step(prompt)
    while len(prompt) + len(out) < max_len:
        if logits_out is not None:
            logits_out.append(logits)
        t = int(logits.argmax())
        if t == eos:
            break
        out.append(t)
        logits = dec.step([t])
    return out


def detok(ids, tokens):
    s = "".join(tokens[i] for i in ids if not tokens[i].startswith("<|"))
    # byte fallback
    out, i = bytearray(), 0
    while i < len(s):
        if s.startswith("<0x", i) and s[i + 5 : i + 6] == ">":
            out.append(int(s[i + 3 : i + 5], 16))
            i += 6
        else:
            out += s[i].encode()
            i += 1
    return out.decode("utf-8", "replace").replace("▁", " ").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--samples", default="en_us-1671")
    ap.add_argument("--modes", default="verbatim")
    ap.add_argument("--emb-scale", default="1")
    ap.add_argument("--subsampling-act", default=None)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(int(os.environ.get("THREADS", "2")))

    md = args.model_dir
    cfg = json.load(open(os.path.join(md, "config.json")))
    proc = json.load(open(os.path.join(md, "processor_config.json")))
    tok = json.load(open(os.path.join(md, "tokenizer.json")))
    tokens = {i: p for p, i in tok["model"]["vocab"].items()}
    for a in tok["added_tokens"]:
        tokens[a["id"]] = a["content"]
    par = json.load(open(os.path.join(md, "parity", "samples.json")))
    W = Weights(os.path.join(md, "model.safetensors"))
    ec, dc = cfg["encoder_config"], cfg["decoder_config"]
    act = {"silu": F.silu, "relu": F.relu}[args.subsampling_act or ec["subsampling_act"]]
    import soundfile as sf

    n_ok = n_all = 0
    for s in par["samples"]:
        if args.samples != "all" and not any(x in s["sample_id"] for x in args.samples.split(",")):
            continue
        audio, sr = sf.read(os.path.join(md, "parity", s["audio"]), dtype="float32")
        assert sr == 16000
        mel = log_mel(audio, W, proc["feature_extractor"])
        enc = encoder(pre_encode(mel, W, act), W, ec)
        for mode in args.modes.split(","):
            o = s["outputs"][mode]
            dec = Decoder(W, dc, enc, emb_scale=eval(args.emb_scale, {"math": math, "d": dc["hidden_size"]}))
            ids = greedy(dec, o["decoder_prompt_ids"], dc["eos_token_id"], 512)
            text = detok(ids, tokens)
            ok = text == o["transcript"]
            n_ok += ok
            n_all += 1
            print(f"[{'OK ' if ok else 'BAD'}] {s['sample_id']} {mode}\n   ours: {text}\n   ref : {o['transcript']}", flush=True)
    print(f"{n_ok}/{n_all} exact")


if __name__ == "__main__":
    main()
