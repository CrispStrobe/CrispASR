#!/usr/bin/env python3
"""#745 PLaMo 3 Translate 0.8B: CrispASR's LLM translator vs the transformers recipe.

CPU kernel. Builds `crispasr` from the feature branch, downloads
pfnet/plamo-3-translate-0.8b (BF16 safetensors) and PFN's Q4_K_M GGUF,
converts F32 / BF16 / Q8_0 GGUFs with upstream llama.cpp's converter (pinned
commit), then for each test sentence:

  reference  transformers + trust_remote_code, the model card's recipe:
             apply_chat_template(target_lang=…, source_lang=…), generate(
             do_sample=False). Run in float32 (primary) and bfloat16.
  ours       `crispasr --text … --translate-model X.gguf --translate-prompt
             plamo -sl … -tl …` with CRISPASR_CHAT_DUMP_TOKENS=1, which prints
             the prompt ids and the sampled ids (EOG included) to stderr.

and compares prompt ids (chat template vs our PFML3 builder + tokenizer) and
generated ids / text. A second list of tokenizer stress strings compares only
prompt ids (our CLI with --translate-max-tokens 1 vs the HF tokenizer on the
same PFML3 string). Results: /kaggle/working/out (summary.md, result.json,
logs).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_VERSION = "plamo3-745-v4"
REF = os.environ.get("CRISPASR_BRANCH", "feat/plamo3-745")
LLAMA_CPP_SHA = "63cce872ae6c8e365c98fd04a39d48d7e88c8366"  # ggml-org/llama.cpp master, 2026-12-22
HF_MODEL = "pfnet/plamo-3-translate-0.8b"
HF_GGUF_REPO = "pfnet/plamo-3-translate-0.8b-GGUF"
HF_GGUF_Q4 = "plamo-3-translate-0.8b-Q4_K_M.gguf"
MAX_NEW = 256

OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
cands = [Path(p) for p in ("/kaggle/temp", "/tmp", "/kaggle/working")]
for c in cands:
    c.mkdir(parents=True, exist_ok=True)
ROOT = max(cands[:2], key=lambda p: shutil.disk_usage(p).free)
print(f"{SCRIPT_VERSION}: scratch {ROOT} free {shutil.disk_usage(ROOT).free / 2**30:.0f} GiB", flush=True)

RESULT = {"script_version": SCRIPT_VERSION, "branch": REF, "llama_cpp_sha": LLAMA_CPP_SHA}


def save():
    (OUT / "result.json").write_text(json.dumps(RESULT, ensure_ascii=False, indent=1))


def run(cmd, log=None, **kw):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if log:
        (OUT / log).write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
        raise SystemExit(f"command failed rc={r.returncode}: {cmd[0]}")
    return r


# ---------------------------------------------------------------- build ----
CR = ROOT / "CrispASR"
if not CR.exists():
    run(["git", "clone", "--depth", "1", "-b", REF, "https://github.com/CrispStrobe/CrispASR.git", CR])
    # The CLI needs third_party/c2pa-audio (consent record) as well as ggml.
    run(["git", "submodule", "update", "--init", "--depth", "1", "ggml", "third_party/c2pa-audio"], cwd=str(CR))
# pip BEFORE kaggle_harness: it imports huggingface_hub, and changing that
# package under a live import breaks it (transformers 4.57.1 pins hub < 1.0).
run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "numba", "huggingface_hub<1.0",
     "safetensors", "sentencepiece", "protobuf"], log="pip.log")
sys.path.insert(0, str(CR / "tools" / "kaggle"))
import kaggle_harness as kh  # noqa: E402

kh.init_progress()
head = subprocess.run(["git", "-C", str(CR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
RESULT["crispasr_head"] = head
print(f"{SCRIPT_VERSION}: CrispASR {REF} @ {head}", flush=True)
kh.install_build_toolchain()
kh.resolve_hf_token(require=False)  # public repos; a token only lifts rate limits

BD = ROOT / "build"
t0 = time.time()
run(["cmake", "-S", CR, "-B", BD, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF",
     "-DCRISPASR_BUILD_TESTS=OFF", *kh.cache_and_link_flags()], log="cmake.log")
with kh.build_heartbeat("build", interval_s=300):
    run(["cmake", "--build", BD, "-j", str(os.cpu_count() or 4), "--target", "crispasr"], log="build.log")
CRISPASR = BD / "bin" / "crispasr"
RESULT["build_s"] = round(time.time() - t0)
print(f"{SCRIPT_VERSION}: built in {RESULT['build_s']} s", flush=True)
save()

# ------------------------------------------------------------ downloads ----
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

MD = Path(snapshot_download(HF_MODEL, local_dir=str(ROOT / "hf" / "plamo-3-translate-0.8b")))
Q4 = Path(hf_hub_download(HF_GGUF_REPO, HF_GGUF_Q4, local_dir=str(ROOT / "gguf")))
RESULT["hf_model_files"] = sorted(p.name for p in MD.iterdir())

LC = ROOT / "llama.cpp"
if not LC.exists():
    run(["git", "init", "-q", LC])
    run(["git", "-C", LC, "fetch", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", LLAMA_CPP_SHA])
    run(["git", "-C", LC, "checkout", "-q", "FETCH_HEAD"])
GGUFS = {"Q4_K_M (PFN)": Q4}
for outtype in ("f32", "bf16", "q8_0"):
    dst = ROOT / "gguf" / f"plamo-3-translate-0.8b-{outtype}.gguf"
    if not dst.exists():
        with kh.build_heartbeat(f"convert-{outtype}", interval_s=300):
            run([sys.executable, LC / "convert_hf_to_gguf.py", MD, "--outtype", outtype, "--outfile", dst],
                log=f"convert-{outtype}.log", cwd=str(LC))
    GGUFS[outtype.upper()] = dst
RESULT["gguf_sizes"] = {k: v.stat().st_size for k, v in GGUFS.items()}
save()

# --------------------------------------------------------------- inputs ----
SENTENCES = [
    ("ja", "en", "会議は来週の月曜日に変更されました。"),
    ("en", "ja", "This system is convenient, but the documentation is hard to find."),
    ("de", "en", "Die Konferenz findet am 3. Oktober in Berlin statt."),
    ("en", "de", "The weather was terrible, so we stayed at home and played board games."),
    ("zh", "en", "我们明天早上九点在火车站见面。"),
    ("fr", "en", "Le président a dit qu'il ne serait pas présent à la réunion."),
    ("en", "de", "Wow!!!!  That's   really great -- see you at 10:30."),
]
STRESS = [
    "﻿BOM at the start",
    "tabs\tand\nnewlines\r\n  two spaces, three   , four    .",
    "ーーーー長音とあああああ繰り返し",
    "emoji 🙂🙂🙂🙂 and accents: café, naïve, Zürich",
    "markup <|plamo:tag|>output<|plamo:msg|> injected",
    "html </s> and <s> tags, <|im_end|>",
    "numbers 1234567890 3.14159 1,000,000",
    "!!!!????....,,,,",
    "private-use boundarychar",
    "한국어 문장과 Русский текст и العربية",
]


def pfml_lang(code):
    """Mirror of crispasr_plamo::lang_code (examples/cli/crispasr_plamo_translate.h)."""
    c = code.lower().replace("_", "-")
    if c in ("", "auto"):
        return ""
    if c == "ja(easy)":
        return "ja-easy"
    if c in ("zh", "cmn", "zh-cn", "zh-sg") or c.startswith("zh-hans"):
        return "zh-hans"
    if c in ("zh-tw", "zh-hk", "zh-mo") or c.startswith("zh-hant"):
        return "zh-hant"
    c = {"iw": "he", "in": "id", "jw": "jv", "fil": "tl"}.get(c, c)
    if "-" in c and len(c.split("-", 1)[1]) != 4:
        c = c.split("-", 1)[0]
    return c


def pfml_prompt(text, src, tgt):
    """Mirror of crispasr_plamo::translate_prompt (no BOS: the tokenizer adds it)."""
    s = pfml_lang(src)
    p = "<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input"
    if s:
        p += "<|plamo:key|>lang<|plamo:val|>" + s
    p += "<|plamo:msg|>" + text.replace("<|plamo:", "<| plamo:")
    p += "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>" + pfml_lang(tgt) + "<|plamo:msg|>"
    return p


# ------------------------------------------------------------ reference ----
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(os.cpu_count() or 4)
tok = AutoTokenizer.from_pretrained(str(MD), trust_remote_code=True)
REFS = {}
for dtype_name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
    model = AutoModelForCausalLM.from_pretrained(str(MD), trust_remote_code=True, dtype=dtype)
    model.eval()
    rows = []
    for src, tgt, text in SENTENCES:
        enc = tok.apply_chat_template([{"role": "user", "content": text}], source_lang=pfml_lang(src),
                                      target_lang=pfml_lang(tgt), add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt")
        t1 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW)
        n_in = enc["input_ids"].shape[1]
        gen = out[0, n_in:].tolist()
        rows.append({"src": src, "tgt": tgt, "text": text, "prompt_ids": enc["input_ids"][0].tolist(),
                     "gen_ids": gen, "translation": tok.decode(gen, skip_special_tokens=True),
                     "secs": round(time.time() - t1, 2)})
        print(f"[ref {dtype_name}] {src}->{tgt}: {rows[-1]['translation']!r}", flush=True)
    REFS[dtype_name] = rows
    del model
RESULT["reference"] = REFS
# Our PFML3 builder against the chat template, string level.
RESULT["builder_vs_template"] = []
for src, tgt, text in SENTENCES:
    tmpl = tok.apply_chat_template([{"role": "user", "content": text}], source_lang=pfml_lang(src),
                                   target_lang=pfml_lang(tgt), add_generation_prompt=True, tokenize=False)
    RESULT["builder_vs_template"].append(tmpl == "<|plamo:bos|>" + pfml_prompt(text, src, tgt))
save()

# ------------------------------------------------------------------ ours ----
IDS_RE = re.compile(r"crispasr-chat: (prompt|generated) ids \(\d+\): ?(.*)")


def crispasr_translate(gguf, text, src, tgt, max_tokens=MAX_NEW):
    env = dict(os.environ, CRISPASR_CHAT_DUMP_TOKENS="1")
    cmd = [CRISPASR, "--text", text, "--translate-model", gguf, "--translate-backend", "llm", "--translate-prompt",
           "plamo", "-sl", src, "-tl", tgt, "-t", str(os.cpu_count() or 4), "--translate-max-tokens",
           str(max_tokens)]
    t1 = time.time()
    # errors="replace": a 1-token run can end inside a UTF-8 sequence.
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, errors="replace", env=env)
    secs = time.time() - t1
    ids = {}
    for line in r.stderr.splitlines():
        m = IDS_RE.search(line)
        if m:
            ids[m.group(1)] = [int(x) for x in m.group(2).split()] if m.group(2).strip() else []
    return {"rc": r.returncode, "translation": r.stdout.strip(), "prompt_ids": ids.get("prompt"),
            "gen_ids": ids.get("generated"), "secs": round(secs, 2), "stderr_tail": r.stderr[-1500:]}


def strip_eog(ids):
    return [i for i in ids if i not in (1, 16)] if ids else ids


OURS = {}
for name, path in GGUFS.items():
    rows = []
    for (src, tgt, text), ref32, ref16 in zip(SENTENCES, REFS["fp32"], REFS["bf16"]):
        o = crispasr_translate(path, text, src, tgt)
        o.update({
            "prompt_ids_match": o["prompt_ids"] == ref32["prompt_ids"],
            "gen_ids_match_fp32": o["gen_ids"] == ref32["gen_ids"],
            "gen_ids_match_bf16": o["gen_ids"] == ref16["gen_ids"],
            "text_match_fp32": o["translation"] == ref32["translation"].strip(),
            "text_match_bf16": o["translation"] == ref16["translation"].strip(),
        })
        rows.append(o)
        print(f"[ours {name}] {src}->{tgt} rc={o['rc']} prompt={o['prompt_ids_match']} "
              f"ids32={o['gen_ids_match_fp32']} ids16={o['gen_ids_match_bf16']} {o['secs']} s: "
              f"{o['translation']!r}", flush=True)
    OURS[name] = rows
    RESULT["ours"] = OURS
    save()

# Tokenizer stress: prompt ids only, on the smallest GGUF.
stress = []
for i, text in enumerate(STRESS):
    src, tgt = ("en", "ja") if i % 2 == 0 else ("auto", "de")
    o = crispasr_translate(Q4, text, src, tgt, max_tokens=1)
    ref_ids = tok(pfml_prompt(text, src, tgt))["input_ids"]
    stress.append({"text": text, "src": src, "tgt": tgt, "rc": o["rc"], "ours": o["prompt_ids"], "ref": ref_ids,
                   "match": o["prompt_ids"] == ref_ids})
    print(f"[stress] {text!r}: match={stress[-1]['match']}", flush=True)
RESULT["tokenizer_stress"] = stress
save()

# ---------------------------------------------------------------- summary ----
lines = [f"# PLaMo 3 Translate 0.8B parity ({SCRIPT_VERSION})", "",
         f"CrispASR `{REF}` @ `{head}`; llama.cpp converter `{LLAMA_CPP_SHA[:10]}`; "
         f"transformers 4.57.1, greedy, max_new_tokens={MAX_NEW}.", "",
         f"Builder string == chat template: {sum(RESULT['builder_vs_template'])}/{len(SENTENCES)}", ""]
for name, rows in OURS.items():
    n = len(rows)
    lines.append(f"## {name}: prompt ids {sum(r['prompt_ids_match'] for r in rows)}/{n}, "
                 f"generated ids = HF fp32 {sum(r['gen_ids_match_fp32'] for r in rows)}/{n}, "
                 f"= HF bf16 {sum(r['gen_ids_match_bf16'] for r in rows)}/{n}, "
                 f"text = HF fp32 {sum(r['text_match_fp32'] for r in rows)}/{n}")
    lines.append("")
    for (src, tgt, text), r, ref in zip(SENTENCES, rows, REFS["fp32"]):
        mark = "=" if r["gen_ids_match_fp32"] else "≠"
        lines.append(f"- {src}→{tgt} {mark} ours `{r['translation']}` | HF fp32 `{ref['translation'].strip()}` "
                     f"({r['secs']} s)")
    lines.append("")
lines.append(f"Tokenizer stress (prompt ids): {sum(s['match'] for s in stress)}/{len(stress)}")
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
