#!/usr/bin/env python3
"""#745 follow-up: PLaMo 3 Translate context / glossary / style, CrispASR vs transformers.

CPU kernel. Builds `crispasr` from the feature branch, downloads
pfnet/plamo-3-translate-0.8b (BF16 safetensors) and PFN's Q4_K_M GGUF,
converts BF16 / Q8_0 GGUFs with upstream llama.cpp's converter (pinned
commit), then for each case:

  reference  transformers + trust_remote_code, the model card's recipe:
             apply_chat_template(target_lang=…, source_lang=…, context=…,
             glossary=[{source, target}], form=…), generate(do_sample=False),
             in float32 and bfloat16.
  ours       `crispasr --text … --translate-model X.gguf -sl … -tl …
             [--translate-context TEXT|@FILE] [--translate-glossary FILE]
             [--translate-style plain|polite]` with CRISPASR_CHAT_DUMP_TOKENS=1
             (prompt ids and sampled ids, EOG included, on stderr).

Each option case has a no-option baseline with the same text, so the table
shows whether the option changed the translation on both sides. Also
records apply_chat_template(tokenize=False) for the strings pinned in
tests/test-plamo-translate-prompt.cpp, so they can be checked against the
real tokenizer's template path. Results: /kaggle/working/out.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_VERSION = "plamo3-options-745-v1"
REF = os.environ.get("CRISPASR_BRANCH", "feat/plamo-ctx-745")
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
    run(["git", "submodule", "update", "--init", "--depth", "1", "ggml", "third_party/c2pa-audio"], cwd=str(CR))
# pip BEFORE kaggle_harness (it imports huggingface_hub; transformers 4.57.1 pins hub < 1.0).
run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "numba", "huggingface_hub<1.0",
     "safetensors", "sentencepiece", "protobuf"], log="pip.log")
sys.path.insert(0, str(CR / "tools" / "kaggle"))
import kaggle_harness as kh  # noqa: E402

kh.init_progress()
head = subprocess.run(["git", "-C", str(CR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
RESULT["crispasr_head"] = head
print(f"{SCRIPT_VERSION}: CrispASR {REF} @ {head}", flush=True)
kh.install_build_toolchain()
kh.resolve_hf_token(require=False)

BD = ROOT / "build"
t0 = time.time()
run(["cmake", "-S", CR, "-B", BD, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF",
     "-DCRISPASR_BUILD_TESTS=OFF", *kh.cache_and_link_flags()], log="cmake.log")
with kh.build_heartbeat("build", interval_s=300):
    run(["cmake", "--build", BD, "-j", str(os.cpu_count() or 4), "--target", "crispasr"], log="build.log")
CRISPASR = BD / "bin" / "crispasr"
RESULT["build_s"] = round(time.time() - t0)
save()

# ------------------------------------------------------------ downloads ----
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

MD = Path(snapshot_download(HF_MODEL, local_dir=str(ROOT / "hf" / "plamo-3-translate-0.8b")))
Q4 = Path(hf_hub_download(HF_GGUF_REPO, HF_GGUF_Q4, local_dir=str(ROOT / "gguf")))
RESULT["chat_template_sha256"] = __import__("hashlib").sha256((MD / "chat_template.jinja").read_bytes()).hexdigest()

LC = ROOT / "llama.cpp"
if not LC.exists():
    run(["git", "init", "-q", LC])
    run(["git", "-C", LC, "fetch", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", LLAMA_CPP_SHA])
    run(["git", "-C", LC, "checkout", "-q", "FETCH_HEAD"])
GGUFS = {}
for outtype in ("bf16", "q8_0"):
    dst = ROOT / "gguf" / f"plamo-3-translate-0.8b-{outtype}.gguf"
    if not dst.exists():
        with kh.build_heartbeat(f"convert-{outtype}", interval_s=300):
            run([sys.executable, LC / "convert_hf_to_gguf.py", MD, "--outtype", outtype, "--outfile", dst],
                log=f"convert-{outtype}.log", cwd=str(LC))
    GGUFS[outtype.upper()] = dst
GGUFS["Q4_K_M (PFN)"] = Q4
save()

# ---------------------------------------------------------------- cases ----
OPT = ROOT / "opts"
OPT.mkdir(exist_ok=True)
# Glossary files in both documented line formats, with a BOM, CRLF, comments.
(OPT / "owner.tsv").write_bytes("﻿# term<TAB>translation\r\nオーナー\tassignee\r\n\r\n".encode("utf-8"))
(OPT / "card.txt").write_text("# card example\n管理画面 = dashboard\nプロジェクト = project\n", encoding="utf-8")
(OPT / "app.tsv").write_text("recordings\t録音データ\nSync\t同期\n", encoding="utf-8")
(OPT / "origami.txt").write_text("工作で折り紙を作っています。\n", encoding="utf-8")

# name, src, tgt, text, cli flags, HF kwargs (beyond source/target_lang)
CASES = [
    ("owner-base", "ja", "en", "オーナーでフィルタリングすることもできます。", [], {}),
    ("owner-glossary", "ja", "en", "オーナーでフィルタリングすることもできます。",
     ["--translate-glossary", OPT / "owner.tsv"], {"glossary": [{"source": "オーナー", "target": "assignee"}]}),
    ("dash-base", "auto", "en", "プロジェクトの管理画面を開いてください。", [], {}),
    ("dash-glossary", "auto", "en", "プロジェクトの管理画面を開いてください。",
     ["--translate-glossary", OPT / "card.txt"],
     {"glossary": [{"source": "管理画面", "target": "dashboard"}, {"source": "プロジェクト", "target": "project"}]}),
    ("kami-base", "auto", "en", "かみを切りました。", [], {}),
    ("kami-context@file", "auto", "en", "かみを切りました。", ["--translate-context", f"@{OPT / 'origami.txt'}"],
     {"context": "工作で折り紙を作っています。"}),
    ("conv-base", "en", "ja", "This system is convenient.", [], {}),
    ("conv-plain", "en", "ja", "This system is convenient.", ["--translate-style", "plain"], {"form": "plain"}),
    ("conv-polite", "en", "ja", "This system is convenient.", ["--translate-style", "polite"], {"form": "polite"}),
    ("report-plain", "en", "ja", "Please send me the report by tomorrow.", ["--translate-style", "plain"],
     {"form": "plain"}),
    ("report-polite", "en", "ja", "Please send me the report by tomorrow.", ["--translate-style", "polite"],
     {"form": "polite"}),
    ("app-base", "en", "ja", "Tap Sync to upload your recordings.", [], {}),
    ("app-all", "en", "ja", "Tap Sync to upload your recordings.",
     ["--translate-context", "Help page of a voice recorder app.", "--translate-glossary", OPT / "app.tsv",
      "--translate-style", "plain"],
     {"context": "Help page of a voice recorder app.",
      "glossary": [{"source": "recordings", "target": "録音データ"}, {"source": "Sync", "target": "同期"}],
      "form": "plain"}),
]


def pfml_lang(code):
    """Mirror of crispasr_plamo::lang_code for the codes used here."""
    c = code.lower()
    return "" if c in ("", "auto") else c


def hf_kwargs(src, tgt, extra):
    kw = {"target_lang": pfml_lang(tgt), **extra}
    if pfml_lang(src):
        kw["source_lang"] = pfml_lang(src)
    return kw


# ------------------------------------------------------------ reference ----
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(os.cpu_count() or 4)
tok = AutoTokenizer.from_pretrained(str(MD), trust_remote_code=True)

# The strings pinned in tests/test-plamo-translate-prompt.cpp, through the
# tokenizer's own apply_chat_template (tokenize=False).
U = lambda t: {"role": "user", "content": t}  # noqa: E731
A = lambda t: {"role": "assistant", "content": t}  # noqa: E731
H = [U("プロジェクトの管理画面を開きます。"), A("Open the project dashboard."),
     U("進行中のタスクがすべて表示されます。"), A("It lists all active tasks.")]
PINNED = {
    "card_glossary": ([U("プロジェクトの管理画面を開いてください。")], dict(
        target_lang="en", glossary=[{"source": "管理画面", "target": "dashboard"},
                                    {"source": "プロジェクト", "target": "project"}])),
    "card_context": ([U("かみを切りました。")], dict(target_lang="en", context="工作で折り紙を作っています。")),
    "card_plain": ([U("This system is convenient.")], dict(target_lang="ja", form="plain")),
    "card_polite": ([U("This system is convenient.")], dict(target_lang="ja", form="polite")),
    "card_all": (H + [U("オーナーでフィルタリングすることもできます。")], dict(
        source_lang="ja", target_lang="en", context="プロジェクト管理ツールのヘルプページです。",
        glossary=[{"source": "オーナー", "target": "assignee"}])),
    "card_history": (H + [U("オーナーでフィルタリングすることもできます。")], dict(source_lang="ja", target_lang="en")),
    "all_en_ja_form": ([U("Open the settings."), A("設定を開きます。"), U("Click CrispASR to start.")], dict(
        source_lang="en", target_lang="ja", context="A help page.\nSecond line.",
        glossary=[{"source": "CrispASR", "target": "クリスプASR"}, {"source": "settings", "target": "環境設定"}],
        form="polite")),
    "ctx_glossary_src": ([U("Hello world")], dict(source_lang="de", target_lang="en", context="  spaced  ",
                                                  glossary=[{"source": " a b ", "target": "c\td"}])),
    "ctx_empty": ([U("x")], dict(target_lang="en", context="")),
    "glossary_empty": ([U("x")], dict(target_lang="en", glossary=[])),
    "ctx_ws_only": ([U("x")], dict(target_lang="en", context="   ")),
}
RESULT["pinned_template_strings"] = {
    k: tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False, **kw) for k, (m, kw) in PINNED.items()}
save()

REFS = {}
for dtype_name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
    model = AutoModelForCausalLM.from_pretrained(str(MD), trust_remote_code=True, dtype=dtype)
    model.eval()
    rows = []
    for name, src, tgt, text, _flags, extra in CASES:
        enc = tok.apply_chat_template([U(text)], add_generation_prompt=True, return_dict=True, return_tensors="pt",
                                      **hf_kwargs(src, tgt, extra))
        with torch.no_grad():
            out = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW)
        n_in = enc["input_ids"].shape[1]
        gen = out[0, n_in:].tolist()
        rows.append({"name": name, "prompt_ids": enc["input_ids"][0].tolist(), "gen_ids": gen,
                     "translation": tok.decode(gen, skip_special_tokens=True).strip()})
        print(f"[ref {dtype_name}] {name}: {rows[-1]['translation']!r}", flush=True)
    REFS[dtype_name] = rows
    del model
RESULT["reference"] = REFS
save()

# ------------------------------------------------------------------ ours ----
IDS_RE = re.compile(r"crispasr-chat: (prompt|generated) ids \(\d+\): ?(.*)")


def crispasr_translate(gguf, text, src, tgt, flags):
    env = dict(os.environ, CRISPASR_CHAT_DUMP_TOKENS="1")
    cmd = [CRISPASR, "--text", text, "--translate-model", gguf, "--translate-backend", "llm", "--translate-prompt",
           "plamo", "-sl", src, "-tl", tgt, "-t", str(os.cpu_count() or 4), "--translate-max-tokens",
           str(MAX_NEW), *flags]
    t1 = time.time()
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, errors="replace", env=env)
    ids = {}
    for line in r.stderr.splitlines():
        m = IDS_RE.search(line)
        if m:
            ids[m.group(1)] = [int(x) for x in m.group(2).split()] if m.group(2).strip() else []
    return {"rc": r.returncode, "translation": r.stdout.strip(), "prompt_ids": ids.get("prompt"),
            "gen_ids": ids.get("generated"), "secs": round(time.time() - t1, 2), "stderr_tail": r.stderr[-1500:]}


OURS = {}
for gname, path in GGUFS.items():
    rows = []
    for (name, src, tgt, text, flags, _extra), r32, r16 in zip(CASES, REFS["fp32"], REFS["bf16"]):
        o = crispasr_translate(path, text, src, tgt, flags)
        o.update({"name": name, "prompt_ids_match": o["prompt_ids"] == r32["prompt_ids"],
                  "gen_ids_match_fp32": o["gen_ids"] == r32["gen_ids"],
                  "gen_ids_match_bf16": o["gen_ids"] == r16["gen_ids"]})
        rows.append(o)
        print(f"[ours {gname}] {name} rc={o['rc']} prompt={o['prompt_ids_match']} ids32={o['gen_ids_match_fp32']} "
              f"ids16={o['gen_ids_match_bf16']} {o['secs']} s: {o['translation']!r}", flush=True)
    OURS[gname] = rows
    RESULT["ours"] = OURS
    save()

# Negative controls: what the chat template refuses must be refused by the CLI too.
NEG = {
    "style-non-ja": ["--text", "Hello.", "-sl", "en", "-tl", "de", "--translate-style", "plain"],
    "style-bad": ["--text", "Hello.", "-sl", "en", "-tl", "ja", "--translate-style", "casual"],
    "glossary-bad-line": ["--text", "Hello.", "-sl", "en", "-tl", "ja", "--translate-glossary", OPT / "bad.txt"],
    "glossary-missing": ["--text", "Hello.", "-sl", "en", "-tl", "ja", "--translate-glossary", OPT / "nope.tsv"],
}
(OPT / "bad.txt").write_text("ok\tfine\njust words\n", encoding="utf-8")
neg = {}
for k, args in NEG.items():
    r = subprocess.run([str(c) for c in [CRISPASR, "--translate-model", GGUFS["Q8_0"], "--translate-backend", "llm",
                                         "--translate-prompt", "plamo", *args]],
                       capture_output=True, text=True, errors="replace")
    neg[k] = {"rc": r.returncode, "stdout": r.stdout.strip()[-300:], "stderr_tail": r.stderr.strip()[-400:]}
    print(f"[neg] {k}: rc={r.returncode} {neg[k]['stderr_tail'][-200:]!r}", flush=True)
RESULT["negative"] = neg
save()

# ---------------------------------------------------------------- summary ----
lines = [f"# PLaMo 3 Translate options parity ({SCRIPT_VERSION})", "",
         f"CrispASR `{REF}` @ `{head}`; llama.cpp converter `{LLAMA_CPP_SHA[:10]}`; transformers 4.57.1, greedy.", ""]
for gname, rows in OURS.items():
    n = len(rows)
    lines.append(f"## {gname}: prompt ids {sum(r['prompt_ids_match'] for r in rows)}/{n}, "
                 f"generated ids = HF fp32 {sum(r['gen_ids_match_fp32'] for r in rows)}/{n}, "
                 f"= HF bf16 {sum(r['gen_ids_match_bf16'] for r in rows)}/{n}")
    lines.append("")
    lines.append("| case | prompt | ids=fp32 | ids=bf16 | ours | HF fp32 |")
    lines.append("|---|---|---|---|---|---|")
    for r, ref in zip(rows, REFS["fp32"]):
        lines.append(f"| {r['name']} | {r['prompt_ids_match']} | {r['gen_ids_match_fp32']} | "
                     f"{r['gen_ids_match_bf16']} | {r['translation']} | {ref['translation']} |")
    lines.append("")
lines.append("Negative controls: " + ", ".join(f"{k} rc={v['rc']}" for k, v in neg.items()))
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
