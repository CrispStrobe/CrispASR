#!/usr/bin/env python3
"""#745 follow-up: PLaMo 3 Translate translation history, CrispASR vs transformers.

CPU kernel. Builds `crispasr` from the feature branch, downloads
pfnet/plamo-3-translate-0.8b (BF16 safetensors) and PFN's Q4_K_M GGUF,
converts BF16 / Q8_0 GGUFs with upstream llama.cpp's converter (pinned
commit), then:

  A. text sequences   short multi-sentence ja->en / en->ja documents where an
                      earlier sentence disambiguates a later one (omitted
                      subject, pronoun, a word with two readings).
     ours             `crispasr --text "line1\\nline2\\n..." --translate-history 2`
                      (one segment per line, each with the previous lines'
                      pairs) and, as the no-history baseline, one
                      `crispasr --text LINE` per line; CRISPASR_CHAT_DUMP_TOKENS=1
                      gives every prompt's ids and generated ids.
     reference        transformers + trust_remote_code, the model card's recipe:
                      apply_chat_template([user, assistant]*k + [user], source_lang,
                      target_lang), generate(do_sample=False), fp32 and bf16:
                        - teacher-forced: history = OUR earlier pairs, so prompt
                          ids must be identical and generated ids are compared
                          on the same input;
                        - free-running: history = the reference's own pairs;
                        - no history.
  B. file transcript  `crispasr -m auto --backend whisper -f multispeaker.wav -l en
                      --translate-model Q8_0 --tr-tl ja --translate-history 2 -oj`:
                      every segment's prompt must equal the template with the
                      previous segments' (source, translation) pairs; generated
                      ids compared with transformers fp32 on that prompt.
  C. live sink smoke  the same audio as raw PCM on stdin, `--stream --stream-json
                      --translate-model Q8_0 --translate-history 2`, synchronous
                      translation: each committed `translation` event's prompt
                      (template of the earlier committed pairs) must be among the
                      prompts actually sent, and its "history" count must match.

Results: /kaggle/working/out (result.json, summary.md, logs).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_VERSION = "plamo3-history-745-v1"
REF = os.environ.get("CRISPASR_BRANCH", "feat/plamo-history")
LLAMA_CPP_SHA = "63cce872ae6c8e365c98fd04a39d48d7e88c8366"  # ggml-org/llama.cpp master, 2026-12-22
HF_MODEL = "pfnet/plamo-3-translate-0.8b"
HF_GGUF_REPO = "pfnet/plamo-3-translate-0.8b-GGUF"
HF_GGUF_Q4 = "plamo-3-translate-0.8b-Q4_K_M.gguf"
MAX_NEW = 256
N_HIST = 2
CHAR_BUDGET = 800  # crispasr::translate_history::kDefaultMaxChars

OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
cands = [Path(p) for p in ("/kaggle/temp", "/tmp", "/kaggle/working")]
for c in cands:
    c.mkdir(parents=True, exist_ok=True)
ROOT = max(cands[:2], key=lambda p: shutil.disk_usage(p).free)
print(f"{SCRIPT_VERSION}: scratch {ROOT} free {shutil.disk_usage(ROOT).free / 2**30:.0f} GiB", flush=True)

RESULT = {"script_version": SCRIPT_VERSION, "branch": REF, "llama_cpp_sha": LLAMA_CPP_SHA, "n_hist": N_HIST}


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
     "-DCRISPASR_BUILD_TESTS=ON", *kh.cache_and_link_flags()], log="cmake.log")
with kh.build_heartbeat("build", interval_s=300):
    run(["cmake", "--build", BD, "-j", str(os.cpu_count() or 4), "--target", "crispasr", "test-translate-history",
         "test-plamo-translate-prompt", "test-live-translate"], log="build.log")
CRISPASR = BD / "bin" / "crispasr"
RESULT["build_s"] = round(time.time() - t0)
# The weight-free unit tests, on this machine too.
ut = {}
for t in ("test-translate-history", "test-plamo-translate-prompt", "test-live-translate"):
    r = subprocess.run([str(BD / "bin" / t)], capture_output=True, text=True, errors="replace")
    ut[t] = {"rc": r.returncode, "tail": r.stdout.strip().splitlines()[-2:] if r.stdout.strip() else []}
    print(f"[unit] {t}: rc={r.returncode} {ut[t]['tail']}", flush=True)
RESULT["unit_tests"] = ut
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

# ------------------------------------------------------------ sequences ----
# name, src, tgt, lines: a later line depends on an earlier one.
SEQS = [
    ("mother-ja-en", "ja", "en", ["昨日、母に電話しました。", "元気そうでした。", "来月、会いに行くつもりです。"]),
    ("laptop-ja-en", "ja", "en", ["田中さんは新しいノートパソコンを買いました。", "とても軽くて、毎日持ち歩いています。",
                                  "でも、バッテリーがすぐに切れるそうです。"]),
    ("origami-ja-en", "ja", "en", ["工作の時間に折り紙を使いました。", "かみを半分に切りました。"]),
    ("bank-en-ja", "en", "ja", ["The river overflowed last night.", "Many houses near the water were damaged.",
                                "The bank was completely flooded."]),
    ("doctor-en-ja", "en", "ja", ["I met Dr. Sato at the conference.", "She gave a great talk about sleep.",
                                  "Her lab is in Kyoto."]),
]

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(os.cpu_count() or 4)
tok = AutoTokenizer.from_pretrained(str(MD), trust_remote_code=True)
U = lambda t: {"role": "user", "content": t}  # noqa: E731
A = lambda t: {"role": "assistant", "content": t}  # noqa: E731


def window(pairs):
    """crispasr::translate_history with N_HIST / CHAR_BUDGET: the pairs a commit leaves."""
    w = []
    for s, t in pairs:
        if not s.strip() or not t.strip():
            continue
        w.append((s, t))
        while w and (len(w) > N_HIST or sum(len(a) + len(b) for a, b in w) > CHAR_BUDGET):
            w.pop(0)
    return w


def messages(hist, text):
    m = []
    for s, t in hist:
        m += [U(s), A(t)]
    return m + [U(text)]


def kw(src, tgt):
    k = {"target_lang": tgt}
    if src and src != "auto":
        k["source_lang"] = src
    return k


def prompt_ids(hist, text, src, tgt):
    enc = tok.apply_chat_template(messages(hist, text), add_generation_prompt=True, return_dict=True,
                                  return_tensors="pt", **kw(src, tgt))
    return enc


# The prompt strings tests/test-translate-history.cpp pins, through the real tokenizer's template.
PINNED = {
    "one_pair_ja_en": ([("昨日、母に電話しました。", "I called my mother yesterday.")], "元気そうでした。", "ja", "en"),
    "two_pairs_en_ja": ([("The river overflowed last night.", "昨夜、川が氾濫しました。"),
                         ("Many houses near the water were damaged.", "水辺の多くの家が被害を受けました。")],
                        "The bank was completely flooded.", "en", "ja"),
    "one_pair_auto_en": ([("田中さんは新しいノートパソコンを買いました。", "Mr. Tanaka bought a new laptop.")], "とても軽いです。",
                         "auto", "en"),
}
RESULT["pinned_template_strings"] = {
    k: tok.apply_chat_template(messages(h, t), add_generation_prompt=True, tokenize=False, **kw(s, g))
    for k, (h, t, s, g) in PINNED.items()}
save()

IDS_RE = re.compile(r"crispasr-chat: (prompt|generated) ids \(\d+\): ?(.*)")


def dumped_ids(stderr):
    prompts, gens = [], []
    for line in stderr.splitlines():
        m = IDS_RE.search(line)
        if m:
            ids = [int(x) for x in m.group(2).split()] if m.group(2).strip() else []
            (prompts if m.group(1) == "prompt" else gens).append(ids)
    return prompts, gens


def crispasr(args, env_extra=None, stdin_bytes=None, timeout=3600):
    env = dict(os.environ, CRISPASR_CHAT_DUMP_TOKENS="1", **(env_extra or {}))
    cmd = [CRISPASR, *args, "-t", str(os.cpu_count() or 4)]
    t1 = time.time()
    r = subprocess.run([str(c) for c in cmd], input=stdin_bytes, capture_output=True, env=env, timeout=timeout)
    out = r.stdout.decode("utf-8", "replace")
    err = r.stderr.decode("utf-8", "replace")
    p, g = dumped_ids(err)
    return {"rc": r.returncode, "stdout": out, "prompts": p, "gens": g, "secs": round(time.time() - t1, 2),
            "stderr_tail": err[-2000:]}


def tr_args(gguf, src, tgt):
    return ["--translate-model", gguf, "--translate-backend", "llm", "--translate-prompt", "plamo", "-sl", src,
            "-tl", tgt, "--translate-max-tokens", str(MAX_NEW)]


# ---------------------------------------------------------------- A: ours ----
OURS = {}
for gname, path in GGUFS.items():
    rows = []
    for name, src, tgt, lines in SEQS:
        h = crispasr(["--text", "\n".join(lines), *tr_args(path, src, tgt), "--translate-history", str(N_HIST)])
        hist_out = h["stdout"].rstrip("\n").split("\n")
        base = []
        for line in lines:
            b = crispasr(["--text", line, *tr_args(path, src, tgt)])
            base.append({"translation": b["stdout"].strip(), "prompt_ids": b["prompts"][-1] if b["prompts"] else None,
                         "gen_ids": b["gens"][-1] if b["gens"] else None, "rc": b["rc"]})
        rows.append({"name": name, "rc": h["rc"], "history": hist_out, "history_prompt_ids": h["prompts"],
                     "history_gen_ids": h["gens"], "baseline": base, "secs": h["secs"],
                     "stderr_tail": h["stderr_tail"] if h["rc"] else ""})
        print(f"[ours {gname}] {name} rc={h['rc']} hist={hist_out} base={[b['translation'] for b in base]}",
              flush=True)
    OURS[gname] = rows
    RESULT["ours"] = OURS
    save()

# ----------------------------------------------------------- A: reference ----
def generate(model, enc):
    with torch.no_grad():
        out = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW)
    gen = out[0, enc["input_ids"].shape[1]:].tolist()
    return gen, tok.decode(gen, skip_special_tokens=True).strip()


REFS = {}
CMP = {}
for dtype_name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
    model = AutoModelForCausalLM.from_pretrained(str(MD), trust_remote_code=True, dtype=dtype)
    model.eval()
    ref_rows = []
    for name, src, tgt, lines in SEQS:
        free, free_pairs, nohist = [], [], []
        for line in lines:
            enc = prompt_ids(window(free_pairs), line, src, tgt)
            gen, text = generate(model, enc)
            free.append({"prompt_ids": enc["input_ids"][0].tolist(), "gen_ids": gen, "translation": text})
            free_pairs.append((line, text))
            enc0 = prompt_ids([], line, src, tgt)
            gen0, text0 = generate(model, enc0)
            nohist.append({"prompt_ids": enc0["input_ids"][0].tolist(), "gen_ids": gen0, "translation": text0})
        ref_rows.append({"name": name, "free": free, "nohist": nohist})
        print(f"[ref {dtype_name}] {name}: hist={[f['translation'] for f in free]} "
              f"none={[n['translation'] for n in nohist]}", flush=True)
    REFS[dtype_name] = ref_rows
    # Teacher-forced on OUR history, for every GGUF.
    for gname, rows in OURS.items():
        for (name, src, tgt, lines), ours in zip(SEQS, rows):
            pairs = []
            steps = []
            for i, line in enumerate(lines):
                enc = prompt_ids(window(pairs), line, src, tgt)
                pids = enc["input_ids"][0].tolist()
                gen, text = generate(model, enc)
                o_p = ours["history_prompt_ids"][i] if i < len(ours["history_prompt_ids"]) else None
                o_g = ours["history_gen_ids"][i] if i < len(ours["history_gen_ids"]) else None
                steps.append({"prompt_match": o_p == pids, "gen_match": o_g == gen, "ref_translation": text})
                o_text = ours["history"][i] if i < len(ours["history"]) else ""
                pairs.append((line, o_text))
            CMP.setdefault(gname, {}).setdefault(name, {})[dtype_name] = steps
    del model
RESULT["reference"] = REFS
RESULT["teacher_forced"] = CMP
save()

# -------------------------------------------------- B: a file transcript ----
AUDIO = CR / "samples" / "multispeaker.wav"
Q8 = GGUFS["Q8_0"]
asr_common = ["-m", "auto", "--backend", "whisper", "-f", AUDIO, "-l", "en", "--auto-download", "-np"]
B = {}
try:
    src_run = crispasr([*asr_common, "-oj", "-of", ROOT / "asr-src"])
    src_segs = [s["text"].strip() for s in json.loads((ROOT / "asr-src.json").read_text())["transcription"]]
    B["source_segments"] = src_segs
    for n in (0, N_HIST):
        r = crispasr([*asr_common, "--translate-model", Q8, "--translate-backend", "llm", "--translate-prompt", "plamo",
                      "--tr-tl", "ja", "--translate-history", str(n), "-oj", "-of", ROOT / f"asr-tr{n}"])
        segs = [s["text"].strip() for s in json.loads((ROOT / f"asr-tr{n}.json").read_text())["transcription"]]
        B[f"history{n}"] = {"rc": r["rc"], "translations": segs, "prompts": r["prompts"], "gens": r["gens"],
                            "stderr_tail": r["stderr_tail"] if r["rc"] else ""}
        print(f"[file] history {n}: rc={r['rc']} {segs}", flush=True)
    save()
    model = AutoModelForCausalLM.from_pretrained(str(MD), trust_remote_code=True, dtype=torch.float32)
    model.eval()
    for n in (0, N_HIST):
        res = B[f"history{n}"]
        pairs, steps = [], []
        # The warm-up "Hello." of live translation is not run here: one prompt per segment.
        for i, src in enumerate([s for s in src_segs if s]):
            hist = window(pairs) if n else []
            if n:
                hist = hist[-n:]
            enc = prompt_ids(hist, src, "en", "ja")
            pids = enc["input_ids"][0].tolist()
            gen, text = generate(model, enc)
            o_p = res["prompts"][i] if i < len(res["prompts"]) else None
            o_g = res["gens"][i] if i < len(res["gens"]) else None
            steps.append({"segment": src, "history_pairs": len(hist), "prompt_match": o_p == pids,
                          "gen_match_fp32": o_g == gen, "ref_translation": text})
            pairs.append((src, res["translations"][i] if i < len(res["translations"]) else ""))
        res["check"] = steps
        print(f"[file] history {n}: prompts {sum(s['prompt_match'] for s in steps)}/{len(steps)}, gen ids "
              f"{sum(s['gen_match_fp32'] for s in steps)}/{len(steps)}", flush=True)
    del model
except Exception as e:  # noqa: BLE001 — record and continue to the summary
    B["error"] = repr(e)
    print(f"[file] error: {e!r}", flush=True)
RESULT["file_transcript"] = B
save()

# ---------------------------------------------------- C: live sink smoke ----
C = {}
try:
    import wave

    with wave.open(str(AUDIO)) as w:
        pcm = w.readframes(w.getnframes())
    pcm += b"\0\0" * 16000 * 2  # two seconds of silence: the last utterance closes
    r = crispasr(["-m", "auto", "--backend", "whisper", "--auto-download", "--stream", "--stream-json", "-l", "en",
                  "--translate-model", Q8, "--translate-backend", "llm", "--translate-prompt", "plamo", "--tr-tl",
                  "ja", "--translate-history", str(N_HIST)], env_extra={"CRISPASR_TRANSLATE_SYNC": "1"},
                 stdin_bytes=pcm)
    events = []
    for line in r["stdout"].splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    tr = [e for e in events if e.get("type") == "translation"]
    drafts = [e for e in events if e.get("type") == "translation_partial"]
    pairs, checks = [], []
    sent = {tuple(p) for p in r["prompts"]}
    for e in tr:
        hist = window(pairs)
        pids = prompt_ids(hist, e["text"], "en", "ja")["input_ids"][0].tolist()
        checks.append({"text": e["text"], "translation": e["translation"], "history_field": e.get("history"),
                       "history_expected": len(hist), "prompt_sent": tuple(pids) in sent})
        pairs.append((e["text"], e["translation"]))
    C = {"rc": r["rc"], "n_translations": len(tr), "n_drafts": len(drafts), "n_prompts": len(r["prompts"]),
         "checks": checks, "stderr_tail": r["stderr_tail"] if r["rc"] else ""}
    print(f"[live] rc={r['rc']} {len(tr)} translations, {len(drafts)} drafts, {len(r['prompts'])} prompts; "
          f"prompt sent {sum(c['prompt_sent'] for c in checks)}/{len(checks)}, history field ok "
          f"{sum(c['history_field'] == c['history_expected'] for c in checks)}/{len(checks)}", flush=True)
except Exception as e:  # noqa: BLE001
    C["error"] = repr(e)
    print(f"[live] error: {e!r}", flush=True)
RESULT["live"] = C
save()

# ---------------------------------------------------------------- summary ----
lines = [f"# PLaMo 3 Translate history parity ({SCRIPT_VERSION})", "",
         f"CrispASR `{REF}` @ `{head}`; llama.cpp converter `{LLAMA_CPP_SHA[:10]}`; transformers 4.57.1, greedy; "
         f"history N={N_HIST}.", "",
         "Unit tests: " + ", ".join(f"{k} rc={v['rc']}" for k, v in ut.items()), ""]
for gname, rows in OURS.items():
    lines.append(f"## {gname}")
    lines.append("")
    lines.append("| seq | line | prompt=HF | ids=fp32 | ids=bf16 | ours, history | ours, none | HF fp32 free, history |"
                 " HF fp32, none |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    tot = {"p": 0, "g32": 0, "g16": 0, "n": 0}
    for (name, src, tgt, seq_lines), ours, r32 in zip(SEQS, rows, REFS["fp32"]):
        st32 = CMP[gname][name]["fp32"]
        st16 = CMP[gname][name]["bf16"]
        for i in range(len(seq_lines)):
            tot["n"] += 1
            tot["p"] += st32[i]["prompt_match"]
            tot["g32"] += st32[i]["gen_match"]
            tot["g16"] += st16[i]["gen_match"]
            oh = ours["history"][i] if i < len(ours["history"]) else ""
            lines.append(f"| {name} | {i + 1} | {st32[i]['prompt_match']} | {st32[i]['gen_match']} | "
                         f"{st16[i]['gen_match']} | {oh} | {ours['baseline'][i]['translation']} | "
                         f"{r32['free'][i]['translation']} | {r32['nohist'][i]['translation']} |")
    lines.append("")
    lines.append(f"Totals: prompt ids {tot['p']}/{tot['n']}, generated ids = HF fp32 {tot['g32']}/{tot['n']}, "
                 f"= HF bf16 {tot['g16']}/{tot['n']}")
    changed = sum(ours["history"][i] != ours["baseline"][i]["translation"]
                  for ours in rows for i in range(len(ours["baseline"])) if i < len(ours["history"]))
    lines.append(f"History changed our translation in {changed} line(s).")
    lines.append("")
if "error" not in B:
    for n in (0, N_HIST):
        ch = B[f"history{n}"].get("check", [])
        lines.append(f"File transcript, history {n}: prompts {sum(c['prompt_match'] for c in ch)}/{len(ch)}, "
                     f"gen ids = HF fp32 {sum(c['gen_match_fp32'] for c in ch)}/{len(ch)}")
else:
    lines.append(f"File transcript: error {B['error']}")
if "error" not in C:
    ck = C.get("checks", [])
    lines.append(f"Live sink: rc={C['rc']}, {C['n_translations']} committed, {C['n_drafts']} drafts; committed "
                 f"prompt sent {sum(c['prompt_sent'] for c in ck)}/{len(ck)}, history field "
                 f"{sum(c['history_field'] == c['history_expected'] for c in ck)}/{len(ck)}")
else:
    lines.append(f"Live sink: error {C['error']}")
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
