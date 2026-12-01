#!/usr/bin/env python3
"""#613 control: is the Thai leak in F16 Mandarin the model or our port?

The F16 GGUF writes Thai runs (U+0E00..U+0E7F) into 2 of the first 20 FLEURS
test cmn_hans_cn utterances (run 46641748961: files #7 and #18 by name). This
runs NVIDIA's own pipeline on the same audio — Transformers' Nemotron3_5Asr
(AutoModelForRNNT, offline, the model card's example) with language="zh-CN"
and with "auto" — next to our CLI on the published F16 with -l zh. If the
reference leaks on the same utterances, it is model behaviour; if it does not,
the port diverges and the per-utterance texts say where.

  gh workflow run heavy-cpu.yml --ref main -f script=tools/ci-heavy/nemotron_613_thai_control.py \\
     -f pip="huggingface_hub soundfile librosa requests torch transformers==5.19.0" -f timeout_minutes=180
"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_controls_common as C  # noqa: E402
from nemotron_613_requant import REPO_A, STEM, fleurs, thai  # noqa: E402

MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"
N = int(os.environ.get("N_UTTS", "20"))
NT = str(os.cpu_count() or 4)

REF = r'''
import json, sys
import soundfile as sf
import torch
from transformers import AutoModelForRNNT, AutoProcessor
rev, lang, files = sys.argv[1], sys.argv[2], sys.argv[3:]
proc = AutoProcessor.from_pretrained("nvidia/nemotron-3.5-asr-streaming-0.6b", revision=rev)
model = AutoModelForRNNT.from_pretrained("nvidia/nemotron-3.5-asr-streaming-0.6b", revision=rev,
                                         dtype=torch.float32).eval()
out = []
for f in files:
    a, sr = sf.read(f, dtype="float32")
    x = proc(a, sampling_rate=sr, language=lang, return_tensors="pt")
    with torch.inference_mode():
        g = model.generate(**x, return_dict_in_generate=True)
    t = proc.decode(g.sequences, skip_special_tokens=True)
    out.append(t[0] if isinstance(t, list) else t)
print("@@" + json.dumps(out, ensure_ascii=False))
'''


def main():
    from huggingface_hub import HfApi
    rev = HfApi().model_info(MODEL).sha
    utts = fleurs("cmn_hans_cn", N)
    files = [str(f) for f, _ in utts]
    bin_ = C.build_crispasr()
    f16 = C.hf(REPO_A[0], f"{STEM}-f16.gguf", REPO_A[1])
    ours = [C.cli(bin_, ["-m", f16, "--backend", "nemotron", "-l", "zh", "-f", f, "-np", "-t", NT],
                  C.OUT / f"cpp-{Path(f).stem}.log")["text"] for f in files]
    (C.SCRATCH / "ref.py").write_text(REF)
    refs = {}
    for lang in ("zh-CN", "auto"):
        r = C.run([sys.executable, C.SCRATCH / "ref.py", rev, lang] + files, C.OUT / f"ref-{lang}.log", check=False,
                  timeout=7200)
        m = re.search(r"^@@(.*)$", r.stdout, re.M)
        refs[lang] = json.loads(m.group(1)) if m else None
    if not refs["zh-CN"]:
        raise SystemExit("reference failed; see ref-zh-CN.log")
    rows = []
    for i, (f, gold) in enumerate(utts):
        row = dict(i=i, file=Path(f).name, gold=gold, ours=ours[i], ref=refs["zh-CN"][i],
                   ref_auto=(refs["auto"] or [""] * N)[i])
        for k in ("ours", "ref", "ref_auto"):
            row[f"{k}_thai"] = thai(row[k])
            row[f"{k}_cer"] = C.cer(gold, row[k])
        row["ours_eq_ref"] = row["ours"].strip() == row["ref"].strip()
        rows.append(row)
    (C.OUT / "thai_control.json").write_text(json.dumps(dict(model_revision=rev, rows=rows), ensure_ascii=False,
                                                         indent=1))
    agg = lambda k: (sum(r[f"{k}_thai"] for r in rows), sum(1 for r in rows if r[f"{k}_thai"]),  # noqa: E731
                     round(sum(r[f"{k}_cer"] for r in rows) / len(rows), 4))
    lines = [f"## #613 Thai-leak control (FLEURS cmn_hans_cn test, first {N}; model {rev[:10]})", "",
             "| arm | Thai chars | utts with Thai | mean CER |", "|---|---|---|---|"]
    for k, name in (("ours", "CrispASR F16, -l zh"), ("ref", "Transformers, zh-CN"), ("ref_auto", "Transformers, auto")):
        t, u, c = agg(k)
        lines.append(f"| {name} | {t} | {u} | {c} |")
    lines += ["", f"identical text (ours vs Transformers zh-CN): {sum(r['ours_eq_ref'] for r in rows)}/{len(rows)}",
              "", "| # | ours | Transformers zh-CN |", "|---|---|---|"]
    lines += [f"| {r['i']} | {r['ours']} | {r['ref']} |" for r in rows if r["ours_thai"] or r["ref_thai"]
              or not r["ours_eq_ref"]]
    C.summary(lines)


if __name__ == "__main__":
    main()
