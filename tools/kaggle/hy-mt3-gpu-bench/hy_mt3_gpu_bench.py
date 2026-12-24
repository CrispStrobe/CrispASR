# CrispASR — Hy-MT3 translation on CUDA (Kaggle, GPU). PLAN XLB03.
#
# Why a GPU: on a CPU, CRISPASR_CHAT_REUSE_OUTPUT=1 saves 37-51 % on growing
# sentences and --translate-batch is 2.9x faster at 8. Both trade larger decodes
# for fewer of them, which is worth a different amount on a GPU.
#
# Per model (1.8B, 7B; Q4_K_M):
#   DRAFTS  growing prefixes of WMT19 sentences, one session, reuse off and on,
#           in ABBA order: seconds and the outputs that differ
#   BATCH   WMT19 en->de one by one and 2/4/8/16/32 at once: seconds and chrF
#
# One push, then read the log. Do not re-push in a loop (tools/kaggle/README.md).
# Dry run on a CPU with an existing build:
#   CRISPASR_BENCH_REPO=. CRISPASR_LIB_PATH=<libcrispasr.so> CRISPASR_BENCH_QUICK=1
import json
import os
import subprocess
import sys
import time
from pathlib import Path

VERSION = "hy-mt3-gpu-bench v1"
print(VERSION, flush=True)
QUICK = os.environ.get("CRISPASR_BENCH_QUICK") == "1"
LOCAL = os.environ.get("CRISPASR_BENCH_REPO")
REPO = Path(LOCAL) if LOCAL else Path("/kaggle/working/CrispASR")
OUT = Path(os.environ.get("CRISPASR_BENCH_OUT", "/kaggle/working"))
MODELS = [
    ("tencent/Hy-MT3-1.8B-GGUF", "1.8B"),
    ("tencent/Hy-MT3-7B-GGUF", "7B"),
]
N_DRAFT, N_BATCH = (2, 6) if QUICK else (24, 200)
WIDTHS = [1, 4] if QUICK else [1, 2, 4, 8, 16, 32]


def build():
    subprocess.run(["nvidia-smi"], check=True)
    ref = os.environ.get("CRISPASR_REF", "main")
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", ref,
                           "https://github.com/CrispStrobe/CrispASR.git", str(REPO)])
    subprocess.check_call(["git", "submodule", "update", "--init", "--depth", "1", "ggml"], cwd=REPO)
    sys.path.insert(0, str(REPO / "tools" / "kaggle"))
    import kaggle_harness as kh

    kh.init_progress()
    kh.provenance(VERSION, REPO)
    kh.install_build_toolchain()
    bld = Path("/kaggle/working/build")
    subprocess.check_call(["cmake", "-G", "Ninja", "-B", str(bld), "-S", str(REPO), "-DCMAKE_BUILD_TYPE=Release",
                           "-DBUILD_SHARED_LIBS=ON"] + kh.cache_and_link_flags() + kh.cuda_build_flags())
    with kh.build_heartbeat("crispasr-lib"):
        kh.sh_with_progress(f"cmake --build {bld} --target crispasr-lib -j{kh.safe_build_jobs(gpu=True)}")
    os.environ["CRISPASR_LIB_PATH"] = str(sorted(bld.glob("src/libcrispasr.so*"))[0])


def prompt(text):  # the instruction examples/cli/crispasr_translate_llm.h sends
    return ("Translate the following text into German. Note that you should only output the translated result "
            "without any additional explanation:\n\n" + text)


def drafts(chat, src):
    """Every sentence as a live translator sees it: three words more each time."""
    t0, out = time.time(), []
    for s in src:
        words = s.split()
        for k in list(range(3, len(words), 3)) + [len(words)]:
            out.append(chat.generate([{"role": "user", "content": prompt(" ".join(words[:k]))}],
                                     temperature=0.0, repeat_penalty=1.0, max_tokens=512))
    return time.time() - t0, out


def main():
    if not LOCAL:
        build()
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sacrebleu", "huggingface_hub", "numpy"])
    import sacrebleu
    from huggingface_hub import HfApi, hf_hub_download

    sys.path.insert(0, str(REPO / "python"))
    from crispasr import ChatSession

    src_f, ref_f = sacrebleu.get_source_file("wmt19", "en-de"), sacrebleu.get_reference_files("wmt19", "en-de")[0]
    src = Path(src_f).read_text().splitlines()[:N_BATCH]
    ref = Path(ref_f).read_text().splitlines()[:N_BATCH]
    long_src = [s for s in src if len(s.split()) >= 12][:N_DRAFT]
    results = []

    def record(**row):
        results.append(row)
        print("RESULT", json.dumps(row), flush=True)
        (OUT / "hy-mt3-gpu-bench.json").write_text(json.dumps(results, indent=1) + "\n")

    for repo, name in MODELS[:1] if QUICK else MODELS:
        local = os.environ.get("CRISPASR_BENCH_MODEL")
        if local:
            path = local
        else:
            file = [f for f in HfApi().list_repo_files(repo) if f.lower().endswith("q4_k_m.gguf")][0]
            path = hf_hub_download(repo, file, local_dir="/tmp/models")
        with ChatSession(path, n_ctx=4096, n_gpu_layers=999) as chat:
            drafts(chat, long_src[:1])  # warm-up
            runs = {"0": [], "1": []}
            for reuse in "0110":
                os.environ["CRISPASR_CHAT_REUSE_OUTPUT"] = reuse
                chat.reset()
                runs[reuse].append(drafts(chat, long_src))
            os.environ["CRISPASR_CHAT_REUSE_OUTPUT"] = "0"
            off, on = runs["0"][0][1], runs["1"][0][1]
            record(test="drafts", model=name, drafts=len(off), seconds_off=[round(t, 2) for t, _ in runs["0"]],
                   seconds_on=[round(t, 2) for t, _ in runs["1"]], different=sum(a != b for a, b in zip(off, on)),
                   off_repeats_itself=off == runs["0"][1][1])
        base = None
        for n in [0] + WIDTHS:
            with ChatSession(path, n_ctx=max(4096, 640 * n), n_gpu_layers=999) as chat:
                msgs = [{"role": "user", "content": prompt(s)} for s in src]
                kw = dict(temperature=0.0, repeat_penalty=1.0, max_tokens=512)
                chat.generate(msgs[:1], **kw)  # warm-up
                t0 = time.time()
                hyp = chat.generate_many(msgs, n, **kw) if n else [chat.generate([m], **kw) for m in msgs]
                sec = time.time() - t0
            base = base or hyp
            record(test="batch", model=name, at_once=n or "one by one", sentences=len(src), seconds=round(sec, 2),
                   chrf=round(sacrebleu.corpus_chrf([h or "" for h in hyp], [ref]).score, 2),
                   different=sum(a != b for a, b in zip(hyp, base)), empty=sum(not h for h in hyp))


main()
