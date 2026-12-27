#!/usr/bin/env python3
"""Pick the regression matrix for a Regression workflow run.

schedule / workflow_dispatch -> every backend in tests/regression/nightly_matrix.json.
push / pull_request          -> only the nightly backends the change can affect:
  * a backend's own sources (src/<id>*, examples/cli/crispasr_backend_<id>*,
    models/convert-<id>*) select that backend;
  * shared code (src/core/, src/CMakeLists.txt, CMakeLists.txt, ggml, the CLI
    dispatcher/output code, the regression driver) selects the CORE set - a few
    cheap backends spanning the main code paths;
  * changed manifest entries also select their own nightly backends;
    an unavailable manifest diff or changed nightly list selects all nightly;
  * nothing relevant -> an empty matrix (the regression job is skipped).

    python tools/regression_select.py --event push --base <sha> [--head HEAD]
Prints a JSON list (GitHub Actions `fromJSON` input) on stdout.
With --groups, prints a list of space-separated groups instead: one job builds
the program once and tests every backend of its group.
With --granite5, prints true/false for the separate Granite5 acceptance job.
"""
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Cheap entries that together cover mel/conformer/CTC/RNNT/AED/LLM-decoder/TTS paths.
CORE = ["moonshine-tiny", "parakeet-tdt-0.6b-en", "canary-1b-v2", "qwen3-asr-0.6b", "wav2vec2-xlsr-en",
        "kokoro-82m-en"]
# backend_id -> extra source stems when the file name does not start with the id
ALIASES = {
    "hubert": ["wav2vec2"], "data2vec": ["wav2vec2"], "fastconformer-ctc": ["canary_ctc", "fastconformer"],
    "moonshine-streaming": ["moonshine_streaming"], "qwen3": ["qwen3_asr"], "qwen3-tts": ["qwen3_tts"],
    "bark": ["bark_tts"], "csm": ["csm_tts"], "speecht5": ["speecht5_tts"], "piper": ["piper_tts"],
    "pocket-tts": ["pocket_tts"], "mini-omni2": ["mini_omni2"], "firered-asr": ["firered_asr"],
    "glm-asr": ["glm_asr"], "kyutai-stt": ["kyutai_stt"], "granite": ["granite_speech"],
    # Forced aligners (manifest.align_backends): runtime + shared aligner dispatch.
    "qwen3-forced-aligner": ["qwen3_asr", "crispasr_aligner", "core/qwen3_forced_aligner", "align"],
    "canary-ctc-aligner": ["canary_ctc", "crispasr_aligner", "align"],
}
# Model-specific importers/reference readers do not share the runtime's stem.
MODEL_SOURCES = {
    "index-echo-2b": ("models/convert-index-echo-to-gguf.py", "tools/reference_backends/index_echo.py",
                      "tools/ci-heavy/index_echo_", "tools/index_echo_acceptance.py",
                      "tests/test_index_echo_acceptance.py", "examples/talk-llama/qwen35",
                      "examples/talk-llama/models/qwen35"),
    "phonon2": ("models/phonon2_container.py", "tools/reference_backends/phonon2/",
                "tools/reference_backends/parakeet_hf.py"),
}
SHARED_PREFIXES = ("src/core/", "src/CMakeLists.txt", "CMakeLists.txt", "ggml", "cmake/",
                   "examples/cli/crispasr_run", "examples/cli/crispasr_output", "examples/cli/cli.cpp",
                   "examples/cli/CMakeLists.txt", "examples/cli/crispasr_backend.", "examples/cli/whisper_params",
                   "tests/regression/", "tools/regression_select.py", ".github/workflows/regression.yml",
                   "examples/crispasr-diff", "examples/cli/crispasr_diff")

# Building takes about eight minutes, most backends under 30 seconds.
GROUP_SIZE = 6
# The extended sweep (regression-extended.yml). Its 142 backends took 26 runner hours in a job each, 1.8 of them for the
# tests. At ten to a job the longest group tests for 23 minutes.
EXTENDED_GROUP_SIZE = 10
# Tested with a build and a runner image of its own.
EXTENDED_ALONE = ("parler-tts-mini-v1.1",)

GRANITE5_PREFIXES = (
    "src/core/", "src/granite_speech", "src/crispasr_model_registry", "src/crispasr_c_api",
    "examples/cli/crispasr_backend_granite", "examples/crispasr-quantize/",
    "models/convert-granite", "tools/ci-heavy/granite5", "tests/test_granite",
    "tests/test-registry", "python/crispasr/", "ggml", "cmake/",
)
GRANITE5_FILES = {
    "examples/cli/cli.cpp", "models/granite_rope.py", "tests/regression/granite5.json",
    ".github/workflows/regression.yml", "CMakeLists.txt", "src/CMakeLists.txt", "tests/CMakeLists.txt",
    "examples/cli/CMakeLists.txt", "tools/regression_select.py",
}


def select_granite5(event, changed=None, base="", head="HEAD"):
    """Select the dedicated acceptance job, failing safe when Git cannot compare."""
    if event in ("schedule", "workflow_dispatch", "dispatch"):
        return True
    if changed is None:
        if not base or set(base) == {"0"}:
            return True
        try:
            result = subprocess.run(["git", "diff", "--name-only", base, head],
                                    capture_output=True, text=True, cwd=ROOT)
        except OSError:
            return True
        if result.returncode != 0:
            return True
        changed = result.stdout.splitlines()
    return any(path in GRANITE5_FILES or path.startswith(GRANITE5_PREFIXES) for path in changed)


def manifest_ids():
    m = json.loads((ROOT / "tests/regression/manifest.json").read_text())
    ids = {e["name"]: e["backend_id"] for e in m["backends"]}
    for e in m.get("tts_backends", []):
        ids[e["name"]] = e.get("backend_id") or e.get("tts_backend") or e["name"]
    for group in ("align_backends", "task_backends"):
        for e in m.get(group, []):
            ids[e["name"]] = e.get("backend_id") or e["name"]
    return ids


def stems_for(backend_id):
    base = backend_id.replace("-", "_")
    return [base] + ALIASES.get(backend_id, [])


def changed_entries(before, after):
    """Return names whose complete ASR/TTS/aligner manifest entry changed."""
    def entries(manifest):
        return {e["name"]: e for group in ("backends", "tts_backends", "align_backends", "task_backends")
                for e in manifest.get(group, [])}
    old, new = entries(before), entries(after)
    return {name for name in old.keys() | new.keys() if old.get(name) != new.get(name)}


def manifest_changes(base, head):
    """Read both immutable Git snapshots; None means comparison unavailable."""
    try:
        snapshots = []
        for rev in (base, head):
            out = subprocess.run(["git", "show", f"{rev}:tests/regression/manifest.json"],
                                 cwd=ROOT, capture_output=True, text=True, check=True)
            snapshots.append(json.loads(out.stdout))
        return changed_entries(*snapshots)
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def select(changed, nightly, changed_manifest=None):
    ids = manifest_ids()
    picked = []
    if "tests/regression/nightly_matrix.json" in changed:
        return list(nightly)
    if "tests/regression/manifest.json" in changed:
        if changed_manifest is None:
            return list(nightly)
        picked += [n for n in nightly if n in changed_manifest]
    if any(f.startswith(SHARED_PREFIXES) for f in changed):
        picked += [n for n in CORE if n in nightly]
    for name in nightly:
        if name in MODEL_SOURCES and any(f.startswith(MODEL_SOURCES[name]) for f in changed):
            picked.append(name)
        bid = ids.get(name, name)
        for stem in stems_for(bid):
            if any(f.startswith((f"src/{stem}", f"examples/cli/crispasr_backend_{stem}", f"models/convert-{stem}",
                                 f"models/convert_{stem}")) or f.startswith(f"src/{stem.replace('_', '-')}")
                   for f in changed):
                picked.append(name)
                break
    return sorted(dict.fromkeys(picked), key=nightly.index)


def groups(names, size=GROUP_SIZE):
    """Spread the names over as few jobs as hold them, neighbours apart."""
    n = -(-len(names) // size)
    return [" ".join(names[i::n]) for i in range(n)]


def extended_groups(names):
    shared = [n for n in names if n not in EXTENDED_ALONE]
    return groups(shared, EXTENDED_GROUP_SIZE) + [n for n in names if n in EXTENDED_ALONE]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--changed", nargs="*", help="explicit changed-file list (tests)")
    ap.add_argument("--granite5", action="store_true", help="print the Granite5 acceptance selection as true/false")
    ap.add_argument("--groups", action="store_true", help="print groups of backends that share a job")
    a = ap.parse_args()

    def show(names):
        print(json.dumps(groups(names) if a.groups else names))

    if a.granite5:
        print("true" if select_granite5(a.event, a.changed, a.base, a.head) else "false")
        return
    nightly = json.loads((ROOT / "tests/regression/nightly_matrix.json").read_text())["nightly"]
    if a.event in ("schedule", "workflow_dispatch"):
        show(nightly)
        return
    changed = a.changed
    if changed is None:
        if not a.base or set(a.base) == {"0"}:  # new branch / unknown base: be safe, run the core set
            show([n for n in CORE if n in nightly])
            return
        out = subprocess.run(["git", "diff", "--name-only", a.base, a.head], capture_output=True, text=True, cwd=ROOT)
        if out.returncode != 0:
            show([n for n in CORE if n in nightly])
            return
        changed = [l for l in out.stdout.splitlines() if l]
    affected = None
    if "tests/regression/manifest.json" in changed and a.base and set(a.base) != {"0"}:
        affected = manifest_changes(a.base, a.head)
    show(select(changed, nightly, affected))


if __name__ == "__main__":
    sys.exit(main())
