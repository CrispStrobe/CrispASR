#!/usr/bin/env python3
"""Exercise the local extractor with a tiny fake native C ABI, no teacher model."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

TOOL = Path(__file__).resolve().parents[1] / "tools" / "cohere_spec_extract.py"
SPEC = importlib.util.spec_from_file_location("cohere_spec_extract", TOOL)
extract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extract)

STUB = r'''
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
typedef struct { int n_threads, verbosity; bool use_gpu; int max_new_tokens; bool word_timestamps; int timestamp_mode, beam_size; } params;
params cohere_v2_context_default_params(void) { return (params){0}; }
void crispasr_set_gpu_backend(const char* x) { (void)x; }
void* cohere_v2_init_from_file(const char* path, params p) {
    if (!path || p.n_threads != 4 || p.verbosity != 1 || p.word_timestamps || p.beam_size != 1 ||
            !getenv("CRISPASR_COHERE_V2_BATCH") || strcmp(getenv("CRISPASR_COHERE_V2_BATCH"), "1") ||
            getenv("CRISPASR_COHERE_V2_SPEC_CTC") || getenv("CRISPASR_COHERE_V2_SPEC_DRAFT")) return NULL;
    fprintf(stderr, "cohere_v2: encoder 1 x d=3, decoder 1 x d=3 (1/1 heads), vocab 6, 1 languages, backend CPU\n");
    return malloc(1);
}
void cohere_v2_free(void* ctx) { free(ctx); }
int cohere_v2_n_mels(void* ctx) { return 1; }
int cohere_v2_d_enc(void* ctx) { return 3; }
int cohere_v2_vocab_size(void* ctx) { return 6; }
int cohere_v2_eos_id(void* ctx) { return 0; }
const char* cohere_v2_token_bytes(void* ctx, int id, int* n) {
    static const char* tokens[] = {"<eos>", "<en>", "Z", "a\0b", "", "<pad>"};
    static int lengths[] = {5, 4, 1, 3, 0, 5};
    *n = lengths[id]; return tokens[id];
}
bool cohere_v2_token_is_draft_allowed(void* ctx, int id) { return id == 2 || id == 3; }
float* cohere_v2_compute_mel(void* ctx, const float* pcm, int n, int* T) {
    *T = 4; float* m = malloc(4*sizeof(float)); m[0] = pcm[0] * 32768;
    if (getenv("CRASH_KIND") && atoi(getenv("CRASH_KIND")) == (int)m[0]) raise(SIGKILL);
    return m;
}
float* cohere_v2_run_encoder(void* ctx, const float* mel, int T, int* t, int* d, float** dumps, int n_dumps) {
    *t = 2; *d = 3; float* enc = malloc(6*sizeof(float));
    for (int i = 0; i < 6; ++i) enc[i] = mel[0] + i;
    return enc;
}
int cohere_v2_build_prompt(void* ctx, const char* language, const char* mode, int32_t* p, int cap) {
    if (strcmp(language,getenv("EXPECT_DE") ? "de" : "en") || strcmp(mode,"verbatim") || cap < 1) return -1;
    p[0] = 1; return 1;
}
int32_t* cohere_v2_decode_greedy(void* ctx, const float* enc, int T, const int32_t* p, int n, int cap,
                                int* nt, float** scores, int* steps) {
    if (T != 2 || n != 1 || p[0] != 1) return NULL;
    // Input PCM initial sample controls deterministic edge cases.
    int kind = (int)enc[0];
    int32_t* ids = malloc(4 * sizeof(int32_t));
    ids[0] = 2; ids[1] = 3; ids[2] = 2;
    *nt = 2; *steps = 3;
    if (kind == 3) { *steps = 2; } // no EOS
    if (kind == 4) { *nt = 0; *steps = 1; } // EOS immediately
    if (kind == 5) { ids[0] = 1; } // forbidden prompt id
    if (kind == 6) { *nt = 3; *steps = 4; ids[1] = 2; } // 3 repeated ids need 5 frames, >2*T
    if (kind == 7) { free(ids); return NULL; } // native failure
    *scores = calloc(*steps * 6, sizeof(float));
    for (int i = 0; i < *nt; ++i) (*scores)[i*6 + ids[i]] = 5;
    if (*steps > *nt) (*scores)[(*steps-1)*6] = 5;
    if (kind == 8) (*scores)[3] = 9; // argmax disagrees with returned target
    return ids;
}
'''


class ExtractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform not in ("linux", "darwin") or not shutil.which("cc"):
            raise unittest.SkipTest("requires a C compiler and POSIX native allocator")
        cls.tmp = tempfile.TemporaryDirectory()
        p = Path(cls.tmp.name)
        (p / "stub.c").write_text(STUB)
        cls.lib = p / "stub.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-o", str(cls.lib), str(p / "stub.c")], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.teacher = self.root / "teacher.gguf"
        self.teacher.write_bytes(b"teacher bytes for SHA pin")
        self.sha = extract.sha256(self.teacher)
        self.manifest = self.root / "input.json"
        self.output = self.root / "output"
        self.rows = [self.row(1, "train"), self.row(2, "val")]

    def tearDown(self):
        self.temp.cleanup()

    def row(self, i, split, kind=None):
        path = self.root / f"audio{i}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(struct.pack("<128h", *([i if kind is None else kind] * 128)))
        return dict(id=str(i), split=split, path=path.name, audio_sha256=extract.sha256(path),
                    language="en", mode="verbatim", license="CC0-1.0", source="synthetic audio fixture",
                    rights="created for this test", group=f"group{i}")

    def write_manifest(self, **kw):
        data = dict(schema_version=1, teacher_sha256=self.sha, samples=self.rows)
        data.update(kw)
        self.manifest.write_text(json.dumps(data))

    def run_tool(self, command="extract", extra=(), success=True, overrides=None):
        env = dict(extract.os.environ, CRISPASR_COHERE_V2_SPEC_CTC="4", CRISPASR_COHERE_V2_SPEC_DRAFT="4")
        env.update(overrides or {})
        if "--language" in extra and "de" in extra:
            env["EXPECT_DE"] = "1"
        args = [sys.executable, str(TOOL), command, "--lib", str(self.lib), "--teacher", str(self.teacher),
                "--teacher-sha256", self.sha]
        if command == "extract":
            args += ["--manifest", str(self.manifest), "--output", str(self.output)]
        result = subprocess.run(args + list(extra), env=env, text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result

    def test_identity_and_valid_extract(self):
        ident = json.loads(self.run_tool("identity").stdout)
        tokens = [b"<eos>", b"<en>", b"Z", b"a\0b", b"", b"<pad>"]
        expected = hashlib.sha256(struct.pack("<I", len(tokens)) + b"".join(
            struct.pack("<I", len(t)) + t for t in tokens)).hexdigest()
        self.assertEqual(ident["tokenizer_sha256"], expected)
        self.assertEqual(ident["forbidden_ids"], [0, 1, 4, 5])
        self.assertEqual(ident["input_dim"], 3)
        self.assertEqual(ident["vocab_size"], 6)
        self.assertEqual(ident["teacher_sha256"], self.sha)
        self.write_manifest(tokenizer_sha256=expected)
        self.run_tool()
        result = json.loads((self.output / "manifest.json").read_text())
        self.assertTrue(result["complete"])
        self.assertEqual(result["samples"][0]["audio_sha256"], self.rows[0]["audio_sha256"])
        self.assertEqual(result["extraction"]["backend_observed"], "CPU")
        row = result["samples"][0]
        file = self.output / row["path"]
        self.assertEqual(extract.sha256(file), row["feature_sha256"])
        with np.load(file, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["features"], [[1, 2, 3], [4, 5, 6]])
            np.testing.assert_array_equal(data["target_ids"], [2, 3])
            self.assertEqual(data["features"].dtype, np.dtype("float32"))
            self.assertEqual(data["target_ids"].dtype, np.dtype("int32"))

    def test_german_requires_consistent_rows_and_prompt(self):
        for row in self.rows:
            row["language"] = "de"
        self.write_manifest(language="de")
        self.run_tool(success=False)
        self.rows[0]["language"] = "en"
        self.write_manifest(language="de")
        self.run_tool(extra=("--language", "de"), success=False)
        self.rows[0]["language"] = "de"
        self.write_manifest(language="de")
        self.run_tool(extra=("--language", "de"))
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["language"], "de")
        self.assertTrue(all(r["language"] == "de" for r in manifest["samples"]))

    def test_qualification_probe(self):
        row = self.rows[0]
        path = self.manifest.parent / row["path"]
        result = json.loads(self.run_tool("probe", ["--audio", str(path),
                                                    "--audio-sha256", row["audio_sha256"]]).stdout)
        self.assertTrue(result["qualification_only"])
        self.assertTrue(result["eos_verified"])
        self.assertEqual(result["frames"], 2)
        self.assertEqual(result["tokens"], 2)
        self.assertNotIn("correction_fixture", result)
        failed = self.run_tool("probe", ["--audio", str(path), "--audio-sha256", row["audio_sha256"],
                                         "--correction-fixture", str(self.output)], success=False)
        self.assertIn("at least three tokens", failed.stderr)
        self.assertFalse(self.output.exists())

    def test_known_exclusions(self):
        self.rows += [self.row(i, "val") for i in range(3, 7)]
        self.write_manifest()
        self.run_tool()
        result = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(len(result["samples"]), 2)
        self.assertEqual([x["reason"] for x in result["excluded"]], [
            "no_eos_before_generation_limit", "empty_teacher_target", "forbidden_teacher_target",
            "ctc_infeasible_at_2x_upsampling"])

    def test_resume_budget_and_killed_worker_matches_uninterrupted(self):
        self.rows += [self.row(3, "train"), self.row(9, "test")]
        self.write_manifest()
        self.run_tool(extra=("--resume", "--max-new-rows", "1"))
        self.assertFalse((self.output / "manifest.json").exists())
        first = self.output / "features/00000000.npz"
        initial = first.stat()
        journal = self.output / "journal"
        self.assertTrue((journal / "00000000.json").is_file())
        # Simulate the write-before-seal crash window. An unsealed, bogus
        # canonical feature and a partial temp file cannot become labels.
        (self.output / "features/00000001.npz").write_bytes(b"unsealed")
        (journal / ".pending-crashed").write_bytes(b"partial")
        result = self.run_tool(extra=("--resume",), success=False, overrides={"CRASH_KIND": "3"})
        self.assertEqual(result.returncode, -9)
        self.assertFalse((self.output / "manifest.json").exists())
        self.assertTrue((journal / "00000001.json").exists())
        self.assertFalse((journal / "00000002.json").exists())
        self.run_tool(extra=("--resume", "--max-new-rows", "1"))
        self.assertFalse((self.output / "manifest.json").exists())
        self.run_tool(extra=("--resume",))
        self.assertEqual(first.stat().st_ino, initial.st_ino)
        self.assertEqual(first.stat().st_mtime_ns, initial.st_mtime_ns)
        recovered = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(len(recovered["samples"]), 3)
        self.assertEqual(recovered["excluded"][0]["reason"], "no_eos_before_generation_limit")
        self.output = self.root / "uninterrupted"
        self.run_tool()
        self.assertEqual(recovered, json.loads((self.output / "manifest.json").read_text()))

    def test_resume_rejects_identity_change_and_corrupted_feature(self):
        self.write_manifest()
        self.run_tool(extra=("--resume", "--max-new-rows", "1"))
        raw = self.manifest.read_bytes()
        self.manifest.write_bytes(raw + b"\n")  # same JSON, different exact pin
        self.assertIn("identity mismatch", self.run_tool(extra=("--resume",), success=False).stderr)
        self.manifest.write_bytes(raw)
        self.assertIn("identity mismatch", self.run_tool(extra=("--resume", "--max-new-tokens", "64"),
                                                          success=False).stderr)
        target = self.output / "features/00000000.npz"
        target.write_bytes(b"changed")
        self.assertIn("SHA256 mismatch", self.run_tool(extra=("--resume",), success=False).stderr)
        self.assertFalse((self.output / "manifest.json").exists())

    def test_resume_rejects_foreign_or_missing_journal_records(self):
        self.write_manifest()
        self.run_tool(extra=("--resume", "--max-new-rows", "1"))
        p = self.output / "journal/00000000.json"
        raw = p.read_bytes()
        record = json.loads(raw)
        record["row"]["id"] = "different audio"
        p.write_text(json.dumps(record))
        self.assertIn("audio metadata mismatch", self.run_tool(extra=("--resume",), success=False).stderr)
        p.write_bytes(raw)
        p.rename(p.with_name("00000001.json"))
        self.assertIn("non-contiguous", self.run_tool(extra=("--resume",), success=False).stderr)
        self.assertFalse((self.output / "manifest.json").exists())

    def test_resume_never_imports_legacy_archives_or_overwrites_completed(self):
        self.write_manifest()
        self.output.mkdir()
        (self.output / "features").mkdir()
        (self.output / "features/00000000.npz").write_bytes(b"legacy archive")
        self.assertIn("no extraction journal identity", self.run_tool(extra=("--resume",), success=False).stderr)
        self.output = self.root / "fresh"
        self.run_tool(extra=("--resume",))
        old = (self.output / "manifest.json").read_bytes()
        self.assertIn("completed feature manifest", self.run_tool(extra=("--resume",), success=False).stderr)
        self.assertEqual((self.output / "manifest.json").read_bytes(), old)

    def test_resume_exclusions_cannot_vanish_required_split(self):
        self.rows = [self.rows[0], self.row(4, "val")]
        self.write_manifest()
        self.run_tool(extra=("--resume", "--max-new-rows", "1"))
        self.assertIn("excluded every sample", self.run_tool(extra=("--resume",), success=False).stderr)
        self.assertFalse((self.output / "manifest.json").exists())

    def test_resume_lock_prevents_concurrent_worker(self):
        self.write_manifest()
        self.run_tool(extra=("--resume", "--max-new-rows", "1"))
        with (self.output / ".extract.lock").open("a+b") as owner:
            extract.fcntl.flock(owner, extract.fcntl.LOCK_EX | extract.fcntl.LOCK_NB)
            self.run_tool(extra=("--resume",), success=False)
        self.run_tool(extra=("--resume",))

    def test_native_error_no_usable_manifest(self):
        self.rows += [self.row(7, "val")]
        self.write_manifest()
        result = self.run_tool(success=False)
        self.assertIn("invalid native greedy output", result.stderr)
        self.assertFalse((self.output / "manifest.json").exists())
        self.assertFalse(json.loads((self.output / "incomplete.json").read_text())["complete"])

    def test_logits_mismatch_is_failure(self):
        self.rows += [self.row(8, "train")]
        self.write_manifest()
        self.assertIn("do not match", self.run_tool(success=False).stderr)
        self.assertFalse((self.output / "manifest.json").exists())

    def test_test_split_and_manifest_pin(self):
        self.rows.append(self.row(9, "test"))
        self.write_manifest()
        self.run_tool()
        result = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual([r["split"] for r in result["samples"]], ["train", "val", "test"])
        self.assertEqual(result["audio_manifest_sha256"], extract.sha256(self.manifest))

    def test_test_split_requires_groups_and_must_not_vanish(self):
        self.rows.append(self.row(4, "test"))
        del self.rows[0]["group"]
        self.write_manifest()
        self.assertIn("group", self.run_tool(success=False).stderr)
        self.rows[0]["group"] = "group1"
        self.write_manifest()
        self.assertIn("excluded every sample", self.run_tool(success=False).stderr)
        self.assertFalse((self.output / "manifest.json").exists())

    def test_split_vanishes(self):
        self.rows = [self.rows[0], self.row(4, "val")]
        self.write_manifest()
        self.assertIn("excluded every sample", self.run_tool(success=False).stderr)
        self.assertFalse((self.output / "manifest.json").exists())

    def test_pin_and_backend(self):
        self.assertIn("requested cuda, observed CPU", self.run_tool("identity", ["--device", "cuda"], False).stderr)
        self.teacher.write_bytes(b"changed model")
        self.assertIn("SHA256 mismatch", self.run_tool("identity", success=False).stderr)

    def test_metadata_preflight(self):
        for updates, msg in [({"license": "CC-BY-NC-4.0"}, "unsupported or uncleared license"),
                             ({"id": "1"}, "duplicate id"), ({"rights": ""}, "nonempty text"),
                             ({"group": "group1"}, "group appears in both splits"),
                             ({"audio_sha256": self.rows[0]["audio_sha256"]}, "duplicate source audio"),
                             ({"audio_sha256": "0" * 64}, "audio SHA256 mismatch"),
                             ({"mode": "clean"}, "only en/verbatim")]:
            original = self.rows[1]
            self.rows[1] = dict(original, **updates)
            self.write_manifest()
            self.assertIn(msg, self.run_tool(success=False).stderr)
            self.rows[1] = original
        self.write_manifest(tokenizer_sha256="0" * 64)
        self.assertIn("tokenizer fingerprint differs", self.run_tool(success=False).stderr)
        self.assertFalse(self.output.exists())

    def test_pcm_duplicate_different_file_digest(self):
        self.rows[1] = self.row(2, "val", kind=1)
        path = self.root / self.rows[1]["path"]
        # Append irrelevant bytes so the WAV digest changes but PCM is equal.
        with path.open("ab") as f:
            f.write(b"different")
        self.rows[1]["audio_sha256"] = extract.sha256(path)
        self.write_manifest()
        self.assertIn("duplicate decoded PCM", self.run_tool(success=False).stderr)

    def test_truncated_wav(self):
        path = self.root / self.rows[1]["path"]
        path.write_bytes(path.read_bytes()[:-2])
        self.rows[1]["audio_sha256"] = extract.sha256(path)
        self.write_manifest()
        self.assertIn("truncated WAV", self.run_tool(success=False).stderr)


if __name__ == "__main__":
    unittest.main()
