"""Model-free coverage for the native benchmark parser, gates and runner."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

RUNNER = Path(__file__).resolve().parents[1] / "tools" / "benchmark_cohere_spec.py"
SPEC = importlib.util.spec_from_file_location("benchmark_cohere_spec", RUNNER)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)

PHASE = "cohere_v2: bench 1.00 s audio: mel 1 ms, encoder 9 ms, decode 20 ms (2 tokens, 6.7 ms/token), timestamps 0 ms\n"
ROW = "cohere_v2: spec-oracle K=4 tokens=2 forwards=1 accepted=1 proposed=1 corrections=0 exact=1 eos=1 prefill_ms=5.000 greedy_ms=15.000 replay_ms=5.000\n"


def arm(log):
    return {"text": "test words", "tokens": [10, 11], "logprobs": [-1., -2.],
            "words": [], "align_error": "", "transcribe_ms": 31., "native_log": log}


class TestParser(unittest.TestCase):
    def pair(self, row=ROW, base=PHASE, shadow_phase=PHASE, tag="spec-oracle"):
        return bench.measure_pair(arm(base), arm(shadow_phase + row), 4, tag, 1, False)

    def test_real_decode_must_not_contaminate_shadow(self):
        unexpected = PHASE + "cohere_v2: spec-decode K=4 tokens=2\n"
        self.assertFalse(self.pair(base=unexpected)["pass"])
        self.assertFalse(self.pair(shadow_phase=unexpected)["pass"])

    def test_exact_oracle(self):
        r = self.pair()
        self.assertTrue(r["pass"])
        self.assertEqual(r["loop_ratio"], 3.0)
        self.assertEqual(r["prefill_ms"], 5.0)

    def test_ctc_charges_draft(self):
        row = ROW.replace("spec-oracle", "spec-ctc").strip() + " draft_tokens=2 draft_ms=2.500 timestamps=0 draft_exact=1\n"
        r = self.pair(row, tag="spec-ctc")
        self.assertTrue(r["pass"])
        self.assertEqual(r["loop_ratio"], 2.0)
        self.assertEqual(r["ctc_loop_ratio_with_encoder_delta"], 2.0)
        self.assertEqual(r["draft_exact_chunks"], 1)
        r = self.pair(row, shadow_phase=PHASE.replace("encoder 9", "encoder 12"), tag="spec-ctc")
        self.assertEqual(r["encoder_delta_ms"], 3.0)
        self.assertAlmostEqual(r["ctc_loop_ratio_with_encoder_delta"], 15 / 10.5)

    def test_head_charges_draft(self):
        row = ROW.replace("spec-oracle", "spec-head").strip() + " draft_tokens=0 draft_ms=2.500 timestamps=0 draft_exact=0\n"
        r = self.pair(row, tag="spec-head")
        self.assertTrue(r["pass"])
        self.assertEqual(r["head_loop_ratio_with_encoder_delta"], 2.0)
        self.assertEqual(r["draft_tokens"], 0)
        self.assertFalse(self.pair(base=PHASE + row)["pass"])

    def test_reject_incomplete_or_failed(self):
        for row in ("", ROW.replace("exact=1", "exact=0"), ROW.replace("eos=1", "eos=0"),
                    ROW.replace("K=4", "K=8"), ROW + ROW,
                    ROW.replace("replay_ms=5.000", "replay_ms=nan"),
                    ROW.replace("accepted=1", "accepted=2"),
                    ROW.strip() + " failed=1\n",
                    "cohere_v2: spec-oracle skipped: requires plain greedy decoding\n"):
            with self.subTest(row=row):
                r = self.pair(row)
                self.assertFalse(r["pass"])
                self.assertNotIn("loop_ratio", r)

    def test_reject_truncated_audio_and_recovery(self):
        self.assertFalse(self.pair(base=PHASE.replace("1.00", "0.20"))["pass"])
        self.assertFalse(self.pair(base=PHASE + "cohere_v2: repetitive decode at 0.00-1.00 s\n")["pass"])

    def test_no_shadow_in_baseline(self):
        self.assertFalse(self.pair(base=PHASE + ROW)["pass"])

    def test_token_parity(self):
        shadow = arm(PHASE + ROW)
        shadow["tokens"] = [10, 12]
        r = bench.measure_pair(arm(PHASE), shadow, 4, "spec-oracle", 1, False)
        self.assertFalse(r["pass"])

    def test_logprobs(self):
        shadow = arm(PHASE + ROW)
        shadow["logprobs"] = [-1., -2.1]
        r = bench.measure_pair(arm(PHASE), shadow, 4, "spec-oracle", 1, False)
        self.assertFalse(r["pass"])

    def test_summarise_does_not_hide_failures(self):
        good = self.pair()
        bad = self.pair(ROW.replace("exact=1", "exact=0"))
        pairs = [{"clip": 0, "width": 4, "warmup": False, "assessment": x}
                 for x in (good, bad, good)]
        result = bench.summarise(pairs)[0]
        self.assertEqual(result["failures"], 1)
        self.assertNotIn("loop_ratio", result)
        pairs[1]["warmup"] = True
        self.assertNotIn("loop_ratio", bench.summarise(pairs)[0])

    def test_two_chunk_stats(self):
        baseline = arm(PHASE + PHASE)
        baseline["tokens"] *= 2
        baseline["logprobs"] *= 2
        shadow = dict(baseline, native_log=ROW + ROW + PHASE + PHASE)
        result = bench.measure_pair(baseline, shadow, 4, "spec-oracle", 2, False)
        self.assertTrue(result["pass"])
        self.assertEqual(result["tokens"], 4)
        self.assertEqual(result["forwards"], 2)
        self.assertEqual(bench.stats([1, 2, 99]), {"median": 2, "p95": 99})


FAKE_NATIVE = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    int n_threads, verbosity; bool use_gpu; int max_new_tokens;
    bool word_timestamps; int timestamp_mode, beam_size;
} params;
typedef struct { char *text; float t0, t1; } word;
typedef struct {
    char *text; char language[16]; int n_tokens; int32_t *tokens;
    float *token_logprobs; int n_words; word *words; char *align_error;
} result;
void crispasr_set_gpu_backend(const char *backend) { (void)backend; }
params cohere_v2_context_default_params(void) { return (params){0}; }
void *cohere_v2_init_from_file(const char *p, params q) {
    (void)p;
    if (q.use_gpu || q.beam_size != 1 || q.n_threads < 1 ||
        strcmp(getenv("CRISPASR_COHERE_V2_BATCH"),"1")) return NULL;
    fprintf(stderr,"cohere_v2: encoder 1 x d=1, decoder 1 x d=1 (1/1 heads), vocab 2, 1 languages, backend CPU\n");
    if (getenv("CRISPASR_COHERE_V2_SPEC_HEAD"))
        fprintf(stderr, "cohere_v2: loaded local spec-head (CPU, shadow only)\n");
    return malloc(1);
}
void cohere_v2_free(void *ctx) { free(ctx); }
void cohere_v2_set_batch_workers(void *ctx, int n) { (void) ctx; if(n!=1) abort(); }
result *cohere_v2_transcribe_with_timestamps(void *ctx, const float *pcm, int n,
                            const char *lang, const char *mode, bool ts) {
    (void)ctx;
    if (pcm[0] != 0.0f || n != 16000 || strcmp(lang, "en") || strcmp(mode,"verbatim")) return NULL;
    char *w = getenv("CRISPASR_COHERE_V2_SPEC_ORACLE");
    const char *tag = "oracle";
    if (!w) { w = getenv("CRISPASR_COHERE_V2_SPEC_CTC"); tag = "ctc"; }
    if (!w) { w = getenv("CRISPASR_COHERE_V2_SPEC_HEAD_K"); tag = "head"; }
    if (w) {
        fprintf(stderr, "cohere_v2: spec-%s K=%s tokens=2 forwards=1 accepted=1 proposed=1 corrections=0 exact=%d eos=1 prefill_ms=5.000 greedy_ms=15.000 replay_ms=5.000",
            tag, w, getenv("FAKE_FAIL") ? 0 : 1);
        if (strcmp(tag,"oracle")) fprintf(stderr, " draft_tokens=2 draft_ms=2.500 timestamps=%d draft_exact=1", ts);
        fprintf(stderr,"\n");
    }
    fprintf(stderr,"cohere_v2: bench 1.00 s audio: mel 1 ms, encoder 9 ms, decode 20 ms (2 tokens, 6.7 ms/token), timestamps 0 ms\n");
    static result r = {0};
    static int32_t ids[] = {10,11};
    static float lp[] = {-1,-2};
    static word words[] = {{"test",0.0f,0.5f},{"words",0.5f,1.0f}};
    r.text = "test words"; r.n_tokens = 2; r.tokens = ids; r.token_logprobs = lp;
    r.n_words = ts ? 2 : 0; r.words = ts ? words : NULL;
    return &r;
}
void cohere_v2_result_free(result *r) { (void)r; }
"""


@unittest.skipUnless(sys.platform in ("linux", "darwin") and shutil.which("cc"),
                     "requires POSIX C compiler")
class TestNativeRun(unittest.TestCase):
    def test_resident_abi_and_real_c_stderr(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c = root / "fake.c"
            c.write_text(FAKE_NATIVE, encoding="utf-8")
            lib = root / ("fake.dylib" if sys.platform == "darwin" else "fake.so")
            subprocess.run(["cc", "-shared", "-fPIC", str(c), "-o", str(lib)], check=True)
            model, audio = root / "model.gguf", root / "speech.wav"
            model.write_bytes(b"fake gguf")
            with wave.open(str(audio), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                w.writeframes(bytes(32000))
            args = [sys.executable, str(RUNNER), "--lib", str(lib), "--model", str(model),
                    "--model-revision", "test", "--build-revision", "test",
                    "--build-label", "fake C", "--quant", "q8_0", "--language", "en",
                    "--device", "cpu", "--device-label", "test",
                    "--audio", str(audio), "--runs", "3", "--widths", "4", "--timestamps"]
            for draft, fail in (("oracle", False), ("ctc", False), ("head", False), ("oracle", True)):
                output = root / f"{draft}-{fail}"
                env = dict(os.environ)
                env.pop("FAKE_FAIL", None)
                env["CRISPASR_COHERE_V2_SPEC_DECODE"] = "8"
                if fail:
                    env["FAKE_FAIL"] = "1"
                extra = ["--head", str(model)] if draft == "head" else []
                p = subprocess.run(args + ["--output", str(output), "--draft", draft] + extra,
                                   capture_output=True, text=True, env=env, timeout=30)
                self.assertEqual(p.returncode, int(fail), p.stderr)
                report = json.loads((output / "report.json").read_text())
                self.assertNotIn("CRISPASR_COHERE_V2_SPEC_DECODE", report["settings"]["env_numeric"])
                self.assertEqual(report["pass"], not fail)
                if draft == "head":
                    self.assertEqual(report["head"]["sha256"], bench.sha256(model))
                self.assertTrue(report["complete"])
                self.assertEqual(report["device"]["observed_backend"], "CPU")
                self.assertEqual(len(report["pairs"]), 4)
                self.assertEqual([x["order"] for x in report["pairs"]], ["AB", "BA", "AB", "BA"])
                self.assertEqual(report["summary"][0]["passes"], 0 if fail else 3)
                for pair in report["pairs"]:
                    base_log = (output / pair["baseline"]["stderr_file"]).read_text()
                    shadow_log = (output / pair["shadow"]["stderr_file"]).read_text()
                    self.assertIn("bench", base_log)
                    self.assertNotIn("spec-", base_log)
                    self.assertIn("spec-" + draft, shadow_log)
                if not fail:
                    self.assertEqual(report["summary"][0]["loop_ratio"]["median"],
                                     3. if draft == "oracle" else 2.)


if __name__ == "__main__":
    unittest.main()
