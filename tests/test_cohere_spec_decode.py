#!/usr/bin/env python3
"""SPEC-05 committed scores, rollback, and optional live CPU decode through the C ABI."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_session_utf8 import definition

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark_cohere_spec as bench

LIVE = None
DECODE = bench.PREFIX + "SPEC_DECODE"


def wide_fixture(identity, tokens, path):
    """Make one full 32-row block: six correct IDs, then distinct alternating mistakes."""
    import numpy as np
    import cohere_spec_draft as draft

    data = json.loads(identity.read_text())
    c = draft.Contract(data["input_dim"], 8, 1, 15, data["vocab_size"], data["teacher_sha256"],
                       data["tokenizer_sha256"], bench.sha256(identity), "MIT").validate()
    disallowed = set(data["forbidden_ids"]) | set(tokens)
    wrong = [i for i in range(c.vocab_size) if i not in disallowed][:2]
    weights = {k: np.zeros(shape, np.float32) for k, shape in c.shapes().items()}
    # The two upsampling phases alternate between wrong IDs. Delayed rising
    # edges override only the first six steps, crossing two verification tiles.
    bias = weights["input.bias"].reshape(2, 8)
    bias[:, :6] = 1
    bias[0, 6] = bias[1, 7] = 1
    weights["output.weight"][wrong[0], 6] = weights["output.weight"][wrong[1], 7] = 1
    weights["blk.0.norm.weight"].fill(1)
    weights["blk.0.pw.bias"][:6] = -1
    for channel, token in enumerate(tokens[:6]):
        k = c.kernel_size // 2 - channel
        weights["blk.0.dw.weight"][channel, k-1:k+1] = [-1, 1]
        weights["blk.0.pw.weight"][channel, channel] = 4
        weights["output.weight"][token, channel] = 1
    draft.write_gguf(path, c, weights, synthetic=True)


class DecodeControls(unittest.TestCase):
    def test_committed_rows_and_rollback(self):
        # Extract the real decoder and scorer. Only logits and KV storage are controlled.
        source = (ROOT / "src/cohere_v2.cpp").read_text()
        start = source.index("bool decode_spec_head(")
        end = source.index("\n}", source.index("catch (const std::exception&)", start)) + 2
        code = r'''
#include "core/spec_decode.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
using core_spec_decode::Tokens;
using Row = std::vector<float>;
constexpr const char* kTag = "test";
struct cohere_v2_context {
    struct { struct { int vocab = 6, max_length = 20, eos = 0; } hp; } m;
    struct { int max_new_tokens = 0, beam_size = 1; } params;
    struct Head { bool supports(const std::string& lang) const { return lang == "en"; } } head;
    Head* spec_head = &head;
    int backend = 1, backend_cpu = 1, batch = 1, kstep = 0, frequency_penalty = 0;
    bool backend_blas = false, flash = false, graph_cache = false, boundary_fix = false;
    struct { bool enabled = false; } step_cache;
    Tokens hotword_trie;
    struct Buffer { int ne[2] = {1,20}; } buf;
    Buffer* kv_k = &buf;
    int fault = 0, retired = 0, calls = 0;
};
struct chunk_state {
    Row enc, lp;
    int T_enc = 1;
    Tokens ids;
    struct { Tokens ids; double draft_ms = 0; } ctc_draft;
};
struct decode_scratch { cohere_v2_context* c; ~decode_scratch() { ++c->retired; } };
bool ensure_kv(cohere_v2_context*) { return true; }
bool prepare_cross(cohere_v2_context*, const float*, int) { return true; }
Row logits(int pos) {
    Row r(6, 0);
    r[pos < 4 ? pos + 1 : 0] = (float)(pos + 1);
    return r;
}
bool decoder_step(cohere_v2_context* c, const Tokens&, int past, Row& row) {
    ++c->calls;
    if (past && c->fault == 5) return false;
    row = logits(c->fault == 6 ? 4 : past); // one-token prompt
    return true;
}
bool decoder_verify(cohere_v2_context* c, const Tokens& ids, int past, Tokens& dev, std::vector<Row>* rows) {
    ++c->calls;
    if (c->fault == 1) return false;
    if (c->fault == 2) throw std::runtime_error("controlled");
    rows->clear();
    dev.assign(ids.size(), 5); // force host tie rule
    for (size_t i = 0; i < ids.size(); ++i)
        rows->push_back(logits(past + (int)i));
    if (c->fault == 3) rows->pop_back();
    if (c->fault == 4) rows->front().front() = NAN;
    return true;
}
'''
        for marker in ("std::vector<int> spec_widths(", "int spec_decode_width(", "float log_softmax_at("):
            code += definition(source, marker) + "\n"
        code += source[start:end]
        code += r'''
int main() {
    cohere_v2_context c;
    auto width = [&] { return spec_decode_width(&c, false, "en", "verbatim", 1); };
    assert(width() == 8);
    assert(!spec_decode_width(&c, true, "en", "verbatim", 1));
    assert(!spec_decode_width(&c, false, "en", "clean", 1));
    assert(!spec_decode_width(&c, false, "de", "verbatim", 1));
    assert(!spec_decode_width(&c, false, "en", "verbatim", 2));
    for (auto* field : {&c.params.beam_size, &c.batch, &c.frequency_penalty, &c.backend, &c.kstep}) {
        const int saved = *field;
        *field = 2;
        assert(!width());
        *field = saved;
    }
    for (auto* flag : {&c.backend_blas, &c.flash, &c.graph_cache, &c.boundary_fix, &c.step_cache.enabled}) {
        *flag = true;
        assert(!width());
        *flag = false;
    }
    c.hotword_trie.push_back(1);
    assert(!width());
    c.hotword_trie.clear();
    c.spec_head = nullptr;
    assert(!width());

    chunk_state st;
    for (const Tokens& draft : std::vector<Tokens>{{1,2,5,5}, {1,2,3,4}, {1,5}, {5}}) {
        st.ctc_draft.ids = draft;
        for (int cap : {1, 3, 5}) {
            c.params.max_new_tokens = cap;
            c.calls = 0;
            assert(decode_spec_head(&c, st, {5}, 3));
            const Tokens expected = {1,2,3,4};
            assert(st.ids == Tokens(expected.begin(), expected.begin() + std::min(cap, 4)));
            assert(st.ids.size() == st.lp.size());
            for (size_t i = 0; i < st.ids.size(); ++i)
                assert(st.lp[i] == log_softmax_at(logits((int)i), st.ids[i]));
            if (draft == expected && cap == 5) assert(c.calls == 3); // prefill, bonus, EOS
        }
    }
    st.ctc_draft.ids = {1,2,5};
    for (int fault = 1; fault <= 5; ++fault) {
        st.ids = {5};
        st.lp = {-99};
        c.fault = fault;
        c.retired = 0;
        assert(!decode_spec_head(&c, st, {5}, 8));
        assert(st.ids == Tokens{5} && st.lp == Row{-99} && c.retired == 1);
    }
    c.fault = 6; // prefill EOS
    assert(decode_spec_head(&c, st, {5}, 8) && st.ids.empty() && st.lp.empty());
    core_spec_decode::Stats stats;
    Tokens output;
    auto verify = [](const Tokens&, size_t, Tokens& ids) { ids = {2,3}; return true; };
    auto fail_second_score = [](size_t row, int32_t) { return row == 0; };
    assert(!core_spec_decode::run(1, 0, 1, 8, 2, {1,2}, verify, output, stats, fail_second_score));
    assert(output.empty() && !stats.passes && !stats.accepted && !stats.eos);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "decode"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O1",
                            *shlex.split(os.environ.get("CXXFLAGS", "")), "-UNDEBUG",
                            "-I" + str(ROOT / "src"), "-x", "c++", "-", "-o", str(exe)],
                           input=code, text=True, check=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith(bench.PREFIX)}
            env[DECODE] = "8"
            run = subprocess.run([str(exe)], text=True, capture_output=True, timeout=30, env=env)
            self.assertEqual(run.returncode, 0, run.stderr)


class LiveDecode(unittest.TestCase):
    def test_native(self):
        if not LIVE:
            self.skipTest("supply --lib --model --correction --blank to test real CPU inference")
        with patch.dict(os.environ), tempfile.TemporaryDirectory() as tmp:
            for key in list(os.environ):
                if key.startswith(bench.PREFIX):
                    del os.environ[key]
            os.environ.update(CRISPASR_COHERE_V2_BATCH="1", CRISPASR_COHERE_V2_CPU_BLAS="0")
            pcm = bench.read_pcm(ROOT / "samples/jfk.wav")
            log = Path(tmp) / "native.log"
            wide = Path(tmp) / "wide.gguf"
            for head in [LIVE.correction, LIVE.blank] + ([wide] if LIVE.identity else []):
                os.environ[bench.HEAD_PATH] = str(head.resolve())
                with bench.stderr_log(log):
                    native = bench.Native(LIVE.lib.resolve(), LIVE.model.resolve(), 2, "cpu", False)
                try:
                    def check(audio, width, expected, language="en"):
                        os.environ.pop(DECODE, None)
                        baseline = native.transcribe(audio, language, False)
                        os.environ[DECODE] = width
                        with bench.stderr_log(log):
                            result = native.transcribe(audio, language, False)
                        trace = log.read_text()
                        self.assertIn("spec-decode " + expected, trace)
                        self.assertNotIn("spec-head K=", trace)
                        self.assertEqual(result["text"], baseline["text"])
                        self.assertEqual(result["tokens"], baseline["tokens"])
                        self.assertEqual(len(result["logprobs"]), len(result["tokens"]))
                        diff = max((abs(a - b) for a, b in zip(result["logprobs"], baseline["logprobs"], strict=True)),
                                   default=0.0)
                        self.assertLessEqual(diff, 1e-4)
                        print(f"{head.name} {language} K={width}: {len(result['tokens'])} IDs, max |Δ logp|={diff:g}")
                        return trace, baseline["tokens"]

                    if head == LIVE.correction:
                        for k in ("8", "16"):
                            trace, tokens = check(pcm, k, f"K={k} ")
                            self.assertIn("accepted=1 proposed=2 corrections=1 eos=1 draft_tokens=3", trace)
                        if LIVE.identity:
                            wide_fixture(LIVE.identity, tokens, wide)
                        check((bench.C.c_float * 16000)(), "8", "K=8 ")
                        check(pcm, "sweep", "skipped")
                        check(pcm, "8", "skipped", "de")
                    elif head == LIVE.blank:
                        trace, _ = check(pcm, "8", "fallback K=8 reason=empty")
                        self.assertIn("accepted=0 proposed=0 corrections=0 eos=1 draft_tokens=0", trace)
                    else:
                        trace, _ = check(pcm, "32", "K=32 ")
                        # The draft shares five tokens with the target. It is realigned after every
                        # miss (core/spec_decode.h), so all 21 passes propose 31 tokens.
                        self.assertIn("forwards=21 accepted=5 proposed=651 corrections=21 eos=1", trace)
                finally:
                    native.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("lib", "model", "correction", "blank"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--identity", type=Path, help="teacher identity JSON for full-width verification")
    args, rest = parser.parse_known_args()
    if any(vars(args).values()):
        if not all((args.lib, args.model, args.correction, args.blank)):
            parser.error("live test needs --lib, --model, --correction and --blank")
        LIVE = args
    unittest.main(argv=[sys.argv[0], *rest])
