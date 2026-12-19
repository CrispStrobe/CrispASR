#!/usr/bin/env python3
"""Weight-free control: the cohere_v2 adapter applies hotwords per request (#689).

The server copies a request's `hotwords` / `hotwords_boost` into the
whisper_params it passes to transcribe() (tests/test-server-context.py covers
that routing). This compiles examples/cli/crispasr_backend_cohere_v2.cpp
unchanged against a recording stub of the cohere_v2 C API, and checks that
every transcribe() hands the runtime that call's list: a request's own words,
the startup list when the request has none, and an empty list (which clears)
when neither has any.
"""
from pathlib import Path
import os
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

STUBS = r'''
#include "crispasr_backend.h"
#include "whisper_params.h"
#include "cohere_v2.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

std::unique_ptr<CrispasrBackend> crispasr_make_cohere_v2_backend();

struct cohere_v2_context {};
static cohere_v2_context the_ctx;
static int workers = 0;
static std::vector<std::vector<std::string>> lists; // one per cohere_v2_set_hotwords call
static std::vector<float> boosts;

extern "C" {
// whisper_params' member initializers call it; the adapter never decodes with whisper.
whisper_full_params whisper_full_default_params(enum whisper_sampling_strategy) { return whisper_full_params{}; }
cohere_v2_context_params cohere_v2_context_default_params(void) { return cohere_v2_context_params{}; }
cohere_v2_context* cohere_v2_init_from_file(const char*, cohere_v2_context_params) { return &the_ctx; }
void cohere_v2_free(cohere_v2_context*) {}
bool cohere_v2_is_supported_language(cohere_v2_context*, const char*) { return true; }
void cohere_v2_set_hotwords(cohere_v2_context*, const char** words, int n, float boost) {
    std::vector<std::string> l;
    for (int i = 0; i < n; i++)
        l.push_back(words[i]);
    lists.push_back(l);
    boosts.push_back(boost);
}
void cohere_v2_set_frequency_penalty(cohere_v2_context*, float) {}
void cohere_v2_set_chunk_seconds(cohere_v2_context*, int) {}
void cohere_v2_set_batch_workers(cohere_v2_context*, int n) { workers = n; }
cohere_v2_result* cohere_v2_transcribe_with_timestamps(cohere_v2_context*, const float*, int, const char*,
                                                       const char*, bool) {
    return nullptr;
}
void cohere_v2_result_free(cohere_v2_result*) {}
const char* cohere_v2_token_text(cohere_v2_context*, int) { return ""; }
}

static void require(bool ok, const char* what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        exit(1);
    }
}

static std::vector<std::string> transcribe(CrispasrBackend& b, whisper_params p) {
    static const std::vector<float> pcm(1600, 0.0f);
    const size_t before = lists.size();
    b.transcribe(pcm.data(), (int)pcm.size(), 0, p);
    require(lists.size() == before + 1, "each transcribe() sets the hotwords exactly once");
    return lists.back();
}

int main() {
    using L = std::vector<std::string>;
    whisper_params startup;
    startup.model = "stub.gguf";
    startup.no_prints = true;

    // Only an offline CPU file can spend the processor budget on native batches.
    {
        auto b = crispasr_make_cohere_v2_backend();
        auto p = startup;
        p.fname_inp = {"one.wav"};
        p.use_gpu = false;
        p.n_processors = 2;
        require(b->init(p), "CPU init");
        require(b->capabilities() & CAP_PARALLEL_PROCESSORS, "processor capability");
        transcribe(*b, p);
        require(workers == 2, "two CPU batch workers");
        auto serial = [&](whisper_params q) {
            workers = 0;
            transcribe(*b, q);
            require(workers == 1, "no nested workers");
        };
        for (auto flag : {&whisper_params::vad, &whisper_params::stream, &whisper_params::mic,
                          &whisper_params::server, &whisper_params::use_gpu}) {
            auto q = p;
            q.*flag = true;
            serial(q);
        }
        auto q = p;
        q.vad_model = "vad.gguf";
        serial(q);
        q = p;
        q.vad_import_file = "slices.json";
        serial(q);
        p.fname_inp.push_back("two.wav");
        serial(p);
    }

    // No startup list: a plain request decodes with none, a request's own list applies
    // to it alone, and the next plain request clears it again.
    {
        auto b = crispasr_make_cohere_v2_backend();
        require(b->init(startup), "init");
        require(transcribe(*b, startup).empty(), "plain request: no hotwords");
        whisper_params rq = startup;
        rq.hotwords = " Telewest , whiteboard^3 ";
        rq.hotwords_boost = 4.0f;
        require(transcribe(*b, rq) == L{"Telewest", "whiteboard^3"}, "request list applies, trimmed");
        require(boosts.back() == 4.0f, "request boost applies");
        require(transcribe(*b, startup).empty(), "next plain request clears the previous request's words");
        require(boosts.back() == 2.0f, "next plain request is back to the default boost");
    }

    // A startup list: init() applies it, a request with no list keeps it (the server starts
    // each request from the startup params), and a request's own list replaces it.
    {
        whisper_params s = startup;
        s.hotwords = "Telewest";
        auto b = crispasr_make_cohere_v2_backend();
        require(b->init(s), "init with --hotwords");
        require(lists.back() == L{"Telewest"}, "init applies --hotwords");
        require(transcribe(*b, s) == L{"Telewest"}, "request without a list uses --hotwords");
        whisper_params rq = s;
        rq.hotwords = "whiteboard";
        require(transcribe(*b, rq) == L{"whiteboard"}, "request list replaces --hotwords");
        require(transcribe(*b, s) == L{"Telewest"}, "--hotwords is back for the next plain request");
    }
    puts("PASS: cohere_v2 per-request hotwords");
    return 0;
}
'''


class CohereV2RequestHotwords(unittest.TestCase):
    def test_adapter_applies_each_requests_hotwords(self):
        with tempfile.TemporaryDirectory(prefix='cohere-v2-hotwords-') as tmp:
            path = Path(tmp)
            (path / 'stubs.cpp').write_text(STUBS)
            inc = []
            for d in ('examples/cli', 'src', 'include', 'ggml/include'):
                inc += ['-I', str(ROOT / d)]
            subprocess.run(shlex.split(os.environ.get('CXX', 'c++')) + ['-std=c++17'] + inc + [
                str(ROOT / 'examples/cli/crispasr_backend_cohere_v2.cpp'), str(path / 'stubs.cpp'),
                '-o', str(path / 'probe')], check=True)
            subprocess.run([str(path / 'probe')], check=True)


if __name__ == '__main__':
    unittest.main()
