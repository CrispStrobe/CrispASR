"""Check the incremental retry trigger and HF stopping rule without model weights."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CohereV2EarlyAbort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name)
        cls.binary = path / 'probe'
        source = r'''
#include "core/beam_decode.h"
#include <cassert>
#include <random>
#include <set>

// Check each prefix against the original rules applied to the newest suffix.
void check(const std::vector<int32_t>& ids, int expected = -1) {
    core_repetition::State state;
    int first = 0;
    for (size_t n = 1; n <= ids.size(); ++n) {
        for (size_t p = 1; !first && p <= 4 && n >= 32 * p; ++p)
            if (std::equal(ids.begin() + n - 32 * p, ids.begin() + n - p, ids.begin() + n - 31 * p))
                first = (int)n;
        if (!first && n >= 128 && std::set<int32_t>(ids.begin() + n - 128, ids.begin() + n).size() <= 40)
            first = (int)n;
        assert(state.advance(ids.data(), n) == (first != 0));
    }
    assert(expected < 0 || first == expected);
}

void prefixes() {
    for (int p = 1; p <= 4; ++p) {
        std::vector<int32_t> ids;
        for (int i = 0; i < p * 32; ++i)
            ids.push_back(i % p);
        ids.push_back(99);
        check(ids, p * 32);
    }
    for (int d : {40, 41}) {
        std::vector<int32_t> ids = {99};
        for (int i = 0; i < 256; ++i)
            ids.push_back(i % d);
        check(ids, d == 40 ? 129 : 0);
    }
    std::mt19937 rng(672);
    for (int i = 0; i < 500; ++i) {
        std::vector<int32_t> ids(320);
        const int d = 32 + rng() % 64;
        for (auto& t : ids)
            t = rng() % d;
        check(ids);
    }
}

// The five seeds differ. Four loop after 32 more steps. The last can
// keep changing, or an earlier finish can still win the whole search.
void search(int mode) {
    core_beam_decode::Config cfg;
    cfg.vocab_size = 8;
    cfg.eos_id = 7;
    cfg.beam_size = 5;
    cfg.max_new_tokens = 60;
    int stopped = 0, calls = 0;
    if (mode)
        cfg.repetition_step = &stopped;
    float seed[] = {5, 4, 3, 2, 1, 0, -1, -100};
    if (mode == 3)
        seed[7] = 12;
    auto step = [&](auto& running, auto& logits) {
        ++calls;
        for (size_t i = 0; i < running.size(); ++i) {
            const auto& ids = running[i].tokens;
            logits[i].assign(8, -100.f);
            const int tok = mode == 2 && ids.front() == 4 ? (int)(ids.size() % 7) : 0;
            logits[i][tok] = 0.f;
            if (mode == 4 && ids.size() == 32 && ids.front() == 0)
                logits[i][7] = 0.5f;
        }
    };
    auto r = core_beam_decode::detail::hf_search_batch<int>(seed, cfg, 0, step);
    if (mode == 1 || mode == 4) {
        assert(stopped == 33 && calls == 32 && r.tokens.empty() && r.probs.empty());
    } else {
        assert(!stopped && calls == 59);
        assert(r.tokens.size() == (mode == 3 ? 1 : 60) && r.probs.size() == r.tokens.size());
    }
}

int main(int argc, char** argv) {
    if (argc == 1)
        prefixes();
    else
        search(std::atoi(argv[1]));
}
'''
        (path / 'probe.cpp').write_text(source)
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2',
                        *shlex.split(os.environ.get('CXXFLAGS', '')), '-UNDEBUG',
                        '-I' + str(ROOT / 'src'), str(path / 'probe.cpp'), '-o', str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_prefixes(self):
        subprocess.run([str(self.binary)], check=True, timeout=30)

    def test_possible_winners(self):
        for i, case in enumerate(('disabled', 'all loop', 'one clean', 'clean finish', 'looping finish')):
            with self.subTest(case=case):
                subprocess.run([str(self.binary), str(i)], check=True, timeout=15)


if __name__ == '__main__':
    unittest.main()
