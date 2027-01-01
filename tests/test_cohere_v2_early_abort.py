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
#include <cstdio>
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

// Keep this independent of State: an aborted search is safe only if the
// complete, unguarded winner satisfies the original whole-sequence rules.
bool original_repetition(std::vector<int32_t> ids, const std::vector<int>& eos) {
    auto end = std::find_if(ids.begin(), ids.end(), [&](int t) {
        return std::find(eos.begin(), eos.end(), t) != eos.end();
    });
    ids.erase(end, ids.end());
    for (size_t p = 1; p <= 4; ++p) {
        size_t matching = 0;
        for (size_t i = p; i < ids.size(); ++i) {
            matching = ids[i] == ids[i - p] ? matching + 1 : 0;
            if (matching >= p * 31)
                return true;
        }
    }
    for (size_t n = 128; n <= ids.size(); ++n)
        if (std::set<int32_t>(ids.begin() + n - 128, ids.begin() + n).size() <= 40)
            return true;
    return false;
}

void differential(int mode) {
    using namespace core_beam_decode;
    int aborted = 0;
    for (int beams : {1, 2, 5}) {
        for (float penalty : {0.f, 1.f, 2.f}) {
            for (auto stopping : {EarlyStopping::False, EarlyStopping::True, EarlyStopping::Never}) {
                for (bool branch : {false, true}) {
                    Config cfg;
                    cfg.vocab_size = 48;
                    cfg.eos_ids = {46, 47};
                    cfg.beam_size = beams;
                    cfg.max_new_tokens = 176;
                    cfg.length_penalty = penalty;
                    cfg.length_offset = beams % 3;
                    cfg.early_stopping = stopping;
                    std::vector<float> seed(48, -100.f);
                    for (int i = 0; i < beams; ++i)
                        seed[i] = 5.f - .1f * i;
                    if (mode == 3)
                        seed[47] = 6.f; // clean finish ahead of looping continuations
                    int calls = 0;
                    auto step = [&](auto& running, auto& logits) {
                        ++calls;
                        for (size_t i = 0; i < running.size(); ++i) {
                            const auto& ids = running[i].tokens;
                            const int n = (int)ids.size(), first = ids.front();
                            int t = 0;
                            if (mode == 1)
                                t = n % 4;
                            if (mode == 2)
                                t = n % 17; // only the 128-token window can trigger
                            if (mode == 4 || (mode == 6 && first == beams - 1))
                                t = (n + first) % 43; // non-repetitive active beam
                            logits[i].assign(48, -100.f);
                            logits[i][t] = 0.f;
                            // Close alternatives exercise parent changes and copied detector state.
                            if (branch)
                                logits[i][(t + 1) % (mode == 2 ? 17 : 43)] = -3.f - .1f * (n % 5);
                            if (mode == 5 && n == 31)
                                logits[i][46 + first % 2] = 20.f; // EOS does not count as token 32
                        }
                    };
                    auto full = detail::hf_search_batch<int>(seed.data(), cfg, 0, step);
                    const int full_calls = calls;
                    calls = 0;
                    int stopped = -1; // every call must initialize the output
                    cfg.repetition_step = &stopped;
                    auto guarded = detail::hf_search_batch<int>(seed.data(), cfg, 0, step);
                    const bool safe = stopped
                        ? guarded.tokens.empty() && guarded.probs.empty() && calls < full_calls &&
                              stopped < cfg.max_new_tokens && original_repetition(full.tokens, cfg.eos_ids)
                        : guarded.tokens == full.tokens && guarded.probs == full.probs && calls == full_calls;
                    if (!safe) {
                        std::fprintf(stderr, "mode=%d beams=%d penalty=%g stopping=%d branch=%d stopped=%d\n",
                                     mode, beams, penalty, (int)stopping, branch, stopped);
                        std::abort();
                    }
                    aborted += stopped > 0;
                    if (mode == 4 || mode == 5)
                        assert(!stopped);
                }
            }
        }
    }
    if (mode <= 2)
        assert(aborted > 0);
}

int main(int argc, char** argv) {
    if (argc == 1)
        prefixes();
    else if (argc == 3 && !std::strcmp(argv[1], "differential"))
        differential(std::atoi(argv[2]));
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

    def test_beam_output_equivalence(self):
        cases = ('single-token loop', 'four-token loop', 'low-diversity window',
                 'clean finished winner', 'clean active beams', 'EOS before threshold',
                 'mixed clean and looping beams')
        for mode, case in enumerate(cases):
            with self.subTest(case=case):
                subprocess.run([str(self.binary), 'differential', str(mode)], check=True, timeout=30)


if __name__ == '__main__':
    unittest.main()
