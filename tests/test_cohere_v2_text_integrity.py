"""Exercise production Cohere v2 text/CTC mapping without model weights.

The small vocabulary deliberately byte-falls back for the kanji lost in #668.
It tests real grouping, normalization and detokenization, not ASR accuracy.
"""

import ctypes
import os
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

from test_session_utf8 import definition

ROOT = Path(__file__).resolve().parents[1]


class CohereV2TextIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (ROOT / 'src/cohere_v2.cpp').read_text()
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name)
        code = r'''
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include "cohere_v2_hotwords.h"
#include "core/asr_context_bias.h"
#include "core/repetition_guard.h"
#include "core/spec_decode.h"
#include "core/spec_external_result.h"
#include "core/utf8.h"
using cohere_v2_hotwords::kSpmWord;
constexpr const char* kTag = "cohere_v2";
struct model {
    std::vector<std::string> vocab;
    std::unordered_map<uint32_t, std::string> nfkc, casefold;
    std::unordered_map<std::string, int32_t> spm_tok2id, merge_rank;
    std::unordered_map<std::string, int> ctc_vocab;
};
'''
        for marker in ('std::string detok(', 'void put_utf8(', 'std::vector<uint32_t> codepoints(',
                       'bool is_space_cp(', 'std::string normalize_ctc_text(', 'bool is_byte_piece(',
                       'std::string normalize_ctc_piece(', 'std::vector<std::string> spm_tokenize(',
                       'std::string pieces_to_string('):
            code += definition(source, marker) + '\n'
        code += definition(source, 'struct word_labels {') + ';\n'
        for marker in ('std::vector<std::vector<std::string>> group_ctc_pieces(',
                       'std::vector<word_labels> map_to_ctc_labels(', 'bool excessive_repetition('):
            code += definition(source, marker) + '\n'
        code += r'''
struct cohere_v2_context {
    model m;
    struct { int beam_size = 1, max_new_tokens = 0; } params;
    core_context_bias::Trie hotword_trie;
    float hotword_boost = 2.0f, frequency_penalty = 0.0f;
    std::vector<int32_t> next_ids;
    bool fail = false;
    int calls = 0, used_beam = 0, used_limit = -1;
};
// Test only retry policy and state restoration. This controlled decoder does
// not claim to reproduce neural inference or recognition quality.
bool greedy(cohere_v2_context* c, const float*, int, const std::vector<int32_t>&, int limit,
            std::vector<int32_t>& ids, std::vector<float>* lp, std::vector<float>*, double*, const void*, int*) {
    ++c->calls;
    c->used_beam = c->params.beam_size;
    c->used_limit = limit;
    ids = c->next_ids;
    lp->assign(ids.size(), -.5f);
    return !c->fail;
}
'''
        code += definition(source, 'bool retry_repetitive_decode(') + '\n'
        code += definition(source, 'int pick_token(') + '\n'
        code += definition(source, 'struct ctc_shadow_draft {') + ';\n'
        code += definition(source, 'struct chunk_state {') + ';\n'
        code += definition(source, 'bool decode_in_parts(') + '\n'
        code += r'''
static model fixture() {
    model m;
    auto add = [&](const std::string& p, bool ctc = true) {
        if (m.spm_tok2id.count(p)) return;
        m.spm_tok2id[p] = (int32_t)m.vocab.size();
        m.vocab.push_back(p);
        if (ctc) m.ctc_vocab[p] = (int)m.ctc_vocab.size();
    };
    add(kSpmWord, false);
    for (int b = 0; b < 256; ++b) {
        char piece[7];
        std::snprintf(piece, sizeof(piece), "<0x%02X>", b);
        add(piece);
    }
    const std::string chars = "司配茶てるしなくいいな。！？、「」あハ寿";
    for (size_t i = 0; i < chars.size();) {
        size_t start = i;
        const auto cp = core_unicode::utf8_next(chars.data(), chars.size(), i);
        const auto s = chars.substr(start, i - start);
        // 寿, 膳, 緑, 捨 must pass through the byte fallback path.
        if (s != "寿") add(s, core_unicode::category(cp) != core_unicode::CAT_P);
    }
    for (char c = ' '; c <= '~'; ++c) {
        add(std::string(1, c), c == '.' || core_unicode::category(c) != core_unicode::CAT_P);
        if (c >= 'A' && c <= 'Z') m.casefold[c] = std::string(1, char(c + ('a' - 'A')));
    }
    return m;
}
static std::vector<word_labels> words;
static std::string result;
extern "C" int map_words(const char* text, bool no_space) {
    words = map_to_ctc_labels(fixture(), text, no_space);
    return (int)words.size();
}
extern "C" const char* word_text(int i) { return words.at((size_t)i).word.c_str(); }
extern "C" int label_count(int i) { return (int)words.at((size_t)i).labels.size(); }
extern "C" const char* decode_bytes(const unsigned char* bytes, int n) {
    model m = fixture();
    std::vector<int32_t> ids;
    for (int i = 0; i < n; ++i) {
        char piece[7];
        std::snprintf(piece, sizeof(piece), "<0x%02X>", bytes[i]);
        ids.push_back(m.spm_tok2id.at(piece));
    }
    result = detok(m, ids);
    return result.c_str();
}
extern "C" bool needs_retry(const int32_t* ids, int n) {
    return excessive_repetition(std::vector<int32_t>(ids, ids + n));
}
// Greedy steps over constant logits: the pick and the per-token counts only.
extern "C" void penalized_picks(float penalty, const float* logits, int V, int32_t* out, int steps) {
    cohere_v2_context c;
    c.frequency_penalty = penalty;
    core_context_bias::MatchState hw;
    std::vector<int> counts(penalty > 0.0f ? V : 0);
    std::vector<float> scratch;
    for (int i = 0; i < steps; ++i) {
        out[i] = pick_token(&c, hw, counts, logits, V, scratch);
        if (!counts.empty())
            counts[out[i]]++;
    }
}
// A decoder that loops on any span holding sample `bad` and longer than `max_ok`; spans go to out as a, b, looping.
extern "C" int split_loop(const float* pcm, int a, int b, int bad, int max_ok, int fail_call, int* out, int* calls) {
    std::vector<chunk_state> parts;
    *calls = 0;
    const bool ok = decode_in_parts(pcm, a, b, 16000, 160, [&](chunk_state& st) {
        if (++*calls == fail_call) return false;
        const bool loops = st.a <= bad && bad < st.b && st.b - st.a > max_ok;
        st.ids.assign(loops ? 200 : 5, 1);
        return true;
    }, parts);
    if (!ok) return -1;
    for (const auto& p : parts) { *out++ = p.a; *out++ = p.b; *out++ = p.looping; }
    return (int)parts.size();
}
extern "C" int retry_policy(int scenario, int beam, int* state) {
    cohere_v2_context c;
    c.m = fixture();
    c.params.beam_size = beam;
    c.params.max_new_tokens = 200;
    const auto a = c.m.spm_tok2id.at("a"), b = c.m.spm_tok2id.at("b");
    std::vector<int32_t> ids(scenario == 4 ? 10 : 183, a);
    std::vector<float> lp(ids.size(), -1.f);
    const auto before_ids = ids;
    const auto before_lp = lp;
    c.next_ids = {a, b};
    if (scenario == 1) c.fail = true;
    if (scenario == 2) c.next_ids.assign(40, b);
    if (scenario == 3) c.next_ids.clear();
    const bool changed = retry_repetitive_decode(&c, nullptr, 0, {}, ids, lp);
    state[0] = c.params.beam_size;
    state[1] = c.calls;
    state[2] = c.used_beam;
    state[3] = c.used_limit;
    state[4] = ids == before_ids && lp == before_lp;
    state[5] = ids == c.next_ids && lp == std::vector<float>(ids.size(), -.5f);
    return changed;
}
'''
        (path / 'probe.cpp').write_text(code)
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-shared', '-fPIC',
                        '-I', str(ROOT / 'src'), str(path / 'probe.cpp'), '-o', str(path / 'probe.so')],
                       check=True)
        cls.lib = ctypes.CDLL(str(path / 'probe.so'))
        cls.lib.map_words.argtypes = [ctypes.c_char_p, ctypes.c_bool]
        cls.lib.map_words.restype = ctypes.c_int
        cls.lib.word_text.argtypes = [ctypes.c_int]
        cls.lib.word_text.restype = ctypes.c_char_p
        cls.lib.label_count.argtypes = [ctypes.c_int]
        cls.lib.label_count.restype = ctypes.c_int
        cls.lib.decode_bytes.argtypes = [ctypes.c_char_p, ctypes.c_int]
        cls.lib.decode_bytes.restype = ctypes.c_char_p
        cls.lib.needs_retry.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        cls.lib.needs_retry.restype = ctypes.c_bool
        cls.lib.penalized_picks.argtypes = [ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                            ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        cls.lib.penalized_picks.restype = None
        cls.lib.split_loop.argtypes = [ctypes.POINTER(ctypes.c_float)] + [ctypes.c_int] * 5 + \
            [ctypes.POINTER(ctypes.c_int)] * 2
        cls.lib.split_loop.restype = ctypes.c_int
        cls.lib.retry_policy.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        cls.lib.retry_policy.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def map(self, text, no_space=True):
        n = self.lib.map_words(text.encode(), no_space)
        return [(self.lib.word_text(i).decode('utf-8'), self.lib.label_count(i)) for i in range(n)]

    def retry(self, ids):
        return self.lib.needs_retry((ctypes.c_int32 * len(ids))(*ids), len(ids))

    def test_issue_668_kanji_survive_byte_fallback(self):
        for text in ('寿司', '配膳', '緑茶', '捨てる'):
            with self.subTest(text=text):
                words = self.map(text)
                self.assertEqual(''.join(w for w, _ in words), text)
                self.assertTrue(all(n > 0 for _, n in words))
        self.assertIn(('寿', 3), self.map('寿司'))

    def test_adjacent_byte_characters_form_complete_individual_units(self):
        # Both Japanese characters and a supplementary-plane character use
        # byte fallback; no group may cut a Unicode scalar in half.
        self.assertEqual([w for w, _ in self.map('寿膳𠮷')], ['寿', '膳', '𠮷'])

    def test_unlabelled_punctuation_survives_on_timed_neighbors(self):
        text = '「寿司。配膳！緑茶？捨てる。」'
        words = self.map(text)
        self.assertEqual(''.join(w for w, _ in words), text)
        self.assertTrue(all(n > 0 for _, n in words))
        self.assertEqual(words[0][0], '「寿')
        self.assertIn('司。', [w for w, _ in words])
        self.assertIn('膳！', [w for w, _ in words])
        self.assertIn('茶？', [w for w, _ in words])
        self.assertEqual(words[-1][0], 'る。」')

    def test_latin_word_grouping_and_original_case_are_preserved(self):
        words = self.map('Hello, world!', no_space=False)
        self.assertEqual([w for w, _ in words], ['Hello,', 'world!'])
        self.assertEqual([n for _, n in words], [5, 5])

    def test_ascii_ellipsis_is_not_the_only_preserved_punctuation(self):
        text = '寿司。Sで...Sじゃねえ。緑茶！'
        self.assertEqual(''.join(w for w, _ in self.map(text)), text)

    def test_assembled_byte_tokens_are_valid_utf8(self):
        for raw in ('寿司𠮷'.encode(), b'\xe5' * 177, b'\xc0\xaf', b'\xed\xa0\x80',
                    b'\xf4\x90\x80\x80', b'\xe5\xaf\xbf\xe5'):
            with self.subTest(raw=raw[:12]):
                decoded = self.lib.decode_bytes(raw, len(raw)).decode('utf-8')
                # The shared sanitizer replaces each malformed byte. Python's
                # replacement policy may coalesce a truncated sequence, so
                # compare valid input exactly and assert no lost valid prefix.
                if raw == '寿司𠮷'.encode():
                    self.assertEqual(decoded, '寿司𠮷')
                elif raw.startswith('寿'.encode()):
                    self.assertEqual(decoded, '寿\ufffd')
                else:
                    self.assertEqual(decoded, '\ufffd' * len(raw))

    def test_extreme_decoder_loops_trigger_one_retry_without_truncation(self):
        for ids in ([1] + [10] * 183 + [2, 3], [1] + [11] * 505,
                    [1] + [20, 21] * 68 + [0xE5] * 177):
            self.assertTrue(self.retry(ids))

    def test_issue_672_irregular_loop_triggers_retry(self):
        # #672 never settles into a cycle: a few tokens in changing order, up
        # to the token limit or ended by EOS. Speech before it is unaffected.
        rng = random.Random(672)
        speech = list(range(100, 400))
        for distinct in (8, 33, 40):
            loop = [rng.randrange(distinct) for _ in range(190)]
            with self.subTest(distinct=distinct):
                self.assertTrue(self.retry(speech + loop))
                self.assertTrue(self.retry(speech + loop + speech[:50]))

    def test_low_diversity_speech_does_not_trigger_retry(self):
        # 48 distinct in 128 tokens is the least measured in natural speech
        # (Japanese, #668); short repetitive passages stay below the window.
        rng = random.Random(672)
        cycle = list(range(48))
        ids = []
        for _ in range(8):
            rng.shuffle(cycle)
            ids += cycle
        self.assertGreater(min(len(set(ids[i:i + 128])) for i in range(len(ids) - 127)), 40)
        self.assertFalse(self.retry(ids))
        self.assertFalse(self.retry([rng.randrange(20) for _ in range(100)] + list(range(100, 300))))

    def picks(self, penalty, logits, steps):
        out = (ctypes.c_int32 * steps)()
        self.lib.penalized_picks(penalty, (ctypes.c_float * len(logits))(*logits), len(logits), out, steps)
        return list(out)

    def test_frequency_penalty_changes_greedy_picks(self):
        logits = [1.0, .7, -5.0]
        self.assertEqual(self.picks(0.0, logits, 4), [0, 0, 0, 0])
        # 1.0, then 0.6 < 0.7, then 0.6 > 0.3, then 0.2 < 0.3
        self.assertEqual(self.picks(0.4, logits, 4), [0, 1, 0, 1])

    def test_natural_repetitions_do_not_trigger_retry(self):
        for ids in ([], [1, 2, 3], [1] + [20, 21] * 10 + [2, 3],
                    [7] * 31, list(range(506))):
            self.assertFalse(self.retry(ids))

    def test_retry_restores_requested_beam_and_replaces_tokens_with_probabilities(self):
        for beam in (1, 2, 3, 4):
            with self.subTest(beam=beam):
                state = (ctypes.c_int * 6)()
                self.assertEqual(self.lib.retry_policy(0, beam, state), 1)
                self.assertEqual(list(state), [beam, 1, 5, 200, 0, 1])

    def test_unsuccessful_retry_retains_original_tokens_and_probabilities(self):
        for scenario in (1, 2, 3):
            with self.subTest(scenario=scenario):
                state = (ctypes.c_int * 6)()
                self.assertEqual(self.lib.retry_policy(scenario, 2, state), 0)
                self.assertEqual(list(state), [2, 1, 5, 200, 1, 0])

    def split(self, a, b, bad, max_ok, quiet=None, fail_call=0):
        pcm = [.5] * b
        if quiet is not None:
            pcm[quiet:quiet + 1600] = [0.] * 1600
        out, calls = (ctypes.c_int * 300)(), ctypes.c_int()
        n = self.lib.split_loop((ctypes.c_float * b)(*pcm), a, b, bad, max_ok, fail_call, out, ctypes.byref(calls))
        return [tuple(out[3 * i:3 * i + 3]) for i in range(max(n, 0))], calls.value, n

    def test_issue_674_looping_chunk_is_cut_at_the_quietest_point(self):
        a, b = 1000, 1000 + 34 * 16000
        parts, calls, _ = self.split(a, b, bad=a + 5, max_ok=20 * 16000, quiet=a + 12 * 16000)
        self.assertEqual(calls, 2)
        self.assertEqual([p[2] for p in parts], [0, 0])
        cut = parts[0][1]
        self.assertTrue(a + 12 * 16000 <= cut <= a + 12 * 16000 + 1600, cut)

    def test_issue_674_parts_cover_the_chunk_on_whole_frames(self):
        a, b = 77, 77 + 34 * 16000 + 93
        parts, _, _ = self.split(a, b, bad=a + 14 * 16000, max_ok=3 * 16000)
        self.assertGreater(len(parts), 2)
        self.assertEqual((parts[0][0], parts[-1][1]), (a, b))
        for left, right in zip(parts, parts[1:]):
            self.assertEqual(left[1], right[0])
            self.assertEqual((left[1] - left[0]) % 160, 0)
        self.assertEqual(sum((q - p) // 160 for p, q, _ in parts), (b - a) // 160)
        self.assertFalse(any(p[2] for p in parts))

    def test_issue_674_unrecoverable_part_is_bounded_and_reported(self):
        b = 34 * 16000
        parts, calls, _ = self.split(0, b, bad=b // 2 + 5, max_ok=0)
        looping = [p for p in parts if p[2]]
        self.assertEqual(len(looping), 1)
        self.assertLess(looping[0][1] - looping[0][0], 2 * 16000)
        self.assertLess(calls, 30)

    def test_issue_674_decoder_failure_is_not_a_recovery(self):
        for call in (1, 2, 3):
            self.assertEqual(self.split(0, 34 * 16000, bad=5, max_ok=16000, fail_call=call)[2], -1)

    def test_normal_output_and_already_wide_beams_are_not_redecoded(self):
        for scenario, beam in ((4, 1), (0, 5), (0, 8)):
            with self.subTest(scenario=scenario, beam=beam):
                state = (ctypes.c_int * 6)()
                self.assertEqual(self.lib.retry_policy(scenario, beam, state), 0)
                self.assertEqual(list(state), [beam, 0, 0, -1, 1, 0])


if __name__ == '__main__':
    unittest.main()
