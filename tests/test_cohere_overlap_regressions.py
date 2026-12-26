"""Exercise production overlap stitching independently of ASR model weights.

The production functions and result structs are compiled unchanged. Controlled
decoder outputs test text/token/timestamp integrity, including interactions with
repetitive-decoder recovery. These cases do not measure recognition accuracy.
The same C++ fixtures can also be included after the full production .cpp.
"""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from test_session_utf8 import definition

ROOT = Path(__file__).resolve().parents[1]


class CohereOverlapRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (ROOT / 'src/cohere_v2.cpp').read_text()
        code = r'''
#include "cohere_v2.h"
#include "core/boundary_casing.h"
#include "core/utf8.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
constexpr const char* kTag = "cohere_v2";
'''
        code += definition(source, 'struct hparams {') + ';\n'
        code += 'struct model { hparams hp; std::vector<std::string> vocab; };\n'
        for marker in ('std::string detok(', 'std::vector<uint32_t> codepoints(',
                       'bool is_cj_char(', 'bool no_space_language('):
            code += definition(source, marker) + '\n'
        for marker in ('struct word_time {', 'struct decoded_piece {', 'struct overlap_cut {'):
            code += definition(source, marker) + ';\n'
        for marker in ('bool overlap_word_spans(', 'bool overlap_token_cut(',
                       'bool stitch_overlap(', 'bool stitch_overlaps(',
                       'template <typename T> T* dup_vec(', 'cohere_v2_result* assemble_result(',
                       'extern "C" void cohere_v2_result_free('):
            code += definition(source, marker) + '\n'
        code += (ROOT / 'tests/fixtures/cohere-v2-overlap.cpp').read_text()
        code += r'''
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try { check_overlap_regression_case(argv[1]); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "%s: %s\n", argv[1], e.what());
        return 1;
    }
    return 0;
}
'''
        cls.temp = tempfile.TemporaryDirectory(prefix='cohere-overlap-')
        path = Path(cls.temp.name)
        (path / 'probe.cpp').write_text(code)
        cls.binary = path / 'probe'
        subprocess.run([*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++17', '-O1',
                        *shlex.split(os.environ.get('CXXFLAGS', '')),
                        '-I' + str(ROOT / 'src'), str(path / 'probe.cpp'), '-o', str(cls.binary)],
                       check=True, timeout=120)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check_case(self, case):
        run = subprocess.run([str(self.binary), case], capture_output=True, text=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_recovered_previous_chunk_falls_back_or_preserves_words(self):
        self.check_case('recovered_previous')

    def test_recovered_next_chunk_falls_back_or_preserves_words(self):
        self.check_case('recovered_next')

    def test_recovered_pieces_outside_overlap_still_stitch(self):
        self.check_case('safe_recovered')

    def test_safe_recovery_preserves_deferred_corrections(self):
        self.check_case('safe_recovered_deferred')

    def test_equal_start_recovered_pieces_still_stitch(self):
        self.check_case('equal_start')

    def test_equal_end_recovered_pieces_still_stitch(self):
        self.check_case('equal_end')

    def test_identical_recovered_intervals_still_stitch(self):
        self.check_case('equal_interval')

    def test_three_chunks_preserve_words_times_ids_and_probabilities(self):
        self.check_case('three_chunks')

    def test_punctuation_and_casing_come_from_retained_tokens(self):
        self.check_case('punctuation')

    def test_cjk_byte_fallback_stays_whole(self):
        self.check_case('cjk_bytes')

    def test_unmatched_speech_is_rejected_without_mutation(self):
        self.check_case('unmatched')

    def test_missing_alignment_is_rejected_without_mutation(self):
        self.check_case('missing_alignment')

    def test_cross_word_decoder_token_requires_fallback(self):
        self.check_case('cross_word_token')

    def test_small_timing_conflict_is_clipped_without_reversing_words(self):
        self.check_case('timing_clip')

    def test_340_ms_alignment_difference_is_accepted(self):
        self.check_case('jitter_inside')

    def test_360_ms_alignment_difference_is_rejected(self):
        self.check_case('jitter_outside')

    def test_shared_silence_preserves_both_sides(self):
        self.check_case('shared_silence')

    def test_empty_middle_chunk_does_not_shift_absolute_times(self):
        self.check_case('empty_middle')


if __name__ == '__main__':
    unittest.main()
