"""Exercise production Qwen alignment guards/window orchestration without weights.

Injected timestamp-head results test acceptance and transactional fallback, not
model accuracy. Actual native-word anchors deliberately have very uneven speech
density so proportional transcript partitioning cannot satisfy these cases.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def definition(source, marker):
    start = source.index(marker)
    tail = source[start:]
    # The tokenizer contains a literal '{'. Ignore comments/string/character
    # literals while finding the real function body's balanced braces.
    masked = re.sub(r'''//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''',
                    lambda match: ' ' * len(match.group()), tail, flags=re.VERBOSE)
    begin = masked.index('{')
    depth = 1
    end = begin + 1
    while depth:
        depth += (masked[end] == '{') - (masked[end] == '}')
        end += 1
    return tail[:end]


class QwenAlignmentIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        aligner = (ROOT / 'src/crispasr_aligner.cpp').read_text()
        cli = (ROOT / 'examples/cli/crispasr_run.cpp').read_text()
        cls.temp = tempfile.TemporaryDirectory(prefix='issue668-qwen-')
        path = Path(cls.temp.name)
        fixture = (ROOT / 'tests/fixtures/issue668-qwen-alignment.cpp').read_text()
        helpers = '\n'.join(definition(aligner, marker) for marker in (
            'static bool is_cjk_codepoint(', 'static bool is_alignment_punctuation(',
            'static bool is_opening_punctuation(', 'static std::pair<uint32_t, int> decode_utf8(',
            'std::vector<std::string> tokenise_words(', 'std::vector<std::string> tokenise_display_words(',
            'bool path_contains_ci(', 'bool crispasr_aligner_is_qwen3_forced_aligner('))
        fixture = fixture.replace('// PRODUCTION_TOKENIZERS', helpers)
        wrapper = '\n'.join(definition(aligner, marker) for marker in (
            'static std::vector<CrispasrAlignedWord> coalesce_qwen3_ties(',
            'static std::vector<CrispasrAlignedWord> align_qwen3_fa_one_chunk(',
            'std::vector<CrispasrAlignedWord> align_qwen3_fa('))
        fixture = fixture.replace('// PRODUCTION_WRAPPER', wrapper)
        fixture = fixture.replace('// PRODUCTION_RESTORE', definition(aligner, '    auto restore_text =') + ';')
        fixture = fixture.replace('// PRODUCTION_GROUP',
                                  definition(aligner, 'std::vector<CrispasrAlignedSegment> crispasr_group_aligned_segments('))
        functions = '\n'.join(definition(cli, marker) for marker in (
            'bool crispasr_words_have_positive_span(', 'static bool crispasr_alignment_has_input_units(',
            'static bool crispasr_align_slice_segments('))
        fixture = fixture.replace('// PRODUCTION_CLI', functions)
        (path / 'probe.cpp').write_text(fixture)
        cls.binary = path / 'probe'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1',
                        '-fsanitize=undefined', '-fno-sanitize-recover=all',
                        '-I' + str(ROOT / 'src'), str(path / 'probe.cpp'), '-o', str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check_case(self, case):
        run = subprocess.run([str(self.binary), case], capture_output=True, text=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_valid_measured_spans_keep_absolute_offset(self):
        self.check_case('valid')

    def test_sparse_ties_coalesce_without_inventing_time(self):
        self.check_case('sparse-ties')

    def test_long_collapses_and_invalid_timestamps_are_rejected(self):
        self.check_case('collapsed')

    def test_long_unanchored_audio_is_rejected_before_model_load(self):
        self.check_case('unanchored')

    def test_original_script_punctuation_and_spacing_survive_coalescing(self):
        self.check_case('restore')

    def test_long_windows_follow_native_timing_not_word_count(self):
        self.check_case('anchored')

    def test_missing_or_corrupted_native_anchors_prevent_model_work(self):
        self.check_case('incomplete')

    def test_failed_later_window_keeps_original_segments_transactionally(self):
        self.check_case('transaction')

    def test_coalesced_spans_cannot_cross_original_segment_boundaries(self):
        self.check_case('segment-boundary')

    def test_short_backend_segments_bound_long_audio_without_native_words(self):
        self.check_case('short-segments')

    def test_align_only_groups_coalesced_units_without_shifting_cues(self):
        self.check_case('grouping')


if __name__ == '__main__':
    unittest.main()
