"""Exercise production Qwen alignment guards/window orchestration without weights.

Injected timestamp-head results test acceptance and transactional fallback, not
model accuracy. Actual native-word anchors deliberately have very uneven speech
density so proportional transcript partitioning cannot satisfy these cases.
"""
import json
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
        abi = (ROOT / 'src/crispasr_c_api.cpp').read_text()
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
        fixture = fixture.replace('// PRODUCTION_STRICT', definition(
            (ROOT / 'examples/cli/crispasr_strict.h').read_text(), 'inline int crispasr_count_missing_word_ts(') +
            '\n' + definition(cli, 'static int crispasr_strict_check_words('))
        fixture = fixture.replace('// PRODUCTION_ADAPTER', definition(
            (ROOT / 'examples/cli/crispasr_aligner_cli.cpp').read_text(), 'std::vector<crispasr_word> crispasr_ctc_align('))
        fixture = fixture.replace('// PRODUCTION_ABI', '\n'.join(definition(abi, marker) for marker in (
            'CA_EXPORT crispasr_align_result* crispasr_align_words_abi(',
            'CA_EXPORT int crispasr_align_result_n_words(',
            'CA_EXPORT const char* crispasr_align_result_word_text(',
            'CA_EXPORT int64_t crispasr_align_result_word_t0(',
            'CA_EXPORT int64_t crispasr_align_result_word_t1(',
            'CA_EXPORT void crispasr_align_result_free(')).replace('CA_EXPORT ', ''))
        (path / 'probe.cpp').write_text(fixture)
        cls.binary = path / 'probe'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1',
                        '-fsanitize=undefined', '-fno-sanitize-recover=all',
                        '-I' + str(ROOT / 'src'), '-I' + str(ROOT / 'examples/cli'),
                        str(path / 'probe.cpp'), str(ROOT / 'examples/cli/crispasr_output.cpp'),
                        '-o', str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check_case(self, case, *args):
        run = subprocess.run([str(self.binary), case, *map(str, args)], capture_output=True, text=True, timeout=15,
                             cwd=self.temp.name)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        return run

    def test_valid_measured_spans_keep_absolute_offset(self):
        self.check_case('valid')

    def test_sparse_ties_coalesce_without_inventing_time(self):
        self.check_case('sparse-ties')

    def test_issue816_isolated_ask_keeps_neighbour_timestamps(self):
        self.check_case('isolated-ask')

    def test_recorded_issue816_audio_head_preserves_all_74_input_units(self):
        self.check_case('recorded-816', ROOT / 'tests/fixtures/issue816-qwen-head.tsv')

    def test_isolated_ties_respect_next_word_and_clip_grid_limit(self):
        self.check_case('isolated-bounds')

    def test_isolated_ties_survive_slice_restore_grouping_and_strict_checks(self):
        run = self.check_case('isolated-outputs')
        path = Path(self.temp.name)
        full = json.loads((path / 'isolated.json').read_text())
        words = [w for s in full['transcription'] for w in s['words']]
        self.assertEqual([(w['text'], w['t0'], w['t1']) for w in words],
                         [('you,', 1539, 1571), ('ask', 1611, 1619), ('what', 1643, 1691)])
        self.assertEqual(words[1]['offsets'], {'from': 16110, 'to': 16190})
        self.assertEqual(json.loads((path / 'align-only.json').read_text()),
                         {'word': 'ask', 'start': 16.11, 'end': 16.19})
        for name in ('verbose', 'diarized'):
            data = json.loads((path / f'{name}.json').read_text())
            self.assertEqual([(w['word'], w['start'], w['end']) for s in data['segments'] for w in s['words']],
                             [('you,', 15.39, 15.71), ('ask', 16.11, 16.19), ('what', 16.43, 16.91)])
        native = json.loads((path / 'native.json').read_text())
        self.assertEqual((native['segments'][1]['t0'], native['segments'][1]['t1']), (16110, 16190))
        self.assertEqual(json.loads((path / 'openai.json').read_text())['text'], 'you, ask what')
        for name in ('isolated.srt', 'server.srt'):
            self.assertIn('00:00:16,110 --> 00:00:16,190', (path / name).read_text())
        for name in ('isolated.vtt', 'server.vtt'):
            self.assertIn('00:00:16.110 --> 00:00:16.190', (path / name).read_text())
        self.assertIn('[00:00:16.110 --> 00:00:16.190]', run.stdout)
        self.assertIn('ask', (path / 'isolated.txt').read_text())
        self.assertIn('ask', (path / 'isolated.csv').read_text())
        self.assertIn('[00:16.11]', (path / 'isolated.lrc').read_text())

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
