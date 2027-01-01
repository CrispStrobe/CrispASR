"""Exercise the production Session VAD wrapper with injected detector/ASR results.

No model or network is needed: the compiled wrapper, stitcher and timestamp
mapping are the actual production functions. Injection verifies error handling,
silence and timestamp preservation, not detector or recognizer accuracy.
CRISPASR_TEST_SOURCE_REF can select an existing Git revision for an A/B check.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_session_utf8 import definition

ROOT = Path(__file__).resolve().parents[1]


def production_source(path):
    ref = os.environ.get('CRISPASR_TEST_SOURCE_REF')
    if ref:
        return subprocess.check_output(['git', 'show', f'{ref}:{path}'], cwd=ROOT, text=True)
    return (ROOT / path).read_text()


class SessionVadFailures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = production_source('src/crispasr_c_api.cpp')
        vad = production_source('src/crispasr_vad.cpp')
        fixture = (ROOT / 'tests/fixtures/issue815-session-vad.cpp').read_text()
        structs = '\n'.join(definition(source, marker) + ';' for marker in (
            'struct crispasr_session_seg {', 'struct crispasr_session_result {',
            'struct crispasr_vad_abi_opts {'))
        fixture = fixture.replace('// PRODUCTION_STRUCTS', structs)
        fixture = fixture.replace('// PRODUCTION_SHIFT', definition(source, 'static void shift_segment('))
        fixture = fixture.replace('// PRODUCTION_STITCH', '\n'.join(definition(vad, marker) for marker in (
            'crispasr_stitched_audio crispasr_stitch_vad_slices(',
            'int64_t crispasr_vad_remap_timestamp(')))
        fixture = fixture.replace('// PRODUCTION_WRAPPERS', '\n'.join(definition(source, marker) for marker in (
            'CA_EXPORT crispasr_session_result* crispasr_session_transcribe_vad_lang(',
            'CA_EXPORT crispasr_session_result* crispasr_session_transcribe_vad(')))
        cls.temp = tempfile.TemporaryDirectory(prefix='issue815-session-vad-')
        path = Path(cls.temp.name)
        (path / 'probe.cpp').write_text(fixture)
        cls.binary = path / 'probe'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1',
                        '-fsanitize=undefined', '-fno-sanitize-recover=all',
                        '-I', str(ROOT / 'src'), str(path / 'probe.cpp'),
                        '-o', str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def case(self, name):
        result = subprocess.run([str(self.binary), name], text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_requested_vad_failure_never_decodes(self):
        self.case('failure')

    def test_failed_detector_cannot_publish_partial_slices(self):
        self.case('failure-with-slices')

    def test_successful_silence_returns_empty_result_without_decoding(self):
        self.case('silence')

    def test_absent_model_preserves_plain_transcription(self):
        self.case('absent-model')

    def test_single_slice_clips_audio_and_restores_all_timestamp_offsets(self):
        self.case('single')

    def test_multiple_slices_stitch_audio_and_remap_all_timestamps(self):
        self.case('multiple')

    def test_decoder_failure_preserves_session_hygiene_state(self):
        self.case('decode-error')

    def test_null_options_keep_model_defaults(self):
        self.case('defaults')

    def test_explicit_options_reach_detector_unchanged(self):
        self.case('options')

    def test_invalid_arguments_never_run_vad_or_asr(self):
        self.case('invalid')

    def test_legacy_entry_point_has_same_error_and_silence_contract(self):
        self.case('legacy')


if __name__ == '__main__':
    unittest.main()
