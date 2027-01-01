"""Exercise production early-abort recovery orchestration without model weights.

The original chunk decode, recursive split, retry, and full replay code is
compiled unchanged. Only encoder and decoder responses are controlled. These
checks cover ownership, output completeness, and failure handling, not ASR
accuracy or numerical parity of real inference.
"""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from test_session_utf8 import definition

ROOT = Path(__file__).resolve().parents[1]


class CohereV2EarlyAbortRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (ROOT / 'src/cohere_v2.cpp').read_text()
        fixture = (ROOT / 'tests/fixtures/cohere-v2-early-abort-recovery.cpp').read_text()
        fixture = fixture.replace('// PRODUCTION_CHUNK_STATE', definition(source, 'struct chunk_state {') + ';')
        fixture = fixture.replace('// PRODUCTION_REPETITION', definition(source, 'bool excessive_repetition('))
        functions = '\n'.join(definition(source, marker) for marker in (
            'bool retry_repetitive_decode(', 'bool decode_in_parts('))
        fixture = fixture.replace('// PRODUCTION_RECOVERY_FUNCTIONS', functions)
        start = source.index('        auto decode_part = ', source.index('    auto run_batch = '))
        end = source.index('        for (auto& st : done) {', start)
        fixture = fixture.replace('// PRODUCTION_DECODE_AND_RECOVERY', source[start:end])
        cls.temp = tempfile.TemporaryDirectory(prefix='cohere-v2-early-abort-recovery-')
        path = Path(cls.temp.name)
        (path / 'probe.cpp').write_text(fixture)
        cls.binary = path / 'probe'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1',
                        *shlex.split(os.environ.get('CXXFLAGS', '')),
                        '-I' + str(ROOT / 'src'), str(path / 'probe.cpp'), '-o', str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check_case(self, case):
        run = subprocess.run([str(self.binary), case], capture_output=True, text=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_failed_split_replays_complete_single_original(self):
        self.check_case('single')

    def test_empty_aborted_beam_replays_complete_original(self):
        self.check_case('beam')

    def test_lone_last_chunk_keeps_moved_encoder_for_replay(self):
        self.check_case('lone')

    def test_multiple_failed_splits_replay_original_batch_only_once(self):
        self.check_case('batch')

    def test_failed_split_decoder_discards_partial_parts(self):
        self.check_case('decoder-failure')

    def test_short_recursive_leaves_keep_complete_originals(self):
        self.check_case('leaves')

    def test_single_replay_failure_fails_transcription(self):
        self.check_case('single-replay-failure')

    def test_batch_replay_failure_fails_transcription(self):
        self.check_case('batch-replay-failure')


if __name__ == '__main__':
    unittest.main()
