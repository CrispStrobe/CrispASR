"""Exercise production Cohere beam/retry error propagation without a model.

Both beam branches and the retry policy are extracted unchanged, and the real
shared beam search runs over controlled logits. Only decoder responses and KV
storage are replaced. This covers failure acceptance, not inference accuracy.
"""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from test_session_utf8 import definition

ROOT = Path(__file__).resolve().parents[1]


class CohereV2RetryFailures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (ROOT / 'src/cohere_v2.cpp').read_text()
        greedy = definition(source, 'bool greedy(')
        # Retain both complete beam branches. The ordinary greedy continuation
        # is outside these cases; fail if a case accidentally reaches it.
        beam_prefix = greedy[:greedy.index('    int n_past = (int)prompt.size();')]
        if beam_prefix.count('core_beam_decode::run_') != 2:
            raise AssertionError('Expected both production Cohere beam branches')
        fixture = (ROOT / 'tests/fixtures/cohere-v2-retry.cpp').read_text()
        fixture = fixture.replace('// PRODUCTION_BEAM_BRANCHES', beam_prefix + '\n    std::abort();\n}')
        functions = '\n'.join(definition(source, marker) for marker in (
            'std::string detok(', 'bool excessive_repetition(', 'bool retry_repetitive_decode('))
        fixture = fixture.replace('// PRODUCTION_RETRY_POLICY', functions)
        cls.temp = tempfile.TemporaryDirectory(prefix='cohere-v2-retry-')
        path = Path(cls.temp.name)
        (path / 'probe.cpp').write_text(fixture)
        cls.binary = path / 'probe'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1',
                        *shlex.split(os.environ.get('CXXFLAGS', '')),
                        '-I' + str(ROOT / 'src'), str(path / 'probe.cpp'), '-o', str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check_case(self, route, stage):
        # Both routes are checked against HF candidate selection and stopping rules.
        env = dict(os.environ, CRISPASR_BEAM_SEMANTICS='hf')
        run = subprocess.run([str(self.binary), route, stage], env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_looping_retry_stops_before_the_next_expansion(self):
        for route in ('batched', 'snapshot'):
            with self.subTest(route=route):
                self.check_case(route, 'loop')

    def test_aborted_beam_with_no_winner_is_retried(self):
        for route in ('batched', 'snapshot'):
            with self.subTest(route=route):
                self.check_case(route, 'aborted')

    def test_batched_prefill_failure_preserves_original(self):
        self.check_case('batched', 'prefill')

    def test_batched_first_expansion_failure_preserves_original(self):
        self.check_case('batched', 'first')

    def test_batched_late_failure_preserves_original(self):
        self.check_case('batched', 'late')

    def test_batched_successful_retry(self):
        self.check_case('batched', 'success')

    def test_snapshot_prefill_failure_preserves_original(self):
        self.check_case('snapshot', 'prefill')

    def test_snapshot_first_expansion_failure_preserves_original(self):
        self.check_case('snapshot', 'first')

    def test_snapshot_late_failure_preserves_original(self):
        self.check_case('snapshot', 'late')

    def test_snapshot_successful_retry(self):
        self.check_case('snapshot', 'success')


if __name__ == '__main__':
    unittest.main()
