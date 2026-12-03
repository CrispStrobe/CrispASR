"""Pure diagnostic classification/launch guards, never model measurements."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/ci-heavy'))
SPEC = importlib.util.spec_from_file_location('attention_diag', ROOT/'tools/ci-heavy/thewhisper_attention_diag.py')
DIAG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DIAG)


class DiagnosticControls(unittest.TestCase):
    def test_matched_synthetic_switch_does_not_accept_model(self):
        result = DIAG.score_pair([1., 2.], [-1., -2.], [1., 2.])
        self.assertFalse(result['default_gate']['passed'])
        self.assertTrue(result['no_flash_gate']['passed'])
        self.assertFalse(result['model_accepted'])
        self.assertTrue(result['default_control_reproduces_failed_gate'])
        self.assertEqual(result['thresholds_unchanged'],
                         {'minimum_cosine': .999, 'maximum_relative_l2': .02})

    def test_nonreproducing_control_is_inconclusive(self):
        result = DIAG.score_pair([1., 2.], [1., 2.], [1., 2.])
        self.assertTrue(result['interpretation'].startswith('INCONCLUSIVE'))
        self.assertFalse(result['default_control_reproduces_failed_gate'])
        self.assertFalse(result['model_accepted'])

    def test_both_failed_gates_are_retained(self):
        result = DIAG.score_pair([1., 2.], [-1., -2.], [-1., -2.])
        self.assertFalse(result['default_gate']['passed'])
        self.assertFalse(result['no_flash_gate']['passed'])
        self.assertFalse(result['model_accepted'])

    def test_invalid_vectors_abort_instead_of_becoming_measurements(self):
        for value in ([], [float('nan'), 1.], [0., 0.], [1.]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                DIAG.score_pair([1., 2.], value, [1., 2.])

    def test_local_guard_precedes_subprocess_and_output(self):
        with patch.dict(os.environ, {'GITHUB_ACTIONS': 'false'}), \
                patch.object(DIAG.subprocess, 'run') as command:
            with self.assertRaisesRegex(RuntimeError, 'Hosted-only'):
                DIAG.main()
            command.assert_not_called()

    def test_prepared_paths_must_exist_inside_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'valid').write_bytes(b'control')
            self.assertEqual(DIAG.safe_path(root, 'valid'), root/'valid')
            for name in ('../outside', '/absolute', 'x\\y', 'missing', './valid'):
                with self.subTest(name=name), self.assertRaises(RuntimeError):
                    DIAG.safe_path(root, name)


if __name__ == '__main__':
    unittest.main()
