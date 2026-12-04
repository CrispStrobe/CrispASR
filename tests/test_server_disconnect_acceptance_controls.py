"""Pure acceptance-predicate controls; no server/build/model/network."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'tools/ci-heavy/server_disconnect_acceptance.py'
SPEC = importlib.util.spec_from_file_location('disconnect_acceptance', PATH)
W = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(W)


def log(phase='between slices'):
    return ('parakeet: mel OK (1100 frames)\n'
            f'crispasr-server: client disconnected, stopping transcription ({phase})\n')


class Controls(unittest.TestCase):
    def test_actual_boundary_and_before_diarization_accepted(self):
        for phase in ('between slices', 'before diarization'):
            self.assertEqual(W.cancelled_phase(log(phase), phase), phase)

    def test_before_start_is_not_active_work_cancellation(self):
        with self.assertRaises(RuntimeError):
            W.cancelled_phase(log('before start'), 'between slices')

    def test_initialization_without_backend_entry_rejected(self):
        with self.assertRaises(RuntimeError):
            W.cancelled_phase(log().split('\n', 1)[1], 'between slices')

    def test_diarization_after_cancel_rejected(self):
        with self.assertRaises(RuntimeError):
            W.cancelled_phase(log() + 'sortformer global pass\n', 'between slices')

    def test_normal_completion_after_cancel_rejected(self):
        with self.assertRaises(RuntimeError):
            W.cancelled_phase(log() + 'crispasr-server: transcribed 88s audio\n', 'between slices')

    def test_missing_and_duplicate_cancel_rejected(self):
        for text in ('parakeet: mel OK\n', log() * 2):
            with self.assertRaises(RuntimeError):
                W.cancelled_phase(text, 'between slices')

    def test_multipart_preserves_audio_and_fields(self):
        body, mime = W.multipart(b'RIFF\x00\xff', {'diarize': 'true', 'response_format': 'verbose_json'})
        self.assertIn(b'RIFF\x00\xff', body)
        self.assertIn(b'name="diarize"\r\n\r\ntrue\r\n', body)
        self.assertTrue(body.endswith(b'--\r\n'))
        self.assertIn('boundary=', mime)

    def test_local_execution_refused_before_any_native_operation(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(W.subprocess, 'check_output') as native:
            with self.assertRaisesRegex(RuntimeError, 'Hosted CPU job only'):
                W.main()
            native.assert_not_called()


if __name__ == '__main__':
    unittest.main()
