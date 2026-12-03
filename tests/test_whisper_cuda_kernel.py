"""Pure CUDA-witness rejection/source guards; no hardware or model execution."""
import ast
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('cuda_worker', ROOT / 'tools/kaggle/whisper-padding-cuda/qualify.py')
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)
HEADER = 'use gpu    = 1\nflash attn = 1\nwhisper_backend_init: using CUDA0 backend\n'


def nodes(backend='CUDA0', compute=1, op='FLASH_ATTN'):
    return (f'node #  1 ({op:>10}):              node_12 (  1KB) [{backend:>5}    1.src] use=1,c={compute}: input (  1KB) [CUDA0    1.src]\n'
            f'node #  2 (   MUL_MAT):              node_13 (  1KB) [{backend:>5}    1.src] use=1,c={compute}:\n')


def phase(name, body):
    return f'WHISPER_CUDA_{name}_BEGIN\n{body}WHISPER_CUDA_{name}_END\n'


class WitnessControls(unittest.TestCase):
    def test_successful_compute_assignments_in_both_probe_phases(self):
        evidence = WORKER.cuda_placement(HEADER + phase('ENCODE', nodes()) + phase('DECODE', nodes()), 'probe')
        self.assertTrue(evidence['verified'])
        self.assertEqual(set(evidence['phases']), {'ENCODE', 'DECODE'})

    def test_allocation_and_cuda_request_alone_are_not_compute(self):
        with self.assertRaises(RuntimeError):
            WORKER.cuda_placement(HEADER + phase('ENCODE', '') + phase('DECODE', ''), 'probe')

    def test_cpu_node_with_cuda_source_does_not_count(self):
        with self.assertRaises(RuntimeError):
            WORKER.cuda_placement(HEADER + phase('ENCODE', nodes('CPU')) + phase('DECODE', nodes()), 'probe')

    def test_copy_only_cuda_assignment_does_not_count(self):
        with self.assertRaises(RuntimeError):
            WORKER.cuda_placement(HEADER + phase('ENCODE', nodes(op='CPY')) + phase('DECODE', nodes()), 'probe')

    def test_noncompute_planning_nodes_do_not_count(self):
        with self.assertRaises(RuntimeError):
            WORKER.cuda_placement(HEADER + phase('ENCODE', nodes(compute=0)) + phase('DECODE', nodes()), 'probe')

    def test_initialization_nodes_outside_actual_phase_do_not_count(self):
        with self.assertRaises(RuntimeError):
            WORKER.cuda_placement(HEADER + nodes() + phase('ENCODE', '') + phase('DECODE', nodes()), 'probe')

    def test_cli_requires_actual_decoder_boundary(self):
        with self.assertRaises(RuntimeError):
            WORKER.cuda_placement(HEADER + nodes(), 'cli')
        self.assertTrue(WORKER.cuda_placement(HEADER + 'whisper_full_with_state: strategy = 0\n' + nodes(), 'cli')['verified'])

    def test_cli_initialization_before_decode_boundary_does_not_count(self):
        with self.assertRaises(RuntimeError):
            WORKER.cuda_placement(HEADER + nodes() + 'whisper_full_with_state: strategy = 0\n', 'cli')

    def test_session_needs_complete_unambiguous_transcribe_phase(self):
        self.assertTrue(WORKER.cuda_placement(HEADER + phase('SESSION', nodes()), 'session')['verified'])
        with self.assertRaises(RuntimeError):
            WORKER.cuda_placement(HEADER + phase('SESSION', nodes()) * 2, 'session')

    def test_source_transforms_require_exact_qualified_preimages(self):
        probe = (ROOT / 'tools/kaggle/whisper-padding-cuda/fixtures/cpu-probe-e361.cpp').read_text()
        session = (ROOT / 'tools/kaggle/whisper-padding-cuda/fixtures/cpu-session-e361.py').read_text()
        transformed = WORKER.cuda_probe_source(probe)
        self.assertIn('crispasr_set_gpu_backend("cuda");', transformed)
        self.assertIn('WHISPER_CUDA_ENCODE_BEGIN', transformed)
        ast.parse(WORKER.cuda_session_source(session))
        for function, source in ((WORKER.cuda_probe_source, probe), (WORKER.cuda_session_source, session)):
            with self.assertRaises(RuntimeError):
                function(source + '\n')

    def test_local_worker_guard_rejects_before_subprocess_or_output(self):
        with patch.object(WORKER.Path, 'is_dir', return_value=False), \
                patch.object(WORKER.Path, 'mkdir') as mkdir, patch.object(WORKER.subprocess, 'run') as command:
            with self.assertRaisesRegex(RuntimeError, 'Kaggle-only'):
                WORKER.main()
            mkdir.assert_not_called()
            command.assert_not_called()

    def test_unsafe_input_paths_are_rejected(self):
        for name in ('../outside', '/absolute', 'x\\y', './x', '.', 'a//b'):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                WORKER.safe_path(Path('/virtual-root'), name)


if __name__ == '__main__':
    unittest.main()
