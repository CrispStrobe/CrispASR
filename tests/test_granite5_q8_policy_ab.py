# SPDX-License-Identifier: MIT
"""Model-free coverage of strict stage and token auditing."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/ci-heavy'))
from granite5_q8_policy_ab import STAGES, stage_audit


class Granite5PolicyAudit(unittest.TestCase):
    def test_strict_gate_and_independent_token_checks(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            logits = np.array([3, -1, 4], dtype='<f4')
            prompt = np.array([1, 2], dtype='<i4')
            ids = np.array([4, 5, 6], dtype='<i4')
            tensors = {name: logits for name in STAGES if name != 'pipeline_prefill_logits'}
            tensors.update(prompt_ids=prompt, llm_argmax=np.concatenate([prompt, ids]))
            ref = SimpleNamespace(tensors=[SimpleNamespace(name=k, data=v) for k, v in tensors.items()],
                fields={'crispasr.ref.generated_text': SimpleNamespace(contents=lambda: 'Original text.')})
            for name in STAGES:
                logits.tofile(folder / (name + '.bin'))
            prompt.tofile(folder / 'prompt_ids.bin')
            ids.tofile(folder / 'generated_ids.bin')
            ids.tofile(folder / 'dynamic_generated_ids.bin')
            (folder / 'generated_text.txt').write_text('Original text.')
            self.assertTrue(stage_audit(folder, ref)['stage_and_token_gate'])
            (logits * 1.012).tofile(folder / 'pipeline_prefill_logits.bin')
            bad = stage_audit(folder, ref)
            self.assertTrue(bad['stages']['llm_prefill_logits']['pass'])
            self.assertFalse(bad['stages']['pipeline_prefill_logits']['pass'])
            self.assertFalse(bad['stage_and_token_gate'])
            logits.tofile(folder / 'pipeline_prefill_logits.bin')
            ids[:-1].tofile(folder / 'dynamic_generated_ids.bin')
            self.assertFalse(stage_audit(folder, ref)['stage_and_token_gate'])
            ids.tofile(folder / 'dynamic_generated_ids.bin')
            (folder / 'generated_text.txt').write_text('Wrong text.')
            self.assertFalse(stage_audit(folder, ref)['stage_and_token_gate'])
            (folder / 'generated_text.txt').write_text('Original text.')
            (folder / 'encoder_out.bin').unlink()
            with self.assertRaises(FileNotFoundError):
                stage_audit(folder, ref)


if __name__ == '__main__':
    unittest.main()
