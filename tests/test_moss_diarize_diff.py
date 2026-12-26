"""CPU decoder reference tests. No weights or network access required."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class DecoderTrace(unittest.TestCase):
    def setUp(self):
        import torch
        from reference_backends.moss_diarize import _capture_decoder

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

            def forward(self, inputs_embeds):
                x = inputs_embeds
                for layer in self.layers:
                    x = layer(x + 1)
                return x

        class Model:
            def __init__(self):
                self.model = torch.nn.Module()
                self.model.language_model = Decoder()
                self.lm_head = torch.nn.Identity()
                self.wrong_token = False

            def generate(self, input_ids, **kwargs):
                self.options = kwargs
                for step in (torch.tensor([[[7., 8.], [2., 4.]]]), torch.tensor([[[3., 1.]]])):
                    self.lm_head(self.model.language_model(inputs_embeds=step))
                return torch.cat((input_ids, torch.tensor([[int(not self.wrong_token), 0]])), dim=1)

        self.model = Model()
        self.inputs = {"input_ids": torch.tensor([[8, 9]])}
        self.capture = _capture_decoder
        self.stages = {"logits", "decoder_hidden", "prompt_embeds"}

    def test_prefill_and_cached_step(self):
        import numpy as np

        out = {}
        self.capture(self.model, self.inputs, self.stages, 2, out)
        np.testing.assert_array_equal(out["prompt_embeds"], [[7, 8], [2, 4]])
        np.testing.assert_array_equal(out["decoder_hidden"], [[[3, 5], [4, 6]], [[4, 2], [5, 3]]])
        np.testing.assert_array_equal(out["logits"], [[4, 6], [5, 3]])
        np.testing.assert_array_equal(out["greedy_ids"], [1, 0])
        self.assertEqual(self.model.options, dict(max_new_tokens=2, do_sample=False,
                                                  num_beams=1, repetition_penalty=1.0))

    def test_processed_tokens_are_rejected(self):
        self.model.wrong_token = True
        with self.assertRaisesRegex(ValueError, "raw greedy"):
            self.capture(self.model, self.inputs, self.stages, 2, {})

    def test_generation_failure_propagates_and_removes_hooks(self):
        from unittest.mock import Mock

        self.model.generate = Mock(side_effect=RuntimeError("generation failed"))
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            self.capture(self.model, self.inputs, self.stages, 2, {})
        lm = self.model.model.language_model
        self.assertFalse(lm._forward_pre_hooks)
        self.assertFalse(self.model.lm_head._forward_hooks)
        for layer in lm.layers:
            self.assertFalse(layer._forward_hooks)


if __name__ == "__main__":
    unittest.main()
