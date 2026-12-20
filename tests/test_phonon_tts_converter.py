#!/usr/bin/env python3
"""Hermetic unit tests for Gradium Phonon-31M-EN support in convert-pocket-tts-to-gguf.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

for _dep in ("torch", "gguf", "safetensors", "yaml"):
    if importlib.util.find_spec(_dep) is None:
        print(f"SKIP: optional converter dependency '{_dep}' not installed", file=sys.stderr)
        raise SystemExit(0)

import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "convert_pocket_tts", ROOT / "models" / "convert-pocket-tts-to-gguf.py"
)
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MOD)


class PhononTtsConverterTest(unittest.TestCase):
    def test_parse_phonon_config_json(self):
        cfg = {
            "model_type": "gradium_phonon_tts",
            "eos_threshold": 4.0,
            "lsd_decode_steps": 1,
            "flow_lm": {
                "d_model": 512,
                "num_heads": 8,
                "num_layers": 6,
                "dim_feedforward": 2048,
                "max_period": 10000.0,
                "n_bins": 4000,
                "lut_dim": 512,
                "flow_dim": 512,
                "flow_depth": 6,
                "ldim": 32,
            },
            "mimi": {
                "channels": 1,
                "sample_rate": 24000,
                "frame_rate": 12.5,
                "dimension": 512,
                "quantizer_dimension": 32,
                "quantizer_output_dimension": 512,
                "ratios": [6, 5, 4],
                "transformer_num_layers": 2,
            },
        }
        hp = dict(MOD.FLOW_LM_HPARAMS)
        fh = dict(MOD.FLOW_HEAD_HPARAMS)
        mi = dict(MOD.MIMI_HPARAMS)
        ratios = list(MOD.SEANET_RATIOS)
        MOD.parse_phonon_config_json(cfg, hp, fh, mi, ratios)

        self.assertEqual(hp["d_model"], 512)
        self.assertEqual(hp["num_heads"], 8)
        self.assertEqual(hp["num_layers"], 6)
        self.assertEqual(hp["hidden_scale"], 4)
        self.assertEqual(hp["lut_dim"], 512)
        self.assertAlmostEqual(hp["eos_threshold"], 4.0)
        self.assertEqual(hp["lsd_decode_steps"], 1)
        self.assertEqual(fh["flow_dim"], 512)
        self.assertEqual(fh["flow_depth"], 6)
        self.assertEqual(ratios, [6, 5, 4])

    def test_remap_phonon_keys(self):
        self.assertEqual(
            MOD.remap_flow_lm_from_original(
                "condition_provider.conditioners.transcript_in_segment.embed.weight"
            ),
            "conditioner.embed.weight",
        )
        self.assertEqual(
            MOD.remap_flow_lm_from_original(
                "condition_provider.conditioners.speaker_wavs.output_proj.weight"
            ),
            "speaker_proj_weight",
        )
        self.assertEqual(
            MOD.remap_flow_lm_from_original(
                "condition_provider.conditioners.num_speakers.embed.weight"
            ),
            "__skip__",
        )
        self.assertEqual(
            MOD.remap_flow_lm_from_original(
                "condition_provider.conditioners.duration_delta.output_proj.weight"
            ),
            "__skip__",
        )
        self.assertEqual(MOD.remap_flow_lm_from_original("flow.w_s_t.0.weight"), "__skip__")

    def test_compute_phonon_cond_sum_bias(self):
        cfg = {
            "flow_lm": {"d_model": 8},
            "num_speakers": 1,
            "duration_delta": 0.0,
            "duration_delta_scale": 1000.0,
            "duration_delta_max_period": 10000.0,
            "duration_delta_embedding_dim": 4,
        }
        ns_emb = torch.zeros(4, 2)
        ns_emb[1] = torch.tensor([1.0, 2.0])
        ns_proj = torch.ones(8, 2)
        dd_proj = torch.full((8, 4), 0.5)
        tensors = {
            "flow_lm.condition_provider.conditioners.num_speakers.embed.weight": ns_emb,
            "flow_lm.condition_provider.conditioners.num_speakers.output_proj.weight": ns_proj,
            "flow_lm.condition_provider.conditioners.duration_delta.output_proj.weight": dd_proj,
        }
        bias = MOD.compute_phonon_cond_sum_bias(tensors, cfg)
        self.assertIsNotNone(bias)
        self.assertEqual(list(bias.shape), [8])
        # num_speakers contributes (1+2)=3.0; duration_delta=0 -> cos=[1,1], sin=[0,0] -> 0.5*2=1.0; total=4.0
        self.assertTrue(torch.allclose(bias, torch.full((8,), 4.0), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
