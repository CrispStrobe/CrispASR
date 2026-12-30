"""Model-free controls for reference tracing and source discovery."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

spec = importlib.util.spec_from_file_location(
    "reference", Path(__file__).resolve().parents[1] / "tools/ci-heavy/issue813_reference.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


class ReferenceTest(unittest.TestCase):
    def test_audio_metadata_preserves_ieee_float_waveform(self):
        base = dict(channels=1, samplerate=16000, format="WAV", subtype="PCM_16", frames=16000)
        self.assertEqual(reference.audio_duration(SimpleNamespace(**base)), 1.0)
        self.assertEqual(reference.audio_duration(SimpleNamespace(**{**base, "subtype": "FLOAT"})), 1.0)
        for changed in ({"subtype": "PCM_24"}, {"channels": 2}, {"samplerate": 44100}, {"frames": 0}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                reference.audio_duration(SimpleNamespace(**{**base, **changed}))

    def test_inventory_lists_symbols_without_executing_wheel(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "package.whl"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("package/model.py", "raise RuntimeError('must not execute')\n"
                                 "class Encoder:\n    def forward(self): pass\n")
            with patch.object(reference.bench, "verify_wheel", return_value="verified"):
                inventory = reference.source_inventory(path)
            self.assertEqual([(x["name"], x["line"]) for x in inventory["package/model.py"]],
                             [("Encoder", 2), ("forward", 3)])

    def test_nested_tensor_outputs_preserve_paths(self):
        class Tensor:
            pass
        a, b = Tensor(), Tensor()
        self.assertEqual(list(reference.tensors({"a": (a, "skip"), "b": [b]}, Tensor)),
                         [("output.a.0", a), ("output.b.0", b)])

    def test_units_reject_speaker_tags_and_empty_content(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "units.json"
            for value in ([], [""], [42], ["<spk:1> hi"], "not a list"):
                path.write_text(json.dumps(value), encoding="utf-8")
                with self.subTest(value=value), self.assertRaises(ValueError):
                    reference.read_units(path)
            path.write_text(json.dumps(["日本", "語"]), encoding="utf-8")
            self.assertEqual(reference.read_units(path), ["日本", "語"])


if __name__ == "__main__":
    unittest.main()
