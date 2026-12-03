"""Pure bounded parser/comparison controls; no remote reads or model runtime."""
import importlib.util
from pathlib import Path
import struct
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('tensor_probe', ROOT/'tools/validation/thewhisper_tensor_probe.py')
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def prefix(payload=None, ftype=0):
    header = struct.pack('<12i', 0x67676d6c, 51866, 1500, 1280, 20, 32, 448, 1280, 20, 4, 128, 1)
    filters = struct.pack('<2i', 128, 1) + bytes(128*4)
    vocabulary = struct.pack('<i', 51866) + bytes(51866*4)
    name = PROBE.TARGET_NAME.encode()
    tensor = struct.pack('<5i', 2, len(name), ftype, 1, 1280) + name
    if payload is None:
        payload = struct.pack('<1280f', *([1.0001]*1280))
    return header + filters + vocabulary + tensor + payload


class TensorProbeControls(unittest.TestCase):
    def test_extracts_the_exact_f32_bias_bytes(self):
        data = prefix()
        payload, info = PROBE.parse_bias_prefix(data)
        self.assertEqual(payload, data[-5120:])
        self.assertEqual(info['tensor_shape'], [1, 1280])
        self.assertEqual(info['tensor_ftype'], 0)
        self.assertEqual(info['prefix_bytes_parsed'], len(data))

    def test_rejects_truncation_wrong_type_and_excess_input(self):
        for data in (b'', prefix()[:-1], prefix(ftype=1), b'X'*(PROBE.CAP+1)):
            with self.subTest(bytes=len(data)), self.assertRaises(ValueError):
                PROBE.parse_bias_prefix(data)

    def test_comparison_distinguishes_f32_and_half_roundtrip(self):
        original = struct.pack('<1280f', *([1.0001]*1280))
        rounded = struct.pack('<1280f', *([1.0]*1280))
        old = PROBE.compare_bias(original, rounded)
        self.assertFalse(old['matches_source_f32'])
        self.assertTrue(old['matches_half_then_float'])
        self.assertEqual(old['changed_elements'], 1280)
        fixed = PROBE.compare_bias(original, original)
        self.assertTrue(fixed['matches_source_f32'])
        self.assertFalse(fixed['matches_half_then_float'])
        self.assertEqual(fixed['changed_elements'], 0)


if __name__ == '__main__':
    unittest.main()
