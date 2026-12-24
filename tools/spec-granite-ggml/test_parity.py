import unittest

import numpy as np

from parity import compare, stages


class Parity(unittest.TestCase):
    def test_sizes(self):
        for samples, frames in [(1120, 4), (1439, 4), (1440, 5), (176000, 550)]:
            plan = list(stages(samples))
            self.assertEqual(len(plan), 21)
            self.assertEqual(plan[0], ("mel.in", frames, 320))
            self.assertEqual(plan[2], ("enc.block.0.out", frames // 2, 1024))
            self.assertEqual(plan[-1], ("dec.ctc_logits", frames // 4, 16384))

    def test_gates(self):
        ref = np.ones((3, 5))
        for bad in (ref * np.nan, ref * np.inf, ref.T, ref * 1.1):
            with self.assertRaises(ValueError):
                compare("encoder", ref, bad)
        with self.assertRaises(ValueError):
            compare("mel.in", ref, ref + 0.001)

    def test_ctc(self):
        data = np.ones((4, 3))
        data[[0, 1, 3], 1] += 0.001
        self.assertEqual(compare("dec.ctc_logits", data, data)["ids"], [1, 1])
        other = data.copy()
        other[2, 1] += 0.001
        with self.assertRaises(ValueError):
            compare("dec.ctc_logits", data, other)


if __name__ == "__main__":
    unittest.main()
