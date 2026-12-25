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

    def test_isolated_burst_against_diffuse_error(self):
        ref = np.ones((100, 8))
        burst = ref.copy()
        burst[20] *= 3  # 20% of the clip's RMS in one frame, as CPU kernels can produce
        metrics = compare("enc.block.11.out", ref, burst)
        self.assertGreater(metrics["relative_rms"], 0.05)
        self.assertEqual(metrics["frame_median"], 0)
        with self.assertRaises(ValueError):  # not expected before block 7
            compare("enc.block.3.out", ref, burst)
        burst[20:32] *= 3
        with self.assertRaises(ValueError):  # too many frames
            compare("enc.block.11.out", ref, burst)
        for name, scale in (("enc.block.11.out", 1.03), ("enc.block.3.out", 1.018), ("dec.ctc_logits", 1.01)):
            with self.assertRaises(ValueError):  # small, but in every frame
                compare(name, ref, ref * scale)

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
