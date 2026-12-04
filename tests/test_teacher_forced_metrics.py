import unittest
import tempfile
from pathlib import Path

import numpy as np

from tools.teacher_forced_metrics import evaluate, load_array, load_targets


class TeacherForcedMetricsTest(unittest.TestCase):
    def test_identical(self):
        rng = np.random.default_rng(7)
        ref = rng.normal(size=(8, 11)).astype(np.float32)
        targets = np.arange(8) % 11
        got = evaluate(ref, ref.copy(), targets, chunk=3)
        self.assertEqual(got["top1"], 1.0)
        self.assertEqual(got["disagreements"], 0)
        self.assertAlmostEqual(got["delta_logprob_max_abs"], 0.0)
        self.assertAlmostEqual(got["kl_mean"], 0.0)
        self.assertAlmostEqual(got["relative_perplexity_delta"], 0.0)

    def test_top1_margin_and_chunk_invariance(self):
        ref = np.array([[4.0, 3.9, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32)
        pilot = np.array([[3.9, 4.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32)
        targets = np.array([0, 2])
        a = evaluate(ref, pilot, targets, chunk=1)
        b = evaluate(ref, pilot, targets, chunk=2)
        self.assertEqual(a["top1"], 0.5)
        self.assertEqual(a["disagreements"], 1)
        self.assertAlmostEqual(a["margin_max_at_disagreement"], 0.1, places=6)
        for key in ("delta_logprob_mean_abs", "kl_mean", "relative_perplexity_delta"):
            self.assertAlmostEqual(a[key], b[key], places=12)

    def test_raw_size_and_text_targets(self):
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d) / "x.f32"
            np.arange(6, dtype=np.float32).tofile(raw)
            self.assertEqual(load_array(raw, 2, 3).shape, (2, 3))
            with self.assertRaises(ValueError):
                load_array(raw, 3, 3)
            text = Path(d) / "ids.txt"
            text.write_text("0 1 2\n")
            self.assertEqual(load_targets(text).tolist(), [0, 1, 2])
            text.write_text("0 nope 2\n")
            with self.assertRaises(ValueError):
                load_targets(text)

    def test_rejects_nonfinite(self):
        ref = np.array([[np.nan, 0.0]])
        with self.assertRaises(ValueError):
            evaluate(ref, ref.copy(), np.array([0]))

    def test_allows_longer_target_file(self):
        ref = np.array([[2.0, 1.0, 0.0]], dtype=np.float32)
        got = evaluate(ref, ref.copy(), np.array([0, 1, 2]))
        self.assertEqual(got["rows"], 1)

    def test_rejects_bad_target(self):
        with self.assertRaises(ValueError):
            evaluate(np.zeros((1, 3)), np.zeros((1, 3)), np.array([4]))


if __name__ == "__main__":
    unittest.main()
