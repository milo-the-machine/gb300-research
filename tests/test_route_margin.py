import unittest

import numpy as np

from tools.route_margin import adjusted_scores, analyze, select_topk


class RouteMarginTest(unittest.TestCase):
    def test_adjusted_score(self):
        got = adjusted_scores(np.array([0.0]), np.array([0.25]))
        self.assertAlmostEqual(got[0], 0.75)

    def test_last_slot_near_tie(self):
        raw = np.array([3.0, 2.0, 1.0, 0.0])
        bias = np.array([0.0, 0.0, 0.0, 0.2305])
        got = analyze(raw, bias, (2, 3), topk=3)
        self.assertEqual(got["selected"], [0, 1, 2])
        self.assertEqual(got["first_excluded"], 3)
        self.assertTrue(got["pair_straddles_cut"])
        self.assertLess(abs(got["cut_margin"]), 0.001)

    def test_index_breaks_exact_tie(self):
        selected, excluded = select_topk(np.array([1.0, 1.0, 0.0]), 2)
        self.assertEqual(selected.tolist(), [0, 1])
        self.assertEqual(excluded, 2)
    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            select_topk(np.array([1.0, 0.0]), 2)
        with self.assertRaises(ValueError):
            adjusted_scores(np.array([[0.0]]), np.array([[0.0]]))
        with self.assertRaises(ValueError):
            adjusted_scores(np.array([np.nan]), np.array([0.0]))


if __name__ == "__main__":
    unittest.main()
