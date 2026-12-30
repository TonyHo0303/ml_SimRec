"""Artificial rankings only. No dependency on training or real test outputs."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import diagnose_ideas as diag


class DiagnosisTests(unittest.TestCase):
    def test_target_weighting_coverage_and_frequency_ties(self):
        # Items 1..22 are tied at the median. Item 25 has no training event.
        median, bins = diag.frequency_groups(list(range(1, 23)) + [23]*3 + [24]*4, 25)
        self.assertEqual(median, 1)
        test = pd.DataFrame(dict(user_id=[2, 1, 2, 2], item_id=[21, 1, 24, 25]))
        raw = dict(user=np.array([1, 2]), top20=np.array([range(1, 21), range(2, 22)]),
                   n_pos=np.array([1, 3]), **{"Recall@20": np.array([1., 1/3])})
        groups = diag.by_frequency(test, raw, bins)
        self.assertEqual(groups["all"]["recall20"], 2/4)
        self.assertEqual(groups["all"]["coverage20"], 21/25)
        self.assertEqual(groups["low"]["recall20"], 1.)
        self.assertEqual(groups["low"]["coverage20"], 21/22)
        self.assertEqual(groups["high"]["recall20"], 0.)
        self.assertEqual(groups["cold"]["targets"], 1)
        self.assertEqual(diag.ratio(0, 0), "—")

    def test_pairing_and_four_disjoint_groups(self):
        targets = pd.MultiIndex.from_tuples([(2, 21), (1, 1), (2, 24), (2, 25)])
        raw = dict(rank=np.array([11, 1, 2, 15]), user=np.array([1, 2, 2, 2]), item=np.array([1, 21, 24, 25]))
        expected = {"HR@10": .5, "NDCG@10": (1 + 1/np.log2(3))/4}
        student = diag.aligned_ranks(raw, targets, expected)
        np.testing.assert_array_equal(student, [1, 11, 2, 15])
        row = diag.transitions(student, np.array([15, 1, 2, 18]), np.array([2, 1, 11, 2]))
        g = row["groups"]
        self.assertEqual(g["teacher_only"]["hits"], 1)
        self.assertEqual(g["student_only"]["hits"], 1)
        self.assertEqual(g["both"]["misses"], 1)
        self.assertEqual(g["neither"]["hits"], 1)
        self.assertEqual((row["gains"], row["losses"], row["net"]), (2, 1, 1))
        self.assertAlmostEqual(sum(x["delta_ndcg10_contribution"] for x in g.values()), row["delta_ndcg10"])


if __name__ == "__main__":
    unittest.main()
