"""Tiny CPU-only checks for sampling, encoder equivalence and timing reduction."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_inference as bench


class BenchmarkTests(unittest.TestCase):
    def test_sampling(self):
        frame = pd.DataFrame(dict(user_id=range(1, 11), item_id=range(11, 21),
                                  neg_items=[list(range(21, 120))] * 10))
        batches, rows = bench.sample_batches(frame, 5, 4)
        np.testing.assert_array_equal(rows, bench.sample_batches(frame, 5, 4)[1])
        for ids, (users, candidates) in zip(rows, batches):
            self.assertEqual(len(set(ids)), 5)
            self.assertEqual(candidates.shape, (5, 100))
            self.assertEqual(users.tolist(), (ids + 1).tolist())
            self.assertEqual(candidates[:, 0].tolist(), (ids + 11).tolist())

    def test_encoders_and_measurements(self):
        corpus = SimpleNamespace(n_users=4, n_items=6, train_clicked_set={1: {3, 4}, 2: {2}, 3: {5}})
        models = {}
        for name in bench.BASELINES:
            args = bench.config(name, "toy", Path("."), "cpu", 2024)
            args.train = 0
            models[name] = bench.MODELS[name](args, corpus).requires_grad_(False).eval()
        models["Extension"] = bench.MODELS["SimRec"](args, corpus).requires_grad_(False).eval()
        models["Extension"].load_state_dict(models["SimRec"].state_dict())
        # measure also verifies exact agreement of cached scores with each native forward.
        batch = (torch.tensor([1, 2]), torch.tensor([[2, 5, 2], [1, 3, 4]]))
        results = bench.measure(models, [batch] * 5, warmup=2)
        for name, phases in results.items():
            self.assertEqual("refresh" in phases, name != "BPRMF")
            for s in phases.values():
                self.assertEqual(len(s["samples_ms"]), 3)
                self.assertGreater(s["median_ms"], 0)
                self.assertGreaterEqual(s["p90_ms"], s["median_ms"])
        models["SimRec"].train()
        with self.assertRaises(ValueError):
            bench.measure(models, [batch], warmup=0)

    def test_quantiles(self):
        result = bench.stats([10, 3, 2, 1, 4])
        self.assertEqual(result["median_ms"], 3)
        self.assertAlmostEqual(result["p90_ms"], 7.6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
